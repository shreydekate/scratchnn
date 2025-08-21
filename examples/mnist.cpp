#include <fstream>
#include <cstdint>
#include <vector>
#include <string>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <algorithm>

#include "nn/model.hpp"
#include "nn/dense.hpp"
#include "nn/sgd.hpp"
#include "nn/utils.hpp"
#include "nn/loss.hpp"
#include "nn/activations.hpp"
#include "nn/tensor.hpp"

using namespace nn;

// ---------- simple IDX reader (expects uncompressed .ubyte files) ----------

// read big-endian uint32 from a binary stream
static uint32_t be32(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | uint32_t(b[3]);
}

// load MNIST images from idx file into a (N x 784) tensor in [0,1]
static Tensor load_mnist_images(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("failed to open " + path);

    uint32_t magic = be32(f);
    uint32_t n = be32(f);
    uint32_t rows = be32(f);
    uint32_t cols = be32(f);

    if (magic != 0x00000803) throw std::runtime_error("bad magic for images: " + std::to_string(magic));
    if (rows != 28 || cols != 28) throw std::runtime_error("expected 28x28 images");

    size_t pixels = size_t(rows) * size_t(cols);
    std::vector<unsigned char> buf(size_t(n) * pixels);
    f.read(reinterpret_cast<char*>(buf.data()), buf.size());
    if (!f) throw std::runtime_error("short read for images");

    Tensor X(n, pixels, 0.0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t p = 0; p < pixels; ++p) {
            // normalize to [0,1]
            X(i, p) = static_cast<double>(buf[i * pixels + p]) / 255.0;
        }
    }
    return X;
}

// load MNIST labels into one-hot (N x 10)
static Tensor load_mnist_labels(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("failed to open " + path);

    uint32_t magic = be32(f);
    uint32_t n = be32(f);
    if (magic != 0x00000801) throw std::runtime_error("bad magic for labels: " + std::to_string(magic));

    std::vector<unsigned char> buf(n);
    f.read(reinterpret_cast<char*>(buf.data()), buf.size());
    if (!f) throw std::runtime_error("short read for labels");

    Tensor y(n, 10, 0.0);
    for (size_t i = 0; i < n; ++i) {
        unsigned char cls = buf[i];
        if (cls > 9) throw std::runtime_error("label out of range");
        y(i, static_cast<size_t>(cls)) = 1.0;
    }
    return y;
}

// compute accuracy for one-hot labels
static double accuracy(const Tensor& probs, const Tensor& y_true) {
    size_t correct = 0;
    for (size_t r = 0; r < probs.rows; ++r) {
        // argmax prediction
        size_t pidx = 0;
        double pmax = probs(r, 0);
        for (size_t c = 1; c < probs.cols; ++c) {
            if (probs(r, c) > pmax) { 
                pmax = probs(r, c);
                pidx = c;
            }
        }
        // argmax label
        size_t tidx = 0;
        for (size_t c = 0; c < y_true.cols; ++c) {
            if (y_true(r, c) > y_true(r, tidx)) tidx = c;
        }
        if (pidx == tidx) ++correct;
    }
    return static_cast<double>(correct) / static_cast<double>(probs.rows);
}

// create a mini-batch (copy rows by index) without storing all batches at once
static void make_batch(const Tensor& X, const Tensor& y, const std::vector<size_t>& idx, 
                       size_t start, size_t end, Tensor& bx, Tensor& by) {
    size_t bs = end - start;
    for (size_t i = 0; i < bs; ++i) {
        size_t s = idx[start + i];
        for (size_t c = 0; c < X.cols; ++c) 
            bx(i, c) = X(s, c);
        for (size_t c = 0; c < y.cols; ++c) 
            by(i, c) = y(s, c);
    }
}

// ----- helpers for cli parsing -----

// parse a value that may be given as -f=123 or "-f 123"
static std::string take_flag_value(int& i, int argc, char** argv, const std::string& arg) {
    auto eq = arg.find('=');
    if (eq != std::string::npos) return arg.substr(eq + 1);
    if (i + 1 < argc && argv[i + 1][0] != '-') { ++i; return std::string(argv[i]); }
    return {};
}

// parse size_t with support for "all" / "*" / "0" meaning "no limit"
static bool parse_size(const std::string& s, size_t& out) {
    if (s.empty()) return false;
    std::string t = s;
    std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c){ return std::tolower(c); });
    if (t == "all" || t == "*" || t == "0") { out = 0; return true; }
    try {
        size_t pos = 0;
        unsigned long long v = std::stoull(t, &pos);
        if (pos != t.size()) return false;
        out = static_cast<size_t>(v);
        return true;
    } catch (...) { return false; }
}

int main(int argc, char** argv) {
    // default hyperparams
    std::string data_dir;
    size_t epochs      = 5;   // -e / --epochs
    size_t train_limit = 0;   // -trl / --train-limit  (0/all/* => no limit)
    size_t test_limit  = 0;   // -tl  / --test-limit   (0/all/* => no limit)

    auto print_usage = [&](){
        std::cerr <<
          "usage:\n"
          "  " << argv[0] << " <data_dir> [flags]\n\n"
          "flags (order-independent):\n"
          "  -e N,   --epochs N         number of epochs (default " << epochs << ")\n"
          "  -trl N, --train-limit N    limit training samples; 0/all/* = no limit\n"
          "  -tl N,  --test-limit N     limit test samples;     0/all/* = no limit\n"
          "  -h,     --help             show this message\n";
    };

    // parse argv (positional data_dir + flags in any order)
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        // positional data_dir = first non-flag arg
        if (!arg.empty() && arg[0] != '-') {
            if (data_dir.empty()) { data_dir = arg; continue; }
            std::cerr << "unexpected positional argument: " << arg << "\n";
            print_usage(); return 1;
        }

        if (arg == "-h" || arg == "--help") { print_usage(); return 0; }

        if (arg.rfind("-e", 0) == 0 || arg.rfind("--epochs", 0) == 0) {
            std::string v = take_flag_value(i, argc, argv, arg);
            size_t tmp{};
            if (!parse_size(v, tmp) || tmp == 0) {
                std::cerr << "bad value for epochs: '" << v << "' (must be >= 1)\n";
                return 1;
            }
            epochs = tmp; continue;
        }
        if (arg.rfind("-trl", 0) == 0 || arg.rfind("--train-limit", 0) == 0) {
            std::string v = take_flag_value(i, argc, argv, arg);
            if (!parse_size(v, train_limit)) {
                std::cerr << "bad value for train-limit: '" << v << "'\n";
                return 1;
            }
            continue;
        }
        if (arg.rfind("-tl", 0) == 0 || arg.rfind("--test-limit", 0) == 0) {
            std::string v = take_flag_value(i, argc, argv, arg);
            if (!parse_size(v, test_limit)) {
                std::cerr << "bad value for test-limit: '" << v << "'\n";
                return 1;
            }
            continue;
        }

        std::cerr << "unknown flag: " << arg << "\n";
        print_usage(); return 1;
    }

    if (data_dir.empty()) {
        std::cerr << "missing <data_dir>\n";
        print_usage(); return 1;
    }

    // load data
    auto path = [&](const char* file) { return data_dir + "/" + file; };
    std::cout << "loading MNIST from " << data_dir << " ...\n";
    Tensor Xtr = load_mnist_images(path("train-images-idx3-ubyte"));
    Tensor ytr = load_mnist_labels(path("train-labels-idx1-ubyte"));
    Tensor Xte = load_mnist_images(path("t10k-images-idx3-ubyte"));
    Tensor yte = load_mnist_labels(path("t10k-labels-idx1-ubyte"));
    if (Xtr.rows != ytr.rows || Xte.rows != yte.rows) {
        std::cerr << "mismatched image/label counts\n"; return 1;
    }

    // optional limits
    auto clamp_rows = [](Tensor& A, size_t keep) {
        if (keep == 0 || keep >= A.rows) return;
        Tensor B(keep, A.cols);
        for (size_t r = 0; r < keep; ++r)
            for (size_t c = 0; c < A.cols; ++c)
                B(r, c) = A(r, c);
        A = std::move(B);
    };
    clamp_rows(Xtr, train_limit); clamp_rows(ytr, train_limit);
    clamp_rows(Xte, test_limit);  clamp_rows(yte, test_limit);

    std::cout << "train set: " << Xtr.rows << " samples, input dim " << Xtr.cols << "\n";
    std::cout << "test  set: " << Xte.rows << " samples\n";

    // build model
    Model net;
    net.add<Dense>(784, 128, Act::ReLU,   0.05);
    net.add<Dense>(128,  10,  Act::Softmax, 0.05);

    SGD opt(0.1, 0.9);
    const size_t batch_size = 128;

    // training loop
    for (size_t e = 0; e < epochs; ++e) {
        auto idx = permute_indices(Xtr.rows);
        double epoch_loss = 0.0;
        size_t steps = 0;

        // pre-allocate batch tensors; resize for last partial batch
        Tensor bx(batch_size, Xtr.cols);
        Tensor by(batch_size, ytr.cols);

        for (size_t start = 0; start < Xtr.rows; start += batch_size) {
            size_t end = std::min(Xtr.rows, start + batch_size);
            size_t bs  = end - start;
            if (bs != batch_size) { bx = Tensor(bs, Xtr.cols); by = Tensor(bs, ytr.cols); }

            // use helper to fill the batch
            make_batch(Xtr, ytr, idx, start, end, bx, by);

            epoch_loss += net.train_batch(bx, by, Loss::CrossEntropy, opt);
            ++steps;
        }

        // evaluate with helper
        Tensor probs = net.forward(Xte);
        double acc = accuracy(probs, yte);

        std::cout << "epoch " << (e + 1)
                  << "  loss: " << std::fixed << std::setprecision(6) << (epoch_loss / std::max<size_t>(steps,1))
                  << "  test_acc: " << std::setprecision(4) << (acc * 100.0) << "%\n";
    }
    return 0;
}
