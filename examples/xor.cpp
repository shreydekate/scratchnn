#include <iostream>
#include <iomanip>
#include "nn/model.hpp"
#include "nn/dense.hpp"
#include "nn/sgd.hpp"
#include "nn/utils.hpp"
#include "nn/loss.hpp"
#include "nn/activations.hpp"
#include "nn/tensor.hpp"

using namespace nn;

int main() {
    // xor truth table as a tiny dataset
    Tensor X({
        {0.0, 0.0},
        {0.0, 1.0},
        {1.0, 0.0},
        {1.0, 1.0}
    });

    // one-hot labels for 2 classes: 0-> [1,0], 1-> [0,1]
    Tensor y({
        {1.0, 0.0}, // 0 xor 0 = 0
        {0.0, 1.0}, // 0 xor 1 = 1
        {0.0, 1.0}, // 1 xor 0 = 1
        {1.0, 0.0}  // 1 xor 1 = 0
    });

    // build a small network: 2 -> 8 -> 2 with relu then softmax
    Model net;
    net.add<Dense>(2, 8, Act::ReLU, /*w_scale=*/0.2);
    net.add<Dense>(8, 2, Act::Softmax, /*w_scale=*/0.2);

    SGD opt(/*lr=*/0.2, /*momentum=*/0.9);

    // simple training loop
    const size_t epochs = 5000;
    const size_t batch_size = 4;

    for (size_t e = 0; e < epochs; ++e) {
        double epoch_loss = 0.0;
        auto batches = make_batches(X, y, batch_size);
        for (auto& b : batches) {
            double L = net.train_batch(b.X, b.y, Loss::CrossEntropy, opt);
            epoch_loss += L;
        }
        if ((e + 1) % 500 == 0) {
            std::cout << "epoch " << (e + 1) << " loss: " << std::fixed << std::setprecision(6)
                      << (epoch_loss / batches.size()) << "\n";
        }
    }

    // evaluate
    std::cout << "\nresults:\n";
    Tensor preds = net.forward(X);
    for (size_t i = 0; i < preds.rows; ++i) {
        int pred_class = preds(i, 0) > preds(i, 1) ? 0 : 1;
        std::cout << "input [" << X(i,0) << ", " << X(i,1) << "] -> predicted class "
                  << pred_class << " | probs = [" << preds(i,0) << ", " << preds(i,1) << "]\n";
    }

    return 0;
}
