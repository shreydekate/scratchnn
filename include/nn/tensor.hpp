// used to prevent duplication errors if multiple files use #include "tensor.hpp"
#pragma once
// standard library headers
#include <vector>               // dynamic arrays stored on the heap
#include <cassert>              // assertions
#include <cmath>                // math library
#include <initializer_list>     // lets you iniitialize lists like {{}, {}}
#include <algorithm>            // 
#include <stdexcept>            // 
#include <random>               // 
#include <iostream>             // 

namespace nn {

class Tensor {
public:
    // simple 2d tensor (matrix) stored row-major
    size_t rows{}, cols{};
    std::vector<double> data;

    Tensor() = default;

    Tensor(size_t r, size_t c, double v = 0.0) : rows(r), cols(c), data(r * c, v) {}

    Tensor(std::initializer_list<std::initializer_list<double>> init) {
        // build from nested init lists
        rows = init.size();
        cols = init.begin()->size();
        data.reserve(rows * cols);
        for (const auto& row : init) {
            if (row.size() != cols) throw std::runtime_error("inconsistent row size");
            data.insert(data.end(), row.begin(), row.end());
        }
    }

    inline double& operator()(size_t r, size_t c) {
        return data[r * cols + c];
    }
    inline const double& operator()(size_t r, size_t c) const {
        return data[r * cols + c];
    }

    static Tensor zeros(size_t r, size_t c) { return Tensor(r, c, 0.0); }
    static Tensor ones(size_t r, size_t c) { return Tensor(r, c, 1.0); }

    static Tensor randn(size_t r, size_t c, double mean=0.0, double stddev=1.0, unsigned seed=0) {
        Tensor t(r, c);
        std::mt19937 rng(seed ? seed : std::random_device{}());
        std::normal_distribution<double> dist(mean, stddev);
        for (auto& x : t.data) x = dist(rng);
        return t;
    }

    Tensor transpose() const {
        Tensor out(cols, rows);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                out(c, r) = (*this)(r, c);
            }
        }
        return out;
    }

    Tensor& add_inplace(const Tensor& b) {
        assert(rows == b.rows && cols == b.cols);
        for (size_t i = 0; i < data.size(); ++i) data[i] += b.data[i];
        return *this;
    }

    Tensor& add_row_inplace(const Tensor& rowvec) {
        // add row vector (1 x cols) to each row
        assert(rowvec.rows == 1 && rowvec.cols == cols);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                (*this)(r, c) += rowvec(0, c);
            }
        }
        return *this;
    }

    Tensor operator+(const Tensor& b) const {
        Tensor out = *this; out.add_inplace(b); return out;
    }

    Tensor operator-(const Tensor& b) const {
        assert(rows == b.rows && cols == b.cols);
        Tensor out(rows, cols);
        for (size_t i = 0; i < data.size(); ++i) out.data[i] = data[i] - b.data[i];
        return out;
    }

    Tensor operator*(double s) const {
        Tensor out(rows, cols);
        for (size_t i = 0; i < data.size(); ++i) out.data[i] = data[i] * s;
        return out;
    }

    static Tensor matmul(const Tensor& a, const Tensor& b) {
        // a: (m x k), b: (k x n) -> (m x n)
        assert(a.cols == b.rows);
        Tensor out(a.rows, b.cols, 0.0);
        for (size_t i = 0; i < a.rows; ++i) {
            for (size_t k = 0; k < a.cols; ++k) {
                double aik = a(i, k);
                for (size_t j = 0; j < b.cols; ++j) {
                    out(i, j) += aik * b(k, j);
                }
            }
        }
        return out;
    }

    void apply_inplace(double (*fn)(double)) {
        for (auto& x : data) x = fn(x);
    }

    static Tensor hadamard(const Tensor& a, const Tensor& b) {
        // elementwise multiply
        assert(a.rows == b.rows && a.cols == b.cols);
        Tensor out(a.rows, a.cols);
        for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = a.data[i] * b.data[i];
        return out;
    }

    static Tensor sum_rows(const Tensor& a) {
        // sum over rows -> 1 x cols
        Tensor out(1, a.cols, 0.0);
        for (size_t r = 0; r < a.rows; ++r)
            for (size_t c = 0; c < a.cols; ++c)
                out(0, c) += a(r, c);
        return out;
    }

    static Tensor softmax(const Tensor& z) {
        // softmax row-wise for stability
        Tensor out(z.rows, z.cols);
        for (size_t r = 0; r < z.rows; ++r) {
            double maxv = z(r, 0);
            for (size_t c = 1; c < z.cols; ++c) maxv = std::max(maxv, z(r, c));
            double sum = 0.0;
            for (size_t c = 0; c < z.cols; ++c) {
                out(r, c) = std::exp(z(r, c) - maxv);
                sum += out(r, c);
            }
            for (size_t c = 0; c < z.cols; ++c) out(r, c) /= (sum + 1e-12);
        }
        return out;
    }
};

} // namespace nn
