#pragma once
#include "tensor.hpp"
#include "activations.hpp"

namespace nn {

// supports mse and cross-entropy (expects one-hot targets)
enum class Loss { MSE, CrossEntropy };

struct LossResult {
    double value{};
    Tensor grad; // gradient w.r.t. predictions
};

inline LossResult mse_loss(const Tensor& y_pred, const Tensor& y_true) {
    // L = mean((y_pred - y_true)^2)
    auto diff = y_pred - y_true;
    double sum = 0.0;
    for (double v : diff.data) sum += v * v;
    double val = sum / static_cast<double>(diff.data.size());

    // dL/dy_pred = 2*(y_pred - y_true)/N
    Tensor grad = diff * (2.0 / static_cast<double>(diff.data.size()));
    return { val, grad };
}

inline LossResult cross_entropy_loss_softmax(const Tensor& logits_softmax, const Tensor& y_true) {
    // assumes logits already passed through softmax; y_true one-hot
    // L = -mean(sum(y_true * log(y_pred)))
    double eps = 1e-12;
    double sum = 0.0;
    size_t rows = logits_softmax.rows;
    size_t cols = logits_softmax.cols;

    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            double p = logits_softmax(r, c);
            double t = y_true(r, c);
            if (t > 0.0) sum += -std::log(p + eps);
        }
    }
    double val = sum / static_cast<double>(rows);

    // with softmax + cross-entropy, grad simplifies: (y_pred - y_true)/batch
    Tensor grad = (logits_softmax - y_true) * (1.0 / static_cast<double>(rows));
    return { val, grad };
}

} // namespace nn
