#pragma once
#include "layer.hpp"
#include "utils.hpp"

namespace nn {

// fully connected layer: y = act(x * W + b)
class Dense : public Layer {
public:
    Dense(size_t in_features, size_t out_features, Act act = Act::None, double w_scale=0.01)
        : in_f(in_features), out_f(out_features), activation(act),
          W(Tensor::randn(in_features, out_features, 0.0, w_scale)),
          b(Tensor::zeros(1, out_features)),
          dW(Tensor::zeros(in_features, out_features)),
          db(Tensor::zeros(1, out_features)) {}

    std::string name() const override { return "Dense"; }

    Tensor forward(const Tensor& x) override {
        // cache input for backprop
        X = x;
        // z = xW + b
        Z = Tensor::matmul(x, W);
        Z.add_row_inplace(b);
        // activation
        Y = activate_forward(Z, activation, act_cache);
        return Y;
    }

    Tensor backward(const Tensor& grad_out) override {
        // grad wrt pre-activation
        Tensor dZ;
        if (activation == Act::Softmax) {
            // when used with cross-entropy, the grad_out passed in should already be dL/dZ
            dZ = grad_out;
        } else {
            dZ = activate_backward(grad_out, act_cache, activation);
        }

        // grads wrt weights and bias
        Tensor XT = X.transpose();
        dW = Tensor::matmul(XT, dZ) * (1.0 / static_cast<double>(X.rows));
        db = Tensor::sum_rows(dZ) * (1.0 / static_cast<double>(X.rows));

        // grad wrt inputs
        Tensor WT = W.transpose();
        Tensor dX = Tensor::matmul(dZ, WT);
        return dX;
    }

    std::vector<Tensor*> params() override { return { &W, &b }; }
    std::vector<Tensor*> grads()  override { return { &dW, &db }; }

    // public for simplicity (helps optimizers access shapes), still treat carefully
    size_t in_f, out_f;
    Act activation;

    Tensor W, b;
    Tensor dW, db;

private:
    Tensor X, Z, Y; // caches
    ActivationCache act_cache;
};

} // namespace nn
