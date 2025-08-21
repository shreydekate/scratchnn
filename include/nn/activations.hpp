#pragma once
#include "tensor.hpp"

namespace nn {

// activation kind
enum class Act { None, ReLU, Sigmoid, Tanh, Softmax };

// helpers return pair of (activation_out, local_grad) except softmax handled with loss
inline double relu_fn(double x) { return x > 0.0 ? x : 0.0; }
inline double relu_grad(double x) { return x > 0.0 ? 1.0 : 0.0; }

inline double sigmoid_fn(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double sigmoid_grad_from_y(double y) { return y * (1.0 - y); }

inline double tanh_fn(double x) { return std::tanh(x); }
inline double tanh_grad_from_y(double y) { return 1.0 - y * y; }

struct ActivationCache {
    // stores outputs to compute grads cheaply
    Tensor y;
};

inline Tensor activate_forward(const Tensor& z, Act a, ActivationCache& cache) {
    Tensor y = z; // copy then apply
    switch (a) {
        case Act::None:
            cache.y = y;
            return y;
        case Act::ReLU:
            for (auto& v : y.data) v = relu_fn(v);
            cache.y = y;
            return y;
        case Act::Sigmoid:
            for (auto& v : y.data) v = sigmoid_fn(v);
            cache.y = y;
            return y;
        case Act::Tanh:
            for (auto& v : y.data) v = tanh_fn(v);
            cache.y = y;
            return y;
        case Act::Softmax:
            // softmax is applied row-wise
            y = Tensor::softmax(z);
            cache.y = y;
            return y;
    }
    return y;
}

inline Tensor activate_backward(const Tensor& grad_out, const ActivationCache& cache, Act a) {
    // computes dL/dz from dL/dy for elementwise activations
    switch (a) {
        case Act::None:
            return grad_out;
        case Act::ReLU: {
            Tensor g = cache.y; // y after relu equals max(0,z)
            for (size_t i = 0; i < g.data.size(); ++i) g.data[i] = g.data[i] > 0.0 ? 1.0 : 0.0;
            return Tensor::hadamard(grad_out, g);
        }
        case Act::Sigmoid: {
            Tensor g = cache.y;
            for (size_t i = 0; i < g.data.size(); ++i) g.data[i] = sigmoid_grad_from_y(g.data[i]);
            return Tensor::hadamard(grad_out, g);
        }
        case Act::Tanh: {
            Tensor g = cache.y;
            for (size_t i = 0; i < g.data.size(); ++i) g.data[i] = tanh_grad_from_y(g.data[i]);
            return Tensor::hadamard(grad_out, g);
        }
        case Act::Softmax:
            // for softmax + cross-entropy we do combined gradient elsewhere
            return grad_out; 
    }
    return grad_out;
}

} // namespace nn
