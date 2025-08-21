#pragma once
#include <memory>
#include <string>
#include <vector>
#include "tensor.hpp"
#include "activations.hpp"

namespace nn {

// base class for layers
class Layer {
public:
    virtual ~Layer() = default;

    virtual std::string name() const = 0;

    // forward pass
    virtual Tensor forward(const Tensor& x) = 0;

    // backward pass returns gradient wrt inputs
    virtual Tensor backward(const Tensor& grad_out) = 0;

    // parameter access for optimizers
    virtual std::vector<Tensor*> params() { return {}; }
    virtual std::vector<Tensor*> grads()  { return {}; }
};

using LayerPtr = std::unique_ptr<Layer>;

} // namespace nn
