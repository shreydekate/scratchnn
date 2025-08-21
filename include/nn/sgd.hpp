#pragma once
#include "optimizer.hpp"
#include <unordered_map>

namespace nn {

// simple sgd with optional momentum
class SGD : public Optimizer {
public:
    explicit SGD(double lr = 0.1, double momentum = 0.0) : lr(lr), momentum(momentum) {}

    void step(std::vector<Layer*>& layers) override;

    double lr;
    double momentum;

private:
    // velocity store keyed by param address
    std::unordered_map<const Tensor*, Tensor> velocity;
};

} // namespace nn
