#pragma once
#include <vector>
#include "layer.hpp"

namespace nn {

class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void step(std::vector<Layer*>& layers) = 0;
};

} // namespace nn
