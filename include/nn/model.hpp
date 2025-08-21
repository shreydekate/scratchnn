#pragma once
#include <memory>
#include <vector>
#include <string>
#include "layer.hpp"
#include "loss.hpp"
#include "optimizer.hpp"

namespace nn {

class Model {
public:
    Model() = default;

    template <typename L, typename... Args>
    void add(Args&&... args) {
        layers_.push_back(std::make_unique<L>(std::forward<Args>(args)...));
    }

    Tensor forward(const Tensor& x) {
        Tensor out = x;
        for (auto& l : layers_) out = l->forward(out);
        return out;
    }

    double train_batch(const Tensor& x, const Tensor& y, Loss loss_type, Optimizer& opt) {
        // forward
        Tensor out = forward(x);

        // compute loss and grad
        LossResult L;
        if (loss_type == Loss::MSE) {
            L = mse_loss(out, y);
        } else {
            // assume last layer uses softmax
            L = cross_entropy_loss_softmax(out, y);
        }

        // backward
        Tensor grad = L.grad;
        for (int i = static_cast<int>(layers_.size()) - 1; i >= 0; --i) {
            grad = layers_[i]->backward(grad);
        }

        // step
        std::vector<Layer*> raw;
        raw.reserve(layers_.size());
        for (auto& p : layers_) raw.push_back(p.get());
        opt.step(raw);

        return L.value;
    }

    std::vector<std::unique_ptr<Layer>>& layers() { return layers_; }

private:
    std::vector<std::unique_ptr<Layer>> layers_;
};

} // namespace nn
