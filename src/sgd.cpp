#include "nn/sgd.hpp"
#include "nn/dense.hpp"

namespace nn {

void SGD::step(std::vector<Layer*>& layers) {
    // update any layer that exposes params and grads
    for (auto* l : layers) {
        auto ps = l->params();
        auto gs = l->grads();
        for (size_t i = 0; i < ps.size(); ++i) {
            Tensor* p = ps[i];
            Tensor* g = gs[i];

            // initialize velocity lazily
            auto it = velocity.find(p);
            if (it == velocity.end()) {
                velocity.emplace(p, Tensor::zeros(p->rows, p->cols));
                it = velocity.find(p);
            }

            Tensor& v = it->second;

            // v = momentum*v - lr*g
            for (size_t k = 0; k < v.data.size(); ++k) {
                v.data[k] = momentum * v.data[k] - lr * g->data[k];
                p->data[k] += v.data[k];
            }
        }
    }
}

} // namespace nn
