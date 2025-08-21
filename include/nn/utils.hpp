#pragma once
#include <string>
#include <vector>
#include <random>
#include "tensor.hpp"

namespace nn {

// simple utility helpers to shuffle and batch data
struct Batch {
    Tensor X;
    Tensor y;
};

inline std::vector<size_t> permute_indices(size_t n, unsigned seed = 0) {
    std::vector<size_t> idx(n);
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    std::mt19937 rng(seed ? seed : std::random_device{}());
    std::shuffle(idx.begin(), idx.end(), rng);
    return idx;
}

inline std::vector<Batch> make_batches(const Tensor& X, const Tensor& y, size_t batch_size) {
    // note: expects X.rows == y.rows
    size_t n = X.rows;
    auto idx = permute_indices(n);
    std::vector<Batch> batches;

    for (size_t start = 0; start < n; start += batch_size) {
        size_t end = std::min(n, start + batch_size);
        size_t bs = end - start;

        Tensor bx(bs, X.cols);
        Tensor by(bs, y.cols);
        for (size_t i = 0; i < bs; ++i) {
            size_t s = idx[start + i];
            for (size_t c = 0; c < X.cols; ++c) bx(i, c) = X(s, c);
            for (size_t c = 0; c < y.cols; ++c) by(i, c) = y(s, c);
        }
        batches.push_back({ std::move(bx), std::move(by) });
    }
    return batches;
}

} // namespace nn
