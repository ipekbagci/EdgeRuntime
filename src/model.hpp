#pragma once

#include <cstddef>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Plain data container for a 2-layer MLP (Dense -> ReLU -> Dense).
struct Model {
    std::size_t in_size = 0;
    std::size_t hidden_size = 0;
    std::size_t out_size = 0;

    std::vector<float> w1;  // hidden_size * in_size (row-major)
    std::vector<float> b1;  // hidden_size
    std::vector<float> w2;  // out_size * hidden_size (row-major)
    std::vector<float> b2;  // out_size
};

// Load exported model parameters from a plain-text file produced by python/train.py.
inline bool load_model(const std::string& file_path, Model& model) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        std::cerr << "Error: could not open model file: " << file_path << "\n";
        return false;
    }

    if (!(file >> model.in_size >> model.hidden_size >> model.out_size)) {
        std::cerr << "Error: invalid model header in: " << file_path << "\n";
        return false;
    }

    model.w1.resize(model.hidden_size * model.in_size);
    model.b1.resize(model.hidden_size);
    model.w2.resize(model.out_size * model.hidden_size);
    model.b2.resize(model.out_size);

    for (std::size_t i = 0; i < model.w1.size(); ++i) {
        if (!(file >> model.w1[i])) return false;
    }
    for (std::size_t i = 0; i < model.b1.size(); ++i) {
        if (!(file >> model.b1[i])) return false;
    }
    for (std::size_t i = 0; i < model.w2.size(); ++i) {
        if (!(file >> model.w2[i])) return false;
    }
    for (std::size_t i = 0; i < model.b2.size(); ++i) {
        if (!(file >> model.b2[i])) return false;
    }

    return true;
}
