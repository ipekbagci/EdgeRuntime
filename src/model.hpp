#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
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

// Load v1 plain-text model file.
inline bool load_model_text(const std::string& file_path, Model& model) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        std::cerr << "Error: could not open model file: " << file_path << "\n";
        return false;
    }

    if (!(file >> model.in_size >> model.hidden_size >> model.out_size)) {
        std::cerr << "Error: invalid text model header in: " << file_path << "\n";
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

// Helper: read raw float32 array directly into a vector buffer without text parsing.
inline bool read_float_block(std::ifstream& file, std::vector<float>& dst) {
    const std::streamsize byte_count =
        static_cast<std::streamsize>(dst.size() * sizeof(float));
    file.read(reinterpret_cast<char*>(dst.data()), byte_count);
    return file.gcount() == byte_count;
}

// Load v2 binary model file ("EDGR" magic + 4x uint32 header + raw float32 weights).
inline bool load_model_binary(const std::string& file_path, Model& model) {
    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: could not open binary model file: " << file_path << "\n";
        return false;
    }

    char magic[4] = {};
    file.read(magic, 4);
    if (file.gcount() != 4 || std::memcmp(magic, "EDGR", 4) != 0) {
        std::cerr << "Error: invalid magic header (expected EDGR) in: " << file_path << "\n";
        return false;
    }

    std::uint32_t header[4] = {};  // version, in_size, hidden_size, out_size
    file.read(reinterpret_cast<char*>(header), sizeof(header));
    if (file.gcount() != static_cast<std::streamsize>(sizeof(header))) {
        std::cerr << "Error: truncated binary header in: " << file_path << "\n";
        return false;
    }

    if (header[0] != 2u) {
        std::cerr << "Error: unsupported binary model version: " << header[0] << "\n";
        return false;
    }

    model.in_size = header[1];
    model.hidden_size = header[2];
    model.out_size = header[3];

    model.w1.resize(model.hidden_size * model.in_size);
    model.b1.resize(model.hidden_size);
    model.w2.resize(model.out_size * model.hidden_size);
    model.b2.resize(model.out_size);

    return read_float_block(file, model.w1) &&
           read_float_block(file, model.b1) &&
           read_float_block(file, model.w2) &&
           read_float_block(file, model.b2);
}

// Auto-dispatch based on file extension (.bin -> binary loader, otherwise text loader).
inline bool load_model(const std::string& file_path, Model& model) {
    const bool is_binary =
        file_path.size() >= 4 &&
        file_path.compare(file_path.size() - 4, 4, ".bin") == 0;

    if (is_binary) {
        return load_model_binary(file_path, model);
    }
    return load_model_text(file_path, model);
}
