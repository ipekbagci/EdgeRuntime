#include <cassert>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "features.hpp"
#include "model.hpp"

// Dense (fully connected) layer using a flat row-major weight array (out_size * in_size).
std::vector<float> dense_layer(const std::vector<float>& input,
                               const std::vector<float>& weights,
                               const std::vector<float>& bias,
                               std::size_t in_size,
                               std::size_t out_size) {
    assert(input.size() == in_size);
    assert(weights.size() == out_size * in_size);
    assert(bias.size() == out_size);

    std::vector<float> output(out_size, 0.0f);

    for (std::size_t j = 0; j < out_size; ++j) {
        float acc = 0.0f;
        const std::size_t row_offset = j * in_size;

        for (std::size_t i = 0; i < in_size; ++i) {
            acc += weights[row_offset + i] * input[i];
        }
        output[j] = acc + bias[j];
    }

    return output;
}

// Apply ReLU in-place to avoid allocating a second buffer in RAM.
void relu_inplace(std::vector<float>& values) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (values[i] < 0.0f) {
            values[i] = 0.0f;
        }
    }
}

// Return the index of the largest logit (skips Softmax since exp is monotonic).
std::size_t argmax(const std::vector<float>& scores) {
    assert(!scores.empty());

    std::size_t best_index = 0;
    float best_value = scores[0];

    for (std::size_t i = 1; i < scores.size(); ++i) {
        if (scores[i] > best_value) {
            best_value = scores[i];
            best_index = i;
        }
    }
    return best_index;
}

// Two-layer MLP forward pass: Dense -> ReLU -> Dense (logits).
std::vector<float> forward_mlp(const std::vector<float>& input, const Model& model) {
    std::vector<float> hidden = dense_layer(
        input, model.w1, model.b1, model.in_size, model.hidden_size);
    relu_inplace(hidden);
    return dense_layer(
        hidden, model.w2, model.b2, model.hidden_size, model.out_size);
}

// Measure average inference latency using steady_clock with warm-up and alternating
// inputs + volatile sink so -O3 cannot hoist or eliminate the loop.
void run_benchmark(const std::vector<float>& features,
                   const Model& model,
                   std::size_t iterations) {
    const std::size_t warmup = 1000;
    std::vector<float> inputs[2] = {features, features};
    inputs[1][0] += 1e-5f;  // Tiny perturbation prevents loop-invariant hoisting

    volatile float sink = 0.0f;

    for (std::size_t i = 0; i < warmup; ++i) {
        std::vector<float> logits = forward_mlp(inputs[i & 1u], model);
        sink = logits[0];
    }

    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        std::vector<float> logits = forward_mlp(inputs[i & 1u], model);
        std::size_t pred = argmax(logits);
        sink = logits[pred];
    }
    const auto end = std::chrono::steady_clock::now();
    (void)sink;

    const double total_us =
        std::chrono::duration<double, std::micro>(end - start).count();
    const double avg_us = total_us / static_cast<double>(iterations);
    const double inf_per_sec = 1e6 / avg_us;

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Benchmark: " << iterations << " runs | "
              << "Avg = " << avg_us << " us/inference | "
              << "Throughput = " << static_cast<long long>(inf_per_sec) << " inf/sec\n";
}

int main(int argc, char* argv[]) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: " << argv[0] << " <model_file> <accelerometer_csv> [--benchmark]\n";
        std::cerr << "Example: " << argv[0] << " models/model.bin data/running.csv --benchmark\n";
        return 1;
    }

    const std::string model_path = argv[1];
    const std::string csv_path = argv[2];
    const bool benchmark_mode = (argc == 4 && std::string(argv[3]) == "--benchmark");

    if (argc == 4 && !benchmark_mode) {
        std::cerr << "Error: unknown option: " << argv[3] << " (expected --benchmark)\n";
        return 1;
    }

    Model model;
    if (!load_model(model_path, model)) {
        std::cerr << "Error: failed to load model from " << model_path << "\n";
        return 1;
    }

    std::vector<float> features = extract_features_from_csv(csv_path);
    if (features.size() != model.in_size) {
        std::cerr << "Error: expected " << model.in_size
                  << " features, got " << features.size() << "\n";
        return 1;
    }

    std::vector<float> logits = forward_mlp(features, model);
    std::size_t pred = argmax(logits);

    const char* labels[3] = {"Standing", "Walking", "Running"};
    const char* pred_label = (pred < 3) ? labels[pred] : "Unknown";

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Model    : " << model_path
              << " (" << model.in_size << " -> " << model.hidden_size << " -> " << model.out_size << ")\n";
    std::cout << "Input CSV: " << csv_path << "\n";
    std::cout << "Logits   : [" << logits[0] << ", " << logits[1] << ", " << logits[2] << "]\n";
    std::cout << "Predicted: " << pred << " (" << pred_label << ")\n";

    if (benchmark_mode) {
        run_benchmark(features, model, 100000);
    }

    return 0;
}
