#include <cassert>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

#include "features.hpp"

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
std::vector<float> forward_mlp(const std::vector<float>& input,
                               const std::vector<float>& w1,
                               const std::vector<float>& b1,
                               const std::vector<float>& w2,
                               const std::vector<float>& b2,
                               std::size_t in_size,
                               std::size_t hidden_size,
                               std::size_t out_size) {
    std::vector<float> hidden = dense_layer(input, w1, b1, in_size, hidden_size);
    relu_inplace(hidden);
    return dense_layer(hidden, w2, b2, hidden_size, out_size);
}

int main() {
    const char* labels[3] = {"Standing", "Walking", "Running"};

    // 1) Extract 6 features from the sample accelerometer CSV
    const std::string csv_path = "data/sample_test.csv";
    std::vector<float> features = extract_features_from_csv(csv_path);
    if (features.size() != 6) {
        return 1;
    }

    std::cout << "[CSV Features] " << csv_path << "\n";
    std::cout << "  x -> mean = " << features[0] << ", std = " << features[1] << "\n";
    std::cout << "  y -> mean = " << features[2] << ", std = " << features[3] << "\n";
    std::cout << "  z -> mean = " << features[4] << ", std = " << features[5] << "\n";

    // 2) Feed the 6 extracted features into the 6 -> 8 -> 3 network (placeholder weights)
    const std::vector<float> w1(8 * 6, 0.1f);
    const std::vector<float> b1(8, 0.0f);
    const std::vector<float> w2(3 * 8, 0.2f);
    const std::vector<float> b2 = {-0.5f, 0.2f, 0.8f};

    std::vector<float> logits = forward_mlp(features, w1, b1, w2, b2, 6, 8, 3);
    std::size_t pred = argmax(logits);

    std::cout << "[6->8->3 Inference] Logits: "
              << logits[0] << ", " << logits[1] << ", " << logits[2]
              << " -> Pred: " << pred << " (" << labels[pred] << ")\n";

    return 0;
}
