#include <cassert>
#include <cstddef>
#include <iostream>
#include <vector>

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

    // 1) Small 2 -> 2 -> 3 golden-reference check (easy to verify by hand)
    const std::vector<float> x_small = {1.0f, 2.0f};
    const std::vector<float> w1_small = {
        1.0f,  1.0f,   // neuron 0
        1.0f, -2.0f    // neuron 1
    };
    const std::vector<float> b1_small = {0.0f, 0.0f};
    const std::vector<float> w2_small = {
       -1.0f,  1.0f,   // class 0
        0.5f,  2.0f,   // class 1
        2.0f, -1.0f    // class 2
    };
    const std::vector<float> b2_small = {0.0f, 1.0f, -1.0f};

    std::vector<float> logits_small = forward_mlp(
        x_small, w1_small, b1_small, w2_small, b2_small, 2, 2, 3);
    std::size_t pred_small = argmax(logits_small);

    std::cout << "[2->2->3 Check] Logits: "
              << logits_small[0] << ", "
              << logits_small[1] << ", "
              << logits_small[2]
              << " -> Pred: " << pred_small << " (" << labels[pred_small] << ")\n";

    // 2) Target 6 -> 8 -> 3 EdgeRuntime shape check (dummy weights before Python training)
    const std::vector<float> x_edge = {0.5f, 1.0f, -0.5f, 1.5f, 0.0f, 2.0f};
    const std::vector<float> w1_edge(8 * 6, 0.1f);
    const std::vector<float> b1_edge(8, 0.0f);
    const std::vector<float> w2_edge(3 * 8, 0.2f);
    const std::vector<float> b2_edge = {-0.5f, 0.2f, 0.8f};

    std::vector<float> logits_edge = forward_mlp(
        x_edge, w1_edge, b1_edge, w2_edge, b2_edge, 6, 8, 3);
    std::size_t pred_edge = argmax(logits_edge);

    std::cout << "[6->8->3 Shape] Logits: "
              << logits_edge[0] << ", "
              << logits_edge[1] << ", "
              << logits_edge[2]
              << " -> Pred: " << pred_edge << " (" << labels[pred_edge] << ")\n";

    return 0;
}
