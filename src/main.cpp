#include <cassert>
#include <cstddef>
#include <iostream>
#include <vector>

float relu(float z) {
    if (z > 0.0f) {
        return z;
    }
    return 0.0f;
}

// Compute dot(w, x) + b using 32-bit floats and pass-by-const-ref to avoid copies.
float neuron_linear(const std::vector<float>& x,
                    const std::vector<float>& w,
                    float b) {
    assert(x.size() == w.size());

    float acc = 0.0f;
    for (std::size_t i = 0; i < x.size(); ++i) {
        acc += w[i] * x[i];
    }
    return acc + b;
}

int main() {
    const std::vector<float> w = {0.5f, -1.0f, 2.0f};
    const float b = -0.5f;

    // Test both branches of ReLU: positive z (open) and negative z (clamped to 0).
    const std::vector<float> x1 = {2.0f, 1.0f, 1.5f};
    const std::vector<float> x2 = {1.0f, 3.0f, 0.5f};

    float z1 = neuron_linear(x1, w, b);
    float y1 = relu(z1);

    float z2 = neuron_linear(x2, w, b);
    float y2 = relu(z2);

    std::cout << "EdgeRuntime - Single Neuron Check\n";
    std::cout << "Input 1 -> z = " << z1 << ", y = " << y1 << "\n";
    std::cout << "Input 2 -> z = " << z2 << ", y = " << y2 << "\n";

    return 0;
}
