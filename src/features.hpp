#pragma once

#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Compute population mean and standard deviation (divides by N, matching NumPy ddof=0).
// Uses two-pass variance to avoid floating-point cancellation on nearly constant signals.
inline void compute_mean_std(const std::vector<float>& values,
                             float& out_mean,
                             float& out_std) {
    const float n = static_cast<float>(values.size());

    float sum = 0.0f;
    for (std::size_t i = 0; i < values.size(); ++i) {
        sum += values[i];
    }
    out_mean = sum / n;

    float sq_diff_sum = 0.0f;
    for (std::size_t i = 0; i < values.size(); ++i) {
        float diff = values[i] - out_mean;
        sq_diff_sum += diff * diff;
    }
    out_std = std::sqrt(sq_diff_sum / n);
}

// Read an accelerometer CSV (x,y,z columns) and extract 6 features:
// [mean_x, std_x, mean_y, std_y, mean_z, std_z].
inline std::vector<float> extract_features_from_csv(const std::string& file_path) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        std::cerr << "Error: could not open CSV file: " << file_path << "\n";
        return {};
    }

    std::vector<float> xs;
    std::vector<float> ys;
    std::vector<float> zs;

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        std::istringstream ss(line);
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        char c1 = '\0';
        char c2 = '\0';

        // Expect "x,y,z"; non-numeric lines such as the header are skipped cleanly.
        if ((ss >> x >> c1 >> y >> c2 >> z) && c1 == ',' && c2 == ',') {
            xs.push_back(x);
            ys.push_back(y);
            zs.push_back(z);
        }
    }

    if (xs.empty()) {
        std::cerr << "Error: no valid x,y,z rows found in: " << file_path << "\n";
        return {};
    }

    float mean_x = 0.0f, std_x = 0.0f;
    float mean_y = 0.0f, std_y = 0.0f;
    float mean_z = 0.0f, std_z = 0.0f;

    compute_mean_std(xs, mean_x, std_x);
    compute_mean_std(ys, mean_y, std_y);
    compute_mean_std(zs, mean_z, std_z);

    return {mean_x, std_x, mean_y, std_y, mean_z, std_z};
}
