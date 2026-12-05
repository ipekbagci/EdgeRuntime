"""Train a 6 -> 8 -> 3 MLP for accelerometer activity classification (Standing/Walking/Running).

Uses only the Python standard library so anyone can reproduce training without extra packages.
Exports weights to models/model.txt in row-major order for the C++17 EdgeRuntime engine.
"""

import csv
import math
import os
import random
import struct

LABELS = ["Standing", "Walking", "Running"]
IN_SIZE = 6
HIDDEN_SIZE = 8
OUT_SIZE = 3


def compute_mean_std(values):
    """Population mean and std (divides by N, matching C++ features.hpp)."""
    n = float(len(values))
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)


def extract_features_from_csv(file_path):
    """Read x,y,z CSV and return [mean_x, std_x, mean_y, std_y, mean_z, std_z]."""
    xs, ys, zs = [], [], []
    with open(file_path, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) != 3:
                continue
            try:
                x, y, z = float(row[0]), float(row[1]), float(row[2])
            except ValueError:
                continue  # Skip header row such as "x,y,z"
            xs.append(x)
            ys.append(y)
            zs.append(z)

    mean_x, std_x = compute_mean_std(xs)
    mean_y, std_y = compute_mean_std(ys)
    mean_z, std_z = compute_mean_std(zs)
    return [mean_x, std_x, mean_y, std_y, mean_z, std_z]


def simulate_recording(activity_id, rng, num_samples=100, sample_rate_hz=50.0):
    """Generate a realistic synthetic 3-axis accelerometer window (m/s^2)."""
    # Random phone tilt so the network learns motion intensity across orientations.
    pitch = rng.uniform(-0.6, 0.6)
    roll = rng.uniform(-0.6, 0.6)
    gx = 9.81 * math.sin(roll)
    gy = 9.81 * math.cos(pitch) * math.cos(roll)
    gz = 9.81 * math.sin(pitch)

    rows = []
    phase = rng.uniform(0.0, 2.0 * math.pi)

    if activity_id == 0:  # Standing: mostly gravity + tiny sensor noise
        amp_x, amp_y, amp_z = 0.0, 0.0, 0.0
        freq = 0.0
        noise = rng.uniform(0.04, 0.18)
    elif activity_id == 1:  # Walking: steady moderate oscillation (~1.8 Hz)
        amp_x = rng.uniform(0.8, 1.8)
        amp_y = rng.uniform(1.5, 3.0)
        amp_z = rng.uniform(0.8, 1.8)
        freq = rng.uniform(1.4, 2.2)
        noise = rng.uniform(0.15, 0.45)
    else:  # Running: strong high-frequency bursts (~3.0 Hz)
        amp_x = rng.uniform(3.0, 5.5)
        amp_y = rng.uniform(5.0, 8.5)
        amp_z = rng.uniform(3.0, 5.5)
        freq = rng.uniform(2.6, 3.6)
        noise = rng.uniform(0.5, 1.2)

    for k in range(num_samples):
        t = k / sample_rate_hz
        w = 2.0 * math.pi * freq * t + phase
        x = gx + amp_x * math.sin(w) + rng.gauss(0.0, noise)
        y = gy + amp_y * math.sin(w + 0.5) + rng.gauss(0.0, noise)
        z = gz + amp_z * math.cos(w) + rng.gauss(0.0, noise)
        rows.append((x, y, z))

    return rows


def save_csv(file_path, rows):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "z"])
        for x, y, z in rows:
            writer.writerow([f"{x:.4f}", f"{y:.4f}", f"{z:.4f}"])


def forward(x, w1, b1, w2, b2):
    """Forward pass matching C++ forward_mlp: Dense -> ReLU -> Dense (logits)."""
    z1 = [0.0] * HIDDEN_SIZE
    h = [0.0] * HIDDEN_SIZE
    for j in range(HIDDEN_SIZE):
        row = j * IN_SIZE
        acc = sum(w1[row + i] * x[i] for i in range(IN_SIZE)) + b1[j]
        z1[j] = acc
        h[j] = acc if acc > 0.0 else 0.0

    logits = [0.0] * OUT_SIZE
    for j in range(OUT_SIZE):
        row = j * HIDDEN_SIZE
        logits[j] = sum(w2[row + i] * h[i] for i in range(HIDDEN_SIZE)) + b2[j]

    return z1, h, logits


def softmax(logits):
    """Numerically stable Softmax (used only during training for Cross-Entropy loss)."""
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def argmax(values):
    best_i = 0
    best_v = values[0]
    for i in range(1, len(values)):
        if values[i] > best_v:
            best_v = values[i]
            best_i = i
    return best_i


def export_model(file_path, w1, b1, w2, b2):
    """Save 6 -> 8 -> 3 parameters in flat row-major text format for C++."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", newline="\n") as f:
        f.write(f"{IN_SIZE} {HIDDEN_SIZE} {OUT_SIZE}\n")
        f.write(" ".join(f"{v:.6f}" for v in w1) + "\n")
        f.write(" ".join(f"{v:.6f}" for v in b1) + "\n")
        f.write(" ".join(f"{v:.6f}" for v in w2) + "\n")
        f.write(" ".join(f"{v:.6f}" for v in b2) + "\n")


def export_model_binary(file_path, w1, b1, w2, b2):
    """Save parameters in compact little-endian binary format (EDGR v2 header + raw float32)."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    params = w1 + b1 + w2 + b2
    with open(file_path, "wb") as f:
        # 20-byte header: 4-byte magic "EDGR" + 4x uint32 (version, in, hidden, out)
        f.write(struct.pack("<4s4I", b"EDGR", 2, IN_SIZE, HIDDEN_SIZE, OUT_SIZE))
        # Raw IEEE-754 32-bit floats in row-major order
        f.write(struct.pack(f"<{len(params)}f", *params))


def main():
    rng = random.Random(42)

    # 1) Create training dataset (120 synthetic windows per activity = 360 total)
    dataset = []
    for label in range(OUT_SIZE):
        for _ in range(120):
            rows = simulate_recording(label, rng)
            xs = [r[0] for r in rows]
            ys = [r[1] for r in rows]
            zs = [r[2] for r in rows]
            mx, sx = compute_mean_std(xs)
            my, sy = compute_mean_std(ys)
            mz, sz = compute_mean_std(zs)
            dataset.append(([mx, sx, my, sy, mz, sz], label))

    # 2) Initialize weights with small random values
    w1 = [rng.gauss(0.0, 0.25) for _ in range(HIDDEN_SIZE * IN_SIZE)]
    b1 = [0.0] * HIDDEN_SIZE
    w2 = [rng.gauss(0.0, 0.25) for _ in range(OUT_SIZE * HIDDEN_SIZE)]
    b2 = [0.0] * OUT_SIZE

    # 3) Train with full-batch gradient descent + Cross-Entropy loss
    epochs = 400
    lr = 0.03
    n_samples = float(len(dataset))

    print("Training 6 -> 8 -> 3 MLP (pure Python)...")
    for epoch in range(1, epochs + 1):
        dw1 = [0.0] * len(w1)
        db1 = [0.0] * len(b1)
        dw2 = [0.0] * len(w2)
        db2 = [0.0] * len(b2)

        total_loss = 0.0
        correct = 0

        for x, target in dataset:
            z1, h, logits = forward(x, w1, b1, w2, b2)
            probs = softmax(logits)

            total_loss += -math.log(max(probs[target], 1e-12))
            if argmax(logits) == target:
                correct += 1

            # Gradient of Cross-Entropy + Softmax with respect to logits
            dlogits = [probs[k] - (1.0 if k == target else 0.0) for k in range(OUT_SIZE)]

            # Backprop through Layer 2 (8 -> 3)
            dh = [0.0] * HIDDEN_SIZE
            for k in range(OUT_SIZE):
                row = k * HIDDEN_SIZE
                db2[k] += dlogits[k]
                for j in range(HIDDEN_SIZE):
                    dw2[row + j] += dlogits[k] * h[j]
                    dh[j] += dlogits[k] * w2[row + j]

            # Backprop through ReLU + Layer 1 (6 -> 8)
            for j in range(HIDDEN_SIZE):
                if z1[j] <= 0.0:
                    continue
                row = j * IN_SIZE
                db1[j] += dh[j]
                for i in range(IN_SIZE):
                    dw1[row + i] += dh[j] * x[i]

        # Apply averaged gradient step
        for idx in range(len(w1)):
            w1[idx] -= lr * (dw1[idx] / n_samples)
        for idx in range(len(b1)):
            b1[idx] -= lr * (db1[idx] / n_samples)
        for idx in range(len(w2)):
            w2[idx] -= lr * (dw2[idx] / n_samples)
        for idx in range(len(b2)):
            b2[idx] -= lr * (db2[idx] / n_samples)

        if epoch == 1 or epoch % 100 == 0:
            avg_loss = total_loss / n_samples
            acc = 100.0 * correct / n_samples
            print(f"  Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.4f} | Acc: {acc:5.1f}%")

    # 4) Export trained weights in both text (v1) and binary (v2) formats
    txt_path = "models/model.txt"
    bin_path = "models/model.bin"
    export_model(txt_path, w1, b1, w2, b2)
    export_model_binary(bin_path, w1, b1, w2, b2)
    txt_bytes = os.path.getsize(txt_path)
    bin_bytes = os.path.getsize(bin_path)
    print(f"\nSaved {txt_path} ({txt_bytes} bytes) and {bin_path} ({bin_bytes} bytes).")

    # 5) Generate 3 unseen demo CSV files and print Python reference scores
    demo_files = [
        ("data/standing.csv", 0),
        ("data/walking.csv", 1),
        ("data/running.csv", 2),
    ]
    print("\nPython Reference Predictions on Demo CSVs:")
    for path, true_label in demo_files:
        save_csv(path, simulate_recording(true_label, rng))
        feats = extract_features_from_csv(path)
        _, _, logits = forward(feats, w1, b1, w2, b2)
        pred = argmax(logits)
        print(
            f"  {path:18s} | Logits: [{logits[0]:7.4f}, {logits[1]:7.4f}, {logits[2]:7.4f}]"
            f" -> Pred: {pred} ({LABELS[pred]})"
        )


if __name__ == "__main__":
    main()
