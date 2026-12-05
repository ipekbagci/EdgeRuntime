# EdgeRuntime

Lightweight, zero-dependency C++17 neural network inference engine for embedded/edge-style activity recognition from 3-axis accelerometer CSV recordings (`Standing`, `Walking`, `Running`).

Models are trained offline in pure Python (`python/train.py`), exported as a flat row-major parameter file (`models/model.txt`), and executed using only the C++17 standard library.

## Architecture

```text
Accelerometer CSV (x, y, z)
  -> Feature Extraction (6 features: mean & population std per axis)
  -> Dense (6 -> 8) + In-place ReLU
  -> Dense (8 -> 3, raw logits)
  -> argmax -> Activity Prediction (0: Standing, 1: Walking, 2: Running)
```

### Key Embedded AI Design Decisions
- **Zero external dependencies:** Inference uses only standard C++17 headers; training uses only the Python 3 standard library.
- **32-bit `float` + flat row-major weights:** All layer weights are stored contiguously in 1D arrays (`weights[j * in_size + i]`) for cache locality and low memory overhead. Total model size is **83 parameters (332 bytes)**.
- **In-place ReLU:** Negative hidden activations are zeroed directly in the existing buffer to avoid extra RAM allocations.
- **No Softmax at inference:** Because `exp(x)` is strictly monotonic, `argmax` on raw logits yields the exact same predicted class without expensive exponential/division math.
- **Train–serve numerical parity:** Both Python and C++ compute population standard deviation (dividing by `N`) using two-pass variance.

## Project Structure

```text
EdgeRuntime/
├── src/
│   ├── main.cpp         # CLI entry point + Dense, in-place ReLU, argmax
│   ├── features.hpp     # CSV parser + 6-feature mean/std extractor
│   └── model.hpp        # Flat row-major model loader
├── python/
│   └── train.py         # Pure Python 6->8->3 trainer + model exporter + demo CSVs
├── models/
│   └── model.txt        # Exported 83-parameter model (6 -> 8 -> 3)
└── data/
    ├── standing.csv
    ├── walking.csv
    └── running.csv
```

## Build & Run

### 1. (Optional) Retrain the Model in Python
```bash
python python/train.py
```

### 2. Compile the C++17 Inference Engine
```bash
g++ -std=c++17 -Wall -Wextra src/main.cpp -o edgeruntime.exe
```

### 3. Run Inference on an Accelerometer CSV
```bash
./edgeruntime.exe models/model.txt data/standing.csv
./edgeruntime.exe models/model.txt data/walking.csv
./edgeruntime.exe models/model.txt data/running.csv
```

## Python vs C++17 Verification

Using the same exported `models/model.txt` and unseen demo CSVs, the C++17 runtime matches the Python reference logits to 4 decimal places:

| Input CSV | Python Reference Logits | C++17 EdgeRuntime Logits | Prediction |
| :--- | :--- | :--- | :--- |
| `data/standing.csv` | `[ 4.6321,  1.1626, -6.3015]` | `[ 4.6321,  1.1626, -6.3015]` | `0` (Standing) |
| `data/walking.csv` | `[ 0.2610,  2.5316, -2.9041]` | `[ 0.2610,  2.5316, -2.9041]` | `1` (Walking) |
| `data/running.csv` | `[-11.5473, 3.9948,  8.1143]` | `[-11.5473, 3.9948,  8.1143]` | `2` (Running) |
