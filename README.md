# When Does a Larger Ring Pay Off? Ring Dimension and Time to Target in Interactive CKKS Training

Code and measurements for the paper of the same title. A client that holds the data and the secret key trains a neural
network on a GPU server that sees only CKKS ciphertexts. The client refreshes ciphertexts between layers instead of the
server bootstrapping them. The experiments measure how the cost of a training step grows with the ring dimension, and use
the gradient noise scale to decide when a larger ring reaches a target accuracy sooner.

## Contents

| Path | What it is |
|---|---|
| `src/heferl/` | Interactive training: data loading, the client (key holder) and the GPU server, run by `python -m heferl.nn_benchmark` |
| `native/fides/` | GPU worker on [FIDESlib](https://github.com/CAPS-UMU/FIDESlib): the server's ciphertext arithmetic |
| `native/trusted/` | Client-side refresh (decrypt, activation, re-encrypt) on OpenFHE 1.5.1 |
| `scripts/` | Experiment runner and the analysis scripts that produce the paper's numbers |
| `experiments/density/` | Run configurations (`A`–`F`) and the measured results |

## Measured results

`experiments/density/results.json` holds every encrypted run (two per configuration): step and epoch time, GPU memory,
traffic per step, and the largest absolute difference of any parameter from a plaintext replay of the same run.
`points.json` is the mean of the two runs per configuration. Series E (ring dimension 2^14, 2^15, 2^16) is the ring
comparison, series F (1 to 4 ciphertext blocks per step) the comparison with several blocks per step.

| Paper | Source |
|---|---|
| Table II, Fig. 4: step time, memory and traffic per ring | series E in `points.json` |
| Eq. (1) and Table III: several blocks per step | `python scripts/density_series_f.py experiments/density/points.json OUT.json` |
| Table IV, Figs. 3 and 5: noise scale and time to target | plaintext curves from `density_time_to_target.py run` (below), then `density_noise_vs_target.py` |
| Crossover thresholds, Eq. (3) | `python scripts/density_crossover.py experiments/density/points.json CURVES.json OUT.html` |

The analysis scripts need no GPU. The validation curves behind Table IV are not included: rebuild them on a CPU with
`python scripts/density_time_to_target.py run CURVES.json` (6 batch sizes x 19 learning rates, plaintext, needs the data set).

## Rerunning the encrypted experiments

Requirements: Linux, an NVIDIA H100 (FIDESlib is built for `sm_90`), CUDA 12, CMake 3.25 or later, g++, Python 3.12.

```bash
pip install -e '.[test]'
scripts/get-data.sh                    # YearPrediction MSD from UCI, checked by SHA-256
scripts/setup-fideslib.sh              # patched OpenFHE 1.5.1 + FIDESlib (commit 593ad73) + build/heferl-fides
cmake -S native/trusted -B build/heferl-trusted -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="$HOME/.local/heferl-fides"
cmake --build build/heferl-trusted -j
ray start --head                       # the runner connects to a local Ray instance

python scripts/density_experiment.py run E      # one series, or no argument for all of A-F
python scripts/density_experiment.py summary    # artifacts/density/results.json
python scripts/density_aggregate.py artifacts/density/results.json artifacts/density/points.json
```

Every run encrypts its inputs under fresh keys and is checked against a plaintext replay. Results go to
`artifacts/density` (`DENSITY_OUT`), and the GPU sampled for memory and utilization is `DENSITY_GPU` (default 0). The
executables, Ray address and data directory can be overridden from the environment (see `run()` in
`scripts/density_experiment.py`). Step times depend on the GPU and on other load on the host.

## Tests

```bash
pytest
```

Tests that need FIDESlib, the native client or a GPU are skipped when those are not available.
