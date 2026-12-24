# Reproduction environment

The maintained outcome analysis runs on CPU. Python 3.12.14 on Windows x86-64 was used for the package checks. NumPy 2.3.5 supplies the resampling functions. The smoke and paired-distribution commands require only the Python standard library. CUDA and a GPU are unnecessary for these analyses.

Core, raw HDF5, figure and development dependencies are pinned separately. Run `python -m pip install -r configs/figure-requirements.txt` to regenerate figures with `python figures/draw.py --all --output runs/figures`. The archived PDFs embed Times New Roman. The renderer accepts installed Times New Roman regular and bold faces or the Liberation Serif fallback on Linux. Changing fonts can change the PDF and SVG bytes. Raw verification additionally requires `configs/raw-requirements.txt`.

## Numerical reproducibility

`configs/study.yaml` fixes the seeds, observation ordering, time horizons and normalization. Check the following fields in `run_manifest.json` when comparing two runs.

| Field | How to interpret it |
|---|---|
| `seeds`, `numerics.rng` | Streams used by the requested analysis. A run without resampling has null seeds and an empty RNG map. The `all` command omits the standalone `audit-chain` preset. |
| `numerics.thread_environment` | Values of `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS`. The CLI sets all three to one before loading numerical routines. |
| `numerics.blas_pools` | For resampling runs, `threadpoolctl` reports the detected BLAS libraries, versions and thread counts inside the one-thread limit. An empty list means no pool was reported. |
| `numerics.float_tolerance`, `numerics.integer_comparison` | Archived result checks use Python `math.isclose` with relative and absolute tolerances of `1e-11`. Counts, integer fields and boolean flags require exact types and values. |
| `numerics.feature_tolerance` | Raw feature and calibration checks use NumPy `allclose` with `rtol=1e-12` and `atol=1e-14`. The receipt audit records both sets of tolerances. |
| `environment_sha256` | Fingerprint of the recorded platform, Python and package versions. Different patch versions can produce different fingerprints even when the results match. |

The archived decision-budget draws and first-day cross-chip comparisons use the historical unsigned 32-bit linear congruential generator (LCG32). NumPy sampling explicitly uses `Generator(PCG64(seed))`. The bootstrap draws seed weights before map weights from the same stream. The archived stimulation routine preserves its original batching. A change in NumPy's distribution implementation can affect draws even if the generator name is unchanged. Run `python -m unittest discover -s tests -p test_numerics.py` to compare against fixed draws from the original implementation.

The floating-point tolerances preserve the release's comparison rules. These engineering thresholds have no empirical coverage guarantee across architectures. Direct calls to the matrix products use a temporary single-thread BLAS limit even when the caller has already imported NumPy. The limit is process-wide while active. For concurrent analyses, run separate CLI processes. Run timestamps and directory names are intentionally unique.

## Historical training environment

The original successful PPO processes were not rerun in this release. Complete historical driver, CUDA, GPU, dependency, process-fingerprint and GPU-hour records were not verified across all runs. The original HDF5 bytes and upstream weights, tokenizers and game code have distinct access and licensing requirements. The CLI can verify original archived training and evaluation source if the holder supplies the matching archive. That operation does not reproduce historical runtime determinism.

A future retraining run would need a locked accelerator environment, Python, NumPy and torch seeds, deterministic algorithm selection such as `torch.use_deterministic_algorithms(True)`, and recorded CUDA configuration. Some device operations use nondeterministic kernels or reject deterministic mode. The maintained CPU outcome computations do not invoke torch or replace an archived training trace.
