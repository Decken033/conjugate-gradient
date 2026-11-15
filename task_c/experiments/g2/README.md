# G2 Two GPU fusions

Compare none and both fusion modes in the same executable.

## Source and build

`src/`, `include/`, tests and CMake retain the supplied implementation. Each version is built independently. Run these commands from the repository root:

```bash
bash scripts/build.sh g2 cuda
bash scripts/test.sh g2 cuda
```

CPU-only compilation and tests do not need CUDA:

```bash
bash scripts/build.sh g2 cpu
bash scripts/test.sh g2 cpu
```

Use `BUILD_PROFILE=cpu` for CPU cases in that build. A CPU-only binary rejects GPU requests; there is no silent GPU fallback.

## Code entry points

- `src/main.cpp`: CLI, input preparation and raw outputs.
- `src/solver.cpp`: shared ordinary CG controller and true-residual verification.
- `src/gpu_backend.cu`: device resources and GPU operations.
- `src/cpu_backend.cpp`: CPU control path.

## Independent experiment cases

The exact argument list is printed before execution. `full` uses the listed input with 5 warmups and 10 measured solves by default. `smoke` uses one warmup and one measured solve, a 32 by 32 or 16 cubed Poisson grid, or the small SPD fixture for thermal cases. Smoke output is not a reproduction of a performance measurement.

| Case | Input | Execution | Extra options | Archived evidence |
|---|---|---|---|---|
| `poisson_2d512_gpu_both` | 2d 512 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --gpu-fusion both` | [CSV](../../results/g2/recorded/g2/poisson_2d512_gpu_both.csv) (10 rows) |
| `poisson_2d512_gpu_none` | 2d 512 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --gpu-fusion none` | [CSV](../../results/g2/recorded/g2/poisson_2d512_gpu_none.csv) (10 rows) |
| `poisson_3d128_gpu_both` | 3d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --gpu-fusion both` | [CSV](../../results/g2/recorded/g2/poisson_3d128_gpu_both.csv) (10 rows) |
| `poisson_3d128_gpu_none` | 3d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --gpu-fusion none` | [CSV](../../results/g2/recorded/g2/poisson_3d128_gpu_none.csv) (10 rows) |
| `poisson_3d256_gpu_both` | 3d 256 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --gpu-fusion both` | [CSV](../../results/g2/recorded/g2/poisson_3d256_gpu_both.csv) (10 rows) |
| `poisson_3d256_gpu_none` | 3d 256 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --gpu-fusion none` | [CSV](../../results/g2/recorded/g2/poisson_3d256_gpu_none.csv) (10 rows) |
| `poisson_3d512_gpu_both` | 3d 512 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --gpu-fusion both` | [CSV](../../results/g2/recorded/g2/poisson_3d512_gpu_both.csv) (10 rows) |
| `poisson_3d512_gpu_none` | 3d 512 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --gpu-fusion none` | [CSV](../../results/g2/recorded/g2/poisson_3d512_gpu_none.csv) (10 rows) |
| `thermal2_real_gpu_both` | thermal2 / original RHS | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --gpu-fusion both` | [CSV](../../results/g2/recorded/g2/thermal2_real_gpu_both.csv) (10 rows) |
| `thermal2_real_gpu_none` | thermal2 / original RHS | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --gpu-fusion none` | [CSV](../../results/g2/recorded/g2/thermal2_real_gpu_none.csv) (10 rows) |

Run each case independently using the following commands; all commands are runnable, not placeholders:

```bash
bash experiments/g2/run.sh poisson_2d512_gpu_both full
bash experiments/g2/run.sh poisson_2d512_gpu_none full
bash experiments/g2/run.sh poisson_3d128_gpu_both full
bash experiments/g2/run.sh poisson_3d128_gpu_none full
bash experiments/g2/run.sh poisson_3d256_gpu_both full
bash experiments/g2/run.sh poisson_3d256_gpu_none full
bash experiments/g2/run.sh poisson_3d512_gpu_both full
bash experiments/g2/run.sh poisson_3d512_gpu_none full
bash experiments/g2/run.sh thermal2_real_gpu_both full
bash experiments/g2/run.sh thermal2_real_gpu_none full
```

Start with a small check:

```bash
bash experiments/g2/run.sh poisson_2d512_gpu_both smoke
```

## Outputs and checks

Every execution creates a fresh directory under `results/runs/<version>/<case>/`. It stores the command, environment, build cache, input hashes for file inputs, log, generated main CSV and companion files. The wrapper verifies the number of measured rows, convergence and true relative residual after execution. Original results under `results/<version>/` are never used as output targets. Run `DRY_RUN=1` to inspect a command without allocating a result directory or launching a solver.

Keep `OMP_PROC_BIND=true`, `OMP_PLACES=cores`, static scheduling and chunk zero for the documented timing campaign. The default MPI launcher syntax is Open MPI. Set `MPI_LAUNCHER` and `MPI_BIND_ARGS` for another scheduler/MPI implementation; record the placement change. `REPEATS`, `WARMUPS`, `BUILD_DIR` and `RUN_DIR` are explicit overrides, so a changed run must not be labeled as the original protocol.

GPU cases use FP64, a zero initial guess, tolerance 1e-8, maximum 10000 iterations and custom block size 256. The host still controls alpha/beta. Eight denotes CPU OpenMP threads, not CUDA threads. The recorded device is an RTX 4090; set `CUDA_ARCHITECTURES` when compiling for another supported device. Absolute timings need not match on different hardware.

The recorded modes are none and both. The code also accepts spmv and xr, but no formal single-fusion results were supplied. The 512 cubed case is large; it retains the actual completed recorded configuration.
