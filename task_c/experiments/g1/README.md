# G1 Resident single GPU CG

Compare eight-thread CPU and one CUDA GPU using reusable device data and library kernels.

## Source and build

`src/`, `include/`, tests and CMake retain the supplied implementation. Each version is built independently. Run these commands from the repository root:

```bash
bash scripts/build.sh g1 cuda
bash scripts/test.sh g1 cuda
```

CPU-only compilation and tests do not need CUDA:

```bash
bash scripts/build.sh g1 cpu
bash scripts/test.sh g1 cpu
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
| `poisson_2d512_cpu` | 2d 512 | cpu, 1 rank(s), 8 CPU thread(s) | `--backend cpu` | [CSV](../../results/g1/recorded/g1/poisson_2d512_cpu.csv) (10 rows) |
| `poisson_2d512_gpu` | 2d 512 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu` | [CSV](../../results/g1/recorded/g1/poisson_2d512_gpu.csv) (10 rows) |
| `poisson_3d128_cpu` | 3d 128 | cpu, 1 rank(s), 8 CPU thread(s) | `--backend cpu` | [CSV](../../results/g1/recorded/g1/poisson_3d128_cpu.csv) (10 rows) |
| `poisson_3d128_gpu` | 3d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu` | [CSV](../../results/g1/recorded/g1/poisson_3d128_gpu.csv) (10 rows) |
| `poisson_3d256_cpu` | 3d 256 | cpu, 1 rank(s), 8 CPU thread(s) | `--backend cpu` | [CSV](../../results/g1/recorded/g1/poisson_3d256_cpu.csv) (10 rows) |
| `poisson_3d256_gpu` | 3d 256 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu` | [CSV](../../results/g1/recorded/g1/poisson_3d256_gpu.csv) (10 rows) |
| `thermal2_real_cpu` | thermal2 / original RHS | cpu, 1 rank(s), 8 CPU thread(s) | `--backend cpu` | [CSV](../../results/g1/recorded/g1/thermal2_real_cpu.csv) (10 rows) |
| `thermal2_real_gpu` | thermal2 / original RHS | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu` | [CSV](../../results/g1/recorded/g1/thermal2_real_gpu.csv) (10 rows) |

Run each case independently using the following commands; all commands are runnable, not placeholders:

```bash
bash experiments/g1/run.sh poisson_2d512_cpu full
bash experiments/g1/run.sh poisson_2d512_gpu full
bash experiments/g1/run.sh poisson_3d128_cpu full
bash experiments/g1/run.sh poisson_3d128_gpu full
bash experiments/g1/run.sh poisson_3d256_cpu full
bash experiments/g1/run.sh poisson_3d256_gpu full
bash experiments/g1/run.sh thermal2_real_cpu full
bash experiments/g1/run.sh thermal2_real_gpu full
```

Start with a small check:

```bash
bash experiments/g1/run.sh poisson_2d512_cpu smoke
```

## Outputs and checks

Every execution creates a fresh directory under `results/runs/<version>/<case>/`. It stores the command, environment, build cache, input hashes for file inputs, log, generated main CSV and companion files. The wrapper verifies the number of measured rows, convergence and true relative residual after execution. Original results under `results/<version>/` are never used as output targets. Run `DRY_RUN=1` to inspect a command without allocating a result directory or launching a solver.

Keep `OMP_PROC_BIND=true`, `OMP_PLACES=cores`, static scheduling and chunk zero for the documented timing campaign. The default MPI launcher syntax is Open MPI. Set `MPI_LAUNCHER` and `MPI_BIND_ARGS` for another scheduler/MPI implementation; record the placement change. `REPEATS`, `WARMUPS`, `BUILD_DIR` and `RUN_DIR` are explicit overrides, so a changed run must not be labeled as the original protocol.

GPU cases use FP64, a zero initial guess, tolerance 1e-8, maximum 10000 iterations and custom block size 256. The host still controls alpha/beta. Eight denotes CPU OpenMP threads, not CUDA threads. The recorded device is an RTX 4090; set `CUDA_ARCHITECTURES` when compiling for another supported device. Absolute timings need not match on different hardware.

G1 3D 512 has only setup and metadata in the supplied results. These files are retained but not exposed as a completed recorded case.
