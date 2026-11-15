# G3 Grouped CSR and cache priority

Branch from G1, independently testing row group widths and p-vector cache priority.

## Source and build

`src/`, `include/`, tests and CMake retain the supplied implementation. Each version is built independently. Run these commands from the repository root:

```bash
bash scripts/build.sh g3 cuda
bash scripts/test.sh g3 cuda
```

CPU-only compilation and tests do not need CUDA:

```bash
bash scripts/build.sh g3 cpu
bash scripts/test.sh g3 cpu
```

Use `BUILD_PROFILE=cpu` for CPU cases in that build. A CPU-only binary rejects GPU requests; there is no silent GPU fallback.

## Code entry points

- `src/main.cpp`: CLI, input preparation and raw outputs.
- `src/solver.cpp`: shared ordinary CG controller and true-residual verification.
- `src/gpu_backend.cu`: device resources and GPU operations.
- `src/cpu_backend.cpp`: CPU control path.
- `src/gpu_config.cpp`: grouped-kernel and full-cache-window checks.

## Independent experiment cases

The exact argument list is printed before execution. `full` uses the listed input with 5 warmups and 10 measured solves by default. `smoke` uses one warmup and one measured solve, a 32 by 32 or 16 cubed Poisson grid, or the small SPD fixture for thermal cases. Smoke output is not a reproduction of a performance measurement.

| Case | Input | Execution | Extra options | Archived evidence |
|---|---|---|---|---|
| `poisson_2d128_gpu_cusparse_cacheon` | 2d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend cusparse --p-cache on` | [CSV](../../results/g3/recorded/g3/poisson_2d128_gpu_cusparse_cacheon.csv) (10 rows) |
| `poisson_2d128_gpu_grouped_r4_cacheon` | 2d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache on --threads-per-row 4` | [CSV](../../results/g3/recorded/g3/poisson_2d128_gpu_grouped_r4_cacheon.csv) (10 rows) |
| `poisson_2d128_gpu_grouped_r8_cacheoff` | 2d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache off --threads-per-row 8` | [CSV](../../results/g3/recorded/g3/poisson_2d128_gpu_grouped_r8_cacheoff.csv) (10 rows) |
| `poisson_2d128_gpu_grouped_r8_cacheon` | 2d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache on --threads-per-row 8` | [CSV](../../results/g3/recorded/g3/poisson_2d128_gpu_grouped_r8_cacheon.csv) (10 rows) |
| `poisson_2d512_gpu_cusparse_cacheoff` | 2d 512 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend cusparse --p-cache off` | [CSV](../../results/g3/recorded/g3/poisson_2d512_gpu_cusparse_cacheoff.csv) (10 rows) |
| `poisson_2d512_gpu_grouped_r4_cacheoff` | 2d 512 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache off --threads-per-row 4` | [CSV](../../results/g3/recorded/g3/poisson_2d512_gpu_grouped_r4_cacheoff.csv) (10 rows) |
| `poisson_3d128_gpu_cusparse_cacheoff` | 3d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend cusparse --p-cache off` | [CSV](../../results/g3/recorded/g3/poisson_3d128_gpu_cusparse_cacheoff.csv) (10 rows) |
| `poisson_3d128_gpu_cusparse_cacheon` | 3d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend cusparse --p-cache on` | [CSV](../../results/g3/recorded/g3/poisson_3d128_gpu_cusparse_cacheon.csv) (10 rows) |
| `poisson_3d128_gpu_grouped_r4_cacheoff` | 3d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache off --threads-per-row 4` | [CSV](../../results/g3/recorded/g3/poisson_3d128_gpu_grouped_r4_cacheoff.csv) (10 rows) |
| `poisson_3d128_gpu_grouped_r4_cacheon` | 3d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache on --threads-per-row 4` | [CSV](../../results/g3/recorded/g3/poisson_3d128_gpu_grouped_r4_cacheon.csv) (10 rows) |
| `poisson_3d128_gpu_grouped_r8_cacheoff` | 3d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache off --threads-per-row 8` | [CSV](../../results/g3/recorded/g3/poisson_3d128_gpu_grouped_r8_cacheoff.csv) (10 rows) |
| `poisson_3d128_gpu_grouped_r8_cacheon` | 3d 128 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache on --threads-per-row 8` | [CSV](../../results/g3/recorded/g3/poisson_3d128_gpu_grouped_r8_cacheon.csv) (10 rows) |
| `poisson_3d256_gpu_cusparse_cacheoff` | 3d 256 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend cusparse --p-cache off` | [CSV](../../results/g3/recorded/g3/poisson_3d256_gpu_cusparse_cacheoff.csv) (10 rows) |
| `poisson_3d256_gpu_grouped_r4_cacheoff` | 3d 256 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache off --threads-per-row 4` | [CSV](../../results/g3/recorded/g3/poisson_3d256_gpu_grouped_r4_cacheoff.csv) (10 rows) |
| `poisson_3d256_gpu_grouped_r8_cacheoff` | 3d 256 | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache off --threads-per-row 8` | [CSV](../../results/g3/recorded/g3/poisson_3d256_gpu_grouped_r8_cacheoff.csv) (10 rows) |
| `thermal2_real_gpu_grouped_cusparse_cacheoff` | thermal2 / original RHS | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend cusparse --p-cache off` | [CSV](../../results/g3/recorded/g3/thermal2_real_gpu_grouped_cusparse_cacheoff.csv) (10 rows) |
| `thermal2_real_gpu_grouped_cusparse_cacheon` | thermal2 / original RHS | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend cusparse --p-cache on` | [CSV](../../results/g3/recorded/g3/thermal2_real_gpu_grouped_cusparse_cacheon.csv) (10 rows) |
| `thermal2_real_gpu_grouped_r16_cacheoff` | thermal2 / original RHS | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache off --threads-per-row 16` | [CSV](../../results/g3/recorded/g3/thermal2_real_gpu_grouped_r16_cacheoff.csv) (10 rows) |
| `thermal2_real_gpu_grouped_r16_cacheon` | thermal2 / original RHS | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache on --threads-per-row 16` | [CSV](../../results/g3/recorded/g3/thermal2_real_gpu_grouped_r16_cacheon.csv) (10 rows) |
| `thermal2_real_gpu_grouped_r4_cacheoff` | thermal2 / original RHS | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache off --threads-per-row 4` | [CSV](../../results/g3/recorded/g3/thermal2_real_gpu_grouped_r4_cacheoff.csv) (10 rows) |
| `thermal2_real_gpu_grouped_r4_cacheon` | thermal2 / original RHS | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache on --threads-per-row 4` | [CSV](../../results/g3/recorded/g3/thermal2_real_gpu_grouped_r4_cacheon.csv) (10 rows) |
| `thermal2_real_gpu_grouped_r8_cacheoff` | thermal2 / original RHS | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache off --threads-per-row 8` | [CSV](../../results/g3/recorded/g3/thermal2_real_gpu_grouped_r8_cacheoff.csv) (10 rows) |
| `thermal2_real_gpu_grouped_r8_cacheon` | thermal2 / original RHS | gpu, 1 rank(s), 8 CPU thread(s) | `--backend gpu --spmv-backend grouped --p-cache on --threads-per-row 8` | [CSV](../../results/g3/recorded/g3/thermal2_real_gpu_grouped_r8_cacheon.csv) (10 rows) |

Run each case independently using the following commands; all commands are runnable, not placeholders:

```bash
bash experiments/g3/run.sh poisson_2d128_gpu_cusparse_cacheon full
bash experiments/g3/run.sh poisson_2d128_gpu_grouped_r4_cacheon full
bash experiments/g3/run.sh poisson_2d128_gpu_grouped_r8_cacheoff full
bash experiments/g3/run.sh poisson_2d128_gpu_grouped_r8_cacheon full
bash experiments/g3/run.sh poisson_2d512_gpu_cusparse_cacheoff full
bash experiments/g3/run.sh poisson_2d512_gpu_grouped_r4_cacheoff full
bash experiments/g3/run.sh poisson_3d128_gpu_cusparse_cacheoff full
bash experiments/g3/run.sh poisson_3d128_gpu_cusparse_cacheon full
bash experiments/g3/run.sh poisson_3d128_gpu_grouped_r4_cacheoff full
bash experiments/g3/run.sh poisson_3d128_gpu_grouped_r4_cacheon full
bash experiments/g3/run.sh poisson_3d128_gpu_grouped_r8_cacheoff full
bash experiments/g3/run.sh poisson_3d128_gpu_grouped_r8_cacheon full
bash experiments/g3/run.sh poisson_3d256_gpu_cusparse_cacheoff full
bash experiments/g3/run.sh poisson_3d256_gpu_grouped_r4_cacheoff full
bash experiments/g3/run.sh poisson_3d256_gpu_grouped_r8_cacheoff full
bash experiments/g3/run.sh thermal2_real_gpu_grouped_cusparse_cacheoff full
bash experiments/g3/run.sh thermal2_real_gpu_grouped_cusparse_cacheon full
bash experiments/g3/run.sh thermal2_real_gpu_grouped_r16_cacheoff full
bash experiments/g3/run.sh thermal2_real_gpu_grouped_r16_cacheon full
bash experiments/g3/run.sh thermal2_real_gpu_grouped_r4_cacheoff full
bash experiments/g3/run.sh thermal2_real_gpu_grouped_r4_cacheon full
bash experiments/g3/run.sh thermal2_real_gpu_grouped_r8_cacheoff full
bash experiments/g3/run.sh thermal2_real_gpu_grouped_r8_cacheon full
```

Start with a small check:

```bash
bash experiments/g3/run.sh poisson_2d128_gpu_cusparse_cacheon smoke
```

## Outputs and checks

Every execution creates a fresh directory under `results/runs/<version>/<case>/`. It stores the command, environment, build cache, input hashes for file inputs, log, generated main CSV and companion files. The wrapper verifies the number of measured rows, convergence and true relative residual after execution. Original results under `results/<version>/` are never used as output targets. Run `DRY_RUN=1` to inspect a command without allocating a result directory or launching a solver.

Keep `OMP_PROC_BIND=true`, `OMP_PLACES=cores`, static scheduling and chunk zero for the documented timing campaign. The default MPI launcher syntax is Open MPI. Set `MPI_LAUNCHER` and `MPI_BIND_ARGS` for another scheduler/MPI implementation; record the placement change. `REPEATS`, `WARMUPS`, `BUILD_DIR` and `RUN_DIR` are explicit overrides, so a changed run must not be labeled as the original protocol.

GPU cases use FP64, a zero initial guess, tolerance 1e-8, maximum 10000 iterations and custom block size 256. The host still controls alpha/beta. Eight denotes CPU OpenMP threads, not CUDA threads. The recorded device is an RTX 4090; set `CUDA_ARCHITECTURES` when compiling for another supported device. Absolute timings need not match on different hardware.

G3 branches directly from G1 and does not inherit G2 fusion. Only configurations with recorded main CSVs are listed. Cache off means default caching. Cache on requires a supported full-p window; at 256 cubed the recorded vector exceeds the device window limit by 4096 bytes, so no cache-on reference exists. Library and custom cases are determined by CSV fields, not filenames.
