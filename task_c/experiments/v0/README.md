# V0 Initial operation profiling

Baseline serial, OpenMP, MPI, hybrid and optional NVHPC offload implementations.

## Source and build

`src/`, `include/`, tests and CMake retain the supplied implementation. Each version is built independently. Run these commands from the repository root:

```bash
bash scripts/build.sh v0 default
bash scripts/test.sh v0 default
```

Run the MPI and hybrid backends on LP64 Linux. The unchanged legacy partitioner transmits size_t storage using MPI_UNSIGNED_LONG, which is incompatible with Windows LLP64. Windows non-MPI checks do not validate those distributed backends.

The source also retains serial, MPI-only, OpenMP-only and optional NVHPC OpenMP offload solvers. For offload use `CXX=nvc++ bash scripts/build.sh v0 nvhpc`, then `BUILD_PROFILE=nvhpc` when selecting an `example_nvhpc_*` case. The original CMake retains `-mp=gpu -gpu=cc86`; this is separate from CUDA G1 to G3 and requires a compatible NVHPC installation/target. Supplementary cases have no recorded performance CSV here.

## Code entry points

- `src/hybrid/run_hybrid_benchmark.cpp`: CLI, input preparation and raw outputs.
- `src/hybrid/hybrid_solver.cpp`: ordinary hybrid CG.
- `src/hybrid/hybrid_ops.cpp`: local operations and communication.

## Independent experiment cases

The exact argument list is printed before execution. `full` uses the listed input with 5 warmups and 10 measured solves by default. `smoke` uses one warmup and one measured solve, a 32 by 32 or 16 cubed Poisson grid, or the small SPD fixture for thermal cases. Smoke output is not a reproduction of a performance measurement.

| Case | Input | Execution | Extra options | Archived evidence |
|---|---|---|---|---|
| `hybrid_2d512_r2_t4` | 2d 512 | hybrid, 2 rank(s), 4 CPU thread(s) | `(none)` | [CSV](../../results/v0/recorded/profiling/hybrid/hybrid_2d512_r2_t4.csv) (10 rows) |
| `hybrid_2d512_r4_t2` | 2d 512 | hybrid, 4 rank(s), 2 CPU thread(s) | `(none)` | [CSV](../../results/v0/recorded/profiling/hybrid/hybrid_2d512_r4_t2.csv) (10 rows) |
| `hybrid_3d128_r2_t4` | 3d 128 | hybrid, 2 rank(s), 4 CPU thread(s) | `(none)` | [CSV](../../results/v0/recorded/profiling/hybrid/hybrid_3d128_r2_t4.csv) (10 rows) |
| `hybrid_3d128_r4_t2` | 3d 128 | hybrid, 4 rank(s), 2 CPU thread(s) | `(none)` | [CSV](../../results/v0/recorded/profiling/hybrid/hybrid_3d128_r4_t2.csv) (10 rows) |
| `mpi_2d512_r8` | 2d 512 | mpi, 8 rank(s), 1 CPU thread(s) | `(none)` | [CSV](../../results/v0/recorded/profiling/mpi/mpi_2d512_r8.csv) (10 rows) |
| `mpi_3d128_r8` | 3d 128 | mpi, 8 rank(s), 1 CPU thread(s) | `(none)` | [CSV](../../results/v0/recorded/profiling/mpi/mpi_3d128_r8.csv) (10 rows) |
| `openmp_2d512_t8` | 2d 512 | openmp, 1 rank(s), 8 CPU thread(s) | `(none)` | [CSV](../../results/v0/recorded/profiling/openmp/openmp_2d512_t8.csv) (10 rows) |
| `openmp_3d128_t8` | 3d 128 | openmp, 1 rank(s), 8 CPU thread(s) | `(none)` | [CSV](../../results/v0/recorded/profiling/openmp/openmp_3d128_t8.csv) (10 rows) |
| `example_serial_2d512` | 2d 512 | serial, 1 rank(s), 1 CPU thread(s) | `(none)` | supplementary recipe; no formal reference |
| `example_serial_3d128` | 3d 128 | serial, 1 rank(s), 1 CPU thread(s) | `(none)` | supplementary recipe; no formal reference |
| `example_serial_thermal2_manufactured` | thermal2 / manufactured RHS | serial, 1 rank(s), 1 CPU thread(s) | `(none)` | supplementary recipe; no formal reference |
| `example_nvhpc_2d512` | 2d 512 | nvhpc, 1 rank(s), 1 CPU thread(s) | `(none)` | supplementary recipe; no formal reference |
| `example_nvhpc_3d128` | 3d 128 | nvhpc, 1 rank(s), 1 CPU thread(s) | `(none)` | supplementary recipe; no formal reference |
| `example_nvhpc_thermal2_manufactured` | thermal2 / manufactured RHS | nvhpc, 1 rank(s), 1 CPU thread(s) | `(none)` | supplementary recipe; no formal reference |

Run each case independently using the following commands; all commands are runnable, not placeholders:

```bash
bash experiments/v0/run.sh hybrid_2d512_r2_t4 full
bash experiments/v0/run.sh hybrid_2d512_r4_t2 full
bash experiments/v0/run.sh hybrid_3d128_r2_t4 full
bash experiments/v0/run.sh hybrid_3d128_r4_t2 full
bash experiments/v0/run.sh mpi_2d512_r8 full
bash experiments/v0/run.sh mpi_3d128_r8 full
bash experiments/v0/run.sh openmp_2d512_t8 full
bash experiments/v0/run.sh openmp_3d128_t8 full
bash experiments/v0/run.sh example_serial_2d512 full
bash experiments/v0/run.sh example_serial_3d128 full
bash experiments/v0/run.sh example_serial_thermal2_manufactured full
BUILD_PROFILE=nvhpc bash experiments/v0/run.sh example_nvhpc_2d512 full
BUILD_PROFILE=nvhpc bash experiments/v0/run.sh example_nvhpc_3d128 full
BUILD_PROFILE=nvhpc bash experiments/v0/run.sh example_nvhpc_thermal2_manufactured full
```

Start with a small check:

```bash
bash experiments/v0/run.sh hybrid_2d512_r2_t4 smoke
```

## Outputs and checks

Every execution creates a fresh directory under `results/runs/<version>/<case>/`. It stores the command, environment, build cache, input hashes for file inputs, log, generated main CSV and companion files. The wrapper verifies the number of measured rows, convergence and true relative residual after execution. Original results under `results/<version>/` are never used as output targets. Run `DRY_RUN=1` to inspect a command without allocating a result directory or launching a solver.

Keep `OMP_PROC_BIND=true`, `OMP_PLACES=cores`, static scheduling and chunk zero for the documented timing campaign. The default MPI launcher syntax is Open MPI. Set `MPI_LAUNCHER` and `MPI_BIND_ARGS` for another scheduler/MPI implementation; record the placement change. `REPEATS`, `WARMUPS`, `BUILD_DIR` and `RUN_DIR` are explicit overrides, so a changed run must not be labeled as the original protocol.

