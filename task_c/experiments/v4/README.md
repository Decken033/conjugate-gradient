# V4 Block SGS preconditioned CG

Compare ordinary CG and block-SGS PCG, including the original thermal2 RHS.

## Source and build

`src/`, `include/`, tests and CMake retain the supplied implementation. Each version is built independently. Run these commands from the repository root:

```bash
bash scripts/build.sh v4 default
bash scripts/test.sh v4 default
```

This Halo implementation is tested with exactly two MPI ranks; the provided cases retain two ranks and four OpenMP threads per rank. Do not infer support for arbitrary distributed layouts from this collection.

## Code entry points

- `src/hybrid/run_hybrid_benchmark.cpp`: CLI, input preparation and raw outputs.
- `src/hybrid/hybrid_solver.cpp`: ordinary hybrid CG.
- `src/hybrid/hybrid_ops.cpp`: local operations and communication.
- `src/hybrid/hybrid_workspace.cpp`: reusable workspace and, from V2, Halo metadata.
- `src/hybrid/hybrid_pcg.cpp` and `block_sgs.cpp`: PCG and block-SGS application.

## Independent experiment cases

The exact argument list is printed before execution. `full` uses the listed input with 5 warmups and 10 measured solves by default. `smoke` uses one warmup and one measured solve, a 32 by 32 or 16 cubed Poisson grid, or the small SPD fixture for thermal cases. Smoke output is not a reproduction of a performance measurement.

| Case | Input | Execution | Extra options | Archived evidence |
|---|---|---|---|---|
| `hybrid_2d512_r2_t4_v4_cg` | 2d 512 | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner none` | [CSV](../../results/v4/recorded/v4-profile/hybrid_2d512_r2_t4_v4_cg.csv) (10 rows) |
| `hybrid_2d512_r2_t4_v4_pcg` | 2d 512 | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner block-sgs` | [CSV](../../results/v4/recorded/v4-profile/hybrid_2d512_r2_t4_v4_pcg.csv) (10 rows) |
| `hybrid_3d128_r2_t4_v4_cg` | 3d 128 | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner none` | [CSV](../../results/v4/recorded/v4-profile/hybrid_3d128_r2_t4_v4_cg.csv) (10 rows) |
| `hybrid_3d128_r2_t4_v4_pcg` | 3d 128 | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner block-sgs` | [CSV](../../results/v4/recorded/v4-profile/hybrid_3d128_r2_t4_v4_pcg.csv) (10 rows) |
| `hybrid_3d256_r2_t4_v4_cg` | 3d 256 | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner none` | [CSV](../../results/v4/recorded/v4-profile/hybrid_3d256_r2_t4_v4_cg.csv) (10 rows) |
| `hybrid_3d256_r2_t4_v4_pcg` | 3d 256 | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner block-sgs` | [CSV](../../results/v4/recorded/v4-profile/hybrid_3d256_r2_t4_v4_pcg.csv) (10 rows) |
| `hybrid_thermal2_real_r2_t4_v4_cg` | thermal2 / original RHS | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner none` | [CSV](../../results/v4/recorded/v4-profile/hybrid_thermal2_real_r2_t4_v4_cg.csv) (10 rows) |
| `hybrid_thermal2_real_r2_t4_v4_pcg` | thermal2 / original RHS | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner block-sgs` | [CSV](../../results/v4/recorded/v4-profile/hybrid_thermal2_real_r2_t4_v4_pcg.csv) (10 rows) |

Run each case independently using the following commands; all commands are runnable, not placeholders:

```bash
bash experiments/v4/run.sh hybrid_2d512_r2_t4_v4_cg full
bash experiments/v4/run.sh hybrid_2d512_r2_t4_v4_pcg full
bash experiments/v4/run.sh hybrid_3d128_r2_t4_v4_cg full
bash experiments/v4/run.sh hybrid_3d128_r2_t4_v4_pcg full
bash experiments/v4/run.sh hybrid_3d256_r2_t4_v4_cg full
bash experiments/v4/run.sh hybrid_3d256_r2_t4_v4_pcg full
bash experiments/v4/run.sh hybrid_thermal2_real_r2_t4_v4_cg full
bash experiments/v4/run.sh hybrid_thermal2_real_r2_t4_v4_pcg full
```

Start with a small check:

```bash
bash experiments/v4/run.sh hybrid_2d512_r2_t4_v4_cg smoke
```

## Outputs and checks

Every execution creates a fresh directory under `results/runs/<version>/<case>/`. It stores the command, environment, build cache, input hashes for file inputs, log, generated main CSV and companion files. The wrapper verifies the number of measured rows, convergence and true relative residual after execution. Original results under `results/<version>/` are never used as output targets. Run `DRY_RUN=1` to inspect a command without allocating a result directory or launching a solver.

Keep `OMP_PROC_BIND=true`, `OMP_PLACES=cores`, static scheduling and chunk zero for the documented timing campaign. The default MPI launcher syntax is Open MPI. Set `MPI_LAUNCHER` and `MPI_BIND_ARGS` for another scheduler/MPI implementation; record the placement change. `REPEATS`, `WARMUPS`, `BUILD_DIR` and `RUN_DIR` are explicit overrides, so a changed run must not be labeled as the original protocol.

