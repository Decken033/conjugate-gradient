# V5 Rank local graph SGS

Graph-based local SGS blocks; archived evidence is validation, not a formal performance campaign.

## Source and build

`src/`, `include/`, tests and CMake retain the supplied implementation. Each version is built independently. Run these commands from the repository root:

```bash
bash scripts/build.sh v5 default
bash scripts/test.sh v5 default
```

This Halo implementation is tested with exactly two MPI ranks; the provided cases retain two ranks and four OpenMP threads per rank. Do not infer support for arbitrary distributed layouts from this collection.

The METIS/GKlib source and headers needed by BundledMetis.cmake are included under `third_party/` and built offline. Source notices and licenses are retained; upstream standalone programs, manuals and example graphs are omitted. Use the provided build with METIS enabled for graph cases. Global MPI ownership (`--matrix-partition`) in V5.1 and rank-local SGS blocks (`--block-partition`) are separate options.

## Code entry points

- `src/hybrid/run_hybrid_benchmark.cpp`: CLI, input preparation and raw outputs.
- `src/hybrid/hybrid_solver.cpp`: ordinary hybrid CG.
- `src/hybrid/hybrid_ops.cpp`: local operations and communication.
- `src/hybrid/hybrid_workspace.cpp`: reusable workspace and, from V2, Halo metadata.
- `src/hybrid/hybrid_pcg.cpp` and `block_sgs.cpp`: PCG and block-SGS application.
- `src/hybrid/graph_sgs.cpp`: graph-based rank-local blocks.

## Independent experiment cases

The exact argument list is printed before execution. `full` uses the listed input with 5 warmups and 10 measured solves by default. `smoke` uses one warmup and one measured solve, a 32 by 32 or 16 cubed Poisson grid, or the small SPD fixture for thermal cases. Smoke output is not a reproduction of a performance measurement.

| Case | Input | Execution | Extra options | Archived evidence |
|---|---|---|---|---|
| `poisson_2d16_cg_contiguous` | 2d 16 | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner none --block-partition contiguous` | validation recipe; no formal reference |
| `poisson_2d16_pcg_contiguous` | 2d 16 | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner block-sgs --block-partition contiguous` | validation recipe; no formal reference |
| `poisson_2d16_pcg_graph` | 2d 16 | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner block-sgs --block-partition graph` | validation recipe; no formal reference |
| `thermal2_real_cg_contiguous` | thermal2 / original RHS | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner none --block-partition contiguous` | validation recipe; no formal reference |
| `thermal2_real_pcg_contiguous` | thermal2 / original RHS | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner block-sgs --block-partition contiguous` | validation recipe; no formal reference |
| `thermal2_real_pcg_graph` | thermal2 / original RHS | hybrid, 2 rank(s), 4 CPU thread(s) | `--preconditioner block-sgs --block-partition graph` | validation recipe; no formal reference |

Run each case independently using the following commands; all commands are runnable, not placeholders:

```bash
bash experiments/v5/run.sh poisson_2d16_cg_contiguous full
bash experiments/v5/run.sh poisson_2d16_pcg_contiguous full
bash experiments/v5/run.sh poisson_2d16_pcg_graph full
bash experiments/v5/run.sh thermal2_real_cg_contiguous full
bash experiments/v5/run.sh thermal2_real_pcg_contiguous full
bash experiments/v5/run.sh thermal2_real_pcg_graph full
```

Start with a small check:

```bash
bash experiments/v5/run.sh poisson_2d16_cg_contiguous smoke
```

## Outputs and checks

Every execution creates a fresh directory under `results/runs/<version>/<case>/`. It stores the command, environment, build cache, input hashes for file inputs, log, generated main CSV and companion files. The wrapper verifies the number of measured rows, convergence and true relative residual after execution. Original results under `results/<version>/` are never used as output targets. Run `DRY_RUN=1` to inspect a command without allocating a result directory or launching a solver.

Keep `OMP_PROC_BIND=true`, `OMP_PLACES=cores`, static scheduling and chunk zero for the documented timing campaign. The default MPI launcher syntax is Open MPI. Set `MPI_LAUNCHER` and `MPI_BIND_ARGS` for another scheduler/MPI implementation; record the placement change. `REPEATS`, `WARMUPS`, `BUILD_DIR` and `RUN_DIR` are explicit overrides, so a changed run must not be labeled as the original protocol.

V5 has historical Windows validation outputs but no completed formal results-folder campaign. The runnable cases above exercise its modes and must not be represented as historical formal measurements.
