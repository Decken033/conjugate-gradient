# Conjugate Gradient HPC Reproduction Repository

This repository contains the supplied CG optimization implementations, input data, original generated results and executable reproduction instructions. Numerical analysis and figures belong to the separate project report and are intentionally omitted here.

## Layout

- `experiments/<version>/`: independent source, CMake, existing correctness tests and an English run guide.
- `data/`: the losslessly compressed original thermal2 matrix, original RHS and a small correctness-only fixture. Poisson matrices are generated in memory.
- `results/<version>/recorded/`: unchanged outputs originally stored in that version's results folder.
- `results/<version>/validation/`: separate historical validation outputs, not formal benchmark references.
- `results/runs/`: new runs, never mixed with the recorded outputs.
- `scripts/`: small build, test, run and integrity helpers; no plotting dependencies.
- `SOURCE_MAP.tsv`: mapping to the supplied project_history directories.
- [SOURCE_PROVENANCE.md](SOURCE_PROVENANCE.md): source mapping, exact-byte records, packaging changes and verification boundaries.

## Requirements

The primary reproduction target is Linux with Bash, Python 3.8 or newer, CMake 3.20 or newer, a C++17 compiler and OpenMP. MPI/hybrid experiments require an MPI C++ toolchain and launcher; the default launch options use Open MPI. GNU GCC 13.3 is recorded in the CUDA experiment metadata; older profiling instructions name CMake 3.27.6 and Open MPI 4.1.8. These are observed settings, not a claim that every historical environment was captured.

G1 to G3 GPU execution additionally needs CUDA Toolkit with nvcc, cuSPARSE and cuBLAS, a compatible NVIDIA driver and GPU. The recorded runs use RTX 4090 / architecture 89 and CUDA runtime 13.0. A CPU-only G1 to G3 build needs no CUDA. V5/V5.1 include offline METIS and GKlib source and licenses; no network download is required for their build.

The older V0/V1 optional GPU backend uses NVHPC OpenMP target offload, distinct from CUDA G1 to G3. Its supplied CMake requests nvc++ and cc86. See the individual guides. Allocate the required CPU cores, host memory and GPU through your site's scheduler before benchmarking; no account-specific qsub or remote login is embedded in the commands.

## Complete workflow

Run all commands below from the repository root. Paths are calculated from the script location; the repository can be moved to another parent directory.

```bash
# 1. Restore the bundled matrix and verify delivered files/data/source snapshots.
python3 scripts/check.py integrity

# 2. Build an independent version and run its existing correctness tests.
bash scripts/build.sh v3_2 default
bash scripts/test.sh v3_2 default

# 3. Run a small end to end check, then the recorded full configuration.
bash experiments/v3_2/run.sh hybrid_2d512_r2_t4_v3_2_profile smoke
bash experiments/v3_2/run.sh hybrid_2d512_r2_t4_v3_2_profile full

# 4. Run the real matrix with the original supplied RHS.
bash scripts/build.sh v4 default
bash experiments/v4/run.sh hybrid_thermal2_real_r2_t4_v4_cg full

# 5. Build the CUDA branch and compare the two G2 modes.
bash scripts/build.sh g2 cuda
bash scripts/test.sh g2 cuda
bash experiments/g2/run.sh poisson_3d128_gpu_none full
bash experiments/g2/run.sh poisson_3d128_gpu_both full
```

Each experiment README lists **every supplied complete recorded case** and its individual command, with its source CSV. `bash scripts/run.sh VERSION list` lists the case IDs. The exact command is printed and archived. `DRY_RUN=1 bash ...` prints the command without executing it. All formal recipes use 5 warmups and 10 measured solves by default. Smoke recipes use smaller inputs and one warmup/one measured solve; their timings are not formal performance results.

For a sequential collection-wide run, use the optional convenience entry point:

```bash
bash scripts/run_all.sh cpu smoke
bash scripts/run_all.sh cuda smoke
# Change smoke to full for the actual inputs and formal repeat counts.
```

The CPU collection includes V0 through V5.1. The CUDA collection includes G1 through G3, including the G1 CPU controls. The supplementary old NVHPC/serial recipes are run independently. Full collection runs include the supplied 256/512 cubed cases and can require substantial host memory and time. For CPU-only G1 to G3 tests use `bash scripts/build.sh g3 cpu`, `bash scripts/test.sh g3 cpu` and `BUILD_PROFILE=cpu` for CPU cases. Formal performance tests must run serially rather than competing for the same device.

The Bash files are thin entry points to Python's standard-library runner. The same actions can be invoked directly as `python3 scripts/manage.py build v3_2 default`, `python3 scripts/manage.py test v3_2 default` and `python3 scripts/manage.py run v3_2 CASE smoke`. No Python package installation is required. Windows is an optional correctness-check platform; it needs a compatible OpenMP runtime rather than MSVC's legacy OpenMP defaults. The actual local configuration is documented in VALIDATION.md.

## Experiment sequence

| Version | Purpose | Guide |
|---|---|---|
| V0 | Original operation profiling and retained solver backends | [v0](experiments/v0/README.md) |
| V1 | Workspace reuse | [v1](experiments/v1/README.md) |
| V2 | Two-rank Halo exchange | [v2](experiments/v2/README.md) |
| V3.1 | Compact mapped indices | [v3_1](experiments/v3_1/README.md) |
| V3.2 | Local fusion | [v3_2](experiments/v3_2/README.md) |
| V3.3 | Persistent team branch from V3.2 | [v3_3](experiments/v3_3/README.md) |
| V3.4 | SIMD branch from V3.2 | [v3_4](experiments/v3_4/README.md) |
| V4 | CG and block-SGS PCG | [v4](experiments/v4/README.md) |
| V5 | Rank-local graph SGS; validation evidence only | [v5](experiments/v5/README.md) |
| V5.1 | Graph MPI ownership | [v5_1](experiments/v5_1/README.md) |
| G1 | Resident single GPU baseline | [g1](experiments/g1/README.md) |
| G2 | GPU fusion branch from G1 | [g2](experiments/g2/README.md) |
| G3 | Mapping/cache branch directly from G1 | [g3](experiments/g3/README.md) |

G2 and G3 are independent branches, not cumulative optimizations. GPU G1 to G3 are single-process/single-device implementations, not MPI plus GPU runs. V3.3 and V3.4 do not form a cumulative chain. The retained V0 code contains additional serial/OpenMP/MPI and NVHPC entry points even when no result for a supplementary recipe was supplied.

## Inputs, correctness and timing boundaries

Poisson uses a manufactured solution x*=1 and b=A1. Original-RHS thermal2 experiments explicitly pass thermal2_b.mtx. Older thermal runners without --rhs generate b=A1 instead; they are labeled manufactured and must not be compared as the same RHS. Read [data/README.md](data/README.md).

The recorded modern recipes use FP64 and a true relative residual threshold of 1e-8. The runtime wrapper checks convergence, the measured row count and the available original-system residual columns. Equal residual tolerance is not a guarantee of identical solution error. Exact timings and small floating-point iteration differences can vary across compilers, MPI reductions and hardware.

The original timing schemas are retained. MPI hybrid complete times and GPU solve-only times have different boundaries. G1 to G3 separately report input, setup, solution copy and CPU validation; profiling host waits overlap GPU work. These fields are not normalized or recomputed here. [results/README.md](results/README.md) identifies archived evidence and incomplete cases.

## Reproducibility controls

New run directories contain the actual command, log, machine/tool information, CMake cache, input hashes for file inputs and generated CSVs. `OMP_PROC_BIND=true`, `OMP_PLACES=cores`, static scheduling and chunk zero are defaults. Override `MPI_LAUNCHER`, `MPI_NUMPROC_FLAG` and `MPI_BIND_ARGS` only when adapting the Open MPI launch syntax to a different site. Set `MPI_BIND_ARGS` to an empty string for a launcher that does not accept Open MPI binding options. `CUDA_ARCHITECTURES`, `JOBS`, `BUILD_PROFILE`, `BUILD_DIR`, `RUN_DIR`, `REPEATS`, `WARMUPS` and extra configure arguments in `CMAKE_ARGS` are explicit controls. `RUN_DIR` must be a new directory inside `results/runs/`; `PYTHON`, `CMAKE` and `CTEST` select executable paths if needed. A changed run remains a new run, not an exact reconstruction of an unrecorded historical environment.

Source and archived output bytes are recorded in `scripts/original_files.json`; distribution file hashes are in `SHA256SUMS`. These identify the supplied local snapshot, not a retrospective proof of an undocumented remote input. Original inputs were not modified. Duplicate archives, the nested V3.3 copy inside V3.4, old reports, plots and compiled artifacts are excluded from this organized copy. The original project_history directory remains the historical source.

The matrix is versioned as `data/thermal2/thermal2.mtx.gz` in ordinary Git. The integrity command and full thermal2 run helper automatically restore `thermal2.mtx` and check its original SHA-256; the restored file is ignored by Git. To restore it explicitly, run `python3 scripts/prepare_data.py`. This packaging needs no Git LFS or separate dataset download.

See [SOURCE_PROVENANCE.md](SOURCE_PROVENANCE.md) for the complete source history and the enclosing repository's integration changes.

See [VALIDATION.md](VALIDATION.md) for checks actually performed on this assembled copy. Do not interpret historical CTest logs as newly completed CUDA or cluster tests.
