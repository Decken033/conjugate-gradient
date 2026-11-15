# Task C source provenance

Recorded on 15 November 2026. This document identifies the supplied local sources, their organization into Task C, and the scope of the verification evidence. Paths in the tables are relative to this `task_c` package unless stated otherwise.

## Supplied snapshot and scope

The package was imported from the user's `Optimization_history/CG_HPC_Reproducible` directory into the cloned `conjugate-gradient/task_c` directory. That organized snapshot was assembled from `Optimization_history/project_history` and the supplied `data/suitesparse/thermal2` inputs in the local project workspace.

This replaces the former `handoff` and `v1_profile` layouts. Their earlier provenance document described Git revisions `56ac360` and `846239d`; those identifiers must not be assigned to the replacement experiments without separate evidence. The former files remain available in the repository's earlier Git history. The historical preparation manifest and 13 November Vanda verification report describe the former packages.

The replacement's experiment provenance is established by local paths and SHA-256 file hashes. A historical Git commit, original executable, or complete original machine configuration has not been recovered for every experiment. A directory named V0 or V1 does not by itself establish a match to a historical Git revision or a fully controlled performance comparison.

## Experiment source map

Original directories below are relative to the supplied `Optimization_history/project_history` directory. The machine-readable mapping is [SOURCE_MAP.tsv](SOURCE_MAP.tsv).

| Destination | Original directory | Experiment purpose |
|---|---|---|
| `experiments/v0` | `Conjugate_Gradient_Ops_Profiling_V0/conjugate-gradient-profiling` | Operation profiling and retained solver backends |
| `experiments/v1` | `Conjugate_Gradient_V1_Profiling/conjugate-gradient-v1-profiling` | Workspace reuse |
| `experiments/v2` | `v2_hybrid_halo_exchange` | Two-rank Halo exchange |
| `experiments/v3_1` | `v3_1_hybrid_csr_index32` | Compact mapped indices |
| `experiments/v3_2` | `v3_2_hybrid_csr_fused` | Local kernel fusion |
| `experiments/v3_3` | `v3_3_hybrid_csr_persistent` | Persistent OpenMP team branch from V3.2 |
| `experiments/v3_4` | `v3_4_hybrid_csr_simd_xr` | SIMD branch from V3.2 |
| `experiments/v4` | `v4_hybrid_pcg_block_sgs` | CG and block-SGS PCG |
| `experiments/v5` | `v5_hybrid_pcg_graph_sgs` | Rank-local graph SGS; validation evidence only |
| `experiments/v5_1` | `v5_1_hybrid_cg_graph` | Graph-based MPI ownership |
| `experiments/g1` | `g1_gpu_resident` | Resident single-GPU baseline |
| `experiments/g2` | `g2_gpu_fused` | GPU fusion branch from G1 |
| `experiments/g3` | `g3_gpu_csr_mapping_cache` | GPU mapping/cache branch from G1 |

V3.3 and V3.4 are separate branches from V3.2. G2 and G3 are separate branches from G1. G1-G3 use one process and one GPU; they are not MPI-plus-GPU implementations.

## Per-file provenance and original inputs

[scripts/original_files.json](scripts/original_files.json) contains 1,145 records, each with a destination `path`, supplied `origin`, and SHA-256 digest:

| Destination group | Original files |
|---|---:|
| Experiment sources, build definitions, tests, retained helpers and vendor files | 609 |
| Recorded results and historical validation files | 534 |
| Original thermal2 matrix and RHS | 2 |
| Total | 1,145 |

For experiment and result records, resolve `origin` against `Optimization_history/project_history`. The two input records instead resolve against the local project workspace: `data/suitesparse/thermal2/thermal2.mtx` and `data/suitesparse/thermal2/thermal2_b.mtx`.

During this provenance update, all 1,145 origin paths were found locally and their bytes matched the recorded SHA-256 values. The delivered counterparts are checked independently by `scripts/check.py integrity`. These checks establish identity with the supplied local files; they do not authenticate an undocumented historical remote input or prove which executable produced every archived result.

| Delivered input | SHA-256 |
|---|---|
| `data/thermal2/thermal2.mtx` | `f22cafc97c150c1333545f519ee92226f8407ec281938a6a39b5ff685d61acf2` |
| `data/thermal2/thermal2_b.mtx` | `52275b81021e97f9e2bc958367745860ed2702cba4d2b20c918d5adc7d0dec9f` |

The matrix is stored losslessly as `data/thermal2/thermal2.mtx.gz` in ordinary Git, without Git LFS. The packaging helper `scripts/prepare_data.py` restores the original 163,044,976 bytes and verifies the SHA-256 above. The integrity command and full thermal2 run helper call it automatically; an existing different matrix is rejected without being overwritten. Both archive and original matrix hashes are retained in `SHA256SUMS`, while the restored matrix is ignored by Git. See [input documentation](data/README.md) and the enclosing [repository README](../README.md).

Poisson inputs are generated in memory using the manufactured solution `x*=1` and `b=A1`. Original-RHS thermal2 recipes explicitly pass `--rhs`; older manufactured-RHS thermal2 recipes use `b=A1`. The small files under `data/smoke` are correctness fixtures, not original thermal2 inputs.

## Organization and integration changes

The 1,145 files in the original-file manifest retain their supplied bytes, including solver kernels, retained CMake files, original scripts, metadata and CSVs. The original-file manifest itself is also preserved from the organized source package.

The organized package additionally supplies English run guides, per-version `run.sh` entry points, the shared `scripts/manage.py` runner, integrity checks, case definitions, smoke fixtures, documentation, Git attributes/ignore rules, and supplementary vendor license texts. These packaging additions are separate from the original-file identity claims.

Duplicate ZIP archives, build products, reports, plots, and the redundant nested V3.3 source copy inside V3.4 were excluded during the earlier organization step. The original project history remains the reference for excluded material. This repository does not recreate missing files or rewrite archived timing values.

Integration into the cloned repository makes these additional packaging changes:

- Replace Task C's `.gitattributes` rules with exact-byte preservation.
- Store the matrix as a deterministic gzip archive (compression level 9, no filename or timestamp in its header), and ignore the restored raw matrix. Add `scripts/prepare_data.py` and automatic restoration calls in the packaging integrity and run helpers. The restored matrix must match its original size and SHA-256 before being accepted.
- Include supplied Task C inputs and archived evidence despite the enclosing repository's generic ignore rules; retain local exclusions for new builds and runs.
- Update the enclosing README and add this provenance document and README links.
- Update affected distribution hashes and include this document in `SHA256SUMS`.

No solver source, original input bytes, historical result, or original experiment benchmark implementation is changed by those integration and documentation updates. The shared packaging helpers change only to restore the compressed input before verification or full thermal2 execution; decompression is outside the solver's timed region. Tasks A and B are outside this replacement.

## Bundled third-party sources

V5 and V5.1 contain offline METIS/GKlib sources and license material. Their supplied upstream records identify METIS v5.2.1 at `f5ae915a84d3bbf1508b529af90292dd7085b9ec` and GKlib at `3b7d61b9f885063c89901f3901fb4426f9cfb58f`. These identifiers are transcribed from the bundled source records; no new upstream fetch or independent upstream audit is claimed.

See the V5 [METIS source record](experiments/v5/third_party/metis_SOURCE.txt), [GKlib source record](experiments/v5/third_party/gklib_SOURCE.txt), and corresponding V5.1 [METIS](experiments/v5_1/third_party/metis_SOURCE.txt) and [GKlib](experiments/v5_1/third_party/gklib_SOURCE.txt) records. Build and license files remain with each experiment.

## Evidence and verification boundaries

[VALIDATION.md](VALIDATION.md) records the supplied organized-package validation: 44 existing correctness tests and 39 small CLI cases passed on the documented Windows platform. It also records the V0/V1 Windows MPI limitation, the V3.4 compiler limitation, and the absence of newly executed CUDA/NVHPC tests. Those are prior recorded checks, not builds or benchmark runs performed by this documentation update.

The local import checks additionally validated 184 generated commands (92 cases, full and smoke) and 74 complete archived benchmark CSVs totaling 740 measured rows. Git snapshot reconstruction and lossless restoration of the compressed matrix are also checked. These checks do not reproduce the full performance campaign.

V5 has validation outputs only. G1's 512-cubed setup-only files do not establish a complete solve. Preserve the original timing schemas, RHS choices and configuration metadata when interpreting results. See the [evidence inventory](results/README.md) and experiment guides. New outputs belong under `results/runs/`.

## Verify the delivered package

From the enclosing Git repository root, using Python's standard library:

```bash
cd task_c
python3 scripts/check.py integrity
```

[SHA256SUMS](SHA256SUMS) covers the delivered files and the automatically restored raw matrix, including this document, while `scripts/original_files.json` retains the separate original-file hashes. The checksum manifest does not hash itself. A passing check establishes agreement with these delivered manifests; new full Linux/HPC/GPU runs require the documented toolchains and compute resources.
