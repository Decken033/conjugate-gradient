# Validation of the organized repository

Validation date: 15 November 2026. Primary experiment reproduction target: LP64 Linux with an appropriate OpenMP/MPI or CUDA toolchain. Local checks below used Windows, Visual Studio 2022/MSVC 19.39, LLVM OpenMP, Microsoft MPI and Release builds. No solver source was changed to accommodate this validation platform.

| Version | Local build | Existing CTest checks passed | Small end to end cases passed |
|---|---|---:|---:|
| v0 | Passed | 7 (Non-MPI tests only) | 5 |
| v1 | Passed | 7 (Non-MPI tests only) | 3 |
| v2 | Passed | 2 (MPI and OpenMP) | 2 |
| v3_1 | Passed | 2 (MPI and OpenMP) | 2 |
| v3_2 | Passed | 3 (MPI and OpenMP) | 2 |
| v3_3 | Passed | 4 (MPI and OpenMP) | 3 |
| v3_4 | Compiler limitation below | 0 (MPI and OpenMP) | 0 |
| v4 | Passed | 4 (MPI and OpenMP) | 8 |
| v5 | Passed | 5 (MPI and OpenMP) | 6 |
| v5_1 | Passed | 6 (MPI and OpenMP) | 4 |
| g1 | Passed | 1 (CPU only) | 4 |
| g2 | Passed | 1 (CPU only) | 0 |
| g3 | Passed | 2 (CPU only) | 0 |

44 existing correctness tests and 39 small CLI cases passed on this local platform. Smoke cases used smaller Poisson inputs or the included small SPD fixture. They do not rerun the full performance campaign.

## Actual platform limitations

- V0/V1: initial full Windows MPI tests failed. The original partitioner transmits size_t storage with MPI_UNSIGNED_LONG, assuming a data model that is not Windows LLP64. Those failed distributed tests are not counted as passed. Seven non-MPI tests per version passed; run their MPI/hybrid campaign on the documented LP64 Linux target.
- V3.4: the local MSVC compiler rejected `parallel for simd`, so no local executable or numerical run is claimed. The unchanged organized hybrid_ops.cpp passed a separate Clang 17 clang-tidy frontend syntax/semantic check with OpenMP enabled. This is not an executable test; use a Linux compiler supporting the directive.
- CUDA and NVHPC: no usable target compiler/device was available for new compilation or execution. G1/G2/G3 were built with CUDA disabled for CPU checks. The supplied original GPU CSVs are retained, but are not newly rerun experiments.
- Bash: the host MSYS runtime could not start under the local process restrictions. The thin Bash entry points were inspected, while their Python build/test/run implementations were exercised directly. No claim of a new Linux shell execution is made.

## Repository and evidence checks

- All 74 complete archived main benchmark CSVs passed convergence, residual and expected row-count checks, totaling 740 measured rows.
- All 92 cases generated both full and smoke command lines successfully: 184 dry-run checks. Missing GPU capabilities were not replaced with CPU results.
- Python entry points were parsed, local documentation links resolved, CLI option names checked against the corresponding source, and authored guides/source inspected for unexpected Chinese text.
- All 1145 copied original files matched their source hashes. The redundant nested V3.3 src/include/tests inside V3.4 matched the canonical V3.3 copy before exclusion.
- Raw metadata/logs remain byte-identical and can contain their original machine paths or locale-specific messages. English documentation does not translate or rewrite those records.
- Code, data and recorded-output paths are relative to the repository. The clean relocated copy passed a fresh offline V5 build and all five existing V5 CTest checks after unused vendor examples were removed. Build artifacts and the new local smoke outputs are excluded from the delivered repository.

## Optional Windows configuration

Windows checks are supplemental; Linux remains the intended full campaign target. With the installed MSVC 14.39 toolset, the following CMake options selected the OpenMP runtime used above (adapt the library path for another installation):

```text
-DOpenMP_CXX_FLAGS=/openmp:llvm
-DOpenMP_CXX_LIB_NAMES=libomp
"-DOpenMP_libomp_LIBRARY=C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.39.33519/lib/x64/libomp.lib"
```

Pass them in CMAKE_ARGS. Set CMAKE_GENERATOR to Visual Studio 17 2022, JOBS=1, MPI_LAUNCHER to the quoted Microsoft MPI executable, MPI_NUMPROC_FLAG=-n and MPI_BIND_ARGS to an empty string. Invoke scripts/manage.py directly with Python for the same actions exposed by the Bash wrappers. This configuration does not fix the V0/V1 MPI or V3.4 SIMD limits described above.

The original historical validation logs under results are preserved separately and are not used to inflate the new checks reported here. Reproducing formal timings still requires running the full documented recipes on the allocated Linux/HPC/GPU environment.

## Compressed-input packaging checks

The matrix is distributed in ordinary Git as a deterministic 64,720,906-byte gzip archive, replacing the LFS packaging. Restoring it produces the original 163,044,976 bytes and SHA-256 recorded in `scripts/original_files.json`. Solver sources and archived results are unchanged.

The staged Git snapshot was reconstructed into a new directory without the raw matrix. All 184 full/smoke commands generated without extracting data or writing run outputs. Running `scripts/check.py integrity` then automatically restored the matrix and verified 1,195 distribution entries and all 1,145 original-file records. All 74 archived benchmark CSVs (740 measured rows) still passed their checks.

Additional input-restoration checks rejected an existing different matrix without overwriting it, rejected a corrupt-content archive without leaving a partial matrix, and reported a missing archive without creating output. Temporary extraction files were removed on failure. These are packaging checks and do not add to the previously recorded CTest/smoke totals or claim new solver performance measurements.
