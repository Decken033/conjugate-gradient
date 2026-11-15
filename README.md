# DSA5208: standalone Conjugate Gradient experiments

Three independent tasks solve sparse SPD systems using double-precision CG. Tasks A and B preserve their historical implementations and benchmark methodology. Task C contains the complete supplied CPU/hybrid and CUDA optimization reproduction package. There is no root CMake build or shared runtime dependency between tasks.

| Task | Package and instructions | Dependencies |
|---|---|---|
| A: serial, CPU OpenMP, optional GPU | [Task A](task_a/README.md) | C++17, CMake >=3.20, CPU OpenMP; optional NVHPC GPU toolchain |
| B: MPI | [Task B](task_b/README.md) | LP64 Linux, C++17, CMake >=3.20, MPI; Python 3 for tests |
| C: complete optimization reproduction workflow | [Task C](task_c/README.md) | Python >=3.8, C++17, CMake >=3.20, OpenMP; MPI for hybrid; optional CUDA/cuSPARSE/cuBLAS |

Task C was replaced on 15 November 2026 with the supplied `Optimization_history/CG_HPC_Reproducible` snapshot. It includes 13 independent experiments (V0 through V5.1 and G1 through G3), original inputs, archived results, correctness tests, run recipes and SHA-256 manifests. The former `task_c/handoff` and `task_c/v1_profile` layouts remain available in Git history. The preparation-stage manifest and 13 November Vanda report describe those former layouts, not verification of the new package.

Integration changes inside the supplied package comprise exact-byte Git attributes, lossless matrix compression and automatic restoration in the packaging helpers, [source provenance](task_c/SOURCE_PROVENANCE.md), documentation and the corresponding `SHA256SUMS` updates. Experiment sources, restored input bytes and archived outputs retain their supplied bytes.

## Build and correctness tests

Use separate build directories and matching compiler/MPI modules. On Vanda run correctness tests and benchmarks inside allocated compute jobs, never on the login node. These commands are from the repository root; consult each task README for full environment details.

Task A CPU (recorded GCC 13.2 toolchain):

```bash
module load CMake/3.27.6-GCCcore-13.2.0
cmake -S task_a -B task_a/build -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS= \
  '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG' \
  -DCG_ENABLE_OPENMP_GPU=OFF -DBUILD_TESTING=ON
cmake --build task_a/build --parallel 4
ctest --test-dir task_a/build --output-on-failure --no-tests=error
```

Task B (allocate at least four MPI slots for its tests):

```bash
module purge
module load CMake/3.27.6-GCCcore-13.2.0
module load OpenMPI/4.1.6-GCC-13.2.0
cmake -S task_b -B task_b/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ -DMPI_CXX_COMPILER=mpicxx -DBUILD_TESTING=ON
cmake --build task_b/build --parallel 4
ctest --test-dir task_b/build --output-on-failure --no-tests=error -j 1
```

Task C uses its own build/test/run helpers. Its matrix is bundled as a gzip archive in ordinary Git; the integrity command automatically restores and verifies the original 163 MB input using Python's standard library. The commands below target Linux with MPI and OpenMP available; select cluster modules appropriate to that environment. Each version has a separate build directory. Consult [Task C requirements and experiment guides](task_c/README.md) and [validation limits](task_c/VALIDATION.md) before selecting CPU or CUDA cases.

```bash
# From the Git repository root; no Git LFS setup is needed.
cd task_c
python3 scripts/check.py integrity
bash scripts/build.sh v3_2 default
bash scripts/test.sh v3_2 default
```

## Benchmark entry points

Run from the specified package directory, with sufficient allocated cores/ranks. Use fresh output names: original writers can overwrite files. These examples do not replace the complete campaigns documented in each task README.

```bash
# From task_a: serial and OpenMP examples
mkdir -p results
./build/run_serial_benchmark 2d 512 10 results/serial_2d512.csv 4
OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE \
  ./build/run_openmp_benchmark 2d 512 8 static 0 10 results/openmp_2d512_t8.csv 4

# From task_b: MPI example
mkdir -p results/mpi
mpirun -np 4 --map-by slot --bind-to core ./build/run_mpi_benchmark \
  2d 512 10 results/mpi/mpi_2d512_p4.csv 4

# From task_c: small end-to-end check, then the full recorded configuration
bash experiments/v3_2/run.sh hybrid_2d512_r2_t4_v3_2_profile smoke
bash experiments/v3_2/run.sh hybrid_2d512_r2_t4_v3_2_profile full
```

Task C formal recipes default to five warmups and ten measured solves; smoke recipes use smaller inputs and one warmup/one measurement. New outputs go under `task_c/results/runs/`, separate from archived evidence. Version guides list the complete recorded cases and commands. V3.3/V3.4 branch from V3.2; G2/G3 independently branch from G1. G1-G3 use a single process and a single CUDA GPU. Preserve the documented timing boundaries and RHS distinctions when comparing versions.

For PBS campaigns, from `task_a` export `TASK_A_DIR="$PWD"`; from `task_b` export `TASK_B_DIR="$PWD"`. Submit with your authorized account, for example:

```bash
# From task_a, after the required CPU build
export TASK_A_DIR="$PWD"
qsub -P YOUR_ACCOUNT -v TASK_A_DIR scripts/benchmark_openmp_scaling_72.pbs
# From task_b, after the benchmark-module build
export TASK_B_DIR="$PWD"
qsub -P YOUR_ACCOUNT -v TASK_B_DIR scripts/benchmark_mpi_scaling.pbs
```

Task A contains serial scaling, two OpenMP scaling recipes and the GPU campaign. Task B contains correctness, 2D512/1024, 3D, thermal2 and strong/weak 256-rank recipes. Follow task-specific resource, module, output and binding requirements; do not configure a shared build directory concurrently. Archived scripts are historical snapshots, not supported launch entry points.

## Optional Task A GPU

See [GPU compilation and execution](task_a/README.md). Load the documented CMake module and NVHPC 24.7/CUDA 12.3 environment, configure with `nvc++`, GPU support enabled and the documented Release flags. Build targets are `test_gpu_cg` and `run_gpu_benchmark`; offloading uses `-mp=gpu -gpu=cc86` and requires a compatible GPU. GPU compilation is distinct from execution: correctness tests and benchmarks require a properly allocated Vanda GPU job and `OMP_TARGET_OFFLOAD=MANDATORY`. Historical CPU/GPU timings used different toolchains/nodes.

## thermal2 dataset on Linux/Vanda

For Tasks A and B, Poisson matrices are generated and thermal2 is downloaded separately. From the Task A or Task B package directory, use the original [University of Florida archive](https://www.cise.ufl.edu/research/sparse/MM/Schmid/thermal2.tar.gz), corresponding to [SuiteSparse Schmid/thermal2](https://sparse.tamu.edu/Schmid/thermal2):

```bash
mkdir -p data/suitesparse
curl -fL --retry 3 -o data/suitesparse/thermal2.tar.gz \
  https://www.cise.ufl.edu/research/sparse/MM/Schmid/thermal2.tar.gz
gzip -t data/suitesparse/thermal2.tar.gz
tar -xzf data/suitesparse/thermal2.tar.gz -C data/suitesparse
head -n 1 data/suitesparse/thermal2/thermal2.mtx
```

Expected header: `%%MatrixMarket matrix coordinate real symmetric`. The historical loaded matrix has 1,228,045 rows and 8,580,313 expanded CSR entries. Pass `data/suitesparse/thermal2/thermal2.mtx` to the runner; Task A GPU/Task B recipes also accept the documented `THERMAL2_PATH` override. No verified checksum is supplied for this separate download and current network availability was not tested. Task A/B runners manufacture `b=A*ones`, with a zero initial guess, tolerance 1e-8 and maximum 10000 iterations; their downloaded data stays excluded from Git.

Task C instead includes its losslessly compressed matrix (`task_c/data/thermal2/thermal2.mtx.gz`) and original RHS, with hashes in `task_c/SHA256SUMS`. The integrity command or a full thermal2 run automatically restores the original matrix bytes; no separate download or Git LFS budget is needed. Original-RHS recipes explicitly pass `--rhs`; older manufactured-RHS recipes use `b=A*ones`. See [Task C input documentation](task_c/data/README.md). These RHS choices represent different experiments.

## Reports, provenance and verification status

- [Task A report](REPORT_TASK_A.md), [Task A methodology](docs/task_a/benchmark_methodology.md), [Task B report](REPORT_TASK_B.md), [Task B evidence](docs/task_b/evidence/README.md).
- [Historical handoff/archive index](docs/archive/README.md), including original reports, scheduling evidence and the exact cleanup inventory. Existing `results/` evidence is retained for report verification, not used as benchmark input.
- [Task A provenance](task_a/SOURCE_PROVENANCE.md), [Task B provenance](task_b/SOURCE_PROVENANCE.md), [Task C provenance](task_c/SOURCE_PROVENANCE.md), [Task C source map](task_c/SOURCE_MAP.tsv), [Task C original-file hashes](task_c/scripts/original_files.json), [historical preparation manifest](STANDALONE_SOURCE_MANIFEST.md).

Task A and historical Task B derive from 56ac360; Task B retains its documented three safety deviations outside the normal timed solver operations. The current Task C package is the supplied local reproduction snapshot, identified by its source map, original-file hashes and distribution checksums. Its source hashes identify those supplied files; they do not retrospectively establish missing historical remote/build provenance. Analysis and report figures are maintained separately. Complete original Task A scheduling scripts/raw OpenMP evidence and some historical build/placement fingerprints remain missing. Exact historical timing identity is not promised.

Independent standalone compilation and runtime verification was completed on NUS Vanda on 13 November 2026. All four CPU packages built successfully, all 24 CPU CTests passed, and the Task A GPU build and correctness test passed on an NVIDIA A40. Representative benchmark executions, CSV generation, Task C V1 profiling, and actual CUDA kernel launches were verified. See [Vanda verification results](docs/VANDA_VERIFICATION_2026-11-13.md) for commands, numerical results, environment details, and limitations.

For the verified NVHPC 24.7 GPU build, an explicit `-DCMAKE_CXX_FLAGS="--gcc-toolchain=$(which gcc)"` was required to resolve GCC startup-object paths on the tested Vanda node. See the verification report and Task A README. Historical performance campaigns were not reproduced in full. The 13 November Task C checks apply to the former handoff/V1 layouts. For the replacement package, [Task C validation](task_c/VALIDATION.md) records the supplied Windows correctness checks, archived evidence checks and platform limitations; it does not claim new CUDA or Vanda execution of the replacement.

From the repository root, these Python checks validate archived evidence only:

```bash
python3 scripts/verify_mpi_evidence.py
python3 scripts/validate_task_b_report.py
python3 scripts/validate_gpu_evidence.py
```

Analysis/plotting utilities under `scripts/` can require matplotlib/Pillow and archived evidence. `archive_mpi_evidence.py` is a historical import utility requiring an external backup; it is not needed for build, benchmarking or evidence validation.
