#pragma once

#include "mpi/mpi_partition.hpp"
#include "hybrid/hybrid_workspace.hpp"
#include "openmp/openmp_ops.hpp"

#include <mpi.h>
#include <vector>

namespace cg {

// Hybrid distributed SpMV using reusable buffers. The returned reference
// refers to workspace.spmv_output and remains valid until the next SpMV call
// using the same workspace. Only requested remote vector entries are
// exchanged; each CSR row retains its original accumulation order.
const std::vector<double>& hybrid_csr_matvec(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& x_local,
    HybridWorkspace& workspace,
    const OpenMPOptions& omp_options = {},
    MPI_Comm comm = MPI_COMM_WORLD
);

// Compatibility overload: creates a temporary workspace and returns an
// owning vector. Repeated CG iterations should use the workspace overload.
std::vector<double> hybrid_csr_matvec(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& x_local,
    const OpenMPOptions& omp_options = {},
    MPI_Comm comm = MPI_COMM_WORLD
);

// V3.2: one row-parallel loop computes q=Ap and local p^Tq; then one
// Allreduce returns global p^TAp. q is workspace.spmv_output (same lifetime
// as the ordinary SpMV result). All ranks in comm must participate.
double hybrid_csr_matvec_dot(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& p_local,
    HybridWorkspace& workspace,
    const OpenMPOptions& omp_options = {},
    MPI_Comm comm = MPI_COMM_WORLD
);

// V3.2: update x/r and accumulate the UPDATED residual's squared norm in
// one loop. Returns the globally reduced squared norm (not its square root).
// x, r, p and Ap must refer to distinct vector storage, as in the CG solver.
// All ranks in comm must participate.
double hybrid_update_solution_residual_rr(
    std::vector<double>& x_local,
    std::vector<double>& r_local,
    const std::vector<double>& p_local,
    const std::vector<double>& Ap_local,
    double alpha,
    const OpenMPOptions& omp_options = {},
    MPI_Comm comm = MPI_COMM_WORLD
);

// OpenMP reduction within each rank, followed by MPI_Allreduce across ranks.
double hybrid_dot(
    const std::vector<double>& a_local,
    const std::vector<double>& b_local,
    const OpenMPOptions& omp_options = {},
    MPI_Comm comm = MPI_COMM_WORLD
);

double hybrid_norm2(
    const std::vector<double>& v_local,
    const OpenMPOptions& omp_options = {},
    MPI_Comm comm = MPI_COMM_WORLD
);

// Rank-local elementwise operations, parallelized with OpenMP.
void hybrid_axpy(
    std::vector<double>& y_local,
    const std::vector<double>& x_local,
    double alpha,
    const OpenMPOptions& omp_options = {}
);

void hybrid_update_solution_residual(
    std::vector<double>& x_local,
    std::vector<double>& r_local,
    const std::vector<double>& p_local,
    const std::vector<double>& Ap_local,
    double alpha,
    const OpenMPOptions& omp_options = {}
);

void hybrid_update_direction(
    std::vector<double>& p_local,
    const std::vector<double>& r_local,
    double beta,
    const OpenMPOptions& omp_options = {}
);

std::vector<double> hybrid_true_residual(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& b_local,
    const std::vector<double>& x_local,
    HybridWorkspace& workspace,
    const OpenMPOptions& omp_options = {},
    MPI_Comm comm = MPI_COMM_WORLD
);

// Compatibility overload for callers that do not manage a workspace.
std::vector<double> hybrid_true_residual(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& b_local,
    const std::vector<double>& x_local,
    const OpenMPOptions& omp_options = {},
    MPI_Comm comm = MPI_COMM_WORLD
);

} // namespace cg
