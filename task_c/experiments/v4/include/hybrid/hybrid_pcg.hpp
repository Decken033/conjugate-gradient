#pragma once
#include "hybrid/hybrid_solver.hpp"

namespace cg {
struct HybridPCGOptions {
    bool use_block_sgs = true;
    // Fixed independently of the actual OpenMP team size, preserving M.
    int blocks_per_rank = 4;
};

HybridCGResult solve_hybrid_pcg(
    const MPIPartitionedMatrix& A, const std::vector<double>& b_local,
    const CGOptions& options = {}, const OpenMPOptions& omp_options = {},
    const HybridPCGOptions& pcg_options = {}, MPI_Comm comm = MPI_COMM_WORLD);
} // namespace cg
