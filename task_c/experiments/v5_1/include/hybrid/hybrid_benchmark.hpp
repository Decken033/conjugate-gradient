#pragma once

#include "hybrid/hybrid_pcg.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace cg {

struct HybridBenchmarkRecord {
    std::string matrix_name;
    std::size_t n = 0;
    std::size_t nnz = 0;
    int ranks = 1;
    int threads = 1;
    OpenMPSchedule schedule = OpenMPSchedule::Static;
    int chunk_size = 0;
    std::size_t run_index = 0;
    std::size_t iterations = 0;
    bool converged = false;
    double solve_seconds = 0.0; // maximum elapsed time across MPI ranks
    double true_relative_residual = 0.0;
    double relative_solution_error = 0.0;
    bool reference_solution_available = true;
    std::string preconditioner = "none";
    int blocks_per_rank = 0;
    std::string rhs_mode = "manufactured";
    std::string block_partition = "none";
    std::string matrix_partition = "contiguous";
    // One-time per matrix, shared by all repetitions (do not sum this column).
    // Includes rank layout/reordering, distribution and RHS/Halo reporting setup;
    // excludes disk loading and the individual timed solves.
    double matrix_setup_seconds = 0.0;
};

// All ranks participate. Rank 0 receives records; other ranks return empty.
std::vector<HybridBenchmarkRecord> benchmark_hybrid_cg(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& b_local,
    const std::vector<double>& exact_solution_local,
    const std::string& matrix_name,
    std::size_t repeats = 5,
    const CGOptions& options = {},
    const OpenMPOptions& omp_options = {},
    std::size_t warmups = 1,
    MPI_Comm comm = MPI_COMM_WORLD,
    const HybridPCGOptions& pcg_options = {},
    bool has_reference = true,
    const std::string& rhs_mode = "manufactured",
    std::vector<PartitionDiagnostics>* partition_records = nullptr
);

void write_hybrid_benchmark_csv(
    const std::vector<HybridBenchmarkRecord>& records,
    const std::string& output_path,
    int rank
);

} // namespace cg
