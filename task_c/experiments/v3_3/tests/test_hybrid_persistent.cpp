#include "hybrid/hybrid_solver.hpp"
#include "common/ops_profiler.hpp"
#include "common/poisson.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace cg {
HybridCGResult solve_hybrid_cg_reference_v3_2(const MPIPartitionedMatrix&,
    const std::vector<double>&, const CGOptions&, const OpenMPOptions&, MPI_Comm);
}
namespace {
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
unsigned long long calls(const cg::OpsProfile& profile, cg::ProfileSection section) {
    return profile.calls[static_cast<std::size_t>(section)];
}
cg::MPIPartitionedMatrix distribute(const cg::CSRMatrix& global, int rank) {
    cg::MPIPartitionedMatrix a;
    a.global_rows = a.global_cols = global.rows;
    a.partition_offsets = {0, (global.rows+1)/2, global.rows};
    a.row_start = a.partition_offsets[rank]; a.row_end = a.partition_offsets[rank+1];
    a.local_matrix.rows = a.local_rows(); a.local_matrix.cols = global.cols;
    const auto first = global.row_ptr[a.row_start], last = global.row_ptr[a.row_end];
    for (auto i = a.row_start; i <= a.row_end; ++i)
        a.local_matrix.row_ptr.push_back(global.row_ptr[i]-first);
    a.local_matrix.col_idx.assign(global.col_idx.begin()+first, global.col_idx.begin()+last);
    a.local_matrix.values.assign(global.values.begin()+first, global.values.begin()+last);
    return a;
}
void compare(const cg::CSRMatrix& global, int rank, const cg::OpenMPOptions& omp,
             const cg::CGOptions& options, const char* label, bool require_restart = false) {
    const auto a = distribute(global, rank);
    const std::vector<double> exact(a.local_rows(), 1.0);
    const auto b = cg::hybrid_csr_matvec(a, exact, omp);
    cg::OpsProfile reference_profile, persistent_profile;
    cg::HybridCGResult reference, persistent;
    {
        cg::ProfileSession session(reference_profile);
        reference = cg::solve_hybrid_cg_reference_v3_2(a, b, options, omp, MPI_COMM_WORLD);
    }
    {
        cg::ProfileSession session(persistent_profile);
        persistent = cg::solve_hybrid_cg(a, b, options, omp);
    }
    check(persistent.iterations <= options.max_iterations, "Exceeded iteration limit");
    check(calls(persistent_profile, cg::ProfileSection::TeamStartup) == 1 &&
          calls(persistent_profile, cg::ProfileSection::TeamShutdown) == 1,
          "Expected one persistent team, including verification/restarts");
    if (require_restart)
        check(calls(persistent_profile, cg::ProfileSection::ResidualRestart) > 0,
              "Tight-tolerance test did not exercise a true-residual restart");
    else
        check(persistent.converged == reference.converged, "Convergence differs from V3.2");
    const auto true_r = cg::hybrid_true_residual(a, b, persistent.x_local, omp);
    const double measured = cg::hybrid_norm2(true_r, omp)/cg::hybrid_norm2(b, omp);
    check(std::isfinite(measured) && std::abs(measured-persistent.relative_residual) <= 1e-12,
          "Reported residual is not the independently recomputed true residual");
    if (persistent.converged)
        check(measured <= options.relative_tolerance, "Convergence does not meet tolerance");
    double local_diff = 0.0, local_ref = 0.0;
    for (std::size_t i = 0; i < a.local_rows(); ++i) {
        const double difference = persistent.x_local[i]-reference.x_local[i];
        local_diff += difference*difference;
        local_ref += reference.x_local[i]*reference.x_local[i];
    }
    double local[2] = {local_diff, local_ref}, all[2] = {};
    MPI_Allreduce(local, all, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    check(std::sqrt(all[0]) <= 1e-7*(1.0+std::sqrt(all[1])), "Solution differs from V3.2");
    const auto fused = calls(persistent_profile, cg::ProfileSection::SpmvDotCompute);
    const auto plain = calls(persistent_profile, cg::ProfileSection::SpmvCompute);
    const auto dot = calls(persistent_profile, cg::ProfileSection::DotCompute);
    check(fused == persistent.iterations &&
          calls(persistent_profile, cg::ProfileSection::SolutionResidualRR) == persistent.iterations,
          "Fused stages not executed exactly once per successful iteration");
    check(calls(persistent_profile, cg::ProfileSection::SpmvHaloExchange) == fused+plain &&
          calls(persistent_profile, cg::ProfileSection::Allreduce) == 2*fused+dot,
          "Unexpected communication counts in persistent solver");
    if (rank == 0)
        std::cout << "PASS persistent " << label << " threads=" << omp.num_threads
                  << " iterations=" << persistent.iterations
                  << " reference=" << reference.iterations
                  << " restarts=" << calls(persistent_profile, cg::ProfileSection::ResidualRestart)
                  << '\n';
}
cg::CSRMatrix weighted_spd() {
    cg::CSRMatrix a;
    a.rows = a.cols = 17;
    a.row_ptr.push_back(0);
    for (std::size_t i = 0; i < a.rows; ++i) {
        // Symmetric, strictly diagonally dominant, non-Poisson coefficients.
        a.col_idx.push_back(i); a.values.push_back(4.1+0.02*i);
        for (std::size_t j = 0; j < a.cols; ++j) {
            if (i == j+1 || j == i+1 || i == j+4 || j == i+4) {
                a.col_idx.push_back(j);
                a.values.push_back(-0.3-0.01*std::min(i, j));
            }
        }
        a.row_ptr.push_back(a.nnz());
    }
    return a;
}
void errors_and_zero_rhs(int rank, const cg::OpenMPOptions& omp) {
    const auto a = distribute(cg::make_poisson_2d(8), rank);
    cg::CGOptions options;
    cg::OpsProfile zero_profile;
    cg::HybridCGResult zero;
    {
        cg::ProfileSession session(zero_profile);
        zero = cg::solve_hybrid_cg(a, std::vector<double>(a.local_rows(), 0.0), options, omp);
    }
    check(zero.converged && zero.iterations == 0 && zero.relative_residual == 0.0 &&
          calls(zero_profile, cg::ProfileSection::TeamStartup) == 0,
          "Zero RHS should exit before the persistent team");
    auto bad = a;
    for (auto& value : bad.local_matrix.values) value = -value;
    cg::OpsProfile failure_profile;
    bool caught = false;
    try {
        cg::ProfileSession session(failure_profile);
        cg::solve_hybrid_cg(bad, std::vector<double>(bad.local_rows(), 1.0), options, omp);
    } catch (const std::runtime_error& e) {
        caught = std::string(e.what()).find("invalid p^T A p") != std::string::npos;
    }
    check(caught && calls(failure_profile, cg::ProfileSection::TeamStartup) == 1 &&
          calls(failure_profile, cg::ProfileSection::TeamShutdown) == 1,
          "Numerical error was not propagated after the team exited");
    auto b = std::vector<double>(a.local_rows(), 1.0);
    if (rank == 0) b[0] = std::numeric_limits<double>::quiet_NaN();
    caught = false;
    try { cg::solve_hybrid_cg(a, b, options, omp); }
    catch (const std::runtime_error&) { caught = true; }
    check(caught, "Collective nonfinite-RHS check was lost");
    MPI_Barrier(MPI_COMM_WORLD); // both ranks returned cleanly after errors
    if (rank == 0) std::cout << "PASS persistent zero RHS and synchronized error exits\n";
}
} // namespace

int main(int argc, char** argv) {
    int provided = 0, rank = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try {
        check(provided >= MPI_THREAD_FUNNELED, "MPI_THREAD_FUNNELED unavailable");
        cg::OpenMPOptions omp;
        omp.num_threads = 4;
        cg::CGOptions options;
        for (int schedule = 0; schedule < 3; ++schedule) {
            omp.schedule = static_cast<cg::OpenMPSchedule>(schedule);
            for (const int chunk : {0, 2}) {
                omp.chunk_size = chunk;
                compare(cg::make_poisson_2d(12), rank, omp, options, "2D schedules/chunks");
            }
        }
        omp.schedule = cg::OpenMPSchedule::Static; omp.chunk_size = 0;
        compare(cg::make_poisson_3d(5), rank, omp, options, "3D uneven partition");
        compare(weighted_spd(), rank, omp, options, "general SPD CSR");
        cg::CSRMatrix single;
        single.rows = single.cols = 1;
        single.row_ptr = {0, 1}; single.col_idx = {0}; single.values = {2};
        compare(single, rank, omp, options, "empty rank");
        for (const std::size_t limit : {std::size_t{0}, std::size_t{1}}) {
            options.max_iterations = limit;
            compare(cg::make_poisson_2d(8), rank, omp, options, "iteration limit");
        }
        options.max_iterations = 160; options.relative_tolerance = 1e-25;
        compare(cg::make_poisson_2d(16), rank, omp, options, "true-residual restart", true);
        options = {};
        for (const int count : {1, 2}) {
            omp.num_threads = count;
            compare(cg::make_poisson_2d(12), rank, omp, options, "different team size");
        }
        omp.num_threads = 4;
        errors_and_zero_rhs(rank, omp);
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return 0;
}
