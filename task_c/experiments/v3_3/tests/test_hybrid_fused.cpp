#include "hybrid/hybrid_solver.hpp"
#include "common/ops_profiler.hpp"
#include "common/poisson.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void close(double actual, double expected, const char* message) {
    check(std::isfinite(actual) &&
          std::abs(actual-expected) <= 1e-11*(1.0+std::abs(expected)), message);
}
cg::MPIPartitionedMatrix distribute(const cg::CSRMatrix& global, int rank) {
    cg::MPIPartitionedMatrix a;
    a.global_rows = a.global_cols = global.rows;
    a.partition_offsets = {0, (global.rows+1)/2, global.rows};
    a.row_start = a.partition_offsets[rank];
    a.row_end = a.partition_offsets[rank+1];
    auto& m = a.local_matrix;
    m.rows = a.local_rows(); m.cols = global.cols;
    const auto start = global.row_ptr[a.row_start];
    const auto stop = global.row_ptr[a.row_end];
    for (auto i = a.row_start; i <= a.row_end; ++i)
        m.row_ptr.push_back(global.row_ptr[i]-start);
    m.col_idx.assign(global.col_idx.begin()+start, global.col_idx.begin()+stop);
    m.values.assign(global.values.begin()+start, global.values.begin()+stop);
    return a;
}
double p_value(std::size_t i, int pass) {
    return std::sin(0.37*static_cast<double>(i+1)) + 0.07*pass*static_cast<double>(i+2);
}
double initial_x(std::size_t i) { return 0.3*std::cos(static_cast<double>(i)); }
double initial_r(std::size_t i) { return 0.7-0.13*static_cast<double>(i); }
double reference_q(const cg::CSRMatrix& global, std::size_t row, int pass) {
    double q = 0.0;
    for (auto j = global.row_ptr[row]; j < global.row_ptr[row+1]; ++j)
        q += global.values[j]*p_value(global.col_idx[j], pass);
    return q;
}
void exercise(const cg::CSRMatrix& global, int rank, const char* label) {
    const auto a = distribute(global, rank);
    auto w = cg::make_hybrid_workspace(a);
    const auto* output_storage = w.spmv_output.data();
    for (int pass = 0; pass < 6; ++pass) {
        cg::OpenMPOptions omp;
        omp.num_threads = 4;
        omp.schedule = static_cast<cg::OpenMPSchedule>(pass%3);
        omp.chunk_size = pass < 3 ? 0 : 2;
        const double alpha = -0.17+0.05*pass;
        std::vector<double> p(a.local_rows()), x(a.local_rows()), r(a.local_rows());
        for (std::size_t i = 0; i < a.local_rows(); ++i) {
            p[i] = p_value(a.row_start+i, pass);
            x[i] = initial_x(a.row_start+i);
            r[i] = initial_r(a.row_start+i);
        }
        // Preserve the actual unfused outputs before the reusable buffer changes.
        const std::vector<double> q_unfused = cg::hybrid_csr_matvec(a, p, w, omp);
        const double s_unfused = cg::hybrid_dot(p, q_unfused, omp);
        auto x_unfused = x, r_unfused = r;
        cg::hybrid_update_solution_residual(x_unfused, r_unfused, p, q_unfused, alpha, omp);
        const double rr_unfused = cg::hybrid_dot(r_unfused, r_unfused, omp);
        cg::OpsProfile profile;
        double s = 0.0, rr = 0.0;
        {
            cg::ProfileSession session(profile);
            s = cg::hybrid_csr_matvec_dot(a, p, w, omp);
            rr = cg::hybrid_update_solution_residual_rr(x, r, p, w.spmv_output, alpha, omp);
        }
        close(s, s_unfused, "Fused p^TAp differs from unfused operations");
        close(rr, rr_unfused, "Fused updated r^Tr differs from unfused operations");
        double expected_s = 0.0, expected_rr = 0.0;
        for (std::size_t i = 0; i < global.rows; ++i) {
            const double qi = reference_q(global, i, pass);
            expected_s += p_value(i, pass)*qi;
            const double ri = initial_r(i)-alpha*qi;
            expected_rr += ri*ri;
        }
        close(s, expected_s, "Fused p^TAp differs from independent global reference");
        close(rr, expected_rr, "Fused r^Tr differs from independent global reference");
        for (std::size_t i = 0; i < a.local_rows(); ++i) {
            const auto global_i = a.row_start+i;
            const double qi = reference_q(global, global_i, pass);
            close(w.spmv_output[i], qi, "Fused Ap is incorrect");
            close(w.spmv_output[i], q_unfused[i], "Fused/unfused Ap mismatch");
            close(x[i], initial_x(global_i)+alpha*p_value(global_i, pass), "Fused x update is incorrect");
            close(r[i], initial_r(global_i)-alpha*qi, "Fused r update is incorrect");
        }
        check(output_storage == w.spmv_output.data(), "Fused SpMV reallocated output storage");
        const auto calls = [&](cg::ProfileSection section) {
            return profile.calls[static_cast<std::size_t>(section)];
        };
        check(calls(cg::ProfileSection::SpmvDotCompute) == 1 &&
              calls(cg::ProfileSection::SolutionResidualRR) == 1 &&
              calls(cg::ProfileSection::Allreduce) == 2 &&
              calls(cg::ProfileSection::DotCompute) == 0 &&
              calls(cg::ProfileSection::SpmvCompute) == 0 &&
              calls(cg::ProfileSection::SolutionResidualUpdate) == 0,
              "Fused profiling double-counts or misses operations");
    }
    if (rank == 0) std::cout << "PASS fused " << label << " (six schedule/chunk cases)\n";
}
cg::CSRMatrix irregular(bool remote) {
    cg::CSRMatrix a;
    a.rows = a.cols = 9;
    a.row_ptr.push_back(0);
    for (std::size_t i = 0; i < 9; ++i) {
        if (remote && i < 5) { a.col_idx.push_back(8); a.values.push_back(0.25); }
        a.col_idx.push_back(i); a.values.push_back(3.0);
        if (remote && i < 5) {
            a.col_idx.push_back(6); a.values.push_back(-0.5);
            a.col_idx.push_back(8); a.values.push_back(0.125);
        }
        a.row_ptr.push_back(a.nnz());
    }
    return a;
}
void solver_edge_cases(int rank) {
    const auto global = cg::make_poisson_2d(8);
    const auto a = distribute(global, rank);
    cg::OpenMPOptions omp;
    omp.num_threads = 4;
    cg::CGOptions options;
    const auto zero = cg::solve_hybrid_cg(a, std::vector<double>(a.local_rows(), 0.0), options, omp);
    check(zero.converged && zero.iterations == 0 && zero.relative_residual == 0.0,
          "Zero RHS exit is incorrect");
    const std::vector<double> exact(a.local_rows(), 1.0);
    const auto b = cg::hybrid_csr_matvec(a, exact, omp);
    for (const std::size_t max_iterations : {std::size_t{0}, std::size_t{1}}) {
        options.max_iterations = max_iterations;
        const auto result = cg::solve_hybrid_cg(a, b, options, omp);
        check(!result.converged && result.iterations == max_iterations,
              "Iteration-limit exit is incorrect");
        const auto true_r = cg::hybrid_true_residual(a, b, result.x_local, omp);
        close(result.relative_residual, cg::hybrid_norm2(true_r, omp)/cg::hybrid_norm2(b, omp),
              "Iteration-limit result does not report true residual");
    }
    auto negative = irregular(false);
    std::fill(negative.values.begin(), negative.values.end(), -1.0);
    const auto bad_a = distribute(negative, rank);
    options.max_iterations = 10;
    bool caught = false;
    try {
        cg::solve_hybrid_cg(bad_a, std::vector<double>(bad_a.local_rows(), 1.0), options, omp);
    } catch (const std::runtime_error& e) {
        caught = std::string(e.what()).find("invalid p^T A p") != std::string::npos;
    }
    check(caught, "Nonpositive p^TAp breakdown check was lost");
    if (rank == 0) std::cout << "PASS zero RHS, iteration limits, true residual, and breakdown exits\n";
}
} // namespace

int main(int argc, char** argv) {
    int provided = 0, rank = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try {
        check(provided >= MPI_THREAD_FUNNELED, "MPI_THREAD_FUNNELED unavailable");
        exercise(cg::make_poisson_2d(12), rank, "2D Poisson");
        exercise(cg::make_poisson_3d(4), rank, "3D Poisson");
        exercise(irregular(true), rank, "unequal/asymmetric/duplicate-column dependencies");
        exercise(irregular(false), rank, "empty halos");
        cg::CSRMatrix single;
        single.rows = single.cols = 1;
        single.row_ptr = {0, 1}; single.col_idx = {0}; single.values = {2};
        exercise(single, rank, "empty rank");
        solver_edge_cases(rank);
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return 0;
}
