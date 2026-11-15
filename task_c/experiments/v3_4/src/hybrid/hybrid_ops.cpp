#include "hybrid/hybrid_ops.hpp"
#include "common/ops_profiler.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include <omp.h>

namespace cg {
namespace {

int resolve_threads(const OpenMPOptions& options) {
    if (options.num_threads < 0 || options.chunk_size < 0) {
        throw std::invalid_argument("Hybrid OpenMP: negative thread count or chunk size");
    }
    return options.num_threads == 0 ? omp_get_max_threads() : options.num_threads;
}

void validate_schedule(OpenMPSchedule schedule) {
    switch (schedule) {
        case OpenMPSchedule::Static:
        case OpenMPSchedule::Dynamic:
        case OpenMPSchedule::Guided:
            return;
        default:
            throw std::invalid_argument("Hybrid OpenMP: unsupported scheduling policy");
    }
}

} // namespace

namespace {

// The same CSR row kernel serves ordinary SpMV and fused SpMV+dot.
// WithDot is compile-time, so ordinary SpMV has no reduction or extra Allreduce.
template<bool WithDot>
double hybrid_csr_matvec_impl(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& x_local,
    HybridWorkspace& workspace,
    const OpenMPOptions& omp_options,
    MPI_Comm comm
) {
    const int threads = resolve_threads(omp_options);
    validate_schedule(omp_options.schedule);


    if (x_local.size() != A.local_rows() || workspace.matrix != &A ||
        workspace.communicator != comm ||
        workspace.mapped_columns.size() != A.local_matrix.nnz()) {
        throw std::invalid_argument("V2 SpMV: workspace/vector does not match matrix");
    }
    // Only requested entries are packed. No complete global vector is created.
    {
        ProfileScope timer(ProfileSection::SpmvHaloPack);
        for (std::size_t i = 0; i < workspace.send_local_indices.size(); ++i)
            workspace.send_buffer[i] = x_local[workspace.send_local_indices[i]];
    }
    {
        ProfileScope timer(ProfileSection::SpmvHaloExchange);
        if (!workspace.send_buffer.empty() || !workspace.halo_values.empty()) {
            MPI_Sendrecv(
                workspace.send_buffer.data(), static_cast<int>(workspace.send_buffer.size()),
                MPI_DOUBLE, workspace.peer, 204,
                workspace.halo_values.data(), static_cast<int>(workspace.halo_values.size()),
                MPI_DOUBLE, workspace.peer, 204, comm, MPI_STATUS_IGNORE);
        }
    }

    const auto& mat = A.local_matrix;
    auto& y_local = workspace.spmv_output;

    const auto local_n = A.local_rows();
    const auto& columns = workspace.mapped_columns;
    // Most rows use local entries only. The remote/local branch is needed
    // inside the nonzero loop only for rows which actually touch the halo.
    const auto compute_row = [&](std::size_t i) {
        double sum = 0.0;
        if (!workspace.row_uses_halo[i]) {
            for (std::size_t j = mat.row_ptr[i]; j < mat.row_ptr[i+1]; ++j)
                sum += mat.values[j] * x_local[columns[j]];
        } else {
            for (std::size_t j = mat.row_ptr[i]; j < mat.row_ptr[i+1]; ++j) {
                const auto col = columns[j];
                const double value = col < local_n ? x_local[col]
                    : workspace.halo_values[col-local_n];
                sum += mat.values[j] * value;
            }
        }
        return sum;
    };
    const int chunk = omp_options.chunk_size;
    ProfileScope spmv_timer(WithDot ? ProfileSection::SpmvDotCompute
                                    : ProfileSection::SpmvCompute);
    double local_dot = 0.0;
    if constexpr (WithDot) {

        // Every local row is overwritten, so no per-call zero initialization is needed.
        switch (omp_options.schedule) {
            case OpenMPSchedule::Static:
                if (chunk == 0) {
                    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:local_dot)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        const double qi = compute_row(i);
                        y_local[i] = qi;
                        local_dot += x_local[i] * qi;
                    }
                } else {
                    #pragma omp parallel for schedule(static, chunk) num_threads(threads) reduction(+:local_dot)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        const double qi = compute_row(i);
                        y_local[i] = qi;
                        local_dot += x_local[i] * qi;
                    }
                }
                break;
            case OpenMPSchedule::Dynamic:
                if (chunk == 0) {
                    #pragma omp parallel for schedule(dynamic) num_threads(threads) reduction(+:local_dot)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        const double qi = compute_row(i);
                        y_local[i] = qi;
                        local_dot += x_local[i] * qi;
                    }
                } else {
                    #pragma omp parallel for schedule(dynamic, chunk) num_threads(threads) reduction(+:local_dot)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        const double qi = compute_row(i);
                        y_local[i] = qi;
                        local_dot += x_local[i] * qi;
                    }
                }
                break;
            case OpenMPSchedule::Guided:
                if (chunk == 0) {
                    #pragma omp parallel for schedule(guided) num_threads(threads) reduction(+:local_dot)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        const double qi = compute_row(i);
                        y_local[i] = qi;
                        local_dot += x_local[i] * qi;
                    }
                } else {
                    #pragma omp parallel for schedule(guided, chunk) num_threads(threads) reduction(+:local_dot)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        const double qi = compute_row(i);
                        y_local[i] = qi;
                        local_dot += x_local[i] * qi;
                    }
                }
                break;
        }
    } else {
        // Every local row is overwritten, so no per-call zero initialization is needed.
        switch (omp_options.schedule) {
            case OpenMPSchedule::Static:
                if (chunk == 0) {
                    #pragma omp parallel for schedule(static) num_threads(threads)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        y_local[i] = compute_row(i);
                    }
                } else {
                    #pragma omp parallel for schedule(static, chunk) num_threads(threads)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        y_local[i] = compute_row(i);
                    }
                }
                break;
            case OpenMPSchedule::Dynamic:
                if (chunk == 0) {
                    #pragma omp parallel for schedule(dynamic) num_threads(threads)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        y_local[i] = compute_row(i);
                    }
                } else {
                    #pragma omp parallel for schedule(dynamic, chunk) num_threads(threads)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        y_local[i] = compute_row(i);
                    }
                }
                break;
            case OpenMPSchedule::Guided:
                if (chunk == 0) {
                    #pragma omp parallel for schedule(guided) num_threads(threads)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        y_local[i] = compute_row(i);
                    }
                } else {
                    #pragma omp parallel for schedule(guided, chunk) num_threads(threads)
                    for (std::size_t i = 0; i < A.local_rows(); ++i) {
                        y_local[i] = compute_row(i);
                    }
                }
                break;
        }
    }
    return local_dot;
}

} // namespace

const std::vector<double>& hybrid_csr_matvec(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& x_local,
    HybridWorkspace& workspace,
    const OpenMPOptions& omp_options,
    MPI_Comm comm
) {
    hybrid_csr_matvec_impl<false>(A, x_local, workspace, omp_options, comm);
    return workspace.spmv_output;
}

double hybrid_csr_matvec_dot(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& p_local,
    HybridWorkspace& workspace,
    const OpenMPOptions& omp_options,
    MPI_Comm comm
) {
    // q=Ap is retained in the workspace for the subsequent x/r update.
    const double local_dot =
        hybrid_csr_matvec_impl<true>(A, p_local, workspace, omp_options, comm);
    double global_dot = 0.0;
    {
        ProfileScope timer(ProfileSection::Allreduce);
        MPI_Allreduce(&local_dot, &global_dot, 1, MPI_DOUBLE, MPI_SUM, comm);
    }
    return global_dot;
}

std::vector<double> hybrid_csr_matvec(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& x_local,
    const OpenMPOptions& omp_options,
    MPI_Comm comm
) {
    auto workspace = make_hybrid_workspace(A, comm);
    const auto& result = hybrid_csr_matvec(A, x_local, workspace, omp_options, comm);
    return result;
}

double hybrid_dot(
    const std::vector<double>& a_local,
    const std::vector<double>& b_local,
    const OpenMPOptions& omp_options,
    MPI_Comm comm
) {
    const int threads = resolve_threads(omp_options);
    if (a_local.size() != b_local.size())
        throw std::invalid_argument("Hybrid dot: local vector size mismatch");

    double local_sum = 0.0;
    {
        ProfileScope dot_timer(ProfileSection::DotCompute);
        #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:local_sum)
        for (std::size_t i = 0; i < a_local.size(); ++i)
            local_sum += a_local[i] * b_local[i];
    }

    // OpenMP reduction is complete before the master/calling thread enters MPI.
    double global_sum = 0.0;
    {
        ProfileScope allreduce_timer(ProfileSection::Allreduce);
        MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
    }
    return global_sum;
}

double hybrid_norm2(
    const std::vector<double>& v_local,
    const OpenMPOptions& omp_options,
    MPI_Comm comm
) {
    return std::sqrt(hybrid_dot(v_local, v_local, omp_options, comm));
}

void hybrid_axpy(
    std::vector<double>& y_local,
    const std::vector<double>& x_local,
    double alpha,
    const OpenMPOptions& omp_options
) {
    const int threads = resolve_threads(omp_options);
    if (y_local.size() != x_local.size())
        throw std::invalid_argument("Hybrid AXPY: vector size mismatch");
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t i = 0; i < y_local.size(); ++i)
        y_local[i] += alpha * x_local[i];
}

void hybrid_update_solution_residual(
    std::vector<double>& x_local,
    std::vector<double>& r_local,
    const std::vector<double>& p_local,
    const std::vector<double>& Ap_local,
    double alpha,
    const OpenMPOptions& omp_options
) {
    const int threads = resolve_threads(omp_options);
    const std::size_t n = x_local.size();
    if (r_local.size() != n || p_local.size() != n || Ap_local.size() != n)
        throw std::invalid_argument("Hybrid solution/residual update: vector size mismatch");
    ProfileScope update_timer(ProfileSection::SolutionResidualUpdate);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t i = 0; i < n; ++i) {
        x_local[i] += alpha * p_local[i];
        r_local[i] -= alpha * Ap_local[i];
    }
}

double hybrid_update_solution_residual_rr(
    std::vector<double>& x_local,
    std::vector<double>& r_local,
    const std::vector<double>& p_local,
    const std::vector<double>& Ap_local,
    double alpha,
    const OpenMPOptions& omp_options,
    MPI_Comm comm
) {
    const int threads = resolve_threads(omp_options);
    const std::size_t n = x_local.size();
    if (r_local.size() != n || p_local.size() != n || Ap_local.size() != n)
        throw std::invalid_argument("Hybrid fused solution/residual update: vector size mismatch");
    double local_rr = 0.0;
    {
        ProfileScope timer(ProfileSection::SolutionResidualRR);
        #pragma omp parallel for simd schedule(static) num_threads(threads) reduction(+:local_rr)
        for (std::size_t i = 0; i < n; ++i) {
            x_local[i] += alpha * p_local[i];
            const double ri = r_local[i] - alpha * Ap_local[i];
            r_local[i] = ri;
            local_rr += ri * ri;
        }
    }
    double global_rr = 0.0;
    {
        ProfileScope timer(ProfileSection::Allreduce);
        MPI_Allreduce(&local_rr, &global_rr, 1, MPI_DOUBLE, MPI_SUM, comm);
    }
    return global_rr;
}

void hybrid_update_direction(
    std::vector<double>& p_local,
    const std::vector<double>& r_local,
    double beta,
    const OpenMPOptions& omp_options
) {
    const int threads = resolve_threads(omp_options);
    if (p_local.size() != r_local.size())
        throw std::invalid_argument("Hybrid direction update: vector size mismatch");
    ProfileScope direction_timer(ProfileSection::DirectionUpdate);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t i = 0; i < p_local.size(); ++i)
        p_local[i] = r_local[i] + beta * p_local[i];
}

std::vector<double> hybrid_true_residual(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& b_local,
    const std::vector<double>& x_local,
    HybridWorkspace& workspace,
    const OpenMPOptions& omp_options,
    MPI_Comm comm
) {
    if (b_local.size() != A.local_rows())
        throw std::invalid_argument("Hybrid true residual: RHS size mismatch");
    const auto& Ax_local = hybrid_csr_matvec(A, x_local, workspace, omp_options, comm);
    const int threads = resolve_threads(omp_options);
    std::vector<double> residual(b_local.size(), 0.0);
    ProfileScope residual_timer(ProfileSection::ResidualSubtract);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t i = 0; i < b_local.size(); ++i)
        residual[i] = b_local[i] - Ax_local[i];
    return residual;
}

std::vector<double> hybrid_true_residual(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& b_local,
    const std::vector<double>& x_local,
    const OpenMPOptions& omp_options,
    MPI_Comm comm
) {
    auto workspace = make_hybrid_workspace(A, comm);
    return hybrid_true_residual(A, b_local, x_local, workspace, omp_options, comm);
}

} // namespace cg
