#include "hybrid/hybrid_solver.hpp"
#include "hybrid/hybrid_team_ops.hpp"
#include "common/ops_profiler.hpp"

#include <chrono>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <utility>
#include <omp.h>

namespace cg {
namespace {

void collective_check(int local_error, MPI_Comm comm, const char* message) {
    ProfileScope timer(ProfileSection::CollectiveCheck);
    int global_error = 0;
    MPI_Allreduce(&local_error, &global_error, 1, MPI_INT, MPI_MAX, comm);
    if (global_error) throw std::runtime_error(message);
}

// Only the primary thread touches this control state between barriers. Workers
// read failure/reduced only after the explicit publication barriers below.
struct TeamControl {
    using Clock = std::chrono::steady_clock;
    HybridWorkspace& workspace;
    MPI_Comm comm;
    OpsProfile* profile = active_ops_profile;
    std::exception_ptr failure{};
    int team_size = 0;
    double reduced = 0.0;
    Clock::time_point phase_start{};
    ProfileSection phase = ProfileSection::SpmvCompute;

    template<class Function>
    void attempt(Function&& function) noexcept {
        if (failure) return;
        try { function(); }
        catch (...) { failure = std::current_exception(); }
    }
    void record(ProfileSection section, Clock::time_point start) {
        if (profile)
            profile->add(section, std::chrono::duration<double>(Clock::now()-start).count());
    }
    void begin(ProfileSection section) {
        phase = section;
        phase_start = Clock::now();
    }
    void finish() { record(phase, phase_start); }
    double global_sum(double local) {
        double global = 0.0;
        ProfileScope timer(ProfileSection::Allreduce);
        MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm);
        return global;
    }
    void exchange(const std::vector<double>& input) {
        {
            ProfileScope timer(ProfileSection::SpmvHaloPack);
            for (std::size_t i = 0; i < workspace.send_local_indices.size(); ++i)
                workspace.send_buffer[i] = input[workspace.send_local_indices[i]];
        }
        {
            ProfileScope timer(ProfileSection::SpmvHaloExchange);
            if (!workspace.send_buffer.empty() || !workspace.halo_values.empty()) {
                MPI_Sendrecv(workspace.send_buffer.data(), static_cast<int>(workspace.send_buffer.size()),
                    MPI_DOUBLE, workspace.peer, 204,
                    workspace.halo_values.data(), static_cast<int>(workspace.halo_values.size()),
                    MPI_DOUBLE, workspace.peer, 204, comm, MPI_STATUS_IGNORE);
            }
        }
    }
};

// Called collectively by all existing team threads. No nested parallel region.
// The scratch residual is reused for convergence checks and residual restarts.
void team_true_residual(TeamControl& control, const detail::TeamKernels& kernels,
                        const std::vector<double>& x, const std::vector<double>& b,
                        std::vector<double>& true_r) {
    #pragma omp master
    {
        control.attempt([&] {
            control.exchange(x);
            control.begin(ProfileSection::SpmvCompute);
        });
    }
    #pragma omp barrier
    if (control.failure) return;
    kernels.matvec<false>(x);
    #pragma omp barrier
    #pragma omp master
    {
        control.finish();
        control.begin(ProfileSection::ResidualSubtract);
    }
    #pragma omp barrier
    kernels.subtract(b, true_r);
    #pragma omp barrier
    #pragma omp master
    {
        control.finish();
        control.begin(ProfileSection::DotCompute);
    }
    #pragma omp barrier
    kernels.dot(true_r, true_r);
    #pragma omp barrier
    #pragma omp master
    {
        const double local_sum = kernels.sum_partials(control.team_size);
        control.finish();
        control.attempt([&] {
            control.reduced = control.global_sum(local_sum);
        });
    }
    #pragma omp barrier
}

} // namespace

HybridCGResult solve_hybrid_cg(
    const MPIPartitionedMatrix& A,
    const std::vector<double>& b_local,
    const CGOptions& options,
    const OpenMPOptions& omp_options,
    MPI_Comm comm
) {
    int local_error = 0;
    if (b_local.size() != A.local_rows() || A.global_rows != A.global_cols ||
        !std::isfinite(options.relative_tolerance) || options.relative_tolerance <= 0.0 ||
        omp_options.num_threads < 0 || omp_options.chunk_size < 0)
        local_error = 1;
    switch (omp_options.schedule) {
        case OpenMPSchedule::Static:
        case OpenMPSchedule::Dynamic:
        case OpenMPSchedule::Guided: break;
        default: local_error = 1;
    }
    collective_check(local_error, comm, "Hybrid CG: invalid dimensions or options");
    local_error = 0;
    for (double value : b_local) {
        if (!std::isfinite(value)) { local_error = 1; break; }
    }
    collective_check(local_error, comm, "Hybrid CG: nonfinite RHS value");

    HybridWorkspace workspace;
    {
        ProfileScope timer(ProfileSection::WorkspaceInit);
        workspace = make_hybrid_workspace(A, comm);
    }
    HybridCGResult result;
    result.x_local.assign(A.local_rows(), 0.0);
    std::vector<double> r_local = b_local;
    std::vector<double> p_local = r_local;
    // Initialization retains V3.2's ordinary standalone operations.
    const double b_norm = hybrid_norm2(b_local, omp_options, comm);
    collective_check(!std::isfinite(b_norm), comm, "Hybrid CG: invalid RHS norm");
    if (b_norm == 0.0) {
        result.converged = true;
        result.relative_residual = 0.0;
        return result;
    }
    double rr = hybrid_dot(r_local, r_local, omp_options, comm);
    result.relative_residual = 1.0;

    const int threads = omp_options.num_threads == 0 ? omp_get_max_threads() : omp_options.num_threads;
    std::vector<detail::TeamPartial> partials(static_cast<std::size_t>(threads));
    std::vector<double> true_r_local(A.local_rows());
    detail::TeamKernels kernels(A, workspace, omp_options, partials);
    TeamControl control{workspace, comm};
    double alpha = 0.0, beta = 0.0, rr_new = 0.0;
    bool needs_true_residual = false, stopped = false;
    const auto startup = TeamControl::Clock::now();
    TeamControl::Clock::time_point shutdown{};

    // Exactly one parallel region for all iterations, verification and restarts.
    #pragma omp parallel num_threads(threads) default(shared)
    {
        #pragma omp master
        {
            control.team_size = omp_get_num_threads();
            control.record(ProfileSection::TeamStartup, startup);
        }
        for (std::size_t k = 0; k < options.max_iterations; ++k) {
            #pragma omp master
            {
                control.attempt([&] {
                    control.exchange(p_local);
                    control.begin(ProfileSection::SpmvDotCompute);
                });
            }
            #pragma omp barrier
            if (control.failure) break;
            kernels.matvec<true>(p_local);
            #pragma omp barrier
            #pragma omp master
            {
                const double local_sum = kernels.sum_partials(control.team_size);
                control.finish();
                control.attempt([&] {
                    const double pAp = control.global_sum(local_sum);
                    collective_check(!std::isfinite(pAp) || pAp <= 0.0, comm,
                                     "Hybrid CG breakdown: invalid p^T A p");
                    alpha = rr/pAp;
                    collective_check(!std::isfinite(alpha), comm,
                                     "Hybrid CG breakdown: invalid alpha");
                    control.begin(ProfileSection::SolutionResidualRR);
                });
            }
            #pragma omp barrier
            if (control.failure) break;
            kernels.update_rr(result.x_local, r_local, p_local, alpha);
            #pragma omp barrier
            #pragma omp master
            {
                const double local_sum = kernels.sum_partials(control.team_size);
                control.finish();
                control.attempt([&] {
                    rr_new = control.global_sum(local_sum);
                    result.iterations = k+1;
                    collective_check(!std::isfinite(rr_new) || rr_new < 0.0, comm,
                                     "Hybrid CG breakdown: invalid recursive residual");
                    const double recursive_relative = std::sqrt(rr_new)/b_norm;
                    collective_check(!std::isfinite(recursive_relative), comm,
                                     "Hybrid CG breakdown: invalid relative residual");
                    needs_true_residual = recursive_relative <= options.relative_tolerance;
                    if (!needs_true_residual) {
                        beta = rr_new/rr;
                        collective_check(!std::isfinite(beta), comm,
                                         "Hybrid CG breakdown: invalid beta");
                        control.begin(ProfileSection::DirectionUpdate);
                    }
                });
            }
            #pragma omp barrier
            if (control.failure) break;
            if (needs_true_residual) {
                team_true_residual(control, kernels, result.x_local, b_local, true_r_local);
                if (control.failure) break;
                #pragma omp master
                {
                    control.attempt([&] {
                        const double verified_relative = std::sqrt(control.reduced)/b_norm;
                        collective_check(!std::isfinite(verified_relative), comm,
                                         "Hybrid CG breakdown: invalid true residual");
                        result.relative_residual = verified_relative;
                        if (verified_relative <= options.relative_tolerance) {
                            result.converged = true;
                            stopped = true;
                        } else {
                            {
                                ProfileScope timer(ProfileSection::ResidualRestart);
                                r_local.swap(true_r_local);
                                p_local = r_local;
                            }
                            control.begin(ProfileSection::DotCompute);
                        }
                    });
                }
                #pragma omp barrier
                if (control.failure || stopped) break;
                // Preserve V3.2's explicit restart norm and Allreduce.
                kernels.dot(r_local, r_local);
                #pragma omp barrier
                #pragma omp master
                {
                    const double local_sum = kernels.sum_partials(control.team_size);
                    control.finish();
                    control.attempt([&] {
                        rr = control.global_sum(local_sum);
                    });
                }
                #pragma omp barrier
                if (control.failure) break;
                continue;
            }
            kernels.direction(p_local, r_local, beta);
            #pragma omp barrier
            #pragma omp master
            {
                control.finish();
                rr = rr_new;
            }
            // No extra barrier: all p writes completed above, and only the
            // primary thread reads rr before the next publication barrier.
        }
        if (!stopped && !control.failure) {
            team_true_residual(control, kernels, result.x_local, b_local, true_r_local);
            #pragma omp master
            {
                control.attempt([&] {
                    result.relative_residual = std::sqrt(control.reduced)/b_norm;
                    collective_check(!std::isfinite(result.relative_residual), comm,
                                     "Hybrid CG breakdown: invalid final true residual");
                    result.converged = result.relative_residual <= options.relative_tolerance;
                });
            }
            #pragma omp barrier
        }
        #pragma omp master
        { shutdown = TeamControl::Clock::now(); }
    }
    control.record(ProfileSection::TeamShutdown, shutdown);
    if (control.failure) std::rethrow_exception(control.failure);
    return result;
}

} // namespace cg
