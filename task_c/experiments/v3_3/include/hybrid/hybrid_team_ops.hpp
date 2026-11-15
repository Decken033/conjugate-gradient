#pragma once

#include "hybrid/hybrid_ops.hpp"

namespace cg::detail {

// Each thread owns a cache-line-separated slot. The primary thread combines
// slots only after the caller's barrier; no atomics or per-element sharing.
struct alignas(64) TeamPartial {
    double value = 0.0;
    double padding[7]{};
};
static_assert(sizeof(TeamPartial) == 64, "Thread partials must occupy separate cache lines");

// Worksharing-only kernels: EVERY thread in the existing team must call them
// in the same order. No parallel region, MPI, timer, or completion barrier is
// created here. The solver owns the surrounding barriers and phase timers.
class TeamKernels {
public:
    TeamKernels(const MPIPartitionedMatrix& A, HybridWorkspace& workspace,
                const OpenMPOptions& options, std::vector<TeamPartial>& partials)
        : A_(A), w_(workspace), options_(options), partials_(partials) {}

    template<bool WithDot>
    void matvec(const std::vector<double>& input) const;
    void update_rr(std::vector<double>& x, std::vector<double>& r,
                   const std::vector<double>& p, double alpha) const;
    void direction(std::vector<double>& p, const std::vector<double>& r, double beta) const;
    void subtract(const std::vector<double>& b, std::vector<double>& residual) const;
    void dot(const std::vector<double>& a, const std::vector<double>& b) const;
    double sum_partials(int team_size) const;

private:
    double row_product(std::size_t row, const std::vector<double>& input) const;
    const MPIPartitionedMatrix& A_;
    HybridWorkspace& w_;
    const OpenMPOptions& options_;
    std::vector<TeamPartial>& partials_;
};

extern template void TeamKernels::matvec<true>(const std::vector<double>&) const;
extern template void TeamKernels::matvec<false>(const std::vector<double>&) const;

} // namespace cg::detail
