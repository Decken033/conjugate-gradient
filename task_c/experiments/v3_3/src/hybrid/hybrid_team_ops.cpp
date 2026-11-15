#include "hybrid/hybrid_team_ops.hpp"
#include <omp.h>

namespace cg::detail {

double TeamKernels::row_product(std::size_t i, const std::vector<double>& input) const {
    const auto& mat = A_.local_matrix;
    const auto& columns = w_.mapped_columns;
    const auto local_n = A_.local_rows();
    double sum = 0.0;
    // Same nonzero traversal and local/halo selection as V3.2.
    if (!w_.row_uses_halo[i]) {
        for (std::size_t j = mat.row_ptr[i]; j < mat.row_ptr[i+1]; ++j)
            sum += mat.values[j] * input[columns[j]];
    } else {
        for (std::size_t j = mat.row_ptr[i]; j < mat.row_ptr[i+1]; ++j) {
            const auto col = columns[j];
            const double value = col < local_n ? input[col] : w_.halo_values[col-local_n];
            sum += mat.values[j] * value;
        }
    }
    return sum;
}

template<bool WithDot>
void TeamKernels::matvec(const std::vector<double>& input) const {
    double local_sum = 0.0; // private automatic storage in each caller thread
    const auto row = [&](std::size_t i) {
        const double qi = row_product(i, input);
        w_.spmv_output[i] = qi;
        return qi;
    };
    const int chunk = options_.chunk_size;
    switch (options_.schedule) {
        case OpenMPSchedule::Static:
            if (chunk == 0) {
                #pragma omp for schedule(static) nowait
                for (std::size_t i = 0; i < A_.local_rows(); ++i) {
                    const double qi = row(i);
                    if constexpr (WithDot) local_sum += input[i]*qi;
                }
            } else {
                #pragma omp for schedule(static, chunk) nowait
                for (std::size_t i = 0; i < A_.local_rows(); ++i) {
                    const double qi = row(i);
                    if constexpr (WithDot) local_sum += input[i]*qi;
                }
            }
            break;
        case OpenMPSchedule::Dynamic:
            if (chunk == 0) {
                #pragma omp for schedule(dynamic) nowait
                for (std::size_t i = 0; i < A_.local_rows(); ++i) {
                    const double qi = row(i);
                    if constexpr (WithDot) local_sum += input[i]*qi;
                }
            } else {
                #pragma omp for schedule(dynamic, chunk) nowait
                for (std::size_t i = 0; i < A_.local_rows(); ++i) {
                    const double qi = row(i);
                    if constexpr (WithDot) local_sum += input[i]*qi;
                }
            }
            break;
        case OpenMPSchedule::Guided:
            if (chunk == 0) {
                #pragma omp for schedule(guided) nowait
                for (std::size_t i = 0; i < A_.local_rows(); ++i) {
                    const double qi = row(i);
                    if constexpr (WithDot) local_sum += input[i]*qi;
                }
            } else {
                #pragma omp for schedule(guided, chunk) nowait
                for (std::size_t i = 0; i < A_.local_rows(); ++i) {
                    const double qi = row(i);
                    if constexpr (WithDot) local_sum += input[i]*qi;
                }
            }
            break;
    }
    if constexpr (WithDot)
        partials_[static_cast<std::size_t>(omp_get_thread_num())].value = local_sum;
}

void TeamKernels::update_rr(std::vector<double>& x, std::vector<double>& r,
                            const std::vector<double>& p, double alpha) const {
    double local_sum = 0.0;
    #pragma omp for schedule(static) nowait
    for (std::size_t i = 0; i < A_.local_rows(); ++i) {
        x[i] += alpha*p[i];
        const double ri = r[i]-alpha*w_.spmv_output[i];
        r[i] = ri;
        local_sum += ri*ri;
    }
    partials_[static_cast<std::size_t>(omp_get_thread_num())].value = local_sum;
}

void TeamKernels::direction(std::vector<double>& p, const std::vector<double>& r,
                            double beta) const {
    #pragma omp for schedule(static) nowait
    for (std::size_t i = 0; i < A_.local_rows(); ++i)
        p[i] = r[i]+beta*p[i];
}

void TeamKernels::subtract(const std::vector<double>& b, std::vector<double>& residual) const {
    #pragma omp for schedule(static) nowait
    for (std::size_t i = 0; i < A_.local_rows(); ++i)
        residual[i] = b[i]-w_.spmv_output[i];
}

void TeamKernels::dot(const std::vector<double>& a, const std::vector<double>& b) const {
    double local_sum = 0.0;
    #pragma omp for schedule(static) nowait
    for (std::size_t i = 0; i < A_.local_rows(); ++i)
        local_sum += a[i]*b[i];
    partials_[static_cast<std::size_t>(omp_get_thread_num())].value = local_sum;
}

double TeamKernels::sum_partials(int team_size) const {
    double sum = 0.0;
    for (int thread = 0; thread < team_size; ++thread)
        sum += partials_[static_cast<std::size_t>(thread)].value;
    return sum;
}

template void TeamKernels::matvec<true>(const std::vector<double>&) const;
template void TeamKernels::matvec<false>(const std::vector<double>&) const;

} // namespace cg::detail
