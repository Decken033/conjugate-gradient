#pragma once
#include "mpi/mpi_partition.hpp"
#include <cstdint>
#include <vector>

namespace cg {
// Fixed local block-Jacobi preconditioner with symmetric GS in each block.
// A is never modified. All allocation/CSR inspection is done by construction.
// A must be SPD. Local checks do not constitute a global SPD certificate.
class BlockSGS {
public:
    explicit BlockSGS(const MPIPartitionedMatrix& A, int blocks = 4);
    // Overwrites reusable y/z; returns LOCAL r^T z accumulated during the
    // backward solve. No MPI, allocation, warm start, or OpenMP SIMD.
    double apply(const std::vector<double>& r, std::vector<double>& z, int threads);
    std::size_t size() const noexcept { return diagonal_.size(); }
    int blocks() const noexcept { return static_cast<int>(offsets_.size()-1); }
private:
    std::vector<std::size_t> offsets_, lower_rows_, upper_rows_;
    std::vector<std::uint32_t> lower_columns_, upper_columns_;
    std::vector<double> diagonal_, lower_values_, upper_values_, y_;
};
} // namespace cg
