#pragma once
#include "mpi/mpi_partition.hpp"
#include "hybrid/partition_diagnostics.hpp"
#include <cstdint>
#include <vector>
namespace cg {
bool bundled_metis_available() noexcept;
class GraphBlockSGS {
public:
    explicit GraphBlockSGS(const MPIPartitionedMatrix& A,int blocks=4);
    double apply(const std::vector<double>& r,std::vector<double>& z,int threads);
    const PartitionDiagnostics& diagnostics() const noexcept {return info_;}
    const std::vector<std::uint32_t>& permutation() const noexcept {return original_;}
    const std::vector<std::size_t>& offsets() const noexcept {return offsets_;}
private:
    PartitionDiagnostics info_;
    std::vector<std::uint32_t> original_,lower_columns_,upper_columns_;
    std::vector<std::size_t> offsets_,lower_rows_,upper_rows_;
    std::vector<double> diagonal_,lower_values_,upper_values_,y_;
};
} // namespace cg
