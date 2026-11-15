#pragma once

#include "mpi/mpi_partition.hpp"

#include <mpi.h>
#include <cstdint>
#include <vector>

namespace cg {

// Two-rank halo plan, built collectively once per solve. The matrix and
// partition must remain unchanged while this workspace is in use.
struct HybridWorkspace {
    const MPIPartitionedMatrix* matrix = nullptr;
    MPI_Comm communicator = MPI_COMM_NULL;
    int peer = -1;
    std::vector<std::size_t> halo_global_indices;
    std::vector<std::size_t> send_local_indices;
    // Local index, or local_rows + halo index; CSR traversal order is retained.
    // V3.1: only the hot-path mapped column indices use 32-bit storage.
    std::vector<std::uint32_t> mapped_columns;
    std::vector<unsigned char> row_uses_halo;
    std::vector<double> send_buffer;
    std::vector<double> halo_values;
    std::vector<double> spmv_output;
};

// Requires exactly two ranks. Supports general CSR dependencies, asymmetric
// requests, unequal partitions, and empty halos.
HybridWorkspace make_hybrid_workspace(
    const MPIPartitionedMatrix& A,
    MPI_Comm comm = MPI_COMM_WORLD
);

} // namespace cg
