#include "hybrid/hybrid_workspace.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace cg {
namespace {
void require_all(bool valid, MPI_Comm comm, const char* message) {
    int bad = valid ? 0 : 1, any_bad = 0;
    MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, comm);
    if (any_bad) throw std::invalid_argument(message);
}
} // namespace

HybridWorkspace make_hybrid_workspace(const MPIPartitionedMatrix& A, MPI_Comm comm) {
    int rank = 0, ranks = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);
    require_all(ranks == 2, comm, "V2 requires exactly two MPI ranks");
    bool valid = true;
    try { A.local_matrix.validate_structure(); }
    catch (const std::exception&) { valid = false; }
    valid = valid && A.global_rows == A.global_cols && A.global_rows > 0 &&
        A.partition_offsets.size() == 3;
    if (valid) {
        valid = A.partition_offsets[0] == 0 &&
            A.partition_offsets[1] <= A.partition_offsets[2] &&
            A.partition_offsets[2] == A.global_rows &&
            A.row_start == A.partition_offsets[rank] &&
            A.row_end == A.partition_offsets[rank + 1] &&
            A.local_matrix.rows == A.local_rows() &&
            A.local_matrix.cols == A.global_cols;
    }
    require_all(valid, comm, "V2 halo workspace: invalid matrix or partition");
    unsigned long long metadata[3] = {
        static_cast<unsigned long long>(A.global_rows),
        static_cast<unsigned long long>(A.partition_offsets[1]),
        static_cast<unsigned long long>(A.partition_offsets[2])};
    unsigned long long peer_metadata[3] = {};
    MPI_Sendrecv(metadata, 3, MPI_UNSIGNED_LONG_LONG, 1-rank, 201,
                 peer_metadata, 3, MPI_UNSIGNED_LONG_LONG, 1-rank, 201,
                 comm, MPI_STATUS_IGNORE);
    require_all(std::equal(metadata, metadata+3, peer_metadata), comm,
                "V2 halo workspace: ranks disagree on partition");

    HybridWorkspace w;
    w.matrix = &A;
    w.communicator = comm;
    w.peer = 1-rank;
    for (auto col : A.local_matrix.col_idx)
        if (col < A.row_start || col >= A.row_end)
            w.halo_global_indices.push_back(col);
    std::sort(w.halo_global_indices.begin(), w.halo_global_indices.end());
    w.halo_global_indices.erase(
        std::unique(w.halo_global_indices.begin(), w.halo_global_indices.end()),
        w.halo_global_indices.end());
    // Check before narrowing. Capacity is UINT32_MAX+1 addressable entries;
    // subtraction avoids overflow when checking local_rows + halo_count.
    const std::uint64_t mapped_capacity =
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1;
    const auto local_count = static_cast<std::uint64_t>(A.local_rows());
    const auto halo_count = static_cast<std::uint64_t>(w.halo_global_indices.size());
    const bool mapped_indices_fit = local_count <= mapped_capacity &&
        halo_count <= mapped_capacity - local_count;
    // Reuse V2's existing collective validation: no extra collective is added.
    require_all(w.halo_global_indices.size() <=
                    static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
                    mapped_indices_fit,
                comm, "V3.1: halo count exceeds MPI int or mapped indices exceed uint32 range");

    int receive_count = static_cast<int>(w.halo_global_indices.size());
    int send_count = 0;
    MPI_Sendrecv(&receive_count, 1, MPI_INT, w.peer, 202,
                 &send_count, 1, MPI_INT, w.peer, 202, comm, MPI_STATUS_IGNORE);
    std::vector<unsigned long long> requests(w.halo_global_indices.begin(),
                                             w.halo_global_indices.end());
    std::vector<unsigned long long> peer_requests(static_cast<std::size_t>(send_count));
    MPI_Sendrecv(requests.data(), receive_count, MPI_UNSIGNED_LONG_LONG, w.peer, 203,
                 peer_requests.data(), send_count, MPI_UNSIGNED_LONG_LONG, w.peer, 203,
                 comm, MPI_STATUS_IGNORE);
    valid = true;
    for (auto global : peer_requests) {
        if (global < A.row_start || global >= A.row_end) { valid = false; break; }
        w.send_local_indices.push_back(static_cast<std::size_t>(global)-A.row_start);
    }
    require_all(valid, comm, "V2 halo peer requested a nonlocal vector element");
    w.send_buffer.resize(w.send_local_indices.size());
    w.halo_values.resize(w.halo_global_indices.size());
    w.spmv_output.resize(A.local_rows());
    w.mapped_columns.resize(A.local_matrix.nnz());
    w.row_uses_halo.assign(A.local_rows(), 0);
    for (std::size_t row = 0; row < A.local_rows(); ++row) {
        for (std::size_t j = A.local_matrix.row_ptr[row];
             j < A.local_matrix.row_ptr[row+1]; ++j) {
            const auto col = A.local_matrix.col_idx[j];
            if (col >= A.row_start && col < A.row_end) {
                w.mapped_columns[j] = static_cast<std::uint32_t>(col-A.row_start);
            } else {
                const auto pos = std::lower_bound(w.halo_global_indices.begin(),
                                                  w.halo_global_indices.end(), col);
                w.mapped_columns[j] = static_cast<std::uint32_t>(A.local_rows() +
                    static_cast<std::size_t>(pos-w.halo_global_indices.begin()));
                w.row_uses_halo[row] = 1;
            }
        }
    }
    return w;
}
} // namespace cg
