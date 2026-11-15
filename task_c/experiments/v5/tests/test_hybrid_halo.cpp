#include "hybrid/hybrid_ops.hpp"
#include "common/poisson.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <type_traits>

static_assert(std::is_same_v<
    decltype(cg::HybridWorkspace{}.mapped_columns)::value_type, std::uint32_t>,
    "V3.1 mapped columns must use uint32_t");
static_assert(sizeof(std::uint32_t) == 4, "Expected four-byte mapped indices");

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
cg::MPIPartitionedMatrix distribute(const cg::CSRMatrix& global, int rank) {
    // Independent row extraction for testing the halo plan and kernels.
    const std::size_t middle = (global.rows+1)/2;
    cg::MPIPartitionedMatrix a;
    a.global_rows = a.global_cols = global.rows;
    a.partition_offsets = {0, middle, global.rows};
    a.row_start = a.partition_offsets[rank];
    a.row_end = a.partition_offsets[rank+1];
    a.local_matrix.rows = a.local_rows();
    a.local_matrix.cols = global.cols;
    const auto first = global.row_ptr[a.row_start];
    const auto last = global.row_ptr[a.row_end];
    for (auto row = a.row_start; row <= a.row_end; ++row)
        a.local_matrix.row_ptr.push_back(global.row_ptr[row]-first);
    a.local_matrix.col_idx.assign(global.col_idx.begin()+first, global.col_idx.begin()+last);
    a.local_matrix.values.assign(global.values.begin()+first, global.values.begin()+last);
    return a;
}
double input(std::size_t index, int pass) {
    return std::sin(0.37*static_cast<double>(index+1)) +
        0.11*pass*static_cast<double>(index+2);
}
void exercise(const cg::CSRMatrix& global, int rank, const char* label) {
    const auto a = distribute(global, rank);
    auto workspace = cg::make_hybrid_workspace(a);
    const auto* output = workspace.spmv_output.data();
    const auto* halo = workspace.halo_values.data();
    const auto* send = workspace.send_buffer.data();
    for (int pass = 0; pass < 6; ++pass) {
        cg::OpenMPOptions options;
        options.num_threads = 4;
        options.schedule = static_cast<cg::OpenMPSchedule>(pass % 3);
        options.chunk_size = pass < 3 ? 0 : 2;
        std::vector<double> local(a.local_rows());
        for (std::size_t i = 0; i < local.size(); ++i)
            local[i] = input(a.row_start+i, pass);
        const auto& result = cg::hybrid_csr_matvec(a, local, workspace, options);
        for (std::size_t i = 0; i < a.local_rows(); ++i) {
            double expected = 0.0;
            const auto row = a.row_start+i;
            for (auto j = global.row_ptr[row]; j < global.row_ptr[row+1]; ++j)
                expected += global.values[j]*input(global.col_idx[j], pass);
            check(std::abs(result[i]-expected) <= 1e-12*(1+std::abs(expected)),
                  "Halo SpMV differs from independent full-vector reference");
        }
        check(output == workspace.spmv_output.data() && halo == workspace.halo_values.data()
              && send == workspace.send_buffer.data(), "SpMV buffers were reallocated");
    }
    if (rank == 0) std::cout << "PASS " << label << '\n';
}
cg::CSRMatrix irregular(bool remote) {
    cg::CSRMatrix a;
    a.rows = a.cols = 9; // Unequal partitions: 5 and 4.
    a.row_ptr.push_back(0);
    for (std::size_t i = 0; i < a.rows; ++i) {
        // One-way dependency, unsorted columns, and repeated remote references.
        if (remote && i < 5) {
            a.col_idx.push_back(8); a.values.push_back(0.25);
        }
        a.col_idx.push_back(i); a.values.push_back(3.0);
        if (remote && i < 5) {
            a.col_idx.push_back(6); a.values.push_back(-0.5);
            a.col_idx.push_back(8); a.values.push_back(0.125);
        }
        a.row_ptr.push_back(a.nnz());
    }
    return a;
}
} // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try {
        check(provided >= MPI_THREAD_FUNNELED, "MPI_THREAD_FUNNELED unavailable");
        exercise(cg::make_poisson_2d(12), rank, "2D Poisson, all schedules");
        exercise(cg::make_poisson_3d(4), rank, "3D Poisson");
        exercise(irregular(true), rank, "unequal partition, asymmetric/deduplicated halo");
        exercise(irregular(false), rank, "empty halos");
        cg::CSRMatrix singleton;
        singleton.rows = singleton.cols = 1;
        singleton.row_ptr = {0, 1}; singleton.col_idx = {0}; singleton.values = {2};
        exercise(singleton, rank, "zero local rows on one rank");
        const auto global = cg::make_poisson_2d(512);
        const auto a = distribute(global, rank);
        const auto workspace = cg::make_hybrid_workspace(a);
        check(workspace.halo_values.size() == 512 && workspace.send_buffer.size() == 512,
              "512x512 Poisson should exchange exactly 512 doubles per rank");
        check(workspace.mapped_columns.size()*sizeof(std::uint32_t) == 2617344,
              "Unexpected 512x512 mapped-index storage per rank");
        if (rank == 0) {
            std::cout << "PASS 512x512 halo payload = 512 doubles per rank\n";
            std::cout << "PASS mapped index width = 32 bits; storage = 2617344 bytes/rank\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return 0;
}
