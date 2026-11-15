#pragma once
#include <cstddef>
#include <string>
#include <vector>
namespace cg {
struct PartitionDiagnostics {
    bool available=false;
    std::string backend;
    int seed=42;
    double balance_tolerance=1.05,weight_scale=0.0;
    std::size_t local_rows=0,offdiag_entries=0,cross_rank_entries=0;
    std::size_t contiguous_cross_entries=0,graph_cross_entries=0;
    double offdiag_abs_sum=0.0,cross_rank_abs_sum=0.0;
    double contiguous_cross_abs_sum=0.0,graph_cross_abs_sum=0.0;
    double local_normalized_sum=0.0,contiguous_normalized_cut=0.0,graph_normalized_cut=0.0;
    std::vector<std::size_t> block_rows,block_nnz;
    double row_imbalance=0.0,nnz_imbalance=0.0,work_imbalance=0.0;
};
} // namespace cg
