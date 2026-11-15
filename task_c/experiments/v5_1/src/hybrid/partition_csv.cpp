#include "hybrid/partition_csv.hpp"
#include <fstream>
#include <iomanip>
#include <stdexcept>
namespace cg {
void write_partition_csv(const std::vector<PartitionDiagnostics>& records,const std::string& prefix,int rank) {
    std::ofstream out(prefix+".partition.rank"+std::to_string(rank)+".csv");
    std::ofstream blocks(prefix+".blocks.rank"+std::to_string(rank)+".csv");
    if(!out || !blocks) throw std::runtime_error("Cannot write graph partition diagnostics");
    out<<"run_index,rank,available,backend,seed,balance_target,weight_scale,local_rows,blocks,offdiag_entries,cross_rank_entries,contiguous_cross_entries,graph_cross_entries,offdiag_abs_sum,cross_rank_abs_sum,contiguous_cross_abs_sum,graph_cross_abs_sum,local_normalized_sum,contiguous_normalized_cut,graph_normalized_cut,row_imbalance,estimated_work_imbalance,actual_nnz_imbalance,target_balance_met\n";
    blocks<<"run_index,rank,block,rows,internal_nnz\n";
    out<<std::setprecision(17);
    for(std::size_t run=0;run<records.size();++run) {
        const auto& s=records[run];
        if(!s.available) {out<<run+1<<','<<rank<<",0\n";continue;} // zero RHS: no M built
        out<<run+1<<','<<rank<<",1,"<<s.backend<<','<<s.seed<<','<<s.balance_tolerance<<','<<s.weight_scale<<','
            <<s.local_rows<<','<<s.block_rows.size()<<','<<s.offdiag_entries<<','<<s.cross_rank_entries<<','
            <<s.contiguous_cross_entries<<','<<s.graph_cross_entries<<','<<s.offdiag_abs_sum<<','<<s.cross_rank_abs_sum<<','
            <<s.contiguous_cross_abs_sum<<','<<s.graph_cross_abs_sum<<','<<s.local_normalized_sum<<','
            <<s.contiguous_normalized_cut<<','<<s.graph_normalized_cut<<','<<s.row_imbalance<<','<<s.work_imbalance<<','
            <<s.nnz_imbalance<<','<<(s.row_imbalance<=s.balance_tolerance+1e-6 && s.work_imbalance<=s.balance_tolerance+1e-6?1:0)<<'\n';
        for(std::size_t b=0;b<s.block_rows.size();++b)
            blocks<<run+1<<','<<rank<<','<<b<<','<<s.block_rows[b]<<','<<s.block_nnz[b]<<'\n';
    }
    out.flush();blocks.flush();
    if(!out || !blocks)throw std::runtime_error("Failed writing graph partition diagnostics");
}
}
