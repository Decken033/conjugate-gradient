#include "mpi/graph_partition.hpp"
#include "hybrid/graph_sgs.hpp"
#include "hybrid/hybrid_pcg.hpp"
#include "hybrid/hybrid_ops.hpp"
#include "hybrid/hybrid_workspace.hpp"
#include "common/poisson.hpp"
#include "common/ops_profiler.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
template<class F>void must_throw(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}require(caught,"Expected explicit error");}
cg::CSRMatrix clustered() {
    // Even and odd vertices are two weakly connected clusters. Equal row
    // slicing cuts both clusters; graph partition can keep their interiors.
    constexpr std::size_t n=96;
    cg::CSRMatrix A;A.rows=A.cols=n;A.row_ptr.push_back(0);
    for(std::size_t i=0;i<n;++i) {
        double d=1.0;
        // Deliberately reversed columns, duplicates, explicit zeros.
        for(std::size_t cursor=n;cursor>0;) {
            const auto j=--cursor;if(i==j)continue;
            double v=0.0;
            if(i%2==j%2)v=-0.07;
            else if((i==0 && j==1)||(i==1 && j==0))v=-0.001;
            else if((i==2 && j==3)||(i==3 && j==2)) {
                A.col_idx.push_back(j);A.values.push_back(0.0);continue;
            }else continue;
            A.col_idx.push_back(j);A.values.push_back(v*0.5);
            A.col_idx.push_back(j);A.values.push_back(v*0.5);d+=std::abs(v);
        }
        A.col_idx.push_back(i);A.values.push_back(d);A.row_ptr.push_back(A.nnz());
    }
    A.validate();return A;
}
std::vector<double> multiply(const cg::CSRMatrix& A,const std::vector<double>& x) {
    std::vector<double> y(A.rows);
    for(std::size_t i=0;i<A.rows;++i)for(auto k=A.row_ptr[i];k<A.row_ptr[i+1];++k)y[i]+=A.values[k]*x[A.col_idx[k]];
    return y;
}
void root_tests() {
    const auto A=clustered();const auto layout=cg::make_graph_rank_ordering(A);
    const auto again=cg::make_graph_rank_ordering(A);
    require(layout.new_to_old==again.new_to_old && layout.offsets==again.offsets,"METIS layout not reproducible");
    const auto base=layout.baseline.recv_elements[0]+layout.baseline.recv_elements[1];
    const auto next=layout.graph.recv_elements[0]+layout.graph.recv_elements[1];
    require(next<base/4,"Graph volume did not reduce clustered Halo");
    require(layout.graph.row_imbalance<=1.05 && layout.graph.work_imbalance<=1.05,"Cluster balance failed");
    require(static_cast<std::size_t>(layout.objective)==next,"METIS volume disagrees with unique Halo count");
    std::vector<double> x(A.rows);for(std::size_t i=0;i<x.size();++i)x[i]=std::cos(0.23*i)+0.1*i;
    const auto B=cg::symmetric_permute(A,layout.new_to_old);
    const auto y=cg::permute_vector(multiply(A,x),layout.new_to_old);
    const auto z=multiply(B,cg::permute_vector(x,layout.new_to_old));
    require(y==z,"P A P^T / P b arithmetic mismatch");
    require(cg::restore_vector(cg::permute_vector(x,layout.new_to_old),layout.new_to_old)==x,"Vector permutation inverse failed");
    require(B.nnz()==A.nnz(),"Permutation dropped entries");
    for(std::size_t i=0;i<A.rows;++i) {
        const auto old=layout.new_to_old[i];
        require(B.row_ptr[i+1]-B.row_ptr[i]==A.row_ptr[old+1]-A.row_ptr[old],"CSR row nnz changed");
        for(auto k=B.row_ptr[i];k<B.row_ptr[i+1];++k)
            require(B.values[k]==A.values[A.row_ptr[old]+k-B.row_ptr[i]],"CSR numerical values/order changed");
    }
    auto bad=layout.new_to_old;bad[0]=bad[1];
    must_throw([&]{cg::symmetric_permute(A,bad);});
    must_throw([&]{cg::permute_vector(x,bad);});must_throw([&]{cg::restore_vector(x,bad);});
    auto nan=A;nan.values[0]=std::numeric_limits<double>::quiet_NaN();
    must_throw([&]{cg::make_graph_rank_ordering(nan);});
    cg::CSRMatrix diagonal;diagonal.rows=diagonal.cols=9;diagonal.row_ptr.push_back(0);
    for(std::size_t i=0;i<9;++i){diagonal.col_idx.push_back(i);diagonal.values.push_back(2);diagonal.row_ptr.push_back(i+1);}
    const auto d=cg::make_graph_rank_ordering(diagonal);
    require(d.backend=="metis-degenerate-no-search" && d.graph.recv_elements[0]+d.graph.recv_elements[1]==0,"Edgeless graph failed");
    // Asymmetric explicit-zero structural pattern: union graph is legal;
    // measured directed Halo counts still match the original CSR.
    diagonal.col_idx.insert(diagonal.col_idx.begin(),8);diagonal.values.insert(diagonal.values.begin(),0.0);
    for(std::size_t i=1;i<diagonal.row_ptr.size();++i)++diagonal.row_ptr[i];
    const auto asymmetric=cg::make_graph_rank_ordering(diagonal);
    require(asymmetric.new_to_old.size()==9,"Asymmetric structural union failed");
}
void distributed_case(int rank,int type) {
    cg::CSRMatrix original,reordered;cg::GraphRankOrdering layout;
    std::vector<double> exact,rhs;
    if(rank==0) {
        original=type==0?cg::make_poisson_2d(17):(type==1?cg::make_poisson_3d(7):clustered());
        exact.resize(original.rows);for(std::size_t i=0;i<exact.size();++i)exact[i]=0.6+std::sin(0.19*i);
        rhs=multiply(original,exact);
        layout=cg::make_graph_rank_ordering(original);
        reordered=cg::symmetric_permute(original,layout.new_to_old);
        rhs=cg::permute_vector(rhs,layout.new_to_old);
    }
    const auto A=cg::partition_matrix_with_offsets(reordered,layout.offsets);
    cg::validate_partition(A);
    const auto b=cg::scatter_vector(rhs,A);
    // Validate actual Halo buffers against root-side unique-column statistics.
    const auto workspace=cg::make_hybrid_workspace(A);
    unsigned long long sizes[2]={static_cast<unsigned long long>(workspace.send_buffer.size()),static_cast<unsigned long long>(workspace.halo_values.size())};
    unsigned long long all[4]={};MPI_Gather(sizes,2,MPI_UNSIGNED_LONG_LONG,all,2,MPI_UNSIGNED_LONG_LONG,0,MPI_COMM_WORLD);
    if(rank==0)for(int r=0;r<2;++r)require(all[2*r]==layout.graph.send_elements[r] && all[2*r+1]==layout.graph.recv_elements[r],"Graph vs actual Halo mismatch");
    cg::CGOptions options;options.relative_tolerance=1e-10;options.max_iterations=2000;
    cg::OpenMPOptions omp;omp.num_threads=4;
    cg::HybridPCGOptions pcg;pcg.use_block_sgs=false;
    for(int mode=0;mode<3;++mode) {
        pcg.use_block_sgs=mode!=0;
        pcg.block_partition=mode==2?cg::BlockPartition::Graph:cg::BlockPartition::Contiguous;
        cg::OpsProfile profile;cg::HybridCGResult result;
        {cg::ProfileSession session(profile);result=cg::solve_hybrid_pcg(A,b,options,omp,pcg);}
        require(result.converged && result.relative_residual<=1e-10,"Graph-layout CG/PCG convergence failed");
        const auto gathered=cg::gather_vector(result.x_local,A);
        if(rank==0) {
            const auto x=cg::restore_vector(gathered,layout.new_to_old);
            double error=0.0,norm=0.0;
            for(std::size_t i=0;i<x.size();++i){error+=(x[i]-exact[i])*(x[i]-exact[i]);norm+=exact[i]*exact[i];}
            require(std::sqrt(error/norm)<1e-7,"Original-numbering forward error failed");
            const auto Ax=multiply(original,x);const auto old_b=multiply(original,exact);double rr=0,bb=0;
            for(std::size_t i=0;i<x.size();++i){rr+=(Ax[i]-old_b[i])*(Ax[i]-old_b[i]);bb+=old_b[i]*old_b[i];}
            require(std::sqrt(rr/bb)<1.01e-10,"Original-numbering true residual failed");
            std::cout<<"Graph MPI layout type="<<type<<" mode="<<mode<<" k="<<result.iterations<<" residual="<<std::sqrt(rr/bb)<<'\n';
        }
        const auto calls=[&](cg::ProfileSection section){return profile.calls[static_cast<std::size_t>(section)];};
        require(calls(cg::ProfileSection::SpmvDotCompute)==result.iterations && calls(cg::ProfileSection::SolutionResidualRR)==result.iterations,"Original fused kernels lost");
        if(mode==0)require(calls(cg::ProfileSection::PreconditionerSetup)==0 && calls(cg::ProfileSection::PreconditionerApply)==0,"CG graph unexpectedly uses preconditioner");
    }
    std::vector<double> zero(A.local_rows(),0.0);pcg.use_block_sgs=false;
    require(cg::solve_hybrid_pcg(A,zero,options,omp,pcg).converged,"CG graph zero RHS failed");
    options.max_iterations=1;
    require(cg::solve_hybrid_pcg(A,b,options,omp,pcg).iterations==1,"CG graph maxiter failed");
    // Invalid root boundaries must fail on ALL ranks before any point-to-point send.
    must_throw([&]{cg::partition_matrix_with_offsets(reordered,{0,0,reordered.rows});});
}
}
int main(int argc,char** argv) {
    int provided=0;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    int rank=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    try {
        require(provided>=MPI_THREAD_FUNNELED,"MPI FUNNELED unavailable");
        if(!cg::bundled_metis_available()) {
            must_throw([&]{cg::make_graph_rank_ordering(cg::CSRMatrix{});});
            if(rank==0)std::cout<<"Explicit matrix graph-disabled test passed\n";
        } else {
            if(rank==0)root_tests();
            MPI_Barrier(MPI_COMM_WORLD);
            for(int type=0;type<3;++type)distributed_case(rank,type);
            if(rank==0)std::cout<<"All matrix graph CG/PCG/permutation/Halo tests passed\n";
        }
    }catch(const std::exception& e){std::cerr<<"Rank "<<rank<<" matrix graph test: "<<e.what()<<'\n';MPI_Abort(MPI_COMM_WORLD,1);return 1;}
    MPI_Finalize();return 0;
}
