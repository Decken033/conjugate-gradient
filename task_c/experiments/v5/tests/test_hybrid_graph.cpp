#include "hybrid/graph_sgs.hpp"
#include "hybrid/hybrid_pcg.hpp"
#include "common/poisson.hpp"
#include "common/ops_profiler.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {
void require(bool condition,const char* message) {if(!condition)throw std::runtime_error(message);}
template<class F> void must_throw(F f,const char* message) {
    bool caught=false;try{f();}catch(const std::exception&){caught=true;}require(caught,message);
}
cg::CSRMatrix matrix(std::size_t n,bool clusters=false) {
    std::vector<double> dense(n*n,0.0);
    for(std::size_t i=0;i<n;++i) for(std::size_t j=0;j<i;++j) {
        double v=0.0;
        if(clusters) {if(i%4==j%4)v=-1.0;else if(i-j==1)v=-0.001;}
        else if(i-j<=3)v=(i+j)%3==0?0.2:-0.2;
        dense[i*n+j]=dense[j*n+i]=v;
    }
    for(std::size_t i=0;i<n;++i) {
        double d=2.0;for(std::size_t j=0;j<n;++j)d+=std::abs(dense[i*n+j]);dense[i*n+i]=d;
    }
    cg::CSRMatrix a;a.rows=n;a.cols=n;a.row_ptr={0};
    for(std::size_t i=0;i<n;++i) {
        for(std::size_t cursor=n;cursor>0;) {
            const auto j=--cursor;const double v=dense[i*n+j];if(v==0.0)continue;
            a.col_idx.push_back(j);a.values.push_back(v*0.25);
            a.col_idx.push_back(j);a.values.push_back(v*0.75);
        }
        // Unmatched explicit zero must not make the graph asymmetric.
        if(n>1 && i==0){a.col_idx.push_back(n-1);a.values.push_back(0.0);}
        a.row_ptr.push_back(a.nnz());
    }
    return a;
}
std::vector<double> solve_dense(std::vector<double> a,std::vector<double> b) {
    const auto n=b.size();
    for(std::size_t k=0;k<n;++k) {
        std::size_t pivot=k;for(auto i=k+1;i<n;++i)if(std::abs(a[i*n+k])>std::abs(a[pivot*n+k]))pivot=i;
        require(std::abs(a[pivot*n+k])>1e-14,"Singular dense M reference");
        for(auto j=k;j<n;++j)std::swap(a[k*n+j],a[pivot*n+j]);std::swap(b[k],b[pivot]);
        for(auto i=k+1;i<n;++i) {
            const double f=a[i*n+k]/a[k*n+k];for(auto j=k;j<n;++j)a[i*n+j]-=f*a[k*n+j];b[i]-=f*b[k];
        }
    }
    for(auto cursor=n;cursor>0;) {
        const auto i=--cursor;for(auto j=i+1;j<n;++j)b[i]-=a[i*n+j]*b[j];b[i]/=a[i*n+i];
    }
    return b;
}
void local_reference_tests() {
    for(auto n:{std::size_t(0),std::size_t(1),std::size_t(13),std::size_t(64)}) {
        cg::MPIPartitionedMatrix a;a.global_rows=n;a.global_cols=n;a.row_end=n;a.local_matrix=matrix(n,n==64);
        cg::GraphBlockSGS M(a),again(a);
        require(M.permutation()==again.permutation(),"Fixed-seed partition not reproducible");
        auto sorted=M.permutation();std::sort(sorted.begin(),sorted.end());
        for(std::size_t i=0;i<n;++i)require(sorted[i]==i,"Permutation missing/duplicating a row");
        require(M.offsets().size()==5 && M.offsets().back()==n,"Invalid graph block offsets");
        std::vector<double> dense(n*n,0),prec(n*n,0),r(n),s(n),z(n),w(n);
        for(std::size_t i=0;i<n;++i) {
            r[i]=std::sin(0.7*(i+1));s[i]=std::cos(0.3*(i+1));
            for(auto k=a.local_matrix.row_ptr[i];k<a.local_matrix.row_ptr[i+1];++k)dense[i*n+a.local_matrix.col_idx[k]]+=a.local_matrix.values[k];
        }
        // Independent dense construction of the preconditioner in ORIGINAL
        // order; general pivoted elimination, not the production triangular code.
        const auto& p=M.permutation();const auto& offsets=M.offsets();
        for(int b=0;b<4;++b)for(auto i=offsets[b];i<offsets[b+1];++i)
            for(auto j=offsets[b];j<offsets[b+1];++j)
                for(auto k=offsets[b];k<=std::min(i,j);++k)
                    prec[p[i]*n+p[j]]+=dense[p[i]*n+p[k]]*dense[p[j]*n+p[k]]/dense[p[k]*n+p[k]];
        const auto ref=solve_dense(prec,r);const auto ptr=z.data();
        for(int threads:{1,4}) {
            std::fill(z.begin(),z.end(),std::numeric_limits<double>::quiet_NaN());
            const auto rz=M.apply(r,z,threads);double dot=0;
            for(std::size_t i=0;i<n;++i){require(std::abs(z[i]-ref[i])<3e-12,"Graph SGS vs dense reference mismatch");dot+=r[i]*z[i];}
            require(std::abs(dot-rz)<3e-12 && (n==0 || rz>0),"Graph SGS fused rz/positivity failed");
            require(z.data()==ptr,"Graph apply reallocated z");
            M.apply(s,w,threads);double rw=0,sz=0;
            for(std::size_t i=0;i<n;++i){rw+=r[i]*w[i];sz+=s[i]*z[i];}
            require(std::abs(rw-sz)<3e-12,"Graph SGS inverse not symmetric");
            M.apply(r,z,threads);
            for(std::size_t i=0;i<n;++i)require(std::abs(z[i]-ref[i])<3e-12,"Graph apply depends on stale buffer");
        }
        if(n==64) {
            const auto& d=M.diagnostics();
            require(d.graph_normalized_cut<0.1*d.contiguous_normalized_cut,"Weighted graph failed to retain clustered couplings");
            require(d.row_imbalance<=1.05+1e-6 && d.work_imbalance<=1.05+1e-6,"Clustered test balance failed");
        }
    }
}
void solve_tests(int rank) {
    for(int type=0;type<3;++type) {
        cg::CSRMatrix global;
        if(rank==0)global=type==0?cg::make_poisson_2d(16):(type==1?cg::make_poisson_3d(7):matrix(64,true));
        const auto A=cg::partition_matrix(global,MPI_COMM_WORLD);
        cg::OpenMPOptions omp;omp.num_threads=4;
        cg::HybridPCGOptions pcg;pcg.block_partition=cg::BlockPartition::Graph;
        cg::CGOptions options;options.relative_tolerance=1e-9;
        std::vector<double> exact(A.local_rows());
        for(std::size_t i=0;i<exact.size();++i)exact[i]=0.4+std::sin(0.13*(A.row_start+i+1));
        const auto b=cg::hybrid_csr_matvec(A,exact,omp,MPI_COMM_WORLD);
        for(auto schedule:{cg::OpenMPSchedule::Static,cg::OpenMPSchedule::Dynamic,cg::OpenMPSchedule::Guided}) {
            omp.schedule=schedule;
            cg::OpsProfile profile;cg::HybridCGResult result;
            {cg::ProfileSession session(profile);result=cg::solve_hybrid_pcg(A,b,options,omp,pcg,MPI_COMM_WORLD);}
            require(result.converged && result.relative_residual<=1e-9,"Graph PCG convergence failed");
            double e=0,n=0;
            for(std::size_t i=0;i<exact.size();++i){const auto d=result.x_local[i]-exact[i];e+=d*d;n+=exact[i]*exact[i];}
            double input[2]={e,n},sum[2]={};MPI_Allreduce(input,sum,2,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
            require(std::sqrt(sum[0]/sum[1])<1e-7,"Graph PCG forward error failed");
            const auto calls=[&](cg::ProfileSection op){return profile.calls[static_cast<std::size_t>(op)];};
            const auto k=result.iterations;
            require(calls(cg::ProfileSection::GraphBuild)==1 && calls(cg::ProfileSection::GraphPartition)==1 && calls(cg::ProfileSection::PreconditionerSetup)==1,"Graph setup not once per solve");
            require(calls(cg::ProfileSection::PreconditionerApply)==k+1 && calls(cg::ProfileSection::Allreduce)==2*k+3,"Graph numerical reduction/fusion counts changed");
            require(calls(cg::ProfileSection::SolutionResidualRR)==k && calls(cg::ProfileSection::SpmvDotCompute)==k,"Graph original fusion lost");
            if(rank==0 && schedule==cg::OpenMPSchedule::Static)std::cout<<"Graph PCG type="<<type<<" k="<<k<<" residual="<<result.relative_residual<<'\n';
        }
        std::vector<double> zero(A.local_rows(),0);
        require(cg::solve_hybrid_pcg(A,zero,options,omp,pcg,MPI_COMM_WORLD).converged,"Graph zero RHS failed");
        options.max_iterations=0;
        auto limit=cg::solve_hybrid_pcg(A,b,options,omp,pcg,MPI_COMM_WORLD);
        require(!limit.converged && limit.iterations==0,"Graph maxiter=0 failed");
        options.max_iterations=1;
        require(cg::solve_hybrid_pcg(A,b,options,omp,pcg,MPI_COMM_WORLD).iterations==1,"Graph maxiter=1 failed");
        if(type==0) {
            auto bad=A;
            if(rank==0)for(auto k=bad.local_matrix.row_ptr[0];k<bad.local_matrix.row_ptr[1];++k)
                if(bad.local_matrix.col_idx[k]==bad.row_start)bad.local_matrix.values[k]=0;
            must_throw([&]{cg::solve_hybrid_pcg(bad,b,{},omp,pcg,MPI_COMM_WORLD);},"Graph setup failure not collective");
        }
    }
    // A valid empty-rank layout bypasses the unchanged partitioner's P>N
    // restriction. Graph setup/apply must still participate collectively.
    cg::MPIPartitionedMatrix one;
    one.global_rows=one.global_cols=1;one.partition_offsets={0,1,1};
    one.row_start=rank==0?0:1;one.row_end=1;
    one.local_matrix.rows=rank==0?1:0;one.local_matrix.cols=1;
    if(rank==0){one.local_matrix.row_ptr={0,1};one.local_matrix.col_idx={0};one.local_matrix.values={4};}
    else one.local_matrix.row_ptr={0};
    std::vector<double> rhs(one.local_rows(),4.0);
    cg::OpenMPOptions omp;omp.num_threads=4;
    cg::HybridPCGOptions pcg;pcg.block_partition=cg::BlockPartition::Graph;
    const auto result=cg::solve_hybrid_pcg(one,rhs,{},omp,pcg,MPI_COMM_WORLD);
    require(result.converged && result.iterations==1,"Graph empty-rank solve failed");
}
}
int main(int argc,char** argv) {
    int provided=0;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    int rank=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    try {
        require(provided>=MPI_THREAD_FUNNELED,"MPI FUNNELED unavailable");
        if(!cg::bundled_metis_available()) {
            cg::MPIPartitionedMatrix a;
            must_throw([&]{cg::GraphBlockSGS M(a);},"Disabled METIS silently accepted graph mode");
            if(rank==0)std::cout<<"Explicit graph-disabled error test passed\n";
        } else {
            local_reference_tests();solve_tests(rank);
            if(rank==0)std::cout<<"All graph SGS/METIS/reference/PCG tests passed\n";
        }
    }catch(const std::exception& e){std::cerr<<"Rank "<<rank<<" graph test: "<<e.what()<<'\n';MPI_Abort(MPI_COMM_WORLD,1);return 1;}
    MPI_Finalize();return 0;
}
