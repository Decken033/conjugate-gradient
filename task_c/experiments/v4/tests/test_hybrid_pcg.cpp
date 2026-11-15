#include "hybrid/block_sgs.hpp"
#include "hybrid/hybrid_pcg.hpp"
#include "common/poisson.hpp"
#include "common/ops_profiler.hpp"
#include "common/rhs_market.hpp"
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok,const char* message) {if (!ok) throw std::runtime_error(message);}
template<class F> void throws(F f,const char* message) {
    bool caught=false;try {f();} catch(const std::exception&) {caught=true;}
    require(caught,message);
}
std::vector<double> dense_solve(std::vector<double> a,std::vector<double> b) {
    const auto n=b.size();
    for (std::size_t k=0;k<n;++k) {
        std::size_t pivot=k;
        for(auto i=k+1;i<n;++i) if(std::abs(a[i*n+k])>std::abs(a[pivot*n+k])) pivot=i;
        require(std::abs(a[pivot*n+k])>1e-15,"Singular dense reference");
        for(std::size_t j=k;j<n;++j) std::swap(a[k*n+j],a[pivot*n+j]);
        std::swap(b[k],b[pivot]);
        for(auto i=k+1;i<n;++i) {
            const double factor=a[i*n+k]/a[k*n+k];
            for(auto j=k;j<n;++j) a[i*n+j]-=factor*a[k*n+j];
            b[i]-=factor*b[k];
        }
    }
    for(std::size_t cursor=n;cursor>0;) {
        const auto i=--cursor;
        for(auto j=i+1;j<n;++j) b[i]-=a[i*n+j]*b[j];
        b[i]/=a[i*n+i];
    }
    return b;
}
cg::CSRMatrix irregular(std::size_t n) {
    cg::CSRMatrix a;a.rows=n;a.cols=n;a.row_ptr.push_back(0);
    for(std::size_t i=0;i<n;++i) {
        // Deliberately unsorted entries and duplicate diagonals/offdiagonals.
        for(std::size_t cursor=n;cursor>0;) {
            const auto j=--cursor;
            if(i!=j && (i>j?i-j:j-i)>3) continue;
            const double v=i==j?6.0+0.1*i:-0.2;
            a.col_idx.push_back(j);a.values.push_back(v*0.25);
            a.col_idx.push_back(j);a.values.push_back(v*0.75);
        }
        a.row_ptr.push_back(a.nnz());
    }
    return a;
}
void local_preconditioner_tests() {
    for (std::size_t n:{std::size_t(0),std::size_t(1),std::size_t(13)}) {
        cg::MPIPartitionedMatrix a;
        a.local_matrix=irregular(n);a.global_rows=n;a.global_cols=n;a.row_end=n;
        cg::BlockSGS M(a,4);
        std::vector<double> dense(n*n,0.0),prec(n*n,0.0),r(n),s(n),z(n),w(n);
        for(std::size_t i=0;i<n;++i) {
            r[i]=std::sin(0.7*(i+1));s[i]=std::cos(0.2*(i+2));
            for(auto k=a.local_matrix.row_ptr[i];k<a.local_matrix.row_ptr[i+1];++k)
                dense[i*n+a.local_matrix.col_idx[k]]+=a.local_matrix.values[k];
        }
        for(std::size_t b=0;b<4;++b) {
            const auto begin=(n/4)*b+std::min(n%4,b);
            const auto end=(n/4)*(b+1)+std::min(n%4,b+1);
            // Independent dense M = (D+L) D^-1 (D+L)^T.
            for(auto i=begin;i<end;++i) for(auto j=begin;j<end;++j)
                for(auto k=begin;k<=std::min(i,j);++k)
                    prec[i*n+j]+=dense[i*n+k]*dense[j*n+k]/dense[k*n+k];
        }
        const auto reference=dense_solve(prec,r);
        const auto xptr=z.data();
        for(int threads:{1,4}) {
            std::fill(z.begin(),z.end(),std::numeric_limits<double>::quiet_NaN());
            const double rz=M.apply(r,z,threads);
            double dot=0.0;
            for(std::size_t i=0;i<n;++i) {
                require(std::abs(z[i]-reference[i])<2e-13,"Block SGS vs independent dense solve");
                dot+=r[i]*z[i];
            }
            require(std::abs(dot-rz)<2e-13,"Fused r^T z mismatch");
            require(n==0 || rz>0.0,"Preconditioner not positive");
            require(z.data()==xptr,"Output buffer reallocated");
            M.apply(s,w,threads);
            double rw=0.0,sz=0.0;
            for(std::size_t i=0;i<n;++i) {rw+=r[i]*w[i];sz+=s[i]*z[i];}
            require(std::abs(rw-sz)<2e-13,"Preconditioner not symmetric");
            M.apply(r,z,threads);
            for(std::size_t i=0;i<n;++i) require(std::abs(z[i]-reference[i])<2e-13,"Preconditioner uses stale state");
        }
        throws([&]{M.apply(r,r,4);},"Aliased preconditioner buffers accepted");
    }
    cg::MPIPartitionedMatrix a;a.local_matrix=irregular(8);a.global_rows=8;a.global_cols=8;a.row_end=8;
    throws([&]{cg::BlockSGS m(a,0);},"Zero blocks accepted");
    auto bad=a;
    for(auto k=bad.local_matrix.row_ptr[0];k<bad.local_matrix.row_ptr[1];++k)
        if(bad.local_matrix.col_idx[k]==0) bad.local_matrix.values[k]=0.0;
    throws([&]{cg::BlockSGS m(bad);},"Nonpositive diagonal accepted");
    bad=a;bad.local_matrix.values[0]=std::numeric_limits<double>::infinity();
    throws([&]{cg::BlockSGS m(bad);},"Nonfinite entry accepted");
    bad=a;
    for(auto k=bad.local_matrix.row_ptr[0];k<bad.local_matrix.row_ptr[1];++k)
        if(bad.local_matrix.col_idx[k]==1) bad.local_matrix.values[k]*=2;
    throws([&]{cg::BlockSGS m(bad);},"Nonsymmetric block accepted");
    // A mathematically symmetric CSR may contain unmatched explicit zeros.
    bad=a;
    bad.local_matrix.col_idx.clear();bad.local_matrix.values.clear();bad.local_matrix.row_ptr={0};
    for(std::size_t i=0;i<8;++i) {
        bad.local_matrix.col_idx.push_back(i);bad.local_matrix.values.push_back(2.0);
        bad.local_matrix.row_ptr.push_back(bad.local_matrix.values.size());
    }
    bad.local_matrix.col_idx.insert(bad.local_matrix.col_idx.begin(),1);
    bad.local_matrix.values.insert(bad.local_matrix.values.begin(),0.0);
    for(std::size_t i=1;i<bad.local_matrix.row_ptr.size();++i) ++bad.local_matrix.row_ptr[i];
    cg::BlockSGS zeros_ok(bad);
}
void rhs_tests(int rank) {
    const std::string path="v4_rhs_test_rank"+std::to_string(rank)+".mtx";
    {std::ofstream f(path);f<<"%%MatrixMarket matrix array real general\n% test\n3 1\n1\n0\n-2\n";}
    require(cg::load_rhs_market(path,3)==std::vector<double>({1,0,-2}),"RHS load mismatch");
    throws([&]{cg::load_rhs_market(path,4);},"RHS dimensions accepted");
    {std::ofstream f(path);f<<"%%MatrixMarket matrix array real general\n3 1\n1 2 3 4\n";}
    throws([&]{cg::load_rhs_market(path,3);},"Extra RHS values accepted");
    {std::ofstream f(path);f<<"%%MatrixMarket matrix array real general\n3 1\n1 nan 2\n";}
    throws([&]{cg::load_rhs_market(path,3);},"Nonfinite RHS accepted");
    require(std::remove(path.c_str())==0,"Cannot remove temporary RHS fixture");
}
void solve_case(cg::CSRMatrix global,int rank,bool empty_rank=false) {
    cg::MPIPartitionedMatrix a;
    if (empty_rank) {
        // The unchanged V3.2 partitioner rejects P>N. Hand-build a valid
        // empty-rank layout to test the solver/workspace without changing it.
        a.global_rows=1;a.global_cols=1;a.partition_offsets={0,1,1};
        a.row_start=rank==0?0:1;a.row_end=1;
        a.local_matrix.rows=rank==0?1:0;a.local_matrix.cols=1;
        if(rank==0) {a.local_matrix.row_ptr={0,1};a.local_matrix.col_idx={0};a.local_matrix.values={4};}
        else a.local_matrix.row_ptr={0};
    } else a=cg::partition_matrix(global,MPI_COMM_WORLD);
    cg::OpenMPOptions omp;omp.num_threads=4;
    cg::CGOptions options;options.relative_tolerance=1e-9;
    cg::HybridPCGOptions pcg;
    std::vector<double> exact(a.local_rows());
    for(std::size_t i=0;i<exact.size();++i)
        exact[i]=0.4+std::sin(0.13*(a.row_start+i+1));
    const auto b=cg::hybrid_csr_matvec(a,exact,omp,MPI_COMM_WORLD);
    const auto reference=cg::solve_hybrid_cg(a,b,options,omp,MPI_COMM_WORLD);
    pcg.use_block_sgs=false;
    const auto none=cg::solve_hybrid_pcg(a,b,options,omp,pcg,MPI_COMM_WORLD);
    require(none.converged && none.iterations==reference.iterations,"None mode differs from original CG");
    pcg.use_block_sgs=true;
    for(auto schedule:{cg::OpenMPSchedule::Static,cg::OpenMPSchedule::Dynamic,cg::OpenMPSchedule::Guided}) {
        for(int chunk:{0,2}) {
            omp.schedule=schedule;omp.chunk_size=chunk;
            cg::OpsProfile profile;
            cg::HybridCGResult result;
            {cg::ProfileSession session(profile);result=cg::solve_hybrid_pcg(a,b,options,omp,pcg,MPI_COMM_WORLD);}
            require(result.converged && result.relative_residual<=options.relative_tolerance,"PCG did not converge");
            double err=0.0,norm=0.0;
            for(std::size_t i=0;i<exact.size();++i) {const double d=result.x_local[i]-exact[i];err+=d*d;norm+=exact[i]*exact[i];}
            double local[2]={err,norm},sums[2]={};MPI_Allreduce(local,sums,2,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
            require(std::sqrt(sums[0]/sums[1])<1e-7,"PCG solution error");
            const auto count=[&](cg::ProfileSection op){return profile.calls[static_cast<std::size_t>(op)];};
            const auto k=result.iterations;
            require(count(cg::ProfileSection::PreconditionerSetup)==1,"PC setup not once per solve");
            require(count(cg::ProfileSection::PreconditionerApply)==k+1,"Unexpected PC apply/restart count");
            require(count(cg::ProfileSection::SolutionResidualRR)==k && count(cg::ProfileSection::SpmvDotCompute)==k,"Fusion call count");
            require(count(cg::ProfileSection::Allreduce)==2*k+3,"Numerical reductions: expected two per iteration plus initialization/verification");
            if(rank==0 && schedule==cg::OpenMPSchedule::Static && chunk==0)
                std::cout<<"CG="<<reference.iterations<<" PCG="<<k<<" residual="<<result.relative_residual<<'\n';
        }
    }
    std::vector<double> zero(a.local_rows(),0.0);
    require(cg::solve_hybrid_pcg(a,zero,options,omp,pcg,MPI_COMM_WORLD).converged,"Zero RHS failed");
    options.max_iterations=0;
    auto stopped=cg::solve_hybrid_pcg(a,b,options,omp,pcg,MPI_COMM_WORLD);
    require(!stopped.converged && stopped.iterations==0 && std::abs(stopped.relative_residual-1)<1e-12,"Zero iteration limit failed");
    options.max_iterations=1;
    stopped=cg::solve_hybrid_pcg(a,b,options,omp,pcg,MPI_COMM_WORLD);
    require(stopped.iterations==1 && std::isfinite(stopped.relative_residual),"One iteration limit failed");
}
void collective_failure_tests(int rank) {
    cg::CSRMatrix global;if(rank==0) global=cg::make_poisson_2d(4);
    auto a=cg::partition_matrix(global,MPI_COMM_WORLD);
    cg::OpenMPOptions omp;omp.num_threads=4;
    std::vector<double> b(a.local_rows(),1.0);
    if(rank==0) for(auto k=a.local_matrix.row_ptr[0];k<a.local_matrix.row_ptr[1];++k)
        if(a.local_matrix.col_idx[k]==a.row_start) a.local_matrix.values[k]=-1.0;
    throws([&]{cg::solve_hybrid_pcg(a,b,{},omp);},"One-rank PC setup failure not propagated");
    if(rank==0) {global.rows=2;global.cols=2;global.row_ptr={0,2,4};global.col_idx={0,1,0,1};global.values={1,2,2,1};}
    a=cg::partition_matrix(global,MPI_COMM_WORLD);
    b.assign(a.local_rows(),rank==0?1.0:-1.0);
    throws([&]{cg::solve_hybrid_pcg(a,b,{},omp);},"Indefinite p^T A p not rejected");
}
} // namespace

int main(int argc,char** argv) {
    int provided=0;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    int rank=0,size=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
    try {
        require(provided>=MPI_THREAD_FUNNELED && size==2,"PCG tests require FUNNELED and two ranks");
        local_preconditioner_tests();rhs_tests(rank);
        for(int kind=0;kind<4;++kind) {
            cg::CSRMatrix global;
            if(rank==0) {
                if(kind==0) global=cg::make_poisson_2d(16);
                else if(kind==1) global=cg::make_poisson_3d(7);
                else if(kind==2) global=irregular(31);
                else global=cg::make_poisson_2d(1); // empty rank / empty blocks
            }
            solve_case(global,rank,kind==3);
        }
        collective_failure_tests(rank);
        if(rank==0) std::cout<<"All V4 PCG/SGS/reference/edge/profile tests passed!\n";
    } catch(const std::exception& e) {
        std::cerr<<"Rank "<<rank<<" V4 test failure: "<<e.what()<<'\n';
        MPI_Abort(MPI_COMM_WORLD,1);return 1;
    }
    MPI_Finalize();return 0;
}
