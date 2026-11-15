#include "hybrid/hybrid_pcg.hpp"
#include "hybrid/block_sgs.hpp"
#include "hybrid/graph_sgs.hpp"
#include "common/ops_profiler.hpp"
#include <omp.h>
#include <cmath>
#include <memory>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace cg {
namespace {
void check(int local_error,MPI_Comm comm,const char* message) {
    ProfileScope timer(ProfileSection::CollectiveCheck);
    int error=0;
    MPI_Allreduce(&local_error,&error,1,MPI_INT,MPI_MAX,comm);
    if (error) throw std::runtime_error(message);
}
double norm_squared_local(const std::vector<double>& r,int threads) {
    ProfileScope timer(ProfileSection::DotCompute);
    double rr=0.0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:rr)
    for (std::size_t i=0;i<r.size();++i) rr+=r[i]*r[i];
    return rr;
}
double update_local_rr(std::vector<double>& x,std::vector<double>& r,
                       const std::vector<double>& p,const std::vector<double>& q,
                       double alpha,int threads) {
    ProfileScope timer(ProfileSection::SolutionResidualRR);
    double local_rr=0.0;
    // Same fused arithmetic as V3.2, with the global reduction deferred until
    // preconditioning has produced local r^T z. No extra vector traversal.
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:local_rr)
    for (std::size_t i=0;i<x.size();++i) {
        x[i]+=alpha*p[i];
        const double ri=r[i]-alpha*q[i];
        r[i]=ri;
        local_rr+=ri*ri;
    }
    return local_rr;
}
struct PreparedSGS {
    std::unique_ptr<BlockSGS> contiguous;
    std::unique_ptr<GraphBlockSGS> graph;
    double apply(const std::vector<double>& r,std::vector<double>& z,int threads) {
        return graph ? graph->apply(r,z,threads) : contiguous->apply(r,z,threads);
    }
};
void precondition_and_reduce(PreparedSGS& M,const std::vector<double>& r,
                            std::vector<double>& z,double local_rr,int threads,
                            MPI_Comm comm,double& rr,double& rho) {
    double local_rz=0.0;
    {
        ProfileScope timer(ProfileSection::PreconditionerApply);
        local_rz=M.apply(r,z,threads);
    }
    double local[2]={local_rr,local_rz},global[2]={};
    {
        ProfileScope timer(ProfileSection::Allreduce);
        MPI_Allreduce(local,global,2,MPI_DOUBLE,MPI_SUM,comm);
    }
    rr=global[0]; rho=global[1];
}
} // namespace

HybridCGResult solve_hybrid_pcg(const MPIPartitionedMatrix& A,
    const std::vector<double>& b,const CGOptions& options,const OpenMPOptions& omp,
    const HybridPCGOptions& pcg,MPI_Comm comm) {
    // Options, including this mode, must be identical on all ranks.
    if (!pcg.use_block_sgs) return solve_hybrid_cg(A,b,options,omp,comm);
    int bad=(b.size()!=A.local_rows() || A.global_rows!=A.global_cols ||
        !std::isfinite(options.relative_tolerance) || options.relative_tolerance<=0.0 ||
        omp.num_threads<0 || omp.chunk_size<0 || pcg.blocks_per_rank<=0);
    switch (omp.schedule) {
        case OpenMPSchedule::Static: case OpenMPSchedule::Dynamic:
        case OpenMPSchedule::Guided: break;
        default: bad=1;
    }
    if (pcg.block_partition != BlockPartition::Contiguous && pcg.block_partition != BlockPartition::Graph) bad=1;
    if (pcg.block_partition == BlockPartition::Graph && !bundled_metis_available()) bad=1;
    check(bad,comm,"Hybrid PCG: invalid dimensions/options or graph mode built without METIS");
    bad=0;
    for (double v:b) if (!std::isfinite(v)) {bad=1;break;}
    check(bad,comm,"Hybrid PCG: nonfinite RHS value");
    const int threads=omp.num_threads==0?omp_get_max_threads():omp.num_threads;
    HybridWorkspace workspace;
    {
        ProfileScope timer(ProfileSection::WorkspaceInit);
        workspace=make_hybrid_workspace(A,comm);
    }
    HybridCGResult result;
    result.x_local.assign(A.local_rows(),0.0);
    std::vector<double> r=b;
    const double b_norm=hybrid_norm2(b,omp,comm);
    check(!std::isfinite(b_norm),comm,"Hybrid PCG: invalid RHS norm");
    if (b_norm==0.0) {result.converged=true;return result;}
    PreparedSGS M;
    bad=0;
    try {
        if (pcg.block_partition == BlockPartition::Graph) {
            // GraphBuild / GraphPartition / PreconditionerSetup are separate
            // non-overlapping scopes INSIDE construction and solver_total.
            M.graph=std::make_unique<GraphBlockSGS>(A,pcg.blocks_per_rank);
            result.partition=M.graph->diagnostics();
        } else {
            ProfileScope timer(ProfileSection::PreconditionerSetup);
            M.contiguous=std::make_unique<BlockSGS>(A,pcg.blocks_per_rank);
        }
    } catch (const std::exception& e) {
        int rank=0;MPI_Comm_rank(comm,&rank);
        std::cerr << "Rank " << rank << " preconditioner setup: " << e.what() << '\n';
        bad=1;
    }
    check(bad,comm,"Hybrid PCG: preconditioner setup failed collectively; no silent fallback");
    std::vector<double> z(A.local_rows()),p(A.local_rows());
    double rr=0.0,rho=0.0;
    precondition_and_reduce(M,r,z,norm_squared_local(r,threads),threads,comm,rr,rho);
    check(!std::isfinite(rr) || rr<=0.0 || !std::isfinite(rho) || rho<=0.0,
          comm,"Hybrid PCG: invalid initial r^T r or r^T z");
    // Capacity is allocated once; assignment reuses the existing buffer.
    p=z;
    result.relative_residual=1.0;
    for (std::size_t k=0;k<options.max_iterations;++k) {
        const double pAp=hybrid_csr_matvec_dot(A,p,workspace,omp,comm);
        const auto& q=workspace.spmv_output;
        check(!std::isfinite(pAp) || pAp<=0.0,comm,"Hybrid PCG breakdown: invalid p^T A p");
        const double alpha=rho/pAp;
        check(!std::isfinite(alpha),comm,"Hybrid PCG breakdown: invalid alpha");
        const double local_rr=update_local_rr(result.x_local,r,p,q,alpha,threads);
        double rr_new=0.0,rho_new=0.0;
        precondition_and_reduce(M,r,z,local_rr,threads,comm,rr_new,rho_new);
        result.iterations=k+1;
        check(!std::isfinite(rr_new) || rr_new<0.0 || !std::isfinite(rho_new) || rho_new<0.0,
              comm,"Hybrid PCG breakdown: invalid residual/preconditioned product");
        const double recursive_relative=std::sqrt(rr_new)/b_norm;
        check(!std::isfinite(recursive_relative),comm,"Hybrid PCG breakdown: invalid relative residual");
        if (recursive_relative<=options.relative_tolerance) {
            auto true_r=hybrid_true_residual(A,b,result.x_local,workspace,omp,comm);
            const double verified=hybrid_norm2(true_r,omp,comm)/b_norm;
            check(!std::isfinite(verified),comm,"Hybrid PCG breakdown: invalid true residual");
            result.relative_residual=verified;
            if (verified<=options.relative_tolerance) {result.converged=true;return result;}
            // Rebuild ALL PCG state on true-residual restart; M stays fixed.
            r=std::move(true_r);
            precondition_and_reduce(M,r,z,norm_squared_local(r,threads),threads,comm,rr,rho);
            check(!std::isfinite(rr) || rr<=0.0 || !std::isfinite(rho) || rho<=0.0,
                  comm,"Hybrid PCG breakdown: invalid restarted state");
            p=z;
            continue;
        }
        const double beta=rho_new/rho;
        check(!(rho_new>0.0) || !std::isfinite(beta),comm,"Hybrid PCG breakdown: invalid rho or beta");
        // V3.2 direction kernel reused: p <- z + beta*p.
        hybrid_update_direction(p,z,beta,omp);
        rho=rho_new;
    }
    const auto final_r=hybrid_true_residual(A,b,result.x_local,workspace,omp,comm);
    result.relative_residual=hybrid_norm2(final_r,omp,comm)/b_norm;
    check(!std::isfinite(result.relative_residual),comm,"Hybrid PCG breakdown: invalid final true residual");
    result.converged=result.relative_residual<=options.relative_tolerance;
    return result;
}
} // namespace cg
