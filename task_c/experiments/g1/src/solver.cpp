#include "gpu_cg/backend.hpp"
#include <cmath>
#include <stdexcept>

namespace gpu_cg {
namespace {
void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
}
Result solve(Backend& b,const Options& options) {
    if(!std::isfinite(options.tolerance)||options.tolerance<=0.0)throw std::invalid_argument("Invalid tolerance");
    b.reset();Result result;
    const double bb=b.b_squared();check(std::isfinite(bb)&&bb>=0.0,"Invalid RHS norm");
    if(bb==0.0){result.converged=true;result.recursive_residual=result.true_residual=0.0;return result;}
    double rr=b.initial_rr();check(std::isfinite(rr)&&rr>0.0,"Invalid initial residual");
    for(std::size_t k=0;k<options.max_iterations;++k) {
        const double pAp=b.spmv_dot();check(std::isfinite(pAp)&&pAp>0.0,"CG breakdown: nonpositive/nonfinite p^T A p (SPD input required)");
        const double alpha=rr/pAp;check(std::isfinite(alpha),"CG breakdown: invalid alpha");
        const double next=b.update_xr_rr(alpha);check(std::isfinite(next)&&next>=0.0,"CG breakdown: invalid residual norm");
        result.iterations=k+1;result.recursive_residual=std::sqrt(next/bb);
        if(result.recursive_residual<=options.tolerance) {
            const double actual=b.true_rr();check(std::isfinite(actual)&&actual>=0.0,"Invalid true residual");
            result.true_residual=std::sqrt(actual/bb);
            if(result.true_residual<=options.tolerance){result.converged=true;return result;}
            // Same true-residual replacement idea as V3.2. No reallocation.
            b.restart_direction();rr=actual;++result.restarts;continue;
        }
        const double beta=next/rr;check(std::isfinite(beta),"CG breakdown: invalid beta");
        b.direction(beta);rr=next;
    }
    const double actual=b.true_rr();check(std::isfinite(actual)&&actual>=0.0,"Invalid final true residual");
    result.true_residual=std::sqrt(actual/bb);result.converged=result.true_residual<=options.tolerance;
    return result;
}
} // namespace gpu_cg
