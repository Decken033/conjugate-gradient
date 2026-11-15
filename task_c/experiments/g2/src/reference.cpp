#include "gpu_cg/backend.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gpu_cg {
void validate_input(const cg::CSRMatrix& A,const std::vector<double>& b,const Options& o) {
    A.validate();
    if(A.rows==0||b.size()!=A.rows||o.threads<=0||o.chunk<0||!std::isfinite(o.tolerance)||o.tolerance<=0.0)
        throw std::invalid_argument("Invalid dimensions/options");
    if(o.schedule!="static"&&o.schedule!="dynamic"&&o.schedule!="guided")throw std::invalid_argument("Invalid schedule");
    for(double v:A.values)if(!std::isfinite(v))throw std::invalid_argument("Nonfinite matrix entry");
    for(double v:b)if(!std::isfinite(v))throw std::invalid_argument("Nonfinite RHS entry");
}
std::vector<double> reference_matvec(const cg::CSRMatrix& A,const std::vector<double>& x,int threads) {
    A.validate();if(x.size()!=A.cols||threads<=0)throw std::invalid_argument("Reference matvec dimensions");
    std::vector<double> out(A.rows);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(std::size_t i=0;i<A.rows;++i){double s=0.0;for(auto k=A.row_ptr[i];k<A.row_ptr[i+1];++k)s+=A.values[k]*x[A.col_idx[k]];out[i]=s;}
    return out;
}
double reference_residual(const cg::CSRMatrix& A,const std::vector<double>& b,const std::vector<double>& x,int threads) {
    if(b.size()!=A.rows)throw std::invalid_argument("Reference residual dimensions");
    const auto Ax=reference_matvec(A,x,threads);long double rr=0,bb=0;
    // Serial long-double accumulation provides an independent verification
    // path; Linux and MSVC may have different long-double precision.
    for(std::size_t i=0;i<b.size();++i){const auto r=static_cast<long double>(b[i])-Ax[i];rr+=r*r;bb+=static_cast<long double>(b[i])*b[i];}
    if(!std::isfinite(rr)||!std::isfinite(bb))return std::numeric_limits<double>::infinity();
    return bb>0?static_cast<double>(std::sqrt(rr/bb)):static_cast<double>(std::sqrt(rr));
}
double relative_error(const std::vector<double>& x,const std::vector<double>& exact,int threads) {
    (void)threads;if(x.size()!=exact.size())throw std::invalid_argument("Reference error dimensions");
    long double dd=0,ss=0;for(std::size_t i=0;i<x.size();++i){auto d=static_cast<long double>(x[i])-exact[i];dd+=d*d;ss+=static_cast<long double>(exact[i])*exact[i];}
    return ss>0?static_cast<double>(std::sqrt(dd/ss)):static_cast<double>(std::sqrt(dd));
}
} // namespace gpu_cg
