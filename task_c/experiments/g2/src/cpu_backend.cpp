#include "gpu_cg/backend.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <omp.h>

namespace gpu_cg {
namespace {
class CPU final:public Backend {
    const cg::CSRMatrix& A_;const std::vector<double>& b_;Options o_;
    std::vector<std::uint32_t> columns_;
    std::vector<double> x_,r_,p_,q_;
    double dot(const std::vector<double>& v,Phase phase) {
        Scope timer(profile,phase);double sum=0;
        #pragma omp parallel for schedule(static) num_threads(o_.threads) reduction(+:sum)
        for(std::size_t i=0;i<v.size();++i)sum+=v[i]*v[i];return sum;
    }
    double spmv(const std::vector<double>& v,bool with_dot,Phase phase) {
        Scope timer(profile,phase);double sum=0;
        #pragma omp parallel for schedule(runtime) num_threads(o_.threads) reduction(+:sum)
        for(std::size_t i=0;i<A_.rows;++i){
            double qi=0;for(auto k=A_.row_ptr[i];k<A_.row_ptr[i+1];++k)qi+=A_.values[k]*v[columns_[k]];
            q_[i]=qi;if(with_dot)sum+=v[i]*qi;
        }
        return sum;
    }
public:
    CPU(const cg::CSRMatrix& A,const std::vector<double>& b,const Options& o):A_(A),b_(b),o_(o),x_(A.rows),r_(A.rows),p_(A.rows),q_(A.rows) {
        validate_input(A,b,o);
        if(A.cols>static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))throw std::overflow_error("CPU mapped columns exceed uint32");
        columns_.reserve(A.nnz());for(auto col:A.col_idx)columns_.push_back(static_cast<std::uint32_t>(col));
        const auto schedule=o.schedule=="static"?omp_sched_static:(o.schedule=="dynamic"?omp_sched_dynamic:omp_sched_guided);
        omp_set_schedule(schedule,o.chunk);omp_set_dynamic(0);
    }
    void reset()override {
        Scope timer(profile,Phase::Reset);
        #pragma omp parallel for schedule(static) num_threads(o_.threads)
        for(std::size_t i=0;i<x_.size();++i){x_[i]=0;r_[i]=b_[i];p_[i]=b_[i];}
    }
    double b_squared()override{return dot(b_,Phase::BNorm);}
    double initial_rr()override{return dot(r_,Phase::InitialRR);}
    double spmv_dot()override{return spmv(p_,true,Phase::SpmvDotFused);}
    double update_xr_rr(double alpha)override {
        Scope timer(profile,Phase::UpdateXRRRFused);double rr=0;
        #pragma omp parallel for schedule(static) num_threads(o_.threads) reduction(+:rr)
        for(std::size_t i=0;i<x_.size();++i){x_[i]+=alpha*p_[i];const auto ri=r_[i]-alpha*q_[i];r_[i]=ri;rr+=ri*ri;}
        return rr;
    }
    void direction(double beta)override {
        Scope timer(profile,Phase::Direction);
        #pragma omp parallel for schedule(static) num_threads(o_.threads)
        for(std::size_t i=0;i<p_.size();++i)p_[i]=r_[i]+beta*p_[i];
    }
    double true_rr()override {
        spmv(x_,false,Phase::TrueSpmv);
        {Scope timer(profile,Phase::TrueSubtract);
        #pragma omp parallel for schedule(static) num_threads(o_.threads)
        for(std::size_t i=0;i<r_.size();++i)r_[i]=b_[i]-q_[i];}
        return dot(r_,Phase::TrueNorm);
    }
    void restart_direction()override {
        Scope timer(profile,Phase::Direction);
        #pragma omp parallel for schedule(static) num_threads(o_.threads)
        for(std::size_t i=0;i<p_.size();++i)p_[i]=r_[i];
    }
    std::vector<double> solution()override{return x_;}
    std::string info()const override{return "CPU; single process OpenMP; V3.2 arithmetic/fusion; row offsets=size_t, mapped columns=uint32; threads="+std::to_string(o_.threads);}
};
}
std::unique_ptr<Backend> make_cpu_backend(const cg::CSRMatrix& A,const std::vector<double>& b,const Options& o){return std::make_unique<CPU>(A,b,o);}
} // namespace gpu_cg
