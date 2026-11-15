#pragma once
#include "common/csr_matrix.hpp"
#include "gpu_cg/gpu_config.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace gpu_cg {
using Clock=std::chrono::steady_clock;
inline double seconds(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
enum class Phase : std::size_t {
    Reset, Spmv, DotPQ, SpmvDotFused,
    UpdateX, UpdateR, DotRR, UpdateXRRRFused, Direction,
    TrueSpmv, TrueSubtract, TrueNorm, BNorm, InitialRR, ScalarD2H,
    HostWait, OtherSolver, SolverTotal, ResultCopy, Validation, Count
};
inline constexpr std::array<const char*,static_cast<std::size_t>(Phase::Count)> phase_names={
    "reset_vectors","spmv_compute","dot_pq","spmv_dot_fused",
    "update_x","update_r","dot_rr","update_xr_rr_fused","direction_update",
    "true_residual_spmv","true_residual_subtract","true_residual_norm","rhs_norm","initial_rr","scalar_d2h",
    "host_wait","other_solver","solver_total","result_copy","reference_validation"};
struct Profile {
    bool enabled=false;
    std::array<double,static_cast<std::size_t>(Phase::Count)> time{};
    std::array<std::uint64_t,static_cast<std::size_t>(Phase::Count)> calls{};
    void add(Phase p,double value,std::uint64_t count=1){if(enabled){time[static_cast<std::size_t>(p)]+=value;calls[static_cast<std::size_t>(p)]+=count;}}
    double get(Phase p)const{return time[static_cast<std::size_t>(p)];}
    std::uint64_t count(Phase p)const{return calls[static_cast<std::size_t>(p)];}
    void accumulate(const Profile& p){for(std::size_t i=0;i<time.size();++i){time[i]+=p.time[i];calls[i]+=p.calls[i];}}
    double solver_leaf_sum()const{double sum=0;for(std::size_t i=0;i<static_cast<std::size_t>(Phase::HostWait);++i)sum+=time[i];return sum;}
};
struct Scope {
    Profile& profile;Phase phase;Clock::time_point start;
    Scope(Profile& p,Phase ph):profile(p),phase(ph),start(Clock::now()){}
    ~Scope(){profile.add(phase,seconds(start));}
};
struct Options {int threads=8;std::string schedule="static";int chunk=0;double tolerance=1e-8;std::size_t max_iterations=10000;int gpu_block_size=256;std::string spmv_backend="cusparse";int threads_per_row=1;bool p_cache=false;};
struct Result {std::size_t iterations=0,restarts=0;bool converged=false;double recursive_residual=1.0,true_residual=1.0;};
class Backend {
public:
    Profile profile;
    std::vector<std::pair<std::string,double>> setup_parts;
    std::vector<std::pair<std::string,std::string>> details;
    virtual ~Backend()=default;
    virtual void reset()=0;
    virtual double b_squared()=0;
    virtual double initial_rr()=0;
    virtual double spmv_dot()=0;
    virtual double update_xr_rr(double alpha)=0;
    virtual void direction(double beta)=0;
    virtual double true_rr()=0; // replaces r with b-Ax for a possible restart
    virtual void restart_direction()=0;
    virtual std::vector<double> solution()=0;
    virtual std::string info()const=0;
};
std::unique_ptr<Backend> make_cpu_backend(const cg::CSRMatrix&,const std::vector<double>&,const Options&);
std::unique_ptr<Backend> make_gpu_backend(const cg::CSRMatrix&,const std::vector<double>&,const Options&);
bool gpu_available();
Result solve(Backend&,const Options&);
std::vector<double> reference_matvec(const cg::CSRMatrix&,const std::vector<double>&,int threads);
double reference_residual(const cg::CSRMatrix&,const std::vector<double>& b,const std::vector<double>& x,int threads);
double relative_error(const std::vector<double>& x,const std::vector<double>& exact,int threads);
void validate_input(const cg::CSRMatrix&,const std::vector<double>& b,const Options&);
} // namespace gpu_cg
