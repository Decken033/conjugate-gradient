#include "gpu_cg/backend.hpp"
#include "common/poisson.hpp"
#include "common/matrix_market.hpp"
#include "common/rhs_market.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#if CG_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {
using namespace gpu_cg;
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
template<class F>void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}require(caught,"Expected rejection");}
cg::CSRMatrix irregular(){
    cg::CSRMatrix A;A.rows=A.cols=73;A.row_ptr.push_back(0);
    for(std::size_t i=0;i<A.rows;++i){double diagonal=1.0;
        for(std::size_t cursor=A.rows;cursor>0;){const auto j=--cursor;if(i==j)continue;
            if((i/7==j/7)||(i+1==j)||(j+1==i)){const double v=(i+j)%3==0?0.08:-0.12;A.col_idx.push_back(j);A.values.push_back(v);diagonal+=std::abs(v);}}
        A.col_idx.push_back(i);A.values.push_back(diagonal);A.row_ptr.push_back(A.nnz());
    }return A;
}
void cases(const std::string& backend,const std::string& implementation="cusparse",int width=1,bool cache=false){
    for(int type=0;type<3;++type){const auto A=type==0?cg::make_poisson_2d(17):(type==1?cg::make_poisson_3d(7):irregular());
        std::vector<double> exact(A.rows);for(std::size_t i=0;i<exact.size();++i)exact[i]=0.4+std::sin(0.17*i);
        const auto rhs=reference_matvec(A,exact,1);
        const std::vector<std::string> schedules=backend=="cpu"?std::vector<std::string>{"static","dynamic","guided"}:std::vector<std::string>{"static"};
        for(const auto& schedule:schedules){Options o;o.threads=4;o.schedule=schedule;o.chunk=2;o.tolerance=1e-10;o.max_iterations=2000;
            o.spmv_backend=implementation;o.threads_per_row=width;o.p_cache=cache;
            auto b=backend=="cpu"?make_cpu_backend(A,rhs,o):make_gpu_backend(A,rhs,o);
            b->profile.enabled=true;
            for(int repeat=0;repeat<2;++repeat){b->profile=Profile{};b->profile.enabled=true;const auto result=solve(*b,o);const auto x=b->solution();
                require(result.converged&&result.true_residual<=o.tolerance,"Solver did not converge");
                require(reference_residual(A,rhs,x,1)<=o.tolerance,"Independent true residual failed");
                require(relative_error(x,exact,1)<1e-7,"Nonconstant exact solution failed");
                const auto& p=b->profile;
                if(backend=="cpu"){require(p.count(Phase::SpmvDotFused)==result.iterations,"CPU SpMV fusion missing");require(p.count(Phase::UpdateXRRRFused)==result.iterations,"CPU x/r fusion missing");}
                else{require(p.count(Phase::Spmv)==result.iterations&&p.count(Phase::DotPQ)==result.iterations,"G3 separate SpMV/dot counts");require(p.count(Phase::UpdateX)==result.iterations&&p.count(Phase::UpdateR)==result.iterations&&p.count(Phase::DotRR)==result.iterations,"G3 separate update counts");require(p.count(Phase::SpmvDotFused)==0&&p.count(Phase::UpdateXRRRFused)==0,"G3 must not fuse GPU operations");}
                if(repeat==0)std::cout<<backend<<" SpMV="<<implementation<<" R="<<width<<" cache="<<cache<<" type="<<type<<" schedule="<<schedule<<" K="<<result.iterations<<" residual="<<result.true_residual<<'\n';
            }
            o.max_iterations=0;require(!solve(*b,o).converged,"maxiter=0 incorrectly converged");
            o.max_iterations=1;require(solve(*b,o).iterations==1,"maxiter=1 count failed");
        }
    }
    Options o;o.threads=1;o.spmv_backend=implementation;o.threads_per_row=width;o.p_cache=cache;
    auto A=cg::make_poisson_2d(5);std::vector<double> zero(A.rows,0.0);
    auto b=backend=="cpu"?make_cpu_backend(A,zero,o):make_gpu_backend(A,zero,o);
    const auto z=solve(*b,o);require(z.converged&&z.iterations==0&&z.true_residual==0.0,"Zero RHS failed");
    const auto x=b->solution();require(std::all_of(x.begin(),x.end(),[](double v){return v==0.0;}),"Zero solution failed");
    auto nan=zero;nan[0]=std::numeric_limits<double>::quiet_NaN();rejects([&]{validate_input(A,nan,o);});
    o.tolerance=-1;rejects([&]{validate_input(A,zero,o);});
}
bool cache_applicable(std::size_t n){
    try{make_p_cache_plan(true,n,query_gpu_cache_limits());return true;}
    catch(const std::invalid_argument& e){std::cout<<"CACHE CASE NOT APPLICABLE N="<<n<<": "<<e.what()<<'\n';return false;}
}
long double reference_dot(const std::vector<double>& a,const std::vector<double>& b){
    require(a.size()==b.size(),"Reference dot dimensions");long double sum=0;
    for(std::size_t i=0;i<a.size();++i)sum+=static_cast<long double>(a[i])*b[i];return sum;
}
void close(double actual,long double expected,const char* message){
    require(std::isfinite(actual)&&std::abs(static_cast<long double>(actual)-expected)<=2e-11L*std::max(1.0L,std::abs(expected)),message);
}
void gpu_primitives(const std::string& implementation,int width,bool cache){
    struct Shape{std::size_t n;int block;bool long_row;};
    std::vector<Shape> shapes={{1,32,false},{31,96,false},{33,256,false},{257,256,false},{4099,1024,true},{65537,96,false}};
    // Exceed the grouped row grid cap with a moderate diagonal matrix.
    if(implementation=="grouped")shapes.push_back({65535u*static_cast<std::size_t>(32/width)+17u,32,false});
    for(const auto shape:shapes){
        if(cache&&!cache_applicable(shape.n))continue;
        cg::CSRMatrix A;A.rows=A.cols=shape.n;A.row_ptr.push_back(0);
        for(std::size_t i=0;i<shape.n;++i){
            if(shape.long_row&&i==1){for(std::size_t j=shape.n;j>0;){--j;A.col_idx.push_back(j);A.values.push_back(0.001*static_cast<double>(1+j%7));}}
            else if(!shape.long_row||i%11!=0){A.col_idx.push_back(i);A.values.push_back(2.0+0.1*static_cast<double>(i%5));}
            A.row_ptr.push_back(A.nnz());
        }
        std::vector<double> b(A.rows);for(std::size_t i=0;i<b.size();++i)b[i]=0.2+std::sin(0.13*i);
        Options o;o.threads=1;o.spmv_backend=implementation;o.threads_per_row=width;o.p_cache=cache;o.gpu_block_size=shape.block;
        auto engine=make_gpu_backend(A,b,o);engine->profile.enabled=true;
        if(cache){
            const auto detail=[&](const std::string& key){for(const auto& entry:engine->details)if(entry.first==key)return entry.second;throw std::runtime_error("Missing cache detail");};
            require(detail("P_cache_effective")=="on"&&detail("P_cache_coverage")=="full_p_window","Cache must be active, not a fallback");
            require(std::stoull(detail("P_cache_window_requested_bytes"))==b.size()*sizeof(double),"Request must cover full p");
            const auto bytes=std::stoull(detail("P_cache_window_bytes")),offset=std::stoull(detail("P_cache_window_p_offset_bytes"));
            require(offset<=bytes&&b.size()*sizeof(double)<=bytes-offset,"Partial actual cache window is forbidden");
            require(std::stoull(detail("P_cache_setaside_actual_bytes"))>0,"Inactive cache reservation");
        }
        const auto q=reference_matvec(A,b,1);
        for(int repeat=0;repeat<2;++repeat){
            engine->reset();close(engine->spmv_dot(),reference_dot(b,q),"Primitive p^T A p mismatch");
            constexpr double alpha=0.125,beta=0.2;
            std::vector<double> r(b.size()),expected_x(b.size()),p(b.size());
            for(std::size_t i=0;i<b.size();++i){r[i]=b[i]-alpha*q[i];expected_x[i]=alpha*b[i];p[i]=r[i]+beta*b[i];}
            close(engine->update_xr_rr(alpha),reference_dot(r,r),"Primitive residual square mismatch");
            require(relative_error(engine->solution(),expected_x,1)<1e-12,"Primitive x update mismatch");
            close(engine->initial_rr(),reference_dot(r,r),"Primitive stored r mismatch");
            engine->direction(beta);const auto Ap=reference_matvec(A,p,1);
            close(engine->spmv_dot(),reference_dot(p,Ap),"Primitive updated p mismatch");
            const auto Ax=reference_matvec(A,expected_x,1);for(std::size_t i=0;i<r.size();++i)r[i]=b[i]-Ax[i];
            close(engine->true_rr(),reference_dot(r,r),"Primitive true residual mismatch");
            engine->restart_direction();const auto Ar=reference_matvec(A,r,1);
            close(engine->spmv_dot(),reference_dot(r,Ar),"Primitive restart p=r mismatch");
        }
        std::cout<<"GPU primitives SpMV="<<implementation<<" R="<<width<<" cache="<<cache<<" N="<<shape.n<<" block="<<shape.block<<" passed\n";
    }
}
void gpu_cases(bool cache){
    for(const auto* implementation:{"cusparse","grouped"})for(int width:{1,2,4,8,16,32}){
        if(std::string(implementation)=="cusparse"&&width!=1)continue;
#if CG_HAS_CUDA
        std::size_t original=0;
        if(cache)require(cudaDeviceGetLimit(&original,cudaLimitPersistingL2CacheSize)==cudaSuccess,"Cannot query original cache limit");
#endif
        cases("gpu",implementation,width,cache);gpu_primitives(implementation,width,cache);
#if CG_HAS_CUDA
        if(cache){std::size_t restored=0;require(cudaDeviceGetLimit(&restored,cudaLimitPersistingL2CacheSize)==cudaSuccess&&restored==original,"Cache limit not restored after backend destruction");}
#endif
    }
}
void file_tests(){
    const auto folder=std::filesystem::current_path()/"cg_test_fixtures";std::filesystem::create_directories(folder);
    const auto matrix=folder/"tiny.mtx",rhs=folder/"tiny_b.mtx";
    {std::ofstream f(matrix);f<<"%%MatrixMarket matrix coordinate real symmetric\n3 3 6\n3 3 4\n1 2 -0.25\n2 2 4\n1 1 4\n2 3 -1\n1 2 -0.75\n";}
    {std::ofstream f(rhs);f<<"%%MatrixMarket matrix array real general\n3 1\n2\n8\n-6\n";}
    const auto A=cg::load_matrix_market(matrix.string());const auto b=cg::load_rhs_market(rhs.string(),A.rows);
    require(A.nnz()==7,"Duplicate symmetric Matrix Market entries not combined");
    const std::vector<double> exact={1,2,-1};require(reference_matvec(A,exact,1)==b,"Real RHS fixture mismatch");
    Options o;auto engine=make_cpu_backend(A,b,o);const auto result=solve(*engine,o);
    require(result.converged&&relative_error(engine->solution(),exact,1)<1e-12,"Matrix/RHS input solve failed");
    {std::ofstream f(rhs);f<<"%%MatrixMarket matrix array real general\n2 1\n0\n0\n";}
    rejects([&]{cg::load_rhs_market(rhs.string(),A.rows);});
}
}
int main(int argc,char** argv){try{const std::string mode=argc>1?argv[1]:"cpu";
    if(mode!="cpu"&&mode!="gpu"&&mode!="gpu-cache")throw std::invalid_argument("Test mode must be cpu, gpu or gpu-cache");
    if(mode!="cpu"&&!gpu_cg::gpu_available()){std::cout<<"SKIP: CUDA backend/device unavailable\n";return 77;}
    if(mode=="gpu-cache"&&!cache_applicable(343)){std::cout<<"SKIP: p-cache not applicable on this device\n";return 77;}
    if(mode=="cpu"){cases(mode);file_tests();}else gpu_cases(mode=="gpu-cache");
    std::cout<<"All "<<mode<<" CG/input/reuse/verification tests passed\n";return 0;
}catch(const std::exception& e){std::cerr<<"Test failure: "<<e.what()<<'\n';return 1;}}
