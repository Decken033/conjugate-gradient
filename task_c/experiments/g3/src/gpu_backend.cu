#include "gpu_cg/backend.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace gpu_cg {
namespace {
namespace coop=cooperative_groups;
void cuda_check(cudaError_t e,const char* what){if(e!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));}
void blas_check(cublasStatus_t e,const char* what){if(e!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error(std::string(what)+": cuBLAS status "+std::to_string(static_cast<int>(e)));}
void sparse_check(cusparseStatus_t e,const char* what){if(e!=CUSPARSE_STATUS_SUCCESS)throw std::runtime_error(std::string(what)+": cuSPARSE status "+std::to_string(static_cast<int>(e)));}
template<class T>struct Device {
    T* p=nullptr;
    Device()=default;Device(const Device&)=delete;Device& operator=(const Device&)=delete;
    ~Device(){if(p)cudaFree(p);}
    void allocate(std::size_t n){if(n){if(n>std::numeric_limits<std::size_t>::max()/sizeof(T))throw std::overflow_error("Device allocation overflow");cuda_check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)),"cudaMalloc");}}
};
__global__ void reset_vectors(std::size_t n,const double* b,double* x,double* r,double* p){
    for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x){x[i]=0.0;r[i]=b[i];p[i]=b[i];}
}
__global__ void update_x(std::size_t n,double* x,const double* p,double alpha){
    for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x)x[i]+=alpha*p[i];
}
__global__ void update_r(std::size_t n,double* r,const double* q,double alpha){
    for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x)r[i]-=alpha*q[i];
}
__global__ void update_direction(std::size_t n,double* p,const double* r,double beta){
    for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x)p[i]=r[i]+beta*p[i];
}
__global__ void subtract_residual(std::size_t n,const double* b,const double* q,double* r){
    for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x)r[i]=b[i]-q[i];
}
// Only q=A*p is computed here. No p^Tq fusion or global partial sums.
// All threads form their tiles before any row-dependent branch.
template<int Width>
__global__ void grouped_csr_spmv(std::size_t n,const int* rows,const int* cols,
    const double* values,const double* input,double* output){
    const auto tile=coop::tiled_partition<Width>(coop::this_thread_block());
    const auto rows_per_block=static_cast<std::size_t>(blockDim.x/Width);
    const auto first=blockIdx.x*rows_per_block+threadIdx.x/Width;
    const auto stride=rows_per_block*gridDim.x;
    for(std::size_t row=first;row<n;row+=stride){
        double sum=0.0;
        for(std::size_t k=static_cast<std::size_t>(rows[row])+tile.thread_rank();k<static_cast<std::size_t>(rows[row+1]);k+=Width)
            sum+=values[k]*input[cols[k]];
        for(int offset=Width/2;offset>0;offset/=2)sum+=tile.shfl_down(sum,offset);
        if(tile.thread_rank()==0)output[row]=sum;
    }
}
CacheLimits cache_limits(const cudaDeviceProp& prop){
    return {static_cast<std::size_t>(prop.l2CacheSize),static_cast<std::size_t>(prop.persistingL2CacheMaxSize),static_cast<std::size_t>(prop.accessPolicyMaxWindowSize)};
}
struct State {
    cudaStream_t stream=nullptr;cudaEvent_t ready=nullptr;
    cublasHandle_t blas=nullptr;cusparseHandle_t sparse=nullptr;
    cusparseSpMatDescr_t matrix=nullptr;cusparseDnVecDescr_t input=nullptr,output=nullptr;
    struct Pair{cudaEvent_t start=nullptr,stop=nullptr;Phase phase=Phase::Reset;};
    std::array<Pair,32> events{};std::size_t pending=0;
    Device<int> rows,cols;Device<double> values,b,x,r,p,q,scalar;Device<unsigned char> workspace;
    double* host_scalar=nullptr;std::size_t workspace_bytes=0;
    bool cache_limit_changed=false,cache_window_set=false;std::size_t original_cache_limit=0;
    ~State(){
        if(stream)cudaStreamSynchronize(stream);
        if(cache_window_set&&stream){
            cudaStreamAttrValue normal{};normal.accessPolicyWindow.num_bytes=0;
            cudaStreamSetAttribute(stream,cudaStreamAttributeAccessPolicyWindow,&normal);
            cudaCtxResetPersistingL2Cache();
        }
        if(cache_limit_changed)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,original_cache_limit);
        if(matrix)cusparseDestroySpMat(matrix);if(input)cusparseDestroyDnVec(input);if(output)cusparseDestroyDnVec(output);
        if(blas)cublasDestroy(blas);if(sparse)cusparseDestroy(sparse);
        for(auto& e:events){if(e.start)cudaEventDestroy(e.start);if(e.stop)cudaEventDestroy(e.stop);}
        if(ready)cudaEventDestroy(ready);if(host_scalar)cudaFreeHost(host_scalar);if(stream)cudaStreamDestroy(stream);
    }
};
class GPU final:public Backend {
    std::unique_ptr<State> s_=std::make_unique<State>();
    std::size_t n_=0,nnz_=0;int block_=256,grid_=1,spmv_grid_=0,row_width_=1;std::string info_,implementation_;
    bool p_cache_=false;
    template<class F>void timed(Phase phase,F action){
        State::Pair* pair=nullptr;
        if(profile.enabled){if(s_->pending==s_->events.size())throw std::runtime_error("GPU timing pool exhausted");pair=&s_->events[s_->pending++];pair->phase=phase;cuda_check(cudaEventRecord(pair->start,s_->stream),"record phase start");}
        action();
        if(pair)cuda_check(cudaEventRecord(pair->stop,s_->stream),"record phase end");
    }
    void harvest(){
        for(std::size_t i=0;i<s_->pending;++i){auto& e=s_->events[i];float ms=0;cuda_check(cudaEventElapsedTime(&ms,e.start,e.stop),"CUDA elapsed time");profile.add(e.phase,static_cast<double>(ms)*1e-3);}
        s_->pending=0;
    }
    double read_scalar(){
        timed(Phase::ScalarD2H,[&]{cuda_check(cudaMemcpyAsync(s_->host_scalar,s_->scalar.p,sizeof(double),cudaMemcpyDeviceToHost,s_->stream),"copy scalar D2H");});
        cuda_check(cudaEventRecord(s_->ready,s_->stream),"record scalar ready");
        const auto start=Clock::now();cuda_check(cudaEventSynchronize(s_->ready),"wait for scalar");
        profile.add(Phase::HostWait,seconds(start));harvest();return *s_->host_scalar;
    }
    double dot(const double* x,const double* y,Phase phase){
        timed(phase,[&]{blas_check(cublasDdot(s_->blas,static_cast<int>(n_),x,1,y,1,s_->scalar.p),"cublasDdot");});
        return read_scalar();
    }
    void spmv(const double* input,Phase phase){
        timed(phase,[&]{
            sparse_check(cusparseDnVecSetValues(s_->input,const_cast<double*>(input)),"set SpMV input");
            const double one=1.0,zero=0.0;
            sparse_check(cusparseSpMV(s_->sparse,CUSPARSE_OPERATION_NON_TRANSPOSE,&one,s_->matrix,s_->input,&zero,s_->output,CUDA_R_64F,CUSPARSE_SPMV_ALG_DEFAULT,s_->workspace.p),"cusparseSpMV");
        });
    }
    void launched(){cuda_check(cudaGetLastError(),"CUDA kernel launch");}
    template<int Width>void launch_grouped(){
        grouped_csr_spmv<Width><<<spmv_grid_,block_,0,s_->stream>>>(n_,s_->rows.p,s_->cols.p,s_->values.p,s_->p.p,s_->q.p);launched();
    }
    void iteration_spmv(){
        if(implementation_=="cusparse"){spmv(s_->p.p,Phase::Spmv);return;}
        timed(Phase::Spmv,[&]{
            switch(row_width_){
                case 1:launch_grouped<1>();break;case 2:launch_grouped<2>();break;
                case 4:launch_grouped<4>();break;case 8:launch_grouped<8>();break;
                case 16:launch_grouped<16>();break;case 32:launch_grouped<32>();break;
                default:throw std::logic_error("Unvalidated row width");
            }
        });
    }
    void configure_p_cache(const CachePlan& plan,const CacheLimits& limits){
        std::size_t actual_limit=0,actual_window_bytes=0,p_offset=0;float ratio=0.0f,requested_ratio=0.0f;
        bool aligned=false;
        if(p_cache_){
            cuda_check(cudaDeviceGetLimit(&s_->original_cache_limit,cudaLimitPersistingL2CacheSize),"query original persisting L2 size");
            cuda_check(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,plan.setaside_requested_bytes),"set persisting L2 size (p-cache on)");
            s_->cache_limit_changed=true;
            cuda_check(cudaDeviceGetLimit(&actual_limit,cudaLimitPersistingL2CacheSize),"query actual persisting L2 size");
            requested_ratio=static_cast<float>(cache_hit_ratio_hint(plan.window_bytes,actual_limit));
            cudaStreamAttrValue requested{};
            requested.accessPolicyWindow.base_ptr=s_->p.p;
            requested.accessPolicyWindow.num_bytes=plan.window_bytes;
            requested.accessPolicyWindow.hitRatio=requested_ratio;
            requested.accessPolicyWindow.hitProp=cudaAccessPropertyPersisting;
            requested.accessPolicyWindow.missProp=cudaAccessPropertyStreaming;
            cuda_check(cudaStreamSetAttribute(s_->stream,cudaStreamAttributeAccessPolicyWindow,&requested),"set full p access policy window");
            s_->cache_window_set=true;
            cudaStreamAttrValue actual{};
            cuda_check(cudaStreamGetAttribute(s_->stream,cudaStreamAttributeAccessPolicyWindow,&actual),"verify p access policy window");
            const auto& window=actual.accessPolicyWindow;
            const auto p_address=reinterpret_cast<std::uintptr_t>(s_->p.p);
            const auto window_address=reinterpret_cast<std::uintptr_t>(window.base_ptr);
            if(!cache_window_covers_p(p_address,plan.window_bytes,window_address,window.num_bytes)||!std::isfinite(window.hitRatio)||window.hitRatio<=0.0f||window.hitRatio>1.0f||window.hitProp!=cudaAccessPropertyPersisting||window.missProp!=cudaAccessPropertyStreaming)
                throw std::runtime_error("p-cache on policy does not cover full p or is inactive; no silent fallback");
            ratio=window.hitRatio;
            actual_window_bytes=window.num_bytes;p_offset=static_cast<std::size_t>(p_address-window_address);
            aligned=window_address!=p_address||actual_window_bytes!=plan.window_bytes;
        }
        std::ostringstream hint;hint<<std::setprecision(17)<<ratio;
        std::ostringstream requested_hint;requested_hint<<std::setprecision(17)<<requested_ratio;
        details={
            {"SpMV_backend",implementation_},{"Threads_per_row",implementation_=="grouped"?std::to_string(row_width_):"not_applicable"},
            {"SpMV_grid_blocks",implementation_=="grouped"?std::to_string(spmv_grid_):"library_managed"},
            {"Vector_grid_blocks",std::to_string(grid_)},{"GPU_fusion","none"},
            {"P_cache_requested",p_cache_?"on":"off"},{"P_cache_effective",p_cache_?"on":"off"},
            {"P_bytes",std::to_string(n_*sizeof(double))},{"L2_bytes",std::to_string(limits.l2_bytes)},
            {"L2_max_setaside_bytes",std::to_string(limits.max_setaside_bytes)},{"L2_max_window_bytes",std::to_string(limits.max_window_bytes)},
            {"P_cache_window_requested_bytes",std::to_string(plan.window_bytes)},
            {"P_cache_window_bytes",std::to_string(actual_window_bytes)},
            {"P_cache_window_p_offset_bytes",std::to_string(p_offset)},
            {"P_cache_window_alignment_adjusted",aligned?"yes":"no"},
            {"P_cache_setaside_requested_bytes",std::to_string(plan.setaside_requested_bytes)},
            {"P_cache_setaside_actual_bytes",p_cache_?std::to_string(actual_limit):"not_queried"},
            {"P_cache_original_setaside_bytes",p_cache_?std::to_string(s_->original_cache_limit):"not_queried"},
            {"P_cache_hit_ratio_requested_hint",requested_hint.str()},
            {"P_cache_hit_ratio_hint",hint.str()},{"P_cache_scope","p_window_on_solver_stream_all_operations"},
            {"P_cache_cleanup","restore_original_on_backend_destroy_outside_solve"},
            {"P_cache_coverage",p_cache_?"full_p_window":"default_automatic_cache"},
            {"True_residual_SpMV","cuSPARSE_DEFAULT"}
        };
    }
public:
    GPU(const cg::CSRMatrix& A,const std::vector<double>& rhs,const Options& o):n_(A.rows),nnz_(A.nnz()),block_(o.gpu_block_size),row_width_(o.threads_per_row),implementation_(o.spmv_backend),p_cache_(o.p_cache){
        auto setup_clock=Clock::now();
        validate_input(A,rhs,o);
        const auto intmax=static_cast<std::size_t>(std::numeric_limits<int>::max());
        if(n_>intmax||nnz_>intmax)throw std::overflow_error("G3 GPU CSR/int BLAS interface requires N and nnz <= INT_MAX");
        validate_gpu_selection(implementation_,row_width_,block_);
        int device=0;cuda_check(cudaGetDevice(&device),"cudaGetDevice");cudaDeviceProp prop{};cuda_check(cudaGetDeviceProperties(&prop,device),"cudaGetDeviceProperties");
        if(block_>prop.maxThreadsPerBlock)throw std::invalid_argument("GPU block exceeds device limit");
        const auto limits=cache_limits(prop);
        const auto cache_plan=make_p_cache_plan(p_cache_,n_,limits);
        setup_parts.push_back({"validation_device_info",seconds(setup_clock)});setup_clock=Clock::now();
        grid_=static_cast<int>(std::min<std::size_t>((n_+block_-1)/block_,65535));
        if(implementation_=="grouped"){
            const auto rows_per_block=static_cast<std::size_t>(block_/row_width_);
            spmv_grid_=static_cast<int>(std::min<std::size_t>((n_+rows_per_block-1)/rows_per_block,65535));
        }
        cuda_check(cudaStreamCreateWithFlags(&s_->stream,cudaStreamNonBlocking),"create stream");
        cuda_check(cudaEventCreateWithFlags(&s_->ready,cudaEventDisableTiming),"create ready event");
        for(auto& e:s_->events){cuda_check(cudaEventCreate(&e.start),"create timer");cuda_check(cudaEventCreate(&e.stop),"create timer");}
        cuda_check(cudaMallocHost(reinterpret_cast<void**>(&s_->host_scalar),sizeof(double)),"allocate pinned scalar");
        blas_check(cublasCreate(&s_->blas),"create cuBLAS");blas_check(cublasSetStream(s_->blas,s_->stream),"set BLAS stream");
        blas_check(cublasSetPointerMode(s_->blas,CUBLAS_POINTER_MODE_DEVICE),"set BLAS device result");
        sparse_check(cusparseCreate(&s_->sparse),"create cuSPARSE");sparse_check(cusparseSetStream(s_->sparse,s_->stream),"set sparse stream");
        sparse_check(cusparseSetPointerMode(s_->sparse,CUSPARSE_POINTER_MODE_HOST),"set sparse coefficients");
        setup_parts.push_back({"library_stream_event_init",seconds(setup_clock)});setup_clock=Clock::now();
        s_->rows.allocate(n_+1);s_->cols.allocate(nnz_);s_->values.allocate(nnz_);
        s_->b.allocate(n_);s_->x.allocate(n_);s_->r.allocate(n_);s_->p.allocate(n_);s_->q.allocate(n_);s_->scalar.allocate(1);
        setup_parts.push_back({"device_allocations",seconds(setup_clock)});setup_clock=Clock::now();
        std::vector<int> rows,cols;rows.reserve(A.row_ptr.size());cols.reserve(A.col_idx.size());
        for(auto row:A.row_ptr)rows.push_back(static_cast<int>(row));
        for(auto col:A.col_idx)cols.push_back(static_cast<int>(col));
        setup_parts.push_back({"index_conversion",seconds(setup_clock)});setup_clock=Clock::now();
        cuda_check(cudaMemcpyAsync(s_->rows.p,rows.data(),rows.size()*sizeof(int),cudaMemcpyHostToDevice,s_->stream),"upload CSR rows");
        cuda_check(cudaMemcpyAsync(s_->cols.p,cols.data(),cols.size()*sizeof(int),cudaMemcpyHostToDevice,s_->stream),"upload CSR columns");
        cuda_check(cudaMemcpyAsync(s_->values.p,A.values.data(),nnz_*sizeof(double),cudaMemcpyHostToDevice,s_->stream),"upload CSR values");
        cuda_check(cudaMemcpyAsync(s_->b.p,rhs.data(),n_*sizeof(double),cudaMemcpyHostToDevice,s_->stream),"upload RHS");
        cuda_check(cudaStreamSynchronize(s_->stream),"finish one-time uploads");
        setup_parts.push_back({"initial_host_to_device",seconds(setup_clock)});setup_clock=Clock::now();
        sparse_check(cusparseCreateCsr(&s_->matrix,static_cast<int64_t>(n_),static_cast<int64_t>(n_),static_cast<int64_t>(nnz_),s_->rows.p,s_->cols.p,s_->values.p,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_BASE_ZERO,CUDA_R_64F),"create CSR descriptor");
        sparse_check(cusparseCreateDnVec(&s_->input,static_cast<int64_t>(n_),s_->p.p,CUDA_R_64F),"create input descriptor");
        sparse_check(cusparseCreateDnVec(&s_->output,static_cast<int64_t>(n_),s_->q.p,CUDA_R_64F),"create output descriptor");
        const double one=1.0,zero=0.0;
        sparse_check(cusparseSpMV_bufferSize(s_->sparse,CUSPARSE_OPERATION_NON_TRANSPOSE,&one,s_->matrix,s_->input,&zero,s_->output,CUDA_R_64F,CUSPARSE_SPMV_ALG_DEFAULT,&s_->workspace_bytes),"SpMV buffer size");
        s_->workspace.allocate(s_->workspace_bytes);
        cuda_check(cudaStreamSynchronize(s_->stream),"finish one-time GPU setup");
        setup_parts.push_back({"descriptors_workspace",seconds(setup_clock)});
        setup_clock=Clock::now();configure_p_cache(cache_plan,limits);
        setup_parts.push_back({"p_cache_configuration",seconds(setup_clock)});
        int runtime=0,driver=0,blas_version=0;cuda_check(cudaRuntimeGetVersion(&runtime),"runtime version");cuda_check(cudaDriverGetVersion(&driver),"driver version");blas_check(cublasGetVersion(s_->blas,&blas_version),"BLAS version");
        std::ostringstream info;info<<"GPU="<<prop.name<<"; compute_capability="<<prop.major<<'.'<<prop.minor<<"; total_device_bytes="<<prop.totalGlobalMem
            <<"; CUDA_runtime="<<runtime<<"; CUDA_driver_supported="<<driver<<"; cuBLAS="<<blas_version<<"; block_size="<<block_<<"; vector_grid="<<grid_
            <<"; CSR_indices=int32; values=FP64; SpMV="<<(implementation_=="cusparse"?"cuSPARSE_DEFAULT":"grouped_CSR")<<"; preprocess=off; workspace_bytes="<<s_->workspace_bytes
            <<"; resident_arrays=CSR,b,x,r,p,q; scalar_alpha_beta=host; no_MPI; no_GPU_fusion";info_=info.str();
        info_+="; initial_H2D_bytes="+std::to_string((n_+1)*sizeof(int)+nnz_*(sizeof(int)+sizeof(double))+n_*sizeof(double));
    }
    void reset()override {timed(Phase::Reset,[&]{reset_vectors<<<grid_,block_,0,s_->stream>>>(n_,s_->b.p,s_->x.p,s_->r.p,s_->p.p);launched();});}
    double b_squared()override{return dot(s_->b.p,s_->b.p,Phase::BNorm);}
    double initial_rr()override{return dot(s_->r.p,s_->r.p,Phase::InitialRR);}
    double spmv_dot()override {iteration_spmv();return dot(s_->p.p,s_->q.p,Phase::DotPQ);}
    double update_xr_rr(double alpha)override {
        timed(Phase::UpdateX,[&]{update_x<<<grid_,block_,0,s_->stream>>>(n_,s_->x.p,s_->p.p,alpha);launched();});
        timed(Phase::UpdateR,[&]{update_r<<<grid_,block_,0,s_->stream>>>(n_,s_->r.p,s_->q.p,alpha);launched();});
        return dot(s_->r.p,s_->r.p,Phase::DotRR);
    }
    void direction(double beta)override {timed(Phase::Direction,[&]{update_direction<<<grid_,block_,0,s_->stream>>>(n_,s_->p.p,s_->r.p,beta);launched();});}
    double true_rr()override {
        spmv(s_->x.p,Phase::TrueSpmv);
        timed(Phase::TrueSubtract,[&]{subtract_residual<<<grid_,block_,0,s_->stream>>>(n_,s_->b.p,s_->q.p,s_->r.p);launched();});
        return dot(s_->r.p,s_->r.p,Phase::TrueNorm);
    }
    void restart_direction()override {timed(Phase::Direction,[&]{cuda_check(cudaMemcpyAsync(s_->p.p,s_->r.p,n_*sizeof(double),cudaMemcpyDeviceToDevice,s_->stream),"restart p=r");});}
    std::vector<double> solution()override {
        std::vector<double> x(n_);cuda_check(cudaMemcpyAsync(x.data(),s_->x.p,n_*sizeof(double),cudaMemcpyDeviceToHost,s_->stream),"download solution");
        cuda_check(cudaStreamSynchronize(s_->stream),"finish solution download");harvest();return x;
    }
    std::string info()const override{return info_;}
};
}
bool gpu_available(){int count=0;const auto status=cudaGetDeviceCount(&count);if(status!=cudaSuccess){cudaGetLastError();return false;}return count>0;}
CacheLimits query_gpu_cache_limits(){int device=0;cuda_check(cudaGetDevice(&device),"query cache device");cudaDeviceProp prop{};cuda_check(cudaGetDeviceProperties(&prop,device),"query cache capabilities");return cache_limits(prop);}
std::unique_ptr<Backend> make_gpu_backend(const cg::CSRMatrix& A,const std::vector<double>& b,const Options& o){return std::make_unique<GPU>(A,b,o);}
} // namespace gpu_cg
