#include "gpu_cg/backend.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <algorithm>
#include <array>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace gpu_cg {
namespace {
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
struct State {
    cudaStream_t stream=nullptr;cudaEvent_t ready=nullptr;
    cublasHandle_t blas=nullptr;cusparseHandle_t sparse=nullptr;
    cusparseSpMatDescr_t matrix=nullptr;cusparseDnVecDescr_t input=nullptr,output=nullptr;
    struct Pair{cudaEvent_t start=nullptr,stop=nullptr;Phase phase=Phase::Reset;};
    std::array<Pair,32> events{};std::size_t pending=0;
    Device<int> rows,cols;Device<double> values,b,x,r,p,q,scalar;Device<unsigned char> workspace;
    double* host_scalar=nullptr;std::size_t workspace_bytes=0;
    ~State(){
        if(stream)cudaStreamSynchronize(stream);
        if(matrix)cusparseDestroySpMat(matrix);if(input)cusparseDestroyDnVec(input);if(output)cusparseDestroyDnVec(output);
        if(blas)cublasDestroy(blas);if(sparse)cusparseDestroy(sparse);
        for(auto& e:events){if(e.start)cudaEventDestroy(e.start);if(e.stop)cudaEventDestroy(e.stop);}
        if(ready)cudaEventDestroy(ready);if(host_scalar)cudaFreeHost(host_scalar);if(stream)cudaStreamDestroy(stream);
    }
};
class GPU final:public Backend {
    std::unique_ptr<State> s_=std::make_unique<State>();
    std::size_t n_=0,nnz_=0;int block_=256,grid_=1;std::string info_;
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
public:
    GPU(const cg::CSRMatrix& A,const std::vector<double>& rhs,const Options& o):n_(A.rows),nnz_(A.nnz()),block_(o.gpu_block_size){
        auto setup_clock=Clock::now();
        validate_input(A,rhs,o);
        const auto intmax=static_cast<std::size_t>(std::numeric_limits<int>::max());
        if(n_>intmax||nnz_>intmax)throw std::overflow_error("G1 GPU CSR/int BLAS interface requires N and nnz <= INT_MAX");
        if(block_<32||block_>1024||block_%32!=0)throw std::invalid_argument("GPU block size must be a multiple of 32 in [32,1024]");
        int device=0;cuda_check(cudaGetDevice(&device),"cudaGetDevice");cudaDeviceProp prop{};cuda_check(cudaGetDeviceProperties(&prop,device),"cudaGetDeviceProperties");
        if(block_>prop.maxThreadsPerBlock)throw std::invalid_argument("GPU block exceeds device limit");
        setup_parts.push_back({"validation_device_info",seconds(setup_clock)});setup_clock=Clock::now();
        grid_=static_cast<int>(std::min<std::size_t>((n_+block_-1)/block_,65535));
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
        int runtime=0,driver=0,blas_version=0;cuda_check(cudaRuntimeGetVersion(&runtime),"runtime version");cuda_check(cudaDriverGetVersion(&driver),"driver version");blas_check(cublasGetVersion(s_->blas,&blas_version),"BLAS version");
        std::ostringstream info;info<<"GPU="<<prop.name<<"; compute_capability="<<prop.major<<'.'<<prop.minor<<"; total_device_bytes="<<prop.totalGlobalMem
            <<"; CUDA_runtime="<<runtime<<"; CUDA_driver_supported="<<driver<<"; cuBLAS="<<blas_version<<"; block_size="<<block_<<"; vector_grid="<<grid_
            <<"; CSR_indices=int32; values=FP64; SpMV=cuSPARSE_DEFAULT; preprocess=off; workspace_bytes="<<s_->workspace_bytes
            <<"; resident_arrays=CSR,b,x,r,p,q; scalar_alpha_beta=host; no_MPI; no_GPU_fusion";info_=info.str();
        info_+="; initial_H2D_bytes="+std::to_string((n_+1)*sizeof(int)+nnz_*(sizeof(int)+sizeof(double))+n_*sizeof(double));
    }
    void reset()override {timed(Phase::Reset,[&]{reset_vectors<<<grid_,block_,0,s_->stream>>>(n_,s_->b.p,s_->x.p,s_->r.p,s_->p.p);launched();});}
    double b_squared()override{return dot(s_->b.p,s_->b.p,Phase::BNorm);}
    double initial_rr()override{return dot(s_->r.p,s_->r.p,Phase::InitialRR);}
    double spmv_dot()override {spmv(s_->p.p,Phase::Spmv);return dot(s_->p.p,s_->q.p,Phase::DotPQ);}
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
std::unique_ptr<Backend> make_gpu_backend(const cg::CSRMatrix& A,const std::vector<double>& b,const Options& o){return std::make_unique<GPU>(A,b,o);}
} // namespace gpu_cg
