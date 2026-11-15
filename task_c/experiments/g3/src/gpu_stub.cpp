#include "gpu_cg/backend.hpp"
#include <stdexcept>
namespace gpu_cg {
bool gpu_available(){return false;}
CacheLimits query_gpu_cache_limits(){return {};}
std::unique_ptr<Backend> make_gpu_backend(const cg::CSRMatrix&,const std::vector<double>&,const Options&){
    throw std::runtime_error("GPU backend was not built. Configure -DCG_ENABLE_CUDA=ON with a CUDA Toolkit; no CPU fallback is performed.");
}
}
