#include "gpu_cg/gpu_config.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace gpu_cg {
bool valid_row_width(int width){return width==1||width==2||width==4||width==8||width==16||width==32;}
void validate_gpu_selection(const std::string& implementation,int row_width,int block_size){
    if(implementation!="cusparse"&&implementation!="grouped")throw std::invalid_argument("SpMV backend must be cusparse or grouped");
    if(!valid_row_width(row_width))throw std::invalid_argument("Threads per row must be 1, 2, 4, 8, 16 or 32; a hardware warp remains 32 threads");
    if(implementation=="cusparse"&&row_width!=1)throw std::invalid_argument("Threads per row only applies to grouped CSR, not cuSPARSE");
    if(block_size<32||block_size>1024||block_size%32!=0)throw std::invalid_argument("GPU block size must be a multiple of 32 in [32,1024]");
}
CachePlan make_p_cache_plan(bool enabled,std::size_t elements,const CacheLimits& limits){
    if(!enabled)return {};
    if(elements==0||elements>std::numeric_limits<std::size_t>::max()/sizeof(double))throw std::invalid_argument("Invalid p cache vector size");
    if(limits.l2_bytes==0||limits.max_setaside_bytes==0||limits.max_window_bytes==0)throw std::invalid_argument("p-cache on is not applicable: persisting L2/window capabilities unavailable; use --p-cache off");
    const auto bytes=elements*sizeof(double);
    if(bytes>limits.max_window_bytes)throw std::invalid_argument("p-cache on is not applicable: full p needs "+std::to_string(bytes)+" bytes, accessPolicyMaxWindowSize="+std::to_string(limits.max_window_bytes)+". No partial window or silent fallback; use --p-cache off");
    // One fixed rule for every matrix/group width. A full supported reservation
    // also avoids tiny-vector requests rounding down to an inactive limit.
    return {bytes,std::min(limits.max_setaside_bytes,limits.l2_bytes)};
}
double cache_hit_ratio_hint(std::size_t window_bytes,std::size_t actual_setaside_bytes){
    if(window_bytes==0||actual_setaside_bytes==0)throw std::invalid_argument("p-cache on has no active window/set-aside; no silent fallback");
    return std::min(1.0,static_cast<double>(actual_setaside_bytes)/static_cast<double>(window_bytes));
}
bool cache_window_covers_p(std::uintptr_t p_base,std::size_t p_bytes,std::uintptr_t window_base,std::size_t window_bytes){
    if(p_bytes==0||window_bytes==0||window_base>p_base)return false;
    const auto offset=p_base-window_base;
    return offset<=window_bytes&&p_bytes<=window_bytes-offset;
}
} // namespace gpu_cg
