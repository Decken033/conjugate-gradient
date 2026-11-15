#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace gpu_cg {
struct CacheLimits {
    std::size_t l2_bytes=0,max_setaside_bytes=0,max_window_bytes=0;
};
struct CachePlan {
    std::size_t window_bytes=0,setaside_requested_bytes=0;
};
bool valid_row_width(int width);
void validate_gpu_selection(const std::string& implementation,int row_width,int block_size);
CachePlan make_p_cache_plan(bool enabled,std::size_t elements,const CacheLimits& limits);
double cache_hit_ratio_hint(std::size_t window_bytes,std::size_t actual_setaside_bytes);
bool cache_window_covers_p(std::uintptr_t p_base,std::size_t p_bytes,std::uintptr_t window_base,std::size_t window_bytes);
// Device query is read-only; CPU-only builds return zero capabilities.
CacheLimits query_gpu_cache_limits();
} // namespace gpu_cg
