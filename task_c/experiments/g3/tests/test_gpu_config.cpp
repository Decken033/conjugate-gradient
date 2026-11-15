#include "gpu_cg/gpu_config.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
template<class F>void rejects(F f){bool caught=false;try{f();}catch(const std::invalid_argument&){caught=true;}require(caught,"Expected config rejection");}
}
int main(){try{
    using namespace gpu_cg;
    for(int width:{1,2,4,8,16,32})for(int block:{32,96,256,1024})validate_gpu_selection("grouped",width,block);
    validate_gpu_selection("cusparse",1,256);
    for(int width:{0,3,7,33,64})rejects([&]{validate_gpu_selection("grouped",width,256);});
    rejects([]{validate_gpu_selection("cusparse",8,256);});
    rejects([]{validate_gpu_selection("unknown",1,256);});
    for(int block:{0,16,33,1025})rejects([&]{validate_gpu_selection("grouped",8,block);});
    const CacheLimits limits{1024,768,4096};
    const auto disabled=make_p_cache_plan(false,512,{});
    require(disabled.window_bytes==0&&disabled.setaside_requested_bytes==0,"Off must keep the default policy without capabilities");
    const auto small=make_p_cache_plan(true,1,limits);
    require(small.window_bytes==8&&small.setaside_requested_bytes==768,"Small p must use the fixed device-limit reservation rule");
    const auto full=make_p_cache_plan(true,512,limits);
    require(full.window_bytes==4096&&full.setaside_requested_bytes==768,"Full window boundary failed");
    require(std::abs(cache_hit_ratio_hint(4096,512)-0.125)<1e-15,"Use the actual, not requested, set-aside for the hint");
    require(cache_hit_ratio_hint(8,512)==1.0,"Hint must be clamped to one");
    rejects([&]{make_p_cache_plan(true,513,limits);});
    rejects([&]{make_p_cache_plan(true,0,limits);});
    rejects([&]{make_p_cache_plan(true,std::numeric_limits<std::size_t>::max()/sizeof(double)+1,limits);});
    rejects([]{make_p_cache_plan(true,1,{});});
    rejects([]{make_p_cache_plan(true,1,{1024,0,4096});});
    rejects([]{cache_hit_ratio_hint(4096,0);});
    rejects([]{cache_hit_ratio_hint(0,512);});
    require(cache_window_covers_p(1024,100,1024,100),"Exact window coverage failed");
    require(cache_window_covers_p(1040,100,1024,128),"Driver-aligned full coverage failed");
    require(!cache_window_covers_p(1040,100,1024,115),"Truncated tail must fail");
    require(!cache_window_covers_p(1024,100,1040,128),"Truncated head must fail");
    require(!cache_window_covers_p(1024,100,1024,0),"Empty window must fail");
    require(!cache_window_covers_p(1024,0,1024,128),"Empty p must fail");
    require(!cache_window_covers_p(std::numeric_limits<std::uintptr_t>::max()-4,16,0,32),"Coverage must avoid address-overflow arithmetic");
    std::cout<<"GPU selection/cache planning tests passed (no CUDA calls).\n";return 0;
}catch(const std::exception& e){std::cerr<<"Config test failure: "<<e.what()<<'\n';return 1;}}
