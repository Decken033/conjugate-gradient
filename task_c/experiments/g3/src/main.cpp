#include "gpu_cg/backend.hpp"
#include "common/poisson.hpp"
#include "common/matrix_market.hpp"
#include "common/rhs_market.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace {
using namespace gpu_cg;
std::size_t number(const std::string& value,bool zero=false){
    if(value.empty()||value.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("Expected an unsigned integer: "+value);
    const auto n=std::stoull(value);if((!zero&&n==0)||n>std::numeric_limits<std::size_t>::max())throw std::out_of_range("Integer out of range");return static_cast<std::size_t>(n);
}
int integer(const std::string& v,bool zero=false){const auto n=number(v,zero);if(n>static_cast<std::size_t>(std::numeric_limits<int>::max()))throw std::out_of_range("Integer exceeds INT_MAX");return static_cast<int>(n);}
std::string escape(const std::string& text){if(text.find_first_of(",\"\r\n")==std::string::npos)return text;std::string out="\"";for(char c:text){if(c=='"')out+='"';out+=c;}return out+'"';}
void check_file(std::ofstream& file,const std::string& name){file.flush();if(!file)throw std::runtime_error("Failed writing "+name);}
void usage(){std::cerr<<"Usage: run_cg_benchmark <2d|3d|thermal2> <grid_size|matrix.mtx> <cpu_threads> <static|dynamic|guided> <chunk> <repeats> <output.csv> [warmups=5] [--backend cpu|gpu] [--rhs vector.mtx] [--tolerance 1e-8] [--max-iterations 10000] [--gpu-block-size 256] [--spmv-backend cusparse|grouped] [--threads-per-row 1|2|4|8|16|32] [--p-cache off|on]\n";}
std::string phase_kind(Phase ph,const std::string& backend){
    if(ph==Phase::HostWait)return "overlap_host_wait";
    if(ph==Phase::SolverTotal)return "solver_wall_total";
    if(ph==Phase::OtherSolver)return "solver_wall_remainder";
    if(ph==Phase::ResultCopy||ph==Phase::Validation)return "postsolve_wall";
    return backend=="gpu"?"gpu_stream_event":"cpu_wall";
}
void profile_rows(std::ofstream& out,const Profile& profile,const std::string& backend,std::size_t run,std::size_t solves){
    for(std::size_t i=0;i<profile.time.size();++i){auto phase=static_cast<Phase>(i);const auto count=profile.calls[i];
        out<<CG_VERSION_LABEL<<','<<backend<<','<<run<<','<<phase_names[i]<<','<<phase_kind(phase,backend)<<','<<count<<','<<profile.time[i]<<','
           <<profile.time[i]/solves<<','<<(count?profile.time[i]/count:0.0)<<'\n';
    }
    const auto group=[&](const char* name,std::initializer_list<Phase> phases,std::uint64_t calls){double sum=0;for(auto ph:phases)sum+=profile.get(ph);
        out<<CG_VERSION_LABEL<<','<<backend<<','<<run<<','<<name<<",derived_group,"<<calls<<','<<sum<<','<<sum/solves<<','<<(calls?sum/calls:0.0)<<'\n';};
    group("group_spmv_dot",{Phase::Spmv,Phase::DotPQ,Phase::SpmvDotFused},profile.count(Phase::Spmv)+profile.count(Phase::SpmvDotFused));
    group("group_xr_rr",{Phase::UpdateX,Phase::UpdateR,Phase::DotRR,Phase::UpdateXRRRFused},profile.count(Phase::UpdateX)+profile.count(Phase::UpdateXRRRFused));
    group("group_true_residual",{Phase::TrueSpmv,Phase::TrueSubtract,Phase::TrueNorm},profile.count(Phase::TrueSpmv));
}
struct Record {Result result;double solve=0,copy=0,validation=0,reference=0,error=0;bool reference_ok=false;};
void summary(std::ofstream& out,const std::vector<Record>& rows){
    out<<"metric,count,mean,median,sample_stddev,min,max\n";
    for(const auto* key:{"solve_seconds","post_setup_total_seconds","iterations"}){
        std::vector<double> x;for(const auto& r:rows)x.push_back(std::string(key)=="iterations"?static_cast<double>(r.result.iterations):(std::string(key)=="solve_seconds"?r.solve:r.solve+r.copy+r.validation));
        std::sort(x.begin(),x.end());const double m=std::accumulate(x.begin(),x.end(),0.0)/x.size();double ss=0;for(double a:x)ss+=(a-m)*(a-m);
        const double median=(x[(x.size()-1)/2]+x[x.size()/2])/2;
        out<<key<<','<<x.size()<<','<<m<<','<<median<<','<<(x.size()>1?std::sqrt(ss/(x.size()-1)):0)<<','<<x.front()<<','<<x.back()<<'\n';
    }
}
}
int main(int argc,char** argv){
    try{
        if(argc<8){usage();return 1;}
        const std::string type=argv[1],arg=argv[2],path=argv[7];Options options;
        options.threads=integer(argv[3]);options.schedule=argv[4];options.chunk=integer(argv[5],true);
        const auto repeats=number(argv[6]);std::size_t warmups=5;int next=8;
        if(next<argc&&std::string(argv[next]).rfind("--",0)!=0)warmups=number(argv[next++],true);
        std::string backend="cpu",rhs;std::vector<std::string> seen;
        while(next<argc){const std::string key=argv[next++];if(next==argc)throw std::invalid_argument("Missing option value: "+key);const std::string value=argv[next++];
            if(std::find(seen.begin(),seen.end(),key)!=seen.end())throw std::invalid_argument("Duplicate option: "+key);seen.push_back(key);
            if(key=="--backend")backend=value;
            else if(key=="--rhs")rhs=value;
            else if(key=="--max-iterations")options.max_iterations=number(value,true);
            else if(key=="--gpu-block-size")options.gpu_block_size=integer(value);
            else if(key=="--spmv-backend")options.spmv_backend=value;
            else if(key=="--threads-per-row")options.threads_per_row=integer(value);
            else if(key=="--p-cache"){if(value!="off"&&value!="on")throw std::invalid_argument("p-cache must be off or on");options.p_cache=value=="on";}
            else if(key=="--tolerance"){std::size_t used=0;options.tolerance=std::stod(value,&used);if(used!=value.size()||!std::isfinite(options.tolerance)||options.tolerance<=0)throw std::invalid_argument("Invalid tolerance");}
            else throw std::invalid_argument("Unknown option: "+key);
        }
        if(backend!="cpu"&&backend!="gpu")throw std::invalid_argument("Backend must be cpu or gpu");
        const auto supplied=[&](const char* key){return std::find(seen.begin(),seen.end(),key)!=seen.end();};
        if(backend=="cpu"&&(supplied("--spmv-backend")||supplied("--threads-per-row")||supplied("--p-cache")))throw std::invalid_argument("SpMV backend/threads-per-row/p-cache options only apply to --backend gpu");
        if(backend=="gpu"){
            validate_gpu_selection(options.spmv_backend,options.threads_per_row,options.gpu_block_size);
            if(options.spmv_backend=="cusparse"&&supplied("--threads-per-row"))throw std::invalid_argument("--threads-per-row requires --spmv-backend grouped; cuSPARSE manages its own row mapping");
        }
        const std::string implementation=backend=="gpu"?options.spmv_backend:"not_applicable";
        const int effective_width=backend=="gpu"&&options.spmv_backend=="grouped"?options.threads_per_row:0;
        const std::string cache=backend=="gpu"?(options.p_cache?"on":"off"):"not_applicable";
        if(type!="2d"&&type!="3d"&&type!="thermal2")throw std::invalid_argument("Matrix must be 2d, 3d or thermal2");
        if(!rhs.empty()&&type!="thermal2")throw std::invalid_argument("--rhs requires thermal2 input");
        if(options.schedule!="static"&&options.schedule!="dynamic"&&options.schedule!="guided")throw std::invalid_argument("Invalid CPU schedule");
        const auto probe_start=Clock::now();
        if(backend=="gpu"&&!gpu_available())throw std::runtime_error("No CUDA GPU backend/device available. A GPU run never falls back to CPU. For CPU-only builds use --backend cpu; GPU builds need -DCG_ENABLE_CUDA=ON.");
        const double backend_probe=seconds(probe_start);
        if(path.empty())throw std::invalid_argument("Empty output path");
        const auto parent=std::filesystem::path(path).parent_path();if(!parent.empty())std::filesystem::create_directories(parent);
        const auto load_start=Clock::now();
        const auto A=type=="2d"?cg::make_poisson_2d(number(arg)):(type=="3d"?cg::make_poisson_3d(number(arg)):cg::load_matrix_market(arg));
        const bool manufactured=rhs.empty();std::vector<double> exact,b;
        if(manufactured){exact.assign(A.rows,1.0);b=reference_matvec(A,exact,options.threads);}else b=cg::load_rhs_market(rhs,A.rows);
        validate_input(A,b,options);const double load_seconds=seconds(load_start);
        const auto setup_start=Clock::now();auto engine=backend=="cpu"?make_cpu_backend(A,b,options):make_gpu_backend(A,b,options);const double constructor_seconds=seconds(setup_start);const double setup_seconds=backend_probe+constructor_seconds;
        {std::ofstream file(path+".setup.csv");if(!file)throw std::runtime_error("Cannot write setup profile");
        file<<std::setprecision(17)<<"version,backend,phase,kind,seconds\n";
        file<<CG_VERSION_LABEL<<','<<backend<<",backend_probe,setup_leaf,"<<backend_probe<<'\n';
        double parts=0;for(const auto& part:engine->setup_parts){file<<CG_VERSION_LABEL<<','<<backend<<','<<part.first<<",setup_leaf,"<<part.second<<'\n';parts+=part.second;}
        file<<CG_VERSION_LABEL<<','<<backend<<",other_backend_setup,setup_leaf,"<<constructor_seconds-parts<<'\n';
        file<<CG_VERSION_LABEL<<','<<backend<<",backend_setup_total,setup_total,"<<setup_seconds<<'\n';check_file(file,path+".setup.csv");}
        const auto name=type=="thermal2"?type:("poisson_"+type+"_"+arg);
        {std::ofstream meta(path+".metadata.txt");if(!meta)throw std::runtime_error("Cannot write metadata");
        meta<<"version="<<CG_VERSION_LABEL<<"\nbackend="<<backend<<"\n"<<engine->info()<<"\nCG_HAS_CUDA="<<CG_HAS_CUDA
            <<"\nprecision=FP64\npreconditioner=none\nMPI_ranks=1\nCPU_threads="<<options.threads<<"\nCPU_schedule="<<options.schedule<<"\nchunk="<<options.chunk
            <<"\nGPU_block_size="<<options.gpu_block_size<<"\nrepeats="<<repeats<<"\nwarmups="<<warmups<<"\ntolerance="<<std::setprecision(17)<<options.tolerance
            <<"\nmax_iterations="<<options.max_iterations<<"\nN="<<A.rows<<"\nnnz="<<A.nnz()<<"\nRHS_mode="<<(manufactured?"manufactured":"file")
            <<"\nmatrix_argument="<<arg<<"\nRHS_path="<<rhs<<"\ncompiler="<<
#ifdef __VERSION__
            __VERSION__
#elif defined(_MSC_VER)
            "MSVC"
#else
            "unknown"
#endif
            <<"\ncommand=";for(int i=0;i<argc;++i)meta<<'"'<<argv[i]<<"\" ";meta<<"\n";
        meta<<"SpMV_selection="<<implementation<<"\nThreads_per_row_effective="<<effective_width<<"\nP_cache_selection="<<cache<<"\n";
        for(const auto& detail:engine->details)meta<<detail.first<<'='<<detail.second<<'\n';
        check_file(meta,path+".metadata.txt");}
        for(std::size_t i=0;i<warmups;++i){const auto warm=solve(*engine,options);if(!warm.converged)throw std::runtime_error("Warmup failed to converge");
            std::cout<<"["<<CG_VERSION_LABEL<<' '<<backend<<" warmup "<<i+1<<'/'<<warmups<<"] iterations="<<warm.iterations<<" residual="<<warm.true_residual<<'\n';}
        std::ofstream out(path),per_run(path+".runs.profile.csv");if(!out||!per_run)throw std::runtime_error("Cannot open result files");
        out<<"version,backend,spmv_backend,threads_per_row,p_cache,matrix_name,n,nnz,mpi_ranks,cpu_threads,schedule,chunk_size,precision,preconditioner,rhs_mode,reference_solution_available,run_index,iterations,restarts,converged,recursive_relative_residual,solver_true_relative_residual,reference_true_relative_residual,relative_solution_error,solve_seconds,result_copy_seconds,validation_seconds,post_setup_total_seconds,setup_seconds,input_setup_seconds,single_solve_with_setup_seconds,tolerance\n";
        per_run<<"version,backend,run_index,phase,kind,calls,total_seconds,seconds_per_solve,seconds_per_call\n";
        out<<std::setprecision(17);per_run<<std::setprecision(17);std::vector<Record> records;Profile total;bool success=true;
        for(std::size_t run=1;run<=repeats;++run){
            engine->profile=Profile{};engine->profile.enabled=true;Record row;
            auto t=Clock::now();row.result=solve(*engine,options);row.solve=seconds(t);
            engine->profile.add(Phase::OtherSolver,row.solve-engine->profile.solver_leaf_sum());engine->profile.add(Phase::SolverTotal,row.solve);
            t=Clock::now();const auto x=engine->solution();row.copy=seconds(t);engine->profile.add(Phase::ResultCopy,row.copy);
            t=Clock::now();row.reference=reference_residual(A,b,x,options.threads);if(manufactured)row.error=relative_error(x,exact,options.threads);row.validation=seconds(t);
            engine->profile.add(Phase::Validation,row.validation);row.reference_ok=std::isfinite(row.reference)&&row.reference<=options.tolerance;
            const bool converged=row.result.converged&&row.reference_ok;success=success&&converged;
            const double post=row.solve+row.copy+row.validation;
            out<<CG_VERSION_LABEL<<','<<backend<<','<<implementation<<','<<effective_width<<','<<cache<<','<<escape(name)<<','<<A.rows<<','<<A.nnz()<<",1,"<<options.threads<<','<<options.schedule<<','<<options.chunk
               <<",FP64,none,"<<(manufactured?"manufactured":"file")<<','<<(manufactured?1:0)<<','<<run<<','<<row.result.iterations<<','<<row.result.restarts<<','<<(converged?1:0)
               <<','<<row.result.recursive_residual<<','<<row.result.true_residual<<','<<row.reference<<',';if(manufactured)out<<row.error;
            out<<','<<row.solve<<','<<row.copy<<','<<row.validation<<','<<post<<','<<setup_seconds<<','<<load_seconds<<','<<setup_seconds+post<<','<<options.tolerance<<'\n';
            profile_rows(per_run,engine->profile,backend,run,1);check_file(out,path);check_file(per_run,path+".runs.profile.csv");total.accumulate(engine->profile);records.push_back(row);
            std::cout<<'['<<CG_VERSION_LABEL<<' '<<backend<<" run "<<run<<'/'<<repeats<<"] solve="<<row.solve<<" s iterations="<<row.result.iterations<<" true_residual="<<row.reference<<" verified="<<converged<<'\n';
            if(!converged)break;
        }
        {std::ofstream file(path+".profile.csv");if(!file)throw std::runtime_error("Cannot write aggregate profile");file<<std::setprecision(17)<<"version,backend,run_index,phase,kind,calls,total_seconds,seconds_per_solve,seconds_per_call\n";profile_rows(file,total,backend,0,records.size());check_file(file,path+".profile.csv");}
        {std::ofstream file(path+".summary.csv");if(!file)throw std::runtime_error("Cannot write summary");file<<std::setprecision(17);summary(file,records);check_file(file,path+".summary.csv");}
        std::cout<<"Results: "<<path<<" | input setup="<<load_seconds<<" s | shared backend setup="<<setup_seconds<<" s\n";
        return success?0:2;
    }catch(const std::exception& error){std::cerr<<"CG benchmark error: "<<error.what()<<'\n';return 1;}
}
