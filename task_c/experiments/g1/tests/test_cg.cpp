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
void cases(const std::string& backend){
    for(int type=0;type<3;++type){const auto A=type==0?cg::make_poisson_2d(17):(type==1?cg::make_poisson_3d(7):irregular());
        std::vector<double> exact(A.rows);for(std::size_t i=0;i<exact.size();++i)exact[i]=0.4+std::sin(0.17*i);
        const auto rhs=reference_matvec(A,exact,1);
        for(const auto& schedule:{"static","dynamic","guided"}){Options o;o.threads=4;o.schedule=schedule;o.chunk=2;o.tolerance=1e-10;o.max_iterations=2000;
            auto b=backend=="cpu"?make_cpu_backend(A,rhs,o):make_gpu_backend(A,rhs,o);
            b->profile.enabled=true;
            for(int repeat=0;repeat<2;++repeat){b->profile=Profile{};b->profile.enabled=true;const auto result=solve(*b,o);const auto x=b->solution();
                require(result.converged&&result.true_residual<=o.tolerance,"Solver did not converge");
                require(reference_residual(A,rhs,x,1)<=o.tolerance,"Independent true residual failed");
                require(relative_error(x,exact,1)<1e-7,"Nonconstant exact solution failed");
                const auto& p=b->profile;
                if(backend=="cpu"){require(p.count(Phase::SpmvDotFused)==result.iterations,"CPU SpMV fusion missing");require(p.count(Phase::UpdateXRRRFused)==result.iterations,"CPU x/r fusion missing");}
                else{require(p.count(Phase::Spmv)==result.iterations&&p.count(Phase::DotPQ)==result.iterations,"G1 SpMV/dot counts");require(p.count(Phase::UpdateX)==result.iterations&&p.count(Phase::UpdateR)==result.iterations&&p.count(Phase::DotRR)==result.iterations,"G1 update counts");require(p.count(Phase::SpmvDotFused)==0&&p.count(Phase::UpdateXRRRFused)==0,"G1 unexpectedly fused GPU path");}
                if(repeat==0)std::cout<<backend<<" type="<<type<<" schedule="<<schedule<<" K="<<result.iterations<<" residual="<<result.true_residual<<'\n';
            }
            o.max_iterations=0;require(!solve(*b,o).converged,"maxiter=0 incorrectly converged");
            o.max_iterations=1;require(solve(*b,o).iterations==1,"maxiter=1 count failed");
        }
    }
    Options o;o.threads=1;
    auto A=cg::make_poisson_2d(5);std::vector<double> zero(A.rows,0.0);
    auto b=backend=="cpu"?make_cpu_backend(A,zero,o):make_gpu_backend(A,zero,o);
    const auto z=solve(*b,o);require(z.converged&&z.iterations==0&&z.true_residual==0.0,"Zero RHS failed");
    const auto x=b->solution();require(std::all_of(x.begin(),x.end(),[](double v){return v==0.0;}),"Zero solution failed");
    auto nan=zero;nan[0]=std::numeric_limits<double>::quiet_NaN();rejects([&]{validate_input(A,nan,o);});
    o.tolerance=-1;rejects([&]{validate_input(A,zero,o);});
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
    if(mode=="gpu"&&!gpu_cg::gpu_available()){std::cout<<"SKIP: CUDA backend/device unavailable\n";return 77;}
    cases(mode);if(mode=="cpu")file_tests();std::cout<<"All "<<mode<<" CG/input/reuse/verification tests passed\n";return 0;
}catch(const std::exception& e){std::cerr<<"Test failure: "<<e.what()<<'\n';return 1;}}
