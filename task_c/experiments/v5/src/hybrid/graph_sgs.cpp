#include "hybrid/graph_sgs.hpp"
#include "common/ops_profiler.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#if CG_HAS_METIS
#include <metis.h>
#endif

namespace cg {
bool bundled_metis_available() noexcept {return CG_HAS_METIS!=0;}

GraphBlockSGS::GraphBlockSGS(const MPIPartitionedMatrix& A,int blocks) {
#if !CG_HAS_METIS
    (void)A;(void)blocks;
    throw std::runtime_error("Graph partition requested but METIS was disabled; rebuild with CG_ENABLE_METIS=ON");
#else
    const auto n=A.local_rows();const auto& mat=A.local_matrix;
    std::vector<std::size_t> rows,old_offsets;
    std::vector<std::uint32_t> cols,old_block;
    std::vector<double> values,diag,strength;
    std::vector<idx_t> xadj,adjncy,weights,vertex_weights,labels;
    const auto safe=static_cast<std::uint64_t>(std::numeric_limits<idx_t>::max()/4);
    {
        ProfileScope timer(ProfileSection::GraphBuild);
        mat.validate_structure();
        if(blocks<=0 || A.row_start>A.row_end || A.row_end>A.global_rows ||
           A.global_rows!=A.global_cols || mat.rows!=n || mat.cols!=A.global_cols ||
           n>std::numeric_limits<std::uint32_t>::max() || n>safe)
            throw std::invalid_argument("Graph SGS: invalid dimensions, blocks or index range");
        info_.available=true;info_.local_rows=n;
        old_offsets.resize(static_cast<std::size_t>(blocks)+1);
        old_block.resize(n);
        for(int b=0;b<=blocks;++b) old_offsets[b]=(n/blocks)*static_cast<std::size_t>(b)+std::min(n%blocks,static_cast<std::size_t>(b));
        for(int b=0;b<blocks;++b) for(auto i=old_offsets[b];i<old_offsets[b+1];++i) old_block[i]=static_cast<std::uint32_t>(b);
        rows.reserve(n+1);rows.push_back(0);diag.resize(n);
        std::vector<std::pair<std::size_t,double>> row;
        for(std::size_t i=0;i<n;++i) {
            row.clear();
            for(auto k=mat.row_ptr[i];k<mat.row_ptr[i+1];++k) {
                if(!std::isfinite(mat.values[k])) throw std::invalid_argument("Graph SGS: nonfinite matrix value");
                row.emplace_back(mat.col_idx[k],mat.values[k]);
            }
            std::sort(row.begin(),row.end(),[](const auto& a,const auto& b){return a.first<b.first;});
            bool have_diag=false;
            for(std::size_t k=0;k<row.size();) {
                const auto c=row[k].first;double v=0.0;
                do {v+=row[k++].second;} while(k<row.size() && row[k].first==c);
                if(!std::isfinite(v)) throw std::invalid_argument("Graph SGS: nonfinite summed entry");
                if(c==A.row_start+i) {
                    if(!(v>0.0)) throw std::invalid_argument("Graph SGS: positive diagonal required");
                    diag[i]=v;have_diag=true;
                } else if(v==0.0) continue;
                else {++info_.offdiag_entries;info_.offdiag_abs_sum+=std::abs(v);}
                if(c>=A.row_start && c<A.row_end) {
                    cols.push_back(static_cast<std::uint32_t>(c-A.row_start));values.push_back(v);
                } else {++info_.cross_rank_entries;info_.cross_rank_abs_sum+=std::abs(v);}
            }
            if(!have_diag) throw std::invalid_argument("Graph SGS: missing diagonal");
            rows.push_back(values.size());
        }
        auto lookup=[&](std::size_t i,std::uint32_t j)->double {
            auto first=cols.begin()+rows[i],last=cols.begin()+rows[i+1];
            auto found=std::lower_bound(first,last,j);
            if(found==last || *found!=j) throw std::invalid_argument("Graph SGS: nonsymmetric rank-local pattern");
            return values[static_cast<std::size_t>(found-cols.begin())];
        };
        xadj.reserve(n+1);xadj.push_back(0);vertex_weights.reserve(2*n);
        for(std::size_t i=0;i<n;++i) {
            std::size_t degree=0;
            for(auto k=rows[i];k<rows[i+1];++k) {
                const auto j=cols[k];if(j==i)continue;
                const double a=values[k],transpose=lookup(j,static_cast<std::uint32_t>(i));
                if(std::abs(a-transpose)>1e-12*std::max({1.0,std::abs(a),std::abs(transpose)}))
                    throw std::invalid_argument("Graph SGS: nonsymmetric rank-local values");
                // Symmetric dimensionless strength, ONLY for partitioning.
                // Use the same division order for BOTH directed copies of
                // an undirected edge, so integer quantization stays symmetric.
                const auto lo=std::min<std::size_t>(i,j),hi=std::max<std::size_t>(i,j);
                const double w=std::abs(0.5*a+0.5*transpose)/std::sqrt(diag[lo])/std::sqrt(diag[hi]);
                if(!std::isfinite(w)) throw std::invalid_argument("Graph SGS: invalid normalized strength");
                adjncy.push_back(static_cast<idx_t>(j));strength.push_back(w);
                info_.local_normalized_sum+=w;++degree;
            }
            if(adjncy.size()>safe/2 || degree+1>safe) throw std::overflow_error("METIS graph exceeds safe idx_t range");
            xadj.push_back(static_cast<idx_t>(adjncy.size()));
            vertex_weights.push_back(1);vertex_weights.push_back(static_cast<idx_t>(degree+1));
        }
        if(n+adjncy.size()>safe) throw std::overflow_error("METIS vertex-weight sum exceeds safe range");
        // METIS sums/coarsens weights in idx_t. Scale adaptively so the SUM,
        // not just each individual weight, fits with a conservative margin.
        const double budget=static_cast<double>(safe)-2.0*adjncy.size();
        info_.weight_scale=info_.local_normalized_sum>0.0?
            std::min(1e6,budget/info_.local_normalized_sum):1.0;
        if(!(info_.weight_scale>0.0)) throw std::overflow_error("METIS edge-weight budget exhausted");
        std::uint64_t sum=0;weights.reserve(strength.size());
        for(double w:strength) {
            const auto quant=static_cast<std::uint64_t>(1.0+std::floor(info_.weight_scale*w+0.5));
            if(quant==0 || quant>safe-sum) throw std::overflow_error("METIS quantized weight sum overflow");
            sum+=quant;weights.push_back(static_cast<idx_t>(quant));
        }
    }
    {
        ProfileScope timer(ProfileSection::GraphPartition);
        labels.assign(n,0);
        const auto parts=std::min(n,static_cast<std::size_t>(blocks));
        if(parts<=1 || adjncy.empty()) {
            info_.backend="metis-degenerate-no-search";
            // With no rank-local edges all choices give diagonal blocks.
            for(std::size_t i=0;i<n;++i) labels[i]=static_cast<idx_t>(old_block[i]);
        } else {
            info_.backend="bundled-metis";
            idx_t nvtxs=static_cast<idx_t>(n),ncon=2,nparts=static_cast<idx_t>(parts),objective=0;
            idx_t options[METIS_NOPTIONS];
            if(METIS_SetDefaultOptions(options)!=METIS_OK) throw std::runtime_error("METIS default options failed");
            options[METIS_OPTION_NUMBERING]=0;options[METIS_OPTION_SEED]=info_.seed;
            options[METIS_OPTION_OBJTYPE]=METIS_OBJTYPE_CUT;
            options[METIS_OPTION_NCUTS]=1;options[METIS_OPTION_NITER]=10;
            real_t ubvec[2]={static_cast<real_t>(info_.balance_tolerance),static_cast<real_t>(info_.balance_tolerance)};
            const auto status=METIS_PartGraphKway(&nvtxs,&ncon,xadj.data(),adjncy.data(),
                vertex_weights.data(),nullptr,weights.data(),&nparts,nullptr,ubvec,options,&objective,labels.data());
            if(status!=METIS_OK) throw std::runtime_error("METIS_PartGraphKway failed; no contiguous fallback");
        }
        for(auto label:labels) if(label<0 || label>=blocks) throw std::runtime_error("METIS returned invalid labels");
    }
    {
        ProfileScope timer(ProfileSection::PreconditionerSetup);
        offsets_.assign(static_cast<std::size_t>(blocks)+1,0);
        for(auto b:labels)++offsets_[static_cast<std::size_t>(b)+1];
        std::partial_sum(offsets_.begin(),offsets_.end(),offsets_.begin());
        auto cursor=offsets_;original_.resize(n);
        std::vector<std::uint32_t> inverse(n);
        for(std::size_t i=0;i<n;++i) {
            const auto pos=cursor[labels[i]]++;
            original_[pos]=static_cast<std::uint32_t>(i);inverse[i]=static_cast<std::uint32_t>(pos);
        }
        diagonal_.resize(n);y_.resize(n);
        lower_rows_.reserve(n+1);upper_rows_.reserve(n+1);lower_rows_.push_back(0);upper_rows_.push_back(0);
        info_.block_rows.resize(blocks);info_.block_nnz.assign(blocks,0);
        std::vector<std::size_t> work(static_cast<std::size_t>(blocks),0);
        info_.contiguous_cross_entries=info_.graph_cross_entries=info_.cross_rank_entries;
        info_.contiguous_cross_abs_sum=info_.graph_cross_abs_sum=info_.cross_rank_abs_sum;
        for(int b=0;b<blocks;++b) {
            info_.block_rows[b]=offsets_[b+1]-offsets_[b];
            for(auto ni=offsets_[b];ni<offsets_[b+1];++ni) {
                const auto i=original_[ni];diagonal_[ni]=diag[i];
                work[b]+=static_cast<std::size_t>(vertex_weights[2*i+1]);
                for(auto k=rows[i];k<rows[i+1];++k) {
                    const auto j=cols[k];const double v=values[k];
                    if(i!=j && old_block[i]!=old_block[j]) {++info_.contiguous_cross_entries;info_.contiguous_cross_abs_sum+=std::abs(v);}
                    if(labels[j]!=b) {++info_.graph_cross_entries;info_.graph_cross_abs_sum+=std::abs(v);continue;}
                    ++info_.block_nnz[b];
                    if(j<i) {lower_columns_.push_back(inverse[j]);lower_values_.push_back(v);}
                    else if(j>i) {
                        // Store ORIGINAL vector indices for backward z reads:
                        // no per-nonzero permutation lookup or extra z buffer.
                        const auto first=cols.begin()+rows[j],last=cols.begin()+rows[j+1];
                        const auto found=std::lower_bound(first,last,i);
                        if(found==last || *found!=i) throw std::runtime_error("Graph SGS transpose missing");
                        upper_columns_.push_back(j);
                        upper_values_.push_back(values[static_cast<std::size_t>(found-cols.begin())]);
                    }
                }
                lower_rows_.push_back(lower_values_.size());upper_rows_.push_back(upper_values_.size());
            }
        }
        for(std::size_t i=0;i<n;++i) for(auto k=static_cast<std::size_t>(xadj[i]);k<static_cast<std::size_t>(xadj[i+1]);++k) {
            const auto j=static_cast<std::size_t>(adjncy[k]);
            if(old_block[i]!=old_block[j])info_.contiguous_normalized_cut+=strength[k];
            if(labels[i]!=labels[j])info_.graph_normalized_cut+=strength[k];
        }
        auto imbalance=[&](const std::vector<std::size_t>& w) {
            const double total=std::accumulate(w.begin(),w.end(),0.0);
            return total>0.0?*std::max_element(w.begin(),w.end())/(total/blocks):0.0;
        };
        info_.row_imbalance=imbalance(info_.block_rows);info_.nnz_imbalance=imbalance(info_.block_nnz);
        info_.work_imbalance=imbalance(work);
    }
#endif
}

double GraphBlockSGS::apply(const std::vector<double>& r,std::vector<double>& z,int threads) {
    if(r.size()!=original_.size() || z.size()!=original_.size() || &r==&z || threads<=0)
        throw std::invalid_argument("Graph SGS apply: invalid buffers/threads");
    const int count=static_cast<int>(offsets_.size()-1);double local_rz=0.0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:local_rz)
    for(int b=0;b<count;++b) {
        const auto begin=offsets_[b],end=offsets_[b+1];
        for(auto i=begin;i<end;++i) {
            double value=r[original_[i]];
            for(auto k=lower_rows_[i];k<lower_rows_[i+1];++k)value-=lower_values_[k]*y_[lower_columns_[k]];
            y_[i]=value/diagonal_[i];
        }
        for(auto cursor=end;cursor>begin;) {
            const auto i=--cursor;double value=diagonal_[i]*y_[i];
            for(auto k=upper_rows_[i];k<upper_rows_[i+1];++k)value-=upper_values_[k]*z[upper_columns_[k]];
            const double zi=value/diagonal_[i];const auto original=original_[i];
            z[original]=zi;local_rz+=r[original]*zi;
        }
    }
    return local_rz;
}
} // namespace cg
