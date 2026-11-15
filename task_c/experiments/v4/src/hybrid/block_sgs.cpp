#include "hybrid/block_sgs.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cg {
BlockSGS::BlockSGS(const MPIPartitionedMatrix& A, int blocks) {
    const auto n=A.local_rows();
    const auto& mat=A.local_matrix;
    mat.validate_structure();
    if (blocks<=0 || A.global_rows!=A.global_cols || mat.rows!=n ||
        mat.cols!=A.global_cols || A.row_start>A.row_end || A.row_end>A.global_rows ||
        n>std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Block SGS: invalid dimensions/block count/index range");
    offsets_.resize(static_cast<std::size_t>(blocks)+1);
    for (int b=0;b<=blocks;++b)
        offsets_[b]=(n/static_cast<std::size_t>(blocks))*static_cast<std::size_t>(b)+
            std::min(n%static_cast<std::size_t>(blocks),static_cast<std::size_t>(b));
    diagonal_.resize(n);
    y_.resize(n);
    lower_rows_.reserve(n+1); upper_rows_.reserve(n+1);
    lower_rows_.push_back(0); upper_rows_.push_back(0);
    // Only block-local entries are copied. Row sorting/duplicate aggregation
    // affects this private representation, never A or its SpMV ordering.
    std::vector<std::pair<std::uint32_t,double>> row;
    for (int b=0;b<blocks;++b) {
        const auto begin=offsets_[b], end=offsets_[b+1];
        for (auto i=begin;i<end;++i) {
            row.clear();
            for (auto j=mat.row_ptr[i];j<mat.row_ptr[i+1];++j) {
                const auto c=mat.col_idx[j];
                const double v=mat.values[j];
                if (!std::isfinite(v)) throw std::invalid_argument("Block SGS: nonfinite matrix value");
                if (c>=A.row_start+begin && c<A.row_start+end)
                    row.emplace_back(static_cast<std::uint32_t>(c-A.row_start),v);
            }
            std::sort(row.begin(),row.end(),[](const auto& a,const auto& c){return a.first<c.first;});
            bool have_diagonal=false;
            for (std::size_t j=0;j<row.size();) {
                const auto c=row[j].first;
                double v=0.0;
                do { v+=row[j++].second; } while (j<row.size() && row[j].first==c);
                if (!std::isfinite(v)) throw std::invalid_argument("Block SGS: nonfinite summed entry");
                if (c==i) {diagonal_[i]=v; have_diagonal=true;}
                else if (v==0.0) continue; // Explicit/cancelled zeros need no transpose entry.
                else if (c<i) {lower_columns_.push_back(c); lower_values_.push_back(v);}
                else {upper_columns_.push_back(c); upper_values_.push_back(v);}
            }
            if (!have_diagonal || !(diagonal_[i]>0.0))
                throw std::invalid_argument("Block SGS: diagonal must exist and be positive");
            lower_rows_.push_back(lower_values_.size());
            upper_rows_.push_back(upper_values_.size());
        }
    }
    // Check local block symmetry in both directions. Construct the backward
    // factor as the exact transpose of the forward factor (roundoff-tolerant
    // input check). Cross-block/rank symmetry and SPD remain input assumptions.
    for (std::size_t i=0;i<n;++i) {
        for (auto k=lower_rows_[i];k<lower_rows_[i+1];++k) {
            const auto j=lower_columns_[k];
            const auto first=upper_columns_.begin()+upper_rows_[j];
            const auto last=upper_columns_.begin()+upper_rows_[j+1];
            const auto found=std::lower_bound(first,last,static_cast<std::uint32_t>(i));
            if (found==last || *found!=i) throw std::invalid_argument("Block SGS: nonsymmetric block pattern");
            const auto pos=static_cast<std::size_t>(found-upper_columns_.begin());
            const double a=lower_values_[k], u=upper_values_[pos];
            if (std::abs(a-u)>1e-12*std::max({1.0,std::abs(a),std::abs(u)}))
                throw std::invalid_argument("Block SGS: nonsymmetric block values");
            upper_values_[pos]=a;
        }
        for (auto k=upper_rows_[i];k<upper_rows_[i+1];++k) {
            const auto j=upper_columns_[k];
            if (!std::binary_search(lower_columns_.begin()+lower_rows_[j],
                                    lower_columns_.begin()+lower_rows_[j+1],static_cast<std::uint32_t>(i)))
                throw std::invalid_argument("Block SGS: nonsymmetric block pattern");
        }
    }
}

double BlockSGS::apply(const std::vector<double>& r,std::vector<double>& z,int threads) {
    if (r.size()!=size() || z.size()!=size() || &r==&z || threads<=0)
        throw std::invalid_argument("Block SGS apply: invalid buffers/threads");
    double local_rz=0.0;
    const int count=blocks();
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:local_rz)
    for (int b=0;b<count;++b) {
        const auto begin=offsets_[b],end=offsets_[b+1];
        for (auto i=begin;i<end;++i) {
            double value=r[i];
            for (auto k=lower_rows_[i];k<lower_rows_[i+1];++k)
                value-=lower_values_[k]*y_[lower_columns_[k]];
            y_[i]=value/diagonal_[i];
        }
        for (auto cursor=end;cursor>begin;) {
            const auto i=--cursor;
            double value=diagonal_[i]*y_[i];
            for (auto k=upper_rows_[i];k<upper_rows_[i+1];++k)
                value-=upper_values_[k]*z[upper_columns_[k]];
            const double zi=value/diagonal_[i];
            z[i]=zi;
            local_rz+=r[i]*zi;
        }
    }
    return local_rz;
}
} // namespace cg
