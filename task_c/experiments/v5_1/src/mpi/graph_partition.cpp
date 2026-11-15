#include "mpi/graph_partition.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#if CG_HAS_METIS
#include <metis.h>
#endif

namespace cg {
namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}
double imbalance(const std::vector<std::size_t>& values) {
    const double sum=std::accumulate(values.begin(),values.end(),0.0);
    return sum>0 ? *std::max_element(values.begin(),values.end())/(sum/values.size()) : 0.0;
}
std::vector<std::size_t> inverse_permutation(const std::vector<std::size_t>& p,std::size_t n) {
    if(p.size()!=n) throw std::invalid_argument("Permutation size mismatch");
    std::vector<std::size_t> inverse(n,n);
    for(std::size_t i=0;i<n;++i) {
        if(p[i]>=n || inverse[p[i]]!=n) throw std::invalid_argument("Permutation is not a bijection");
        inverse[p[i]]=i;
    }
    return inverse;
}
MPI_Datatype size_type() {
    static_assert(std::is_same_v<std::size_t,unsigned long> ||
                  std::is_same_v<std::size_t,unsigned long long> ||
                  std::is_same_v<std::size_t,unsigned int>);
    if constexpr(std::is_same_v<std::size_t,unsigned long>)return MPI_UNSIGNED_LONG;
    if constexpr(std::is_same_v<std::size_t,unsigned int>)return MPI_UNSIGNED;
    return MPI_UNSIGNED_LONG_LONG;
}
}

std::vector<int> contiguous_rank_owners(std::size_t n,int ranks) {
    if(ranks<1 || static_cast<std::size_t>(ranks)>n)throw std::invalid_argument("Invalid rank count");
    const auto per=n/static_cast<std::size_t>(ranks)+(n%static_cast<std::size_t>(ranks)!=0);
    std::vector<int> owners(n);
    for(std::size_t i=0;i<n;++i)owners[i]=static_cast<int>(i/per);
    return owners;
}
RankPartitionStats rank_partition_stats(const CSRMatrix& A,const std::vector<int>& owners,int ranks) {
    A.validate();
    if(owners.size()!=A.rows || ranks<1 || ranks>63)throw std::invalid_argument("Invalid owners/ranks");
    for(auto r:owners)if(r<0 || r>=ranks)throw std::invalid_argument("Owner out of range");
    RankPartitionStats s;
    s.rows.assign(ranks,0);s.nnz.assign(ranks,0);s.work.assign(ranks,0);
    s.send_elements.assign(ranks,0);s.recv_elements.assign(ranks,0);s.cross_entries.assign(ranks,0);
    // For each p[column], record which remote ranks need it. This counts
    // unique doubles, matching the existing generalized Halo plan exactly,
    // including explicit zeros and duplicate CSR entries.
    std::vector<std::uint64_t> consumers(A.rows,0);
    for(std::size_t i=0;i<A.rows;++i) {
        const auto r=owners[i];++s.rows[r];
        const auto count=A.row_ptr[i+1]-A.row_ptr[i];
        s.nnz[r]+=count;s.work[r]+=std::max<std::size_t>(1,count);
        for(auto k=A.row_ptr[i];k<A.row_ptr[i+1];++k) {
            const auto j=A.col_idx[k];
            if(owners[j]!=r){consumers[j]|=std::uint64_t{1}<<r;++s.cross_entries[r];}
        }
    }
    for(std::size_t j=0;j<A.rows;++j)for(int r=0;r<ranks;++r)
        if(consumers[j]&(std::uint64_t{1}<<r)){++s.recv_elements[r];++s.send_elements[owners[j]];}
    s.row_imbalance=imbalance(s.rows);s.work_imbalance=imbalance(s.work);
    return s;
}

GraphRankOrdering make_graph_rank_ordering(const CSRMatrix& A) {
#if !CG_HAS_METIS
    (void)A;
    throw std::runtime_error("Matrix graph partition requires CG_ENABLE_METIS=ON");
#else
    GraphRankOrdering result;
    const auto begin=Clock::now();A.validate();const auto n=A.rows;
    const auto safe=static_cast<std::size_t>(std::numeric_limits<idx_t>::max()/4);
    if(n<2 || n>safe || n>std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Matrix graph requires 2 <= rows <= safe METIS/halo index range");
    result.baseline=rank_partition_stats(A,contiguous_rank_owners(n));
    std::vector<idx_t> xadj(n+1),adjncy,vertex_weights(2*n),labels(n);
    {
        std::vector<std::vector<idx_t>> graph(n);
        std::size_t raw_edges=0,work_sum=0;
        for(std::size_t i=0;i<n;++i) {
            const auto count=A.row_ptr[i+1]-A.row_ptr[i];
            const auto cost=std::max<std::size_t>(1,count);
            if(cost>safe-work_sum)throw std::overflow_error("METIS vertex work sum overflow");
            work_sum+=cost;vertex_weights[2*i]=1;vertex_weights[2*i+1]=static_cast<idx_t>(cost);
            for(auto k=A.row_ptr[i];k<A.row_ptr[i+1];++k) {
                if(!std::isfinite(A.values[k]))throw std::invalid_argument("Nonfinite matrix value");
                const auto j=A.col_idx[k];if(i==j)continue;
                // Undirected structural union. Explicit zeros can still be
                // communicated by the unmodified Halo kernel, so include them.
                if(raw_edges>safe-2)throw std::overflow_error("METIS graph construction overflow");
                raw_edges+=2;graph[i].push_back(static_cast<idx_t>(j));graph[j].push_back(static_cast<idx_t>(i));
            }
        }
        for(std::size_t i=0;i<n;++i) {
            auto& row=graph[i];std::sort(row.begin(),row.end());row.erase(std::unique(row.begin(),row.end()),row.end());
            if(row.size()>safe-adjncy.size())throw std::overflow_error("METIS adjacency overflow");
            adjncy.insert(adjncy.end(),row.begin(),row.end());xadj[i+1]=static_cast<idx_t>(adjncy.size());
        }
    }
    result.build_seconds=elapsed(begin);
    const auto part_begin=Clock::now();
    if(adjncy.empty() || n==2) {
        result.backend="metis-degenerate-no-search";
        const auto owners=contiguous_rank_owners(n);
        for(std::size_t i=0;i<n;++i)labels[i]=owners[i];
    } else {
        result.backend="bundled-metis-volume";
        idx_t vertices=static_cast<idx_t>(n),constraints=2,parts=2,objective=0;
        idx_t options[METIS_NOPTIONS];
        if(METIS_SetDefaultOptions(options)!=METIS_OK)throw std::runtime_error("METIS options failed");
        options[METIS_OPTION_NUMBERING]=0;options[METIS_OPTION_SEED]=result.seed;
        options[METIS_OPTION_OBJTYPE]=METIS_OBJTYPE_VOL;
        options[METIS_OPTION_NCUTS]=1;options[METIS_OPTION_NITER]=10;
        const auto target=static_cast<real_t>(result.balance_target);
        real_t ubvec[2]={target,target};
        // Unit vertex sizes model one double per p entry. Edge coefficient
        // weights are intentionally absent: they do not affect bytes sent.
        const auto status=METIS_PartGraphKway(&vertices,&constraints,xadj.data(),adjncy.data(),
            vertex_weights.data(),nullptr,nullptr,&parts,nullptr,ubvec,options,&objective,labels.data());
        if(status!=METIS_OK)throw std::runtime_error("METIS matrix volume partition failed; no silent fallback");
        result.objective=static_cast<long long>(objective);
    }
    result.partition_seconds=elapsed(part_begin);
    std::vector<int> owners(n);result.offsets.assign(3,0);
    for(std::size_t i=0;i<n;++i) {
        if(labels[i]<0 || labels[i]>=2)throw std::runtime_error("Invalid METIS rank label");
        owners[i]=static_cast<int>(labels[i]);++result.offsets[owners[i]+1];
    }
    if(result.offsets[1]==0 || result.offsets[2]==0)throw std::runtime_error("METIS produced an empty rank");
    std::partial_sum(result.offsets.begin(),result.offsets.end(),result.offsets.begin());
    auto cursor=result.offsets;result.new_to_old.resize(n);
    for(std::size_t i=0;i<n;++i)result.new_to_old[cursor[owners[i]]++]=i;
    result.graph=rank_partition_stats(A,owners);
    return result;
#endif
}

CSRMatrix symmetric_permute(const CSRMatrix& A,const std::vector<std::size_t>& p) {
    A.validate();const auto inverse=inverse_permutation(p,A.rows);
    CSRMatrix out;out.rows=A.rows;out.cols=A.cols;out.row_ptr.reserve(A.rows+1);out.row_ptr.push_back(0);
    out.col_idx.reserve(A.nnz());out.values.reserve(A.nnz());
    for(auto original:p) {
        // Retain the original order of entries within each row. No numerical
        // dropping, coalescing, precision changes or extra sorting of SpMV sums.
        for(auto k=A.row_ptr[original];k<A.row_ptr[original+1];++k) {
            out.col_idx.push_back(inverse[A.col_idx[k]]);out.values.push_back(A.values[k]);
        }
        out.row_ptr.push_back(out.nnz());
    }
    out.validate();return out;
}
std::vector<double> permute_vector(const std::vector<double>& v,const std::vector<std::size_t>& p) {
    inverse_permutation(p,v.size());std::vector<double> out(v.size());
    for(std::size_t i=0;i<v.size();++i)out[i]=v[p[i]];
    return out;
}
std::vector<double> restore_vector(const std::vector<double>& v,const std::vector<std::size_t>& p) {
    inverse_permutation(p,v.size());std::vector<double> out(v.size());
    for(std::size_t i=0;i<v.size();++i)out[p[i]]=v[i];
    return out;
}

MPIPartitionedMatrix partition_matrix_with_offsets(const CSRMatrix& A,
    const std::vector<std::size_t>& root_offsets,MPI_Comm comm) {
    int rank=0,ranks=0;MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&ranks);
    int error=0;std::size_t dims[2]={};std::vector<std::size_t> offsets(static_cast<std::size_t>(ranks)+1);
    if(rank==0) {
        try {
            A.validate();
            if(root_offsets.size()!=offsets.size() || root_offsets.front()!=0 || root_offsets.back()!=A.rows)
                throw std::invalid_argument("Invalid graph partition boundaries");
            // Existing MPI kernels use int counts/displacements.
            if(A.rows>static_cast<std::size_t>(std::numeric_limits<int>::max()))throw std::overflow_error("MPI row count overflow");
            for(int r=0;r<ranks;++r) {
                if(root_offsets[r]>=root_offsets[r+1] || root_offsets[r+1]>A.rows)
                    throw std::invalid_argument("Graph rank must have a nonempty valid interval");
                if(A.row_ptr[root_offsets[r+1]]-A.row_ptr[root_offsets[r]]>static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                   root_offsets[r+1]-root_offsets[r]>=static_cast<std::size_t>(std::numeric_limits<int>::max()))
                    throw std::overflow_error("MPI CSR count overflow");
            }
            offsets=root_offsets;dims[0]=A.rows;dims[1]=A.cols;
        }catch(const std::exception&){error=1;}
    }
    MPI_Bcast(&error,1,MPI_INT,0,comm);
    if(error)throw std::invalid_argument("Graph matrix distribution: root validation failed collectively");
    MPI_Bcast(dims,2,size_type(),0,comm);MPI_Bcast(offsets.data(),ranks+1,size_type(),0,comm);
    MPIPartitionedMatrix result;result.global_rows=dims[0];result.global_cols=dims[1];
    result.partition_offsets=offsets;result.row_start=offsets[rank];result.row_end=offsets[rank+1];
    const auto local_rows=result.local_rows();
    if(rank==0) {
        for(int dest=0;dest<ranks;++dest) {
            const auto start=offsets[dest],end=offsets[dest+1],first=A.row_ptr[start],last=A.row_ptr[end];
            CSRMatrix block;block.rows=end-start;block.cols=A.cols;block.row_ptr.resize(block.rows+1);
            for(std::size_t i=0;i<=block.rows;++i)block.row_ptr[i]=A.row_ptr[start+i]-first;
            block.col_idx.assign(A.col_idx.begin()+first,A.col_idx.begin()+last);
            block.values.assign(A.values.begin()+first,A.values.begin()+last);
            if(dest==0)result.local_matrix=std::move(block);
            else {
                const auto count=block.nnz();MPI_Send(&count,1,size_type(),dest,70,comm);
                MPI_Send(block.row_ptr.data(),static_cast<int>(block.row_ptr.size()),size_type(),dest,71,comm);
                MPI_Send(block.col_idx.data(),static_cast<int>(count),size_type(),dest,72,comm);
                MPI_Send(block.values.data(),static_cast<int>(count),MPI_DOUBLE,dest,73,comm);
            }
        }
    } else {
        auto& block=result.local_matrix;block.rows=local_rows;block.cols=dims[1];
        std::size_t count=0;MPI_Recv(&count,1,size_type(),0,70,comm,MPI_STATUS_IGNORE);
        block.row_ptr.resize(local_rows+1);block.col_idx.resize(count);block.values.resize(count);
        MPI_Recv(block.row_ptr.data(),static_cast<int>(local_rows+1),size_type(),0,71,comm,MPI_STATUS_IGNORE);
        MPI_Recv(block.col_idx.data(),static_cast<int>(count),size_type(),0,72,comm,MPI_STATUS_IGNORE);
        MPI_Recv(block.values.data(),static_cast<int>(count),MPI_DOUBLE,0,73,comm,MPI_STATUS_IGNORE);
    }
    result.local_matrix.validate_structure();return result;
}
} // namespace cg
