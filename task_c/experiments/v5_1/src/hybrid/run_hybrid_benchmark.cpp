#include "hybrid/hybrid_benchmark.hpp"
#include "common/ops_profiler.hpp"
#include "common/matrix_market.hpp"
#include "common/rhs_market.hpp"
#include "hybrid/graph_sgs.hpp"
#include "hybrid/partition_csv.hpp"
#include "common/poisson.hpp"
#include "mpi/graph_partition.hpp"

#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cctype>
#include <exception>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::size_t parse_size(const char* text, bool allow_zero) {
    const std::string s(text);
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); }))
        throw std::invalid_argument("Expected a nonnegative integer: " + s);
    const auto value = std::stoull(s);
    if (!allow_zero && value == 0) throw std::invalid_argument("Value must be positive: " + s);
    if (value > std::numeric_limits<std::size_t>::max()) throw std::out_of_range("Integer too large: " + s);
    return static_cast<std::size_t>(value);
}

cg::OpenMPSchedule parse_schedule(const std::string& s) {
    if (s == "static") return cg::OpenMPSchedule::Static;
    if (s == "dynamic") return cg::OpenMPSchedule::Dynamic;
    if (s == "guided") return cg::OpenMPSchedule::Guided;
    throw std::invalid_argument("Schedule must be static, dynamic or guided");
}

void usage(const char* exe) {
    std::cerr << "Usage: mpirun -np <ranks> " << exe
              << " <2d|3d|thermal2> <grid_size|matrix.mtx> <threads>"
                 " <static|dynamic|guided> <chunk_size> <repeats> <output.csv> [warmups] [--preconditioner block-sgs|none] [--rhs vector.mtx] [--block-partition contiguous|graph] [--matrix-partition contiguous|graph]\n";
}

} // namespace

int main(int argc, char** argv) {
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    int exit_code = 0;
    std::vector<cg::HybridBenchmarkRecord> records;
    std::string matrix_name;
    std::string output_path;

    try {
        if (provided < MPI_THREAD_FUNNELED) {
            throw std::runtime_error("MPI implementation does not provide MPI_THREAD_FUNNELED");
        }
        if (argc < 8) {
            if (rank == 0) usage(argv[0]);
            MPI_Finalize();
            return 1;
        }

        if (ranks != 2) throw std::invalid_argument("Runner requires exactly 2 MPI ranks");
        const std::string matrix_type = argv[1];
        const std::string matrix_arg = argv[2];
        const auto thread_count = parse_size(argv[3], false);
        const auto chunk = parse_size(argv[5], true);
        const auto repeats = parse_size(argv[6], false);
        int next_arg = 8;
        std::size_t warmups = 1;
        if (next_arg < argc && std::string(argv[next_arg]).rfind("--", 0) != 0)
            warmups = parse_size(argv[next_arg++], true);
        cg::HybridPCGOptions pcg_options;
        std::string rhs_path;
        std::string matrix_partition="contiguous";
        bool matrix_partition_seen=false;
        bool mode_seen = false, rhs_seen = false, partition_seen = false;
        while (next_arg < argc) {
            const std::string key = argv[next_arg++];
            if (next_arg == argc) throw std::invalid_argument("Missing option value: " + key);
            const std::string value = argv[next_arg++];
            if (key == "--preconditioner" && !mode_seen) {
                if (value != "none" && value != "block-sgs")
                    throw std::invalid_argument("Preconditioner must be none or block-sgs");
                pcg_options.use_block_sgs = value == "block-sgs";
                mode_seen = true;
            } else if (key == "--block-partition" && !partition_seen) {
                if (value != "contiguous" && value != "graph")
                    throw std::invalid_argument("Block partition must be contiguous or graph");
                pcg_options.block_partition = value == "graph" ? cg::BlockPartition::Graph : cg::BlockPartition::Contiguous;
                partition_seen = true;
            } else if (key == "--matrix-partition" && !matrix_partition_seen) {
                if(value!="contiguous" && value!="graph")throw std::invalid_argument("Matrix partition must be contiguous or graph");
                matrix_partition=value;matrix_partition_seen=true;
            } else if (key == "--rhs" && !rhs_seen) {
                if (value.empty()) throw std::invalid_argument("Empty RHS path");
                rhs_path = value;
                rhs_seen = true;
            } else throw std::invalid_argument("Unknown or duplicate option: " + key);
        }
        if (!rhs_path.empty() && matrix_type != "thermal2")
            throw std::invalid_argument("--rhs requires thermal2/matrix input");
        if (thread_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            chunk > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::out_of_range("OpenMP threads/chunk exceed int range");
        if (thread_count != 4) throw std::invalid_argument("Runner requires 4 OpenMP threads per rank");
        const auto schedule = parse_schedule(argv[4]);
        output_path = argv[7];

        if ((matrix_partition=="graph" || (pcg_options.use_block_sgs && pcg_options.block_partition == cg::BlockPartition::Graph)) && !cg::bundled_metis_available())
            throw std::runtime_error("Graph mode requires bundled METIS: configure CG_ENABLE_METIS=ON");
        cg::CSRMatrix global_matrix;
        std::vector<double> global_rhs;
        int matrix_load_error = 0;
        if (rank == 0) {
            try {
                if (matrix_type == "2d" || matrix_type == "3d") {
                    const auto n = parse_size(argv[2], false);
                    global_matrix = matrix_type == "2d"
                        ? cg::make_poisson_2d(n) : cg::make_poisson_3d(n);
                    matrix_name = "poisson_" + matrix_type + "_" + matrix_arg;
                } else if (matrix_type == "thermal2") {
                    global_matrix = cg::load_matrix_market(matrix_arg);
                    matrix_name = "thermal2";
                    if (!rhs_path.empty()) global_rhs = cg::load_rhs_market(rhs_path, global_matrix.rows);
                } else {
                    throw std::invalid_argument("Matrix type must be 2d, 3d or thermal2");
                }
            } catch (const std::exception& e) {
                std::cerr << "Matrix setup failed: " << e.what() << '\n';
                matrix_load_error = 1;
            }
        }
        MPI_Bcast(&matrix_load_error, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (matrix_load_error) {
            MPI_Finalize();
            return 1;
        }

        // Broadcast root-side matrix loading status/name before collective partitioning.
        unsigned long long name_len = rank == 0 ? static_cast<unsigned long long>(matrix_name.size()) : 0ULL;
        MPI_Bcast(&name_len, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        matrix_name.resize(static_cast<std::size_t>(name_len));
        MPI_Bcast(matrix_name.data(), static_cast<int>(name_len), MPI_CHAR, 0, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        const double matrix_setup_start=MPI_Wtime();
        cg::GraphRankOrdering ordering;
        cg::RankPartitionStats baseline_stats, actual_stats;
        double permutation_seconds=0.0;
        int layout_error=0;
        if(rank==0) {
            try {
                if(matrix_partition=="graph") {
                    ordering=cg::make_graph_rank_ordering(global_matrix);
                    baseline_stats=ordering.baseline;actual_stats=ordering.graph;
                    const auto t=MPI_Wtime();
                    auto reordered=cg::symmetric_permute(global_matrix,ordering.new_to_old);
                    if(!rhs_path.empty())global_rhs=cg::permute_vector(global_rhs,ordering.new_to_old);
                    global_matrix=std::move(reordered);
                    permutation_seconds=MPI_Wtime()-t;
                } else {
                    baseline_stats=cg::rank_partition_stats(global_matrix,cg::contiguous_rank_owners(global_matrix.rows));
                    actual_stats=baseline_stats;
                }
            }catch(const std::exception& e){std::cerr<<"Matrix layout failed: "<<e.what()<<'\n';layout_error=1;}
        }
        MPI_Bcast(&layout_error,1,MPI_INT,0,MPI_COMM_WORLD);
        if(layout_error)throw std::runtime_error("Matrix layout failed collectively; no silent fallback");
        auto dist_A = matrix_partition=="graph"
            ? cg::partition_matrix_with_offsets(global_matrix,ordering.offsets,MPI_COMM_WORLD)
            : cg::partition_matrix(global_matrix, MPI_COMM_WORLD);
        cg::validate_partition(dist_A, MPI_COMM_WORLD);

        cg::OpenMPOptions omp_options;
        omp_options.num_threads = static_cast<int>(thread_count);
        omp_options.schedule = schedule;
        omp_options.chunk_size = static_cast<int>(chunk);

        // Export actual per-rank halo sizes outside the timed solver region.
        {
            const auto plan = cg::make_hybrid_workspace(dist_A, MPI_COMM_WORLD);
            unsigned long long local_sizes[3] = {
                static_cast<unsigned long long>(dist_A.local_rows()),
                static_cast<unsigned long long>(plan.send_buffer.size()),
                static_cast<unsigned long long>(plan.halo_values.size())};
            unsigned long long all_sizes[6] = {};
            MPI_Gather(local_sizes, 3, MPI_UNSIGNED_LONG_LONG, all_sizes, 3,
                       MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
            if (rank == 0) {
                std::ofstream halo_out(output_path + ".halo.csv");
                if (!halo_out) throw std::runtime_error("Cannot write halo metadata");
                halo_out << "rank,local_rows,send_elements,recv_elements,send_bytes,recv_bytes\n";
                for (int r = 0; r < ranks; ++r) {
                    const auto* v = all_sizes + r*3;
                    if(v[0]!=actual_stats.rows[r] || v[1]!=actual_stats.send_elements[r] || v[2]!=actual_stats.recv_elements[r])
                        throw std::runtime_error("Graph layout statistics disagree with actual Halo plan");
                    halo_out << r << ',' << v[0] << ',' << v[1] << ',' << v[2]
                             << ',' << v[1]*sizeof(double) << ',' << v[2]*sizeof(double) << '\n';
                }
            }
        } // Release the reporting workspace before measured solves.
        // Default RHS is unchanged from V3.2. Real thermal RHS is explicit,
        // and has no manufactured reference solution/error field.
        const bool has_reference = rhs_path.empty();
        std::vector<double> exact_local, b_local;
        if (has_reference) {
            exact_local.assign(dist_A.local_rows(), 1.0);
            b_local = cg::hybrid_csr_matvec(dist_A, exact_local, omp_options, MPI_COMM_WORLD);
        } else {
            b_local = cg::scatter_vector(global_rhs, dist_A, MPI_COMM_WORLD);
        }

        // The global graph is constructed ONCE per loaded matrix, before warmup
        // or repeated solves. Report this separately, never hide it as free.
        const double local_matrix_setup=MPI_Wtime()-matrix_setup_start;
        double matrix_setup_seconds=0.0;
        MPI_Allreduce(&local_matrix_setup,&matrix_setup_seconds,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        if(rank==0) {
            std::ofstream out(output_path+".matrix_partition.csv");
            if(!out)throw std::runtime_error("Cannot write matrix partition diagnostics");
            out<<"matrix_partition,rank,backend,seed,balance_target,rows,nnz,work,send_elements,recv_elements,cross_entries,baseline_rows,baseline_nnz,baseline_send_elements,baseline_recv_elements,row_imbalance,work_imbalance,target_balance_met,metis_volume,graph_build_seconds,graph_partition_seconds,permutation_seconds,matrix_setup_seconds\n";
            out<<std::setprecision(17);
            const bool met=actual_stats.row_imbalance<=ordering.balance_target && actual_stats.work_imbalance<=ordering.balance_target;
            for(int r=0;r<ranks;++r) {
                out<<matrix_partition<<','<<r<<','<<(matrix_partition=="graph"?ordering.backend:"original-contiguous")<<','
                   <<(matrix_partition=="graph"?ordering.seed:0)<<','<<ordering.balance_target<<','
                   <<actual_stats.rows[r]<<','<<actual_stats.nnz[r]<<','<<actual_stats.work[r]<<','
                   <<actual_stats.send_elements[r]<<','<<actual_stats.recv_elements[r]<<','<<actual_stats.cross_entries[r]<<','
                   <<baseline_stats.rows[r]<<','<<baseline_stats.nnz[r]<<','<<baseline_stats.send_elements[r]<<','<<baseline_stats.recv_elements[r]<<','
                   <<actual_stats.row_imbalance<<','<<actual_stats.work_imbalance<<','<<(met?1:0)<<','<<ordering.objective<<','
                   <<ordering.build_seconds<<','<<ordering.partition_seconds<<','<<permutation_seconds<<','<<matrix_setup_seconds<<'\n';
            }
            out.flush();if(!out)throw std::runtime_error("Matrix partition diagnostic write failed");
        }

        // No global matrix or permutation is needed during CG/PCG iterations.
        // Library callers can retain new_to_old and use restore_vector() to
        // return a gathered solution to its original physical numbering.
        global_matrix=cg::CSRMatrix{};
        std::vector<double>().swap(global_rhs);
        std::vector<std::size_t>().swap(ordering.new_to_old);

        cg::CGOptions cg_options;
        cg_options.relative_tolerance = 1e-8;
        cg_options.max_iterations = 10000;

        std::vector<cg::PartitionDiagnostics> partition_records;
        records = cg::benchmark_hybrid_cg(
            dist_A, b_local, exact_local, matrix_name, repeats,
            cg_options, omp_options, warmups, MPI_COMM_WORLD, pcg_options,
            has_reference, has_reference ? "manufactured" : "file", &partition_records);
        for(auto& record:records){record.matrix_partition=matrix_partition;record.matrix_setup_seconds=matrix_setup_seconds;}

        if (pcg_options.use_block_sgs && pcg_options.block_partition == cg::BlockPartition::Graph)
            cg::write_partition_csv(partition_records, output_path, rank);

        cg::write_ops_profile_csv(cg::process_ops_profile, output_path + ".profile.rank" + std::to_string(rank) + ".csv", "hybrid", rank, ranks, static_cast<int>(thread_count));

        if (rank == 0) {
            cg::write_hybrid_benchmark_csv(records, output_path, rank);
            std::cout << "Hybrid benchmark written to " << output_path
                      << " | ranks=" << ranks
                      << " | threads/rank=" << thread_count
                      << " | matrix_partition=" << matrix_partition
                      << " | one-time matrix setup=" << matrix_setup_seconds << " s"
                      << " | preconditioner=" << (pcg_options.use_block_sgs ? "block-sgs" : "none")
                      << " | block_partition=" << (!pcg_options.use_block_sgs ? "none" :
                          (pcg_options.block_partition == cg::BlockPartition::Graph ? "graph" : "contiguous"))
                      << " | rhs=" << (has_reference ? "manufactured" : "file")
                      << " | total MPI+OpenMP workers=" << ranks * static_cast<int>(thread_count)
                      << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << " hybrid benchmark error: " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    int global_exit = 0;
    MPI_Allreduce(&exit_code, &global_exit, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return global_exit;
}
