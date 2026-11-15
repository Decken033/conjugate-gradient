cmake_minimum_required(VERSION 3.20)
project(v5_1_hybrid_cg_graph LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)
option(CG_ENABLE_METIS "Build bundled offline METIS graph partitioner" ON)
option(CG_METIS_INDEX64 "Use 64-bit METIS graph indices" OFF)
if(CG_ENABLE_METIS)
    include(cmake/BundledMetis.cmake)
endif()
add_library(cg_hybrid
    src/common/poisson.cpp
    src/common/matrix_market.cpp
    src/mpi/mpi_partition.cpp
    src/mpi/graph_partition.cpp
    src/hybrid/hybrid_workspace.cpp
    src/hybrid/hybrid_ops.cpp
    src/hybrid/hybrid_solver.cpp
    src/hybrid/block_sgs.cpp
    src/hybrid/graph_sgs.cpp
    src/hybrid/partition_csv.cpp
    src/hybrid/hybrid_pcg.cpp
    src/common/rhs_market.cpp
    src/hybrid/benchmark_hybrid.cpp
    src/hybrid/benchmark_hybrid_csv.cpp)
target_include_directories(cg_hybrid PUBLIC include)
target_link_libraries(cg_hybrid PUBLIC MPI::MPI_CXX OpenMP::OpenMP_CXX)
if(CG_ENABLE_METIS)
    target_link_libraries(cg_hybrid PRIVATE cg_metis)
    target_compile_definitions(cg_hybrid PUBLIC CG_HAS_METIS=1)
else()
    target_compile_definitions(cg_hybrid PUBLIC CG_HAS_METIS=0)
endif()
if(MSVC)
    target_compile_options(cg_hybrid PRIVATE /W4)
else()
    target_compile_options(cg_hybrid PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_executable(run_hybrid_benchmark src/hybrid/run_hybrid_benchmark.cpp)
target_link_libraries(run_hybrid_benchmark PRIVATE cg_hybrid)
include(CTest)
if(BUILD_TESTING)
    foreach(test_name test_hybrid_halo test_hybrid_cg test_hybrid_fused test_hybrid_pcg test_hybrid_graph test_cg_graph_partition)
        add_executable(${test_name} tests/${test_name}.cpp)
        target_link_libraries(${test_name} PRIVATE cg_hybrid)
        add_test(NAME ${test_name}
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${test_name}> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(${test_name} PROPERTIES PROCESSORS 8
            TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=4;OMP_PROC_BIND=true;OMP_PLACES=cores")
    endforeach()
endif()
