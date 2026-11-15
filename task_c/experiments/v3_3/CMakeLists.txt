cmake_minimum_required(VERSION 3.20)
project(v3_3_hybrid_csr_persistent LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)
add_library(cg_hybrid
    src/common/poisson.cpp
    src/common/matrix_market.cpp
    src/mpi/mpi_partition.cpp
    src/hybrid/hybrid_workspace.cpp
    src/hybrid/hybrid_ops.cpp
    src/hybrid/hybrid_solver.cpp
    src/hybrid/hybrid_team_ops.cpp
    src/hybrid/benchmark_hybrid.cpp
    src/hybrid/benchmark_hybrid_csv.cpp)
target_include_directories(cg_hybrid PUBLIC include)
target_link_libraries(cg_hybrid PUBLIC MPI::MPI_CXX OpenMP::OpenMP_CXX)
if(MSVC)
    target_compile_options(cg_hybrid PRIVATE /W4)
else()
    target_compile_options(cg_hybrid PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_executable(run_hybrid_benchmark src/hybrid/run_hybrid_benchmark.cpp)
target_link_libraries(run_hybrid_benchmark PRIVATE cg_hybrid)
include(CTest)
if(BUILD_TESTING)
    foreach(test_name test_hybrid_halo test_hybrid_cg test_hybrid_fused test_hybrid_persistent)
        add_executable(${test_name} tests/${test_name}.cpp)
        target_link_libraries(${test_name} PRIVATE cg_hybrid)
        if(test_name STREQUAL "test_hybrid_persistent")
            target_sources(${test_name} PRIVATE tests/reference_v3_2_solver.cpp)
        endif()
        add_test(NAME ${test_name}
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${test_name}> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(${test_name} PROPERTIES PROCESSORS 8
            TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=4;OMP_PROC_BIND=true;OMP_PLACES=cores")
    endforeach()
endif()
