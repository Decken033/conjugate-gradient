#pragma once
#include <cstddef>
#include <string>
#include <vector>
namespace cg {
// Matrix Market real/integer ARRAY GENERAL, exactly N x 1. Strict finite
// values/dimensions/count checks. Intended for SuiteSparse thermal2_b.mtx.
std::vector<double> load_rhs_market(const std::string& path,std::size_t n);
}
