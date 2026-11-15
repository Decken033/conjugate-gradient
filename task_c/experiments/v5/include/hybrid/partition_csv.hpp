#pragma once
#include "hybrid/partition_diagnostics.hpp"
namespace cg {
// Diagnostic I/O only, outside measured solve. One record per measured run.
void write_partition_csv(const std::vector<PartitionDiagnostics>& records,
                         const std::string& output_prefix,int rank);
}
