#include "common/rhs_market.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace cg {
std::vector<double> load_rhs_market(const std::string& path,std::size_t n) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open RHS: "+path);
    std::string line;
    if (!std::getline(in,line)) throw std::invalid_argument("Empty RHS file");
    std::transform(line.begin(),line.end(),line.begin(),[](unsigned char c){return static_cast<char>(std::tolower(c));});
    std::istringstream header(line);
    std::string magic,object,format,field,symmetry,extra;
    if (!(header>>magic>>object>>format>>field>>symmetry) || header>>extra ||
        magic!="%%matrixmarket" || object!="matrix" || format!="array" ||
        (field!="real" && field!="integer") || symmetry!="general")
        throw std::invalid_argument("RHS must be Matrix Market real/integer array general");
    auto next_data=[&]() {
        while (std::getline(in,line)) {
            const auto pos=line.find_first_not_of(" \t\r");
            if (pos!=std::string::npos && line[pos]!='%') return true;
        }
        return false;
    };
    if (!next_data()) throw std::invalid_argument("Missing RHS dimensions");
    std::istringstream dims(line);
    std::string ns,ms;
    if (!(dims>>ns>>ms) || dims>>extra || ns!=std::to_string(n) || ms!="1")
        throw std::invalid_argument("RHS dimensions must match matrix N x 1");
    std::vector<double> result;
    result.reserve(n);
    while (next_data()) {
        std::istringstream values(line);
        std::string token;
        while (values>>token) {
            std::size_t consumed=0;
            const double value=std::stod(token,&consumed);
            if (consumed!=token.size() || !std::isfinite(value) || result.size()>=n)
                throw std::invalid_argument("Invalid RHS value/count");
            result.push_back(value);
        }
    }
    if (result.size()!=n) throw std::invalid_argument("RHS entry count mismatch");
    return result;
}
}
