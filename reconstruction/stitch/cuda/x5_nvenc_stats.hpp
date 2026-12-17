#pragma once
#include "x5_nvenc.hpp"

namespace x5_nvenc {
inline void enable_block_stats(Encoder& enc, NV_ENC_INITIALIZE_PARAMS& init) {
    NV_ENC_CAPS_PARAM caps{};
    caps.version = NV_ENC_CAPS_PARAM_VER;
    caps.capsToQuery = NV_ENC_CAPS_OUTPUT_BLOCK_STATS;
    int supported = 0;
    check(enc.api.nvEncGetEncodeCaps(enc.handle, init.encodeGUID, &caps, &supported), "query block stats");
    if (!supported) throw std::runtime_error("H.264 block statistics unavailable");
    init.enableOutputStats = 1;
    init.outputStatsLevel = NV_ENC_OUTPUT_STATS_BLOCK_LEVEL;
}

// Each field counts differing 16x16 macroblocks, not the size of the error.
struct BlockDiff {
    unsigned qp = 0, bits = 0, satd = 0;
    int first = -1;

    BlockDiff(const Encoder::BlockStats& baseline, const Encoder::BlockStats& current) {
        uint64_t sum_a = 0, sum_b = 0;
        for (unsigned j = 0; j < current.size(); ++j) {
            const auto& a = baseline[j];
            const auto& b = current[j];
            qp += a.QP != b.QP;
            bits += a.bitcount != b.bitcount;
            satd += a.satdCost != b.satdCost;
            sum_a += a.bitcount;
            sum_b += b.bitcount;
            if (first < 0 && (qp || bits || satd)) first = int(j);
        }
        if (!sum_a || !sum_b) throw std::runtime_error("Missing NVENC block statistics");
    }
};
} // namespace x5_nvenc
