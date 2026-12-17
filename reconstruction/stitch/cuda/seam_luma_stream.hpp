#pragma once

#include <cstdint>

namespace x5 {
constexpr unsigned seam_strip_bytes = 60 * 1080;

struct SeamStripHeader {
    std::int64_t pts;
    std::uint32_t side;
    std::uint32_t reserved;
};
static_assert(sizeof(SeamStripHeader) == 16);
}
