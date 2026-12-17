#pragma once
// Only for this 1920x960 X5 single-slice Main-profile Annex B export.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <stdexcept>
#include <vector>

namespace x5_nvenc {
namespace idr_detail {
// Build the full byte-aligned slice header for one of the two IDR ids.
// No emulation-prevention byte is needed inside these short headers.
// The final byte is nonzero, so the CABAC payload keeps its original escaping.
inline std::vector<uint8_t> slice_header(unsigned id, int qp) {
    if (id > 1 || qp < 0 || qp > 51) throw std::invalid_argument("Invalid X5 IDR fields");
    std::vector<uint8_t> bytes;
    unsigned n = 0;
    auto write = [&](unsigned value, unsigned count) {
        while (count) {
            if (!(n % 8)) bytes.push_back(0);
            bytes.back() |= ((value >> --count) & 1u) << (7 - n++ % 8);
        }
    };
    // first_mb_in_slice=0, I slice type=2, PPS=0, frame_num=0 (8 bits).
    write(0b1011100000000, 13);
    write(id ? 0b010 : 1, id ? 3 : 1);
    write(0, 2); // no_output_of_prior_pics_flag, long_term_reference_flag
    const int delta = qp - 26;
    const unsigned code = 1 + (delta > 0 ? 2 * delta - 1 : -2 * delta);
    unsigned length = 1;
    for (unsigned v = code; v > 1; v >>= 1) length += 2;
    write(code, length); // se(v) slice_qp_delta
    write(7, 3); // deblocking_filter_idc and both offsets are zero
    if (n % 8) write(255, 8 - n % 8);
    return bytes;
}
} // namespace idr_detail

inline std::vector<uint8_t> align_idr(const void* data, unsigned size, unsigned start, unsigned ordinal) {
    if (!data || ordinal < start || start % 60 || ordinal % 60)
        throw std::invalid_argument("Expected X5 IDR ordinals");
    const auto* p = static_cast<const uint8_t*>(data);
    // Two SEI NAL units, then one IDR slice, as in the audited stream.
    constexpr uint8_t sei[] = {0, 0, 0, 1, 6}, slice[] = {0, 0, 0, 1, 0x65};
    constexpr unsigned pos = 32;
    if (size <= pos + 5 || std::memcmp(p, sei, 5) || std::memcmp(p + 15, sei, 5) ||
        std::memcmp(p + pos - 5, slice, 5))
        throw std::runtime_error("Unexpected X5 IDR layout");
    const unsigned local = ((ordinal - start) / 60) % 2, absolute = (ordinal / 60) % 2;
    for (int qp = 0; qp <= 51; ++qp) {
        const auto old = idr_detail::slice_header(local, qp);
        if (!std::equal(old.begin(), old.end(), p + pos)) continue;
        const auto header = idr_detail::slice_header(absolute, qp);
        std::vector<uint8_t> packet;
        packet.reserve(size - old.size() + header.size());
        packet.insert(packet.end(), p, p + pos);
        packet.insert(packet.end(), header.begin(), header.end());
        packet.insert(packet.end(), p + pos + old.size(), p + size);
        return packet;
    }
    throw std::runtime_error("Unsupported X5 IDR header at " + std::to_string(ordinal));
}
} // namespace x5_nvenc
