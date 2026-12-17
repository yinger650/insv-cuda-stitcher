// Standalone test for the X5 video-memory IDR prefix. No device required.
#include "x5_nvenc_device.hpp"
#include <algorithm>
#include <stdexcept>

using namespace x5_nvenc;

int main() {
    // Independently observed Annex B bytes from device and SDK at frame 0.
    constexpr uint8_t raw[] = {0,0,0,1,6,0,7,0x80,0xda,0x74,0,0,3,0,0x40,0x80,
                               0,0,0,1,6,1,4,0,0,8,0x10,0x80,0,0,0,1,0x65,0xb8,4,0x0e};
    constexpr uint8_t sdk[] = {0,0,0,1,6,0,7,0x80,0xda,0x74,0,0x27,0x8b,0xc0,0x80,
                               0,0,0,1,6,1,4,0,0,8,0x10,0x80,0,0,0,1,0x65,0xb8,4,0x0e};
    static_assert(sizeof(sdk) + 1 == sizeof(raw));
    std::vector<uint8_t> data(raw, raw + sizeof(raw));
    restore_cpb_offset(data.data(), data.size());
    if (!std::equal(data.begin() + 1, data.end(), sdk))
        throw std::logic_error("Wrong CPB offset or modified picture bytes");

    auto reject = [&](unsigned length, unsigned bit) {
        data.assign(raw, raw + sizeof(raw));
        if (bit < length * 8) data[bit / 8] ^= 1u << (bit % 8);
        const auto before = data;
        try {
            restore_cpb_offset(data.data(), length);
        } catch (const std::runtime_error&) {
            if (data != before) throw std::logic_error("Rejected input was modified");
            return;
        }
        throw std::logic_error("Accepted a malformed CUDA buffering period");
    };
    for (unsigned i = 0; i < 21; ++i) reject(i, i * 8);
    for (unsigned i = 0; i < 21 * 8; ++i) reject(sizeof(raw), i);
}
