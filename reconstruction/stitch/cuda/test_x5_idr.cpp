// Standalone C++17 test. No CUDA device or packet archive required.
#include "x5_idr.hpp"
#include <cassert>

using namespace x5_nvenc;
using Packet = std::vector<uint8_t>;

static Packet packet(unsigned id, int qp) {
    // The first 32 bytes through the NAL header are independent of QP.
    Packet bytes{0,0,0,1,6,0,7,0x80,0xda,0x74,0,0x27,0x8b,0xc0,0x80,
                 0,0,0,1,6,1,4,0,0x78,8,0x10,0x80,0,0,0,1,0x65};
    const auto header = idr_detail::slice_header(id, qp);
    bytes.insert(bytes.end(), header.begin(), header.end());
    // Include an escaped byte sequence to exercise the CABAC boundary.
    bytes.insert(bytes.end(), {0, 0, 3, 1, 0x7f, 0xe0, 0xe0, 0x7f});
    return bytes;
}

static void reject(const Packet& p, unsigned size) {
    try {
        align_idr(p.data(), size, 60, 60);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::logic_error("Accepted a damaged IDR header");
}

int main() {
    // Values independently read from the original packets at frames 0, 60 and 180.
    assert(idr_detail::slice_header(0,12) == Packet({0xb8,0x04,0x0e,0xff}));
    assert(idr_detail::slice_header(1,20) == Packet({0xb8,0x02,0x06,0xff}));
    assert(idr_detail::slice_header(1,19) == Packet({0xb8,0x02,0x07,0xff}));
    for (int qp = 0; qp <= 51; ++qp) {
        for (unsigned id : {0, 1}) {
            const auto p = packet(id, qp);
            assert(align_idr(p.data(), p.size(), 0, 60 * id) == p);
            assert(align_idr(p.data(), p.size(), 60, 60 + 60 * id) == packet(1 - id, qp));
        }
    }
    auto p = packet(0, 12);
    for (unsigned n = 0; n <= 37; ++n) reject(p, n);
    for (unsigned i : {4, 19, 31, 32, 33}) {
        p[i] ^= 0x80;
        reject(p, p.size());
        p[i] ^= 0x80;
    }
}
