// V3 trailer and the subset of ExtraMetadata needed by the dual-track X5.
#include "insv.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace insv {
namespace {
using Bytes = std::string_view;
constexpr double rad = 3.14159265358979323846 / 180;

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template <class T> T le(Bytes b, size_t offset) {
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
    require(offset <= b.size() && sizeof(T) <= b.size() - offset, "short INSV field");
    T v;
    std::memcpy(&v, b.data() + offset, sizeof v);
    return v;
}

struct Trailer {
    std::ifstream file;
    std::map<int, std::pair<int64_t, uint32_t>> index;
    std::string chunk(int64_t at, size_t length) {
        std::string s(length, '\0');
        file.seekg(at);
        require(bool(file.read(s.data(), length)), "short INSV trailer read");
        return s;
    }
    explicit Trailer(const std::string& path) : file(path, std::ios::binary | std::ios::ate) {
        int64_t end = file.tellg();
        require(end >= 78, "missing or empty INSV file");
        auto tail = chunk(end - 78, 78);
        require(tail.substr(46) == "8db42d694ccc418790edff439fe026bf" && le<uint32_t>(tail, 42) == 3 &&
                    tail[1] == 0,
                "expected V3 INSV footer and index");
        const auto count = le<uint32_t>(tail, 2);
        int64_t begin = end - le<uint32_t>(tail, 38);
        int64_t pos = end - 78 - count;
        require(begin >= 0 && begin < pos && count <= 655360 && count % 10 == 0, "bad INSV index size");
        auto table = chunk(pos, count);
        for (size_t i = 0; i < count; i += 10) {
            uint8_t type = table[i];
            auto n = le<uint32_t>(table, i + 2);
            if (!n || (type != 1 && type != 3 && type != 4)) continue;
            int64_t start = begin + le<uint32_t>(table, i + 6);
            require(start + n + 6 <= pos, "INSV record outside trailer");
            auto hdr = chunk(start + n, 6);
            require(hdr[0] == table[i + 1] && hdr[1] == table[i] && le<uint32_t>(hdr, 2) == n,
                    "INSV index/header mismatch");
            require(index.emplace(type, std::make_pair(start, n)).second,
                    "multiple IMU or metadata segments");
        }
    }
    std::string record(int id, uint32_t stride, size_t limit) {
        auto [p, n] = index[id];
        require(n && n <= limit && n % stride == 0,
                "missing or malformed INSV metadata, IMU or exposure record");
        return chunk(p, n);
    }
};

uint64_t varint(Bytes& b) {
    uint64_t value = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        uint8_t c = le<uint8_t>(b, 0);
        b.remove_prefix(1);
        require(shift < 63 || c <= 1, "overflow in INSV varint");
        value |= uint64_t(c & 127) << shift;
        if (!(c & 128)) return value;
    }
    throw std::runtime_error("invalid INSV varint");
}

// Length-delimited values are views into the original metadata record. Ignore
// unknown fields by their wire type, including embedded messages and fixed32.
struct Fields {
    std::map<unsigned, uint64_t> number;
    std::map<unsigned, Bytes> blob;
    explicit Fields(Bytes b) {
        while (!b.empty()) {
            const uint64_t key = varint(b);
            require(key >= 8 && key <= UINT32_MAX, "invalid INSV metadata key");
            unsigned id = key >> 3;
            uint64_t n;
            switch (key & 7) {
            case 0:
                number[id] = varint(b);
                continue;
            case 1:
                n = 8;
                break;
            case 2:
                n = varint(b);
                break;
            case 5:
                n = 4;
                break;
            default:
                throw std::runtime_error("unknown INSV metadata wire type");
            }
            require(n <= b.size(), "truncated INSV metadata");
            blob[id] = b.substr(0, n);
            b.remove_prefix(n);
        }
    }
};

std::array<Lens, 2> calibration(Bytes offset, Fields crop, int side) {
    std::istringstream in{std::string(offset)};
    std::array<double, 56> fields;
    for (auto& d : fields) {
        std::string part;
        require(bool(std::getline(in, part, '_')), "short V6 lens calibration");
        size_t n;
        d = std::stod(part, &n);
        require(n == part.size() && std::isfinite(d), "bad V6 calibration number");
    }
    require(fields[0] == 2 && in.eof() && side >= 2, "expected dual V6 calibration");
    std::array<Lens, 2> lenses;
    for (int i = 0; i < 2; ++i) {
        const auto* v = &fields[1 + 27 * i];
        require(v[26] == 113 && v[0] == 2 && v[24] == 2 * v[25] && v[25] > 1 && v[1] > 0 && v[2] > 0,
                "unsupported V6 lens type or dimensions");
        double dst = crop.number[3] ? double(crop.number[3]) : v[25];
        require(dst > 1 && dst <= v[25] &&
                    (!crop.number[1] || (crop.number[1] == v[25] && crop.number[2] == v[25] &&
                                         crop.number[4] == dst && !crop.number[5] && !crop.number[6])),
                "expected centered square lens crop");
        double scale = (side - 1) / (dst - 1), margin = (v[25] - dst) / 2;
        auto& lens = lenses[i];
        auto& k = lens.projection;
        k[0] = (v[3] - v[25] * i - margin) * scale;
        k[1] = (v[4] - margin) * scale;
        std::copy_n(v + 11, 13, k.begin() + 2);
        k[16] = k[17] = side;
        k[18] = v[1] * scale;
        k[19] = v[2] * scale;
        k[20] = 1 / k[18];
        k[21] = 1 / k[19];
        k[22] = v[0];
        k[23] = -1 / v[0];
        k[24] = 1;
        lens.crop_side = dst;
        lens.center = {(v[3] - v[25] * i - margin) / dst, (v[4] - margin) / dst};
        auto turn = [](Vec axis, double deg) {
            double a = deg * rad / 2;
            return Quat{axis * std::sin(a), std::cos(a)};
        };
        // Lens coordinates have +z along the optical axis and +y down.
        const Quat mount = i ? Quat{{-.5, -.5, .5}, -.5} : Quat{{.5, -.5, .5}, .5};
        lens.camera = turn({0, 1, 0}, v[6]) * turn({1, 0, 0}, v[5]) * turn({0, 0, 1}, 90 - v[7]) * mount;
    }
    return lenses;
}
} // namespace

Recording read(const std::string& filename, int side) {
    Trailer trailer(filename);
    const auto metadata = trailer.record(1, 1, 16u << 20);
    Fields m(metadata), imu(m.blob[65]);
    require(m.blob[2] == "Insta360 X5" && m.number[62] && m.number[51] == 1 && imu.number[1] && imu.number[2],
            "expected X5 raw 40609 IMU data");
    Recording r;
    r.lenses = calibration(m.blob[111], Fields(m.blob[27]), side);
    require(m.number[131] == 4 || m.number[131] == 3, "unsupported INSV track ordering");
    r.reverse = m.number[131] == 4;
    r.sweep = le<double>(m.blob[25], 0) * 1e-3;
    r.delay = m.number[29] ? le<double>(m.blob[28], 0) * 1e-3 : 0;
    require(std::isfinite(r.delay) && std::abs(r.delay) < 1 && r.sweep >= 0 && r.sweep < 1,
            "invalid scan timing");
    auto gyro = trailer.record(3, 20, 256u << 20);
    r.imu.reserve(gyro.size() / 20);
    const double g = imu.number[2] * rad / 32768, a = imu.number[1] / 32768.;
    for (size_t i = 0; i < gyro.size(); i += 20) {
        auto axis = [&](int j) { return int(le<uint16_t>(gyro, i + 8 + 2 * j)) - 32768; };
        const auto ts = le<uint64_t>(gyro, i) / 1e6;
        require(r.imu.empty() || r.imu.back().time < ts, "non-increasing IMU times");
        r.imu.push_back(
            {{axis(1) * a, -axis(2) * a, axis(0) * a}, {-axis(4) * g, axis(5) * g, -axis(3) * g}, ts});
    }
    auto exposure = trailer.record(4, 16, 64u << 20);
    r.exposure.reserve(exposure.size() / 16);
    const auto first = int64_t(m.number[24]);
    for (size_t i = 0; i < exposure.size(); i += 16) {
        auto us = le<int64_t>(exposure, i);
        if (us < first) continue;
        double sec = le<double>(exposure, i + 8);
        require(sec >= 0 && sec <= 1 && (r.exposure.empty() || r.exposure.back().us < us),
                "invalid exposure sequence");
        r.exposure.push_back({us, sec});
    }
    require(!r.exposure.empty() && r.exposure.front().us == first, "missing exposure anchor for first frame");
    return r;
}
} // namespace insv
