// Synthetic CPU-only checks. The fixture contains no video or camera capture.
#include "insv.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace insv;
#ifdef INSV_TEST_GPU
void gpu_test(const Recording& r);
#endif
namespace {
void expect(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
template <class F> void rejects(F test) {
    try {
        test();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("accepted malformed recording");
}

template <class T> std::string bytes(T n) {
    return {reinterpret_cast<const char*>(&n), sizeof(n)};
}
std::string number(uint64_t n) {
    std::string out;
    while (n >= 128) {
        out.push_back(char(128 | (n & 127)));
        n >>= 7;
    }
    out.push_back(char(n));
    return out;
}
std::string field(unsigned id, uint64_t n) {
    return number(8 * id) + number(n);
}
std::string field(unsigned id, const std::string& data) {
    return number(8 * id + 2) + number(data.size()) + data;
}
std::string fixed(unsigned id, double n) {
    return number(8 * id + 1) + bytes(n);
}

std::string fixture(int order) {
    std::string offset = "2";
    for (int k = 0; k < 2; ++k) {
        offset += "_2_1500_1490_" + std::to_string(1000 + 2000 * k) + "_1000";
        for (int i = 5; i <= 23; ++i)
            offset += "_0";
        offset += "_4000_2000_113";
    }
    offset += "_0";
    auto metadata = field(2, "Insta360 X5") + field(24, 20000) + fixed(25, 10) +
                    field(27, field(1, 2000) + field(2, 2000) + field(3, 1984) + field(4, 1984)) +
                    fixed(28, 1.5) + field(29, 1) + field(51, 1) + field(62, 1) +
                    field(65, field(1, 32) + field(2, 2000)) + field(111, offset) + field(131, order) +
                    field(200, "unknown field");
    std::string imu, exposures;
    for (uint64_t i = 0; i < 60; ++i) {
        imu += bytes(i * 1000) + bytes(uint16_t(32768 - 1024));
        for (int j = 0; j < 5; ++j)
            imu += bytes(uint16_t(32768));
    }
    for (uint64_t i = 0; i < 3; ++i)
        exposures += bytes(i * 20000) + bytes(.01);
    std::string records, index;
    auto append = [&](char type, const std::string& data) {
        auto len = bytes(uint32_t(data.size()));
        index += type + std::string(1, 0) + len + bytes(uint32_t(records.size()));
        records += data + char(0) + type + len;
    };
    append(1, metadata);
    append(3, imu);
    append(4, exposures);
    return records + index + std::string(2, 0) + bytes(uint32_t(index.size())) + std::string(32, 0) +
           bytes(uint32_t(records.size() + index.size() + 78)) + bytes(uint32_t(3)) +
           "8db42d694ccc418790edff439fe026bf";
}

void parser(const std::string& path) {
    auto load = [&](const std::string& data, int side = 2880) {
        std::ofstream(path, std::ios::binary) << data;
        return read(path, side);
    };
    for (int side : {2880, 3840})
        for (int order : {3, 4}) {
            auto r = load(fixture(order), side);
            expect(r.reverse == (order == 4), "track order");
            expect(r.imu.size() == 60 && r.imu[5].acc.z == -1 && r.imu[5].omega.x == 0, "IMU scaling");
            expect(r.exposure.size() == 2 && r.exposure[0].us == 20000, "exposure pre-roll");
            expect(std::abs(r.delay - .0015) < 1e-10 && std::abs(r.sweep - .01) < 1e-10, "scan timing");
            for (const auto& lens : r.lenses) {
                expect(lens.center[0] == .5 && lens.center[1] == .5, "sensor centre");
                expect(std::abs(lens.projection[0] - 992. * (side - 1) / 1983) < 1e-9, "pixel scaling");
            }
            Stabilizer filter(r.imu);
            expect(filter.at(r, 0).rows[25].w == 1, "static horizon");
            rejects([&] { filter.at(r, 2); });
        }
#ifdef INSV_TEST_GPU
    gpu_test(load(fixture(3), 1024));
    std::cout << "CUDA hemisphere, motion, seam and pitch tests passed.\n";
#endif
    rejects([&] { load("invalid"); });
    rejects([&] { load(fixture(9)); });
    auto damaged = fixture(3);
    damaged[damaged.size() - 78 - 30 + 2] = char(255);
    rejects([&] { load(damaged); });
    damaged = fixture(3);
    damaged.back() = 'X';
    rejects([&] { load(damaged); });
}

void motion() {
    Recording r;
    r.sweep = .012;
    r.delay = .003;
    r.exposure = {{2000000, .004}};
    for (int i = 0; i <= 4000; ++i)
        r.imu.push_back({{0, 0, -1}, {0, 0, .8}, i * .001});
    auto result = Stabilizer(r.imu).at(r, 0);
    for (int j = 0; j <= 50; ++j) {
        const auto q = result.rows[j];
        double angle = 2 * std::atan2(q.v.z, q.w);
        double seconds = 2. + r.delay - .002 + (j - 25) * r.sweep / 50 - .0015;
        expect(std::abs(angle + .8 * seconds) < 1e-8, "rolling-shutter yaw");
        expect(std::abs(q.v.x) + std::abs(q.v.y) < 1e-12, "unexpected tilt");
    }
    for (auto& m : r.imu) {
        m.acc = {0, 1, 0};
        m.omega = {};
    }
    auto down = Stabilizer(r.imu).at(r, 0).rows[25].rotate({0, 0, -1});
    expect(std::abs(down.y - 1) < 1e-12, "level rotated camera");
    r.exposure[0].us = 9000000;
    rejects([&] { Stabilizer(r.imu).at(r, 0); });
    r.imu.clear();
    rejects([&] { Stabilizer filter(r.imu); });
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 2 || std::filesystem::exists(argv[1])) return 2;
    try {
        parser(argv[1]);
        motion();
        std::filesystem::remove(argv[1]);
        std::cout << "INSV parser, calibration, exposure and attitude tests passed.\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
