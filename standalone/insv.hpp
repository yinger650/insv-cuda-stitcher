#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace insv {

struct Vec {
    double x, y, z;
    Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator*(double f) const { return {x * f, y * f, z * f}; }
    double dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
    Vec cross(Vec b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
};
struct Quat {
    Vec v{};
    double w = 1;
    Quat inverse() const { return {v * -1, w}; }
    Quat operator*(Quat b) const { return {b.v * w + v * b.w + v.cross(b.v), w * b.w - v.dot(b.v)}; }
    Vec rotate(Vec a) const {
        const auto t = v.cross(a) * 2;
        return a + t * w + v.cross(t);
    }
};

struct Lens {
    Quat camera;
    std::array<double, 25> projection{};
    std::array<double, 2> center{};
    double crop_side = 0;
};
struct Motion {
    Vec acc, omega;
    double time;
};
struct Exposure {
    int64_t us;
    double seconds;
};
struct Recording {
    std::array<Lens, 2> lenses;
    bool reverse = false;
    double delay = 0, sweep = 0;
    std::vector<Motion> imu;
    std::vector<Exposure> exposure;
};
Recording read(const std::string& filename, int side);

struct Sweep {
    std::array<Quat, 51> rows;
};
class Stabilizer {
    std::vector<double> time;
    std::vector<Quat> pose;
    Quat sample(double seconds) const;

  public:
    explicit Stabilizer(const std::vector<Motion>& imu);
    Sweep at(const Recording& data, size_t frame) const;
};

} // namespace insv
