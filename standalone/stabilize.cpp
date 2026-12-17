// Offline, world-fixed (kStill) attitude solution. All timestamps are seconds.
#include "insv.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace insv {
namespace {
double norm(Vec u) {
    return std::sqrt(u.dot(u));
}
Vec unit(Vec u) {
    const double len = norm(u);
    if (!(len > 1e-10)) throw std::runtime_error("degenerate gravity estimate");
    return u * (1 / len);
}
Quat unit(Quat q) {
    const double n = 1 / std::sqrt(q.v.dot(q.v) + q.w * q.w);
    return {q.v * n, q.w * n};
}
Quat between(Vec a, Vec b) {
    double w = 1 + a.dot(b);
    if (w < 1e-12) {
        const Vec axis = std::abs(a.x) < .9 ? Vec{1, 0, 0} : Vec{0, 1, 0};
        return {unit(a.cross(axis)), 0};
    }
    return unit({a.cross(b), w});
}
Quat increment(Vec rotation) {
    double length = norm(rotation);
    if (length < 1e-10) return unit({rotation * .5, 1});
    return {rotation * (std::sin(.5 * length) / length), std::cos(.5 * length)};
}
double peak(Vec v) {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

// Accumulate a half-second mean and the variance of differences between
// adjacent 50-sample integrals. Freeze the bias while the camera is moving.
class StillBias {
    static constexpr int span = 501, half = 50, span2 = span - 2 * half;
    Vec sums[span + 1]{}, power[span2 + 1]{};
    size_t n = 0;
    Vec bias{};

  public:
    Vec feed(Vec omega) {
        ++n;
        auto sum = [&](size_t ago) -> Vec& { return sums[(n - ago) % (span + 1)]; };
        auto energy = [&](size_t ago) -> Vec& { return power[(n - ago) % (span2 + 1)]; };
        sum(0) = sum(1) + omega;
        if (n > 2 * half) {
            const auto d = (sum(0) + sum(2 * half) - sum(half) * 2) * (1. / (half + 1));
            energy(0) = energy(1) + Vec{d.x * d.x, d.y * d.y, d.z * d.z};
        }
        if (n > span) {
            Vec mean = (sum(0) - sum(span)) * (1. / span);
            if (peak(mean) < .03 && peak(energy(0) - energy(span2)) < 5e-6 * span2) bias = mean;
        }
        return omega - bias;
    }
};

Vec single(Vec v) {
    return {float(v.x), float(v.y), float(v.z)};
}

// Second order Butterworth at 0.02 Hz, forward and backward for zero phase.
// The box stage extends each end with a constant gravity vector.
void lowpass(std::vector<Vec>& gravity, double dt) {
    const double k = std::tan(3.14159265358979323846 * .02 * dt);
    const double d = 1 + std::sqrt(2.) * k + k * k;
    const double a1 = 2 * (k * k - 1) / d, a2 = (1 - std::sqrt(2.) * k + k * k) / d, b = k * k / d;
    for (int pass = 0; pass < 2; ++pass) {
        Vec z1 = gravity.front() * (1 - b), z2 = gravity.front() * (b - a2);
        for (auto& x : gravity) {
            auto y = x * b + z1;
            z1 = x * (2 * b) - y * a1 + z2;
            z2 = x * b - y * a2;
            x = y;
        }
        std::reverse(gravity.begin(), gravity.end());
    }
}
} // namespace

Stabilizer::Stabilizer(const std::vector<Motion>& imu) {
    if (imu.size() < 5) throw std::runtime_error("insufficient IMU samples");
    const size_t n = imu.size() - 2;
    const double dt = (imu.back().time - imu.front().time) / (imu.size() - 1);
    if (!(dt > .0001 && dt < .01)) throw std::runtime_error("unsupported IMU sample interval");
    StillBias bias;
    for (size_t i = 0; i < std::min<size_t>(2000, imu.size()); ++i)
        bias.feed(imu[i].omega);
    time.resize(n);
    pose.resize(n);
    std::vector<Vec> integral(n);
    Vec last{};
    for (size_t i = 0; i < n; ++i) {
        auto& a = imu[i];
        auto m = imu[i + 1];
        auto& b = imu[i + 2];
        if ((m.omega - a.omega).dot(m.omega - b.omega) > 2 * 25 * 25) {
            m.omega = (a.omega + b.omega) * .5;
            m.acc = (a.acc + b.acc) * .5;
        }
        if (!i) {
            time[0] = m.time;
            last = m.omega;
            continue;
        }
        auto w = bias.feed(m.omega);
        auto step = increment((last + w) * (-.5 * (m.time - a.time)));
        pose[i] = unit(step * pose[i - 1]);
        time[i] = (m.time + a.time) * .5 + .001;
        if (time[i] <= time[i - 1]) throw std::runtime_error("invalid IMU clock");
        integral[i] = integral[i - 1] + pose[i].inverse().rotate(m.acc);
        last = w;
    }

    // Estimate gravity in a common inertial basis, then parallel-transport
    // the horizon along its path without adding a heading correction.
    const size_t h = std::min(size_t(5 / dt), (n - 1) / 2);
    std::vector<Vec> gravity(n);
    for (size_t i = h; i < n - h; ++i) {
        auto sum = single(integral[i + h] - integral[i - h]);
        gravity[i] = single(unit(sum));
    }
    std::fill_n(gravity.begin(), h, gravity[h]);
    std::fill(gravity.end() - h, gravity.end(), gravity[n - h - 1]);
    if (n > 2 * h + 3) lowpass(gravity, dt);
    Vec previous{0, 0, -1};
    Quat level;
    for (size_t i = 0; i < n; ++i) {
        auto g = unit(single(gravity[i]));
        level = unit(between(previous, g) * level);
        pose[i] = unit(pose[i] * level);
        previous = g;
    }
}

Quat Stabilizer::sample(double when) const {
    auto it = std::lower_bound(time.begin(), time.end(), when);
    if (it == time.begin()) return pose.front();
    if (it == time.end()) return pose.back();
    auto i = it - time.begin();
    double t = (when - time[i - 1]) / (time[i] - time[i - 1]);
    auto a = pose[i - 1], b = pose[i];
    double dot = a.v.dot(b.v) + a.w * b.w;
    double l = 1 - t, r = t;
    if (std::abs(dot) < .9999999999999998) {
        double angle = std::acos(std::abs(dot)), scale = 1 / std::sin(angle);
        l = std::sin(angle * l) * scale;
        r = std::sin(angle * r) * scale;
    }
    r = std::copysign(r, dot);
    return {a.v * l + b.v * r, a.w * l + b.w * r};
}

Sweep Stabilizer::at(const Recording& rec, size_t frame) const {
    if (frame >= rec.exposure.size()) throw std::runtime_error("missing frame exposure");
    const auto& e = rec.exposure[frame];
    const double midpoint = e.us / 1e6 + rec.delay - e.seconds * .5;
    if (midpoint < time.front() - .025 || midpoint > time.back() + .025)
        throw std::runtime_error("video and IMU timelines do not overlap");
    Sweep s;
    for (int i = 0; i <= 50; ++i)
        s.rows[i] = sample(midpoint + rec.sweep * (i - 25) / 50);
    return s;
}
} // namespace insv
