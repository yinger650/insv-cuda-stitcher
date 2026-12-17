#include "render_stitch.cuh"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

unsigned bits(float value) {
    unsigned word;
    std::memcpy(&word, &value, sizeof(word));
    return word;
}

void check_axis(x5::AxisSample sample, x5::AxisRange range, unsigned code) {
    require(range.low == sample.low && range.high == sample.high, "map indices changed");
    require(range.base + code * range.step == bits(sample.weight), "weight bits changed");
}

void check_table(const std::vector<x5::AxisSample>& a, const std::vector<x5::AxisSample>& b) {
    require(a.size() == b.size(), "fallback table size changed");
    for (size_t i = 0; i < a.size(); ++i) {
        require(a[i].low == b[i].low && a[i].high == b[i].high && bits(a[i].weight) == bits(b[i].weight),
                "fallback table changed");
    }
}

void compare(const std::vector<float4>& geometry, int width, int height, int mw, int mh, bool compact) {
    const auto old = x5::prepare_footprints(geometry, width, height, mw, mh);
    const auto plan = x5::prepare_footprints(geometry, width, height, mw, mh, true);
    require(plan.selectors.size() == geometry.size(), "selector count changed");
    if (!compact) {
        require(plan.ranges.empty() && old.selectors == plan.selectors, "incorrect fallback selectors");
        check_table(old.columns, plan.columns);
        check_table(old.rows, plan.rows);
        return;
    }
    require(plan.ranges.size() == size_t(width + height) && plan.columns.empty() && plan.rows.empty(),
            "expected one compact range per axis position");
    for (size_t i = 0; i < geometry.size(); ++i) {
        const size_t x = i % width, y = i / width;
        const unsigned code = plan.selectors[i], index = old.selectors[i];
        check_axis(old.columns[8 * x + (index & 7)], plan.ranges[x], code & 15);
        check_axis(old.rows[4 * y + (index >> 3)], plan.ranges[width + y], code >> 4);
    }
}

}  // namespace

int main(int argc, char** argv) try {
    require(argc <= 2, "usage: test_projection_ranges [draw-1-geometry.float4]");
    // An exact code of 15 fits. Code 16 with unit GCD must keep the original table.
    const auto column = [](int last) {
        std::vector<float4> geometry;
        for (int i : {0, 1, last}) geometry.push_back(make_float4(0, 0, 0.25f + i * 0x1p-24f, 0.5f));
        return geometry;
    };
    compare(column(15), 1, 3, 2, 2, true);
    compare(column(16), 1, 3, 2, 2, false);
    // A row crossing a vertical cell boundary must also fall back.
    compare({make_float4(0, 0, 0, 0), make_float4(0, 0, 1, 1)}, 2, 1, 2, 2, false);
    compare({make_float4(0, 0, 0, 0), make_float4(0, 0, 1, 0)}, 2, 1, 2, 2, true);
    if (argc == 2) {
        std::vector<float4> geometry(1920 * 960);
        std::ifstream input(argv[1], std::ios::binary);
        require(input.read(reinterpret_cast<char*>(geometry.data()), geometry.size() * sizeof(float4)) &&
                input.peek() == std::char_traits<char>::eof(), "invalid geometry size");
        compare(geometry, 1920, 960, 200, 100, true);
        std::printf("All %zu projection footprints match the original indices and FP32 weights.\n", geometry.size());
    }
    std::puts("Projection range and fallback tests passed.");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
