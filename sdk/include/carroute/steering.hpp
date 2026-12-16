#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace carroute {
using Point = std::array<double, 2>;
using Angles = std::array<float, 4>;  // FL, FR, RL, RR. Wheel request degrees, left positive.

struct Frame {
    std::int64_t episode_id{};
    std::int64_t ts_us{};
    std::array<double, 3> rear_pose_dr{};  // x and y in metres, yaw degrees CCW from DR +X
    std::vector<Point> cones_dr;          // unordered centres in the same DR map
    std::optional<std::int64_t> pose_ts_us; // unset only for already synchronized input
};

struct Request {
    std::int64_t episode_id, ts_us;
    std::string status;
    std::optional<Angles> target_deg;
    bool valid() const noexcept { return target_deg.has_value(); }
};

struct Grid {
    double x_min, x_max, y_min, y_max;
};

// One stream per drive. This class also supports independent preprocessing tests.
class Window {
public:
    explicit Window(Grid grid);
    std::string push(const Frame& frame);
    void reset() noexcept;
    std::array<float, 4 * 96 * 96> bev{};
    std::array<float, 4 * 5> motion{};
private:
    Grid grid_;
    std::vector<Frame> history_;
    std::optional<std::int64_t> episode_, last_ts_;
};

// Constructor validates the package, runtime and tensor contract. Inference
// faults clear temporal state and propagate as exceptions to the caller.
class Steering {
public:
    explicit Steering(const std::filesystem::path& package, const std::string& provider = "cpu",
                      const std::string& expected_model_sha256 = "");
    ~Steering();
    Steering(const Steering&) = delete;
    Steering& operator=(const Steering&) = delete;
    Request push(const Frame& frame);
    void reset() noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace carroute
