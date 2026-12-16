#include "carroute/steering.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace carroute {
namespace {
constexpr double deg_to_rad = 3.14159265358979323846 / 180.;
bool inside(const Grid& g, Point p) {
    return p[0] >= g.x_min && p[0] <= g.x_max && p[1] >= g.y_min && p[1] <= g.y_max;
}
}  // namespace

Window::Window(Grid grid) : grid_(grid) {
    if (!(grid.x_min < grid.x_max && grid.y_min < grid.y_max &&
          std::isfinite(grid.x_max - grid.x_min) && std::isfinite(grid.y_max - grid.y_min)))
        throw std::invalid_argument("Invalid BEV grid");
}

void Window::reset() noexcept {
    history_.clear();
    episode_.reset();
    last_ts_.reset();
    bev.fill(0);
    motion.fill(0);
}

std::string Window::push(const Frame& frame) {
    if (episode_ != frame.episode_id) {
        reset();
        episode_ = frame.episode_id;
    }
    if (last_ts_) {
        if (frame.ts_us <= *last_ts_) return "late";
        const auto gap = static_cast<std::uint64_t>(frame.ts_us) - static_cast<std::uint64_t>(*last_ts_);
        if (gap > 150000) history_.clear();
    }
    last_ts_ = frame.ts_us;
    auto reject = [this](const char* reason) {
        history_.clear();
        return std::string(reason);
    };
    if (frame.pose_ts_us && *frame.pose_ts_us != frame.ts_us) return reject("unsynced");
    const auto& pose = frame.rear_pose_dr;
    for (double v : pose) if (!std::isfinite(v)) return reject("invalid");
    const double yaw = pose[2] * deg_to_rad;
    const double c = std::cos(yaw), s = std::sin(yaw);
    auto local = [&](Point point) -> Point {
        const double dx = point[0] - pose[0], dy = point[1] - pose[1];
        return {dx * c + dy * s, -dx * s + dy * c};
    };
    if (frame.cones_dr.empty()) return reject("empty");
    // Retain only points visible at capture. Reproject original DR points,
    // not quantized cells, into the latest rear-axle frame on each call.
    Frame saved{frame.episode_id, frame.ts_us, pose, {}, frame.pose_ts_us};
    for (const auto& point : frame.cones_dr) {
        if (!std::isfinite(point[0]) || !std::isfinite(point[1])) return reject("invalid");
        if (inside(grid_, local(point))) saved.cones_dr.push_back(point);
    }
    if (saved.cones_dr.empty()) return reject("outside");
    if (history_.size() == 4) history_.erase(history_.begin());
    history_.push_back(std::move(saved));
    if (history_.size() < 4) return "warming_up";

    const double dx = (grid_.x_max - grid_.x_min) / 96;
    const double dy = (grid_.y_max - grid_.y_min) / 96;
    bev.fill(0);
    for (std::size_t i = 0; i < 4; ++i) {
        const auto& src = history_[i];
        for (const auto& point : src.cones_dr) {
            const auto xy = local(point);
            if (!inside(grid_, xy)) continue;
            const int row = std::clamp(int((grid_.x_max - xy[0]) / dx), 0, 95);
            const int col = std::clamp(int((xy[1] - grid_.y_min) / dy), 0, 95);
            bev[(i * 96 + row) * 96 + col] = 1.f;
        }
        const auto& prior = src.rear_pose_dr;
        const auto offset = local({prior[0], prior[1]});
        const double angle = prior[2] * deg_to_rad - yaw;
        motion[i*5] = static_cast<float>(offset[0]);
        motion[i*5+1] = static_cast<float>(offset[1]);
        motion[i*5+2] = static_cast<float>(std::sin(angle));
        motion[i*5+3] = static_cast<float>(std::cos(angle));
        motion[i*5+4] = static_cast<float>((src.ts_us - frame.ts_us) * 1e-6);
    }
    for (float v : motion) if (!std::isfinite(v)) return reject("invalid");
    return "ok";
}
}  // namespace carroute
