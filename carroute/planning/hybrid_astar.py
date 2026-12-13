"""Hybrid A* 路径规划器（运动学可行 + 避障 + Dubins 解析扩展）。

用于生成 BC 专家示范：给定起始位姿 (x,y,yaw) 与目标位姿，在锥桶障碍物中
规划一条满足自行车运动学（最小转弯半径 rho = L / tan(delta_max)）的无碰路径。

实现要点（经典 Hybrid-State A*）：
  * 状态 (x, y, theta) 栅格化，g 代价 = 弧长，h 代价 = Dubins 距离（无障非完整下界，可采纳）；
  * 运动基元：固定步长 + 若干前轮转角（前进）；
  * 解析扩展：周期性用 Dubins 曲线直连目标，无碰即成功；
  * 碰撞：车体按中心圆（半径 = 半车宽 + 锥桶半径）与锥桶距离判断，与环境一致。
"""
import heapq
import math

import numpy as np

TWOPI = 2.0 * math.pi


def mod2pi(x):
    """把角度归一化到 [0, 2pi)。"""
    return (x + TWOPI) % TWOPI


# ---------------------------------------------------------------------------
# Dubins（仅前进，最小转弯半径 rho）六种词：LSL / LSR / RSL / RSR / RLR / LRL
# ---------------------------------------------------------------------------

def _dubins_cases(d, alpha, beta):
    """归一化坐标系下（rho=1，起点在原点、目标在 (d,0)、起点航向 alpha、目标航向 beta）。

    返回最短候选 (length, t, p, q, word)，t/p/q 为三段长度（弧段为弧度、直线为归一化距离）。
    无可行候选返回 None。
    """
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    best = None

    def put(word, t, p, q):
        nonlocal best
        L = t + p + q
        if best is None or L < best[0]:
            best = (L, t, p, q, word)

    # LSL
    sq = 2.0 + d * d - 2.0 * math.cos(alpha - beta) + 2.0 * d * (sa - sb)
    if sq >= 0.0:
        p = math.sqrt(sq)
        tmp = math.atan2(cb - ca, d + sa - sb)
        put("LSL", mod2pi(-alpha + tmp), p, mod2pi(beta - tmp))
    # RSR
    sq = 2.0 + d * d - 2.0 * math.cos(alpha - beta) + 2.0 * d * (sb - sa)
    if sq >= 0.0:
        p = math.sqrt(sq)
        tmp = math.atan2(ca - cb, d - sa + sb)
        put("RSR", mod2pi(alpha - tmp), p, mod2pi(-beta + tmp))
    # LSR
    sq = -2.0 + d * d + 2.0 * math.cos(alpha - beta) + 2.0 * d * (sa + sb)
    if sq >= 0.0:
        p = math.sqrt(sq)
        tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        put("LSR", mod2pi(-alpha + tmp), p, mod2pi(-beta + tmp))
    # RSL
    sq = -2.0 + d * d + 2.0 * math.cos(alpha - beta) - 2.0 * d * (sa + sb)
    if sq >= 0.0:
        p = math.sqrt(sq)
        tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        put("RSL", mod2pi(alpha - tmp), p, mod2pi(beta - tmp))
    # RLR
    tmp = (6.0 - d * d + 2.0 * math.cos(alpha - beta) + 2.0 * d * (sa - sb)) / 8.0
    if -1.0 <= tmp <= 1.0:
        p = mod2pi(TWOPI - math.acos(tmp))
        t = mod2pi(alpha - math.atan2(ca - cb, d - sa + sb) + p / 2.0)
        q = mod2pi(alpha - beta - t + p)
        put("RLR", t, p, q)
    # LRL
    tmp = (6.0 - d * d + 2.0 * math.cos(alpha - beta) + 2.0 * d * (-sa + sb)) / 8.0
    if -1.0 <= tmp <= 1.0:
        p = mod2pi(TWOPI - math.acos(tmp))
        t = mod2pi(-alpha + math.atan2(ca - cb, d + sa - sb) + p / 2.0)
        q = mod2pi(beta - alpha - t + p)
        put("LRL", t, p, q)
    return best


def dubins_length(s, g, rho):
    """Dubins 最短路径长度（无障下界，用于启发式）。"""
    dx = g[0] - s[0]
    dy = g[1] - s[1]
    D = math.hypot(dx, dy)
    if D < 1e-9:
        return rho * abs(mod2pi(g[2] - s[2]))
    d = D / rho
    theta = math.atan2(dy, dx)
    alpha = mod2pi(s[2] - theta)
    beta = mod2pi(g[2] - theta)
    cand = _dubins_cases(d, alpha, beta)
    return float("inf") if cand is None else rho * cand[0]


def _arc_samples(pose, direction, angle, n):
    x, y, yaw = pose
    cx = x - direction * math.sin(yaw)
    cy = y + direction * math.cos(yaw)
    a0 = math.atan2(y - cy, x - cx)
    pts = []
    for i in range(n + 1):
        frac = i / n
        a = a0 + direction * angle * frac
        pts.append((cx + math.cos(a), cy + math.sin(a), yaw + direction * angle * frac))
    return pts


def _line_samples(pose, length, n):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * length * i / n, y + s * length * i / n, yaw) for i in range(n + 1)]


def _word_points(word, t, p, q, alpha, step_norm):
    pose = (0.0, 0.0, alpha)
    pts = [(0.0, 0.0, alpha)]
    for seg, length in ((word[0], t), (word[1], p), (word[2], q)):
        if length < 1e-9:
            continue
        if seg == "S":
            new = _line_samples(pose, length, max(1, int(length / step_norm)))
        else:
            direction = 1 if seg == "L" else -1
            new = _arc_samples(pose, direction, length, max(1, int(length / step_norm)))
        pts.extend(new[1:])
        pose = new[-1]
    return pts


def dubins_path(s, g, rho, step=0.1):
    """Dubins 路径点集 (N,3)=[x,y,yaw]，失败返回 None。"""
    dx = g[0] - s[0]
    dy = g[1] - s[1]
    D = math.hypot(dx, dy)
    if D < 1e-6:
        return None
    d = D / rho
    theta = math.atan2(dy, dx)
    alpha = mod2pi(s[2] - theta)
    beta = mod2pi(g[2] - theta)
    cand = _dubins_cases(d, alpha, beta)
    if cand is None:
        return None
    _, t, p, q, word = cand
    pts = _word_points(word, t, p, q, alpha, step / rho)
    ct, st = math.cos(theta), math.sin(theta)
    out = np.empty((len(pts), 3), dtype=np.float64)
    for i, (px, py, pyaw) in enumerate(pts):
        X, Y = rho * px, rho * py
        out[i, 0] = s[0] + ct * X - st * Y
        out[i, 1] = s[1] + st * X + ct * Y
        out[i, 2] = mod2pi(pyaw + theta)
    return out


# ---------------------------------------------------------------------------
# Hybrid A* 搜索
# ---------------------------------------------------------------------------

class HybridAStarPlanner:
    def __init__(self, wheelbase=2.5, max_steer_angle=0.6, xy_res=0.25, yaw_res=0.25,
                 step_len=0.5, n_steer=5, clearance=1.2, max_iter=30000,
                 analytic_every=3, goal_xy_tol=0.5, goal_yaw_tol=0.4, turn_radius=None):
        self.L = wheelbase
        self.max_delta = max_steer_angle
        self.rho = turn_radius if turn_radius is not None else wheelbase / math.tan(max_steer_angle)
        self.max_delta = math.atan(self.L / self.rho)
        self.xy_res = xy_res
        self.yaw_res = yaw_res
        self.step_len = step_len
        self.clearance = clearance
        self.max_iter = max_iter
        self.analytic_every = analytic_every
        self.goal_xy_tol = goal_xy_tol
        self.goal_yaw_tol = goal_yaw_tol
        self.steers = np.linspace(-self.max_delta, self.max_delta, n_steer)

    # -- 运动学基元 --
    def _step(self, pose, steer):
        x, y, yaw = pose
        d = self.step_len / self.L * math.tan(steer)
        if abs(d) < 1e-6:
            return (x + self.step_len * math.cos(yaw),
                    y + self.step_len * math.sin(yaw), yaw)
        R = self.step_len / d
        nyaw = yaw + d
        nx = x + R * (math.sin(nyaw) - math.sin(yaw))
        ny = y + R * (math.cos(yaw) - math.cos(nyaw))
        return (nx, ny, mod2pi(nyaw))

    # -- 碰撞（中心圆，与环境一致）--
    def _pose_free(self, pose, obstacles):
        x, y = pose[0], pose[1]
        c = self.clearance
        c2 = c * c
        for ox, oy in obstacles:
            dx = x - ox
            dy = y - oy
            if dx * dx + dy * dy < c2:
                return False
        return True

    def _primitive_free(self, pose, steer, obstacles, n=3):
        # 沿基元采样 n 个点检查（含终点）
        x, y, yaw = pose
        d = self.step_len / self.L * math.tan(steer)
        for i in range(1, n + 1):
            frac = i / n
            dd = d * frac
            if abs(dd) < 1e-6:
                px = x + self.step_len * frac * math.cos(yaw)
                py = y + self.step_len * frac * math.sin(yaw)
                pyaw = yaw
            else:
                R = (self.step_len * frac) / dd
                nyaw = yaw + dd
                px = x + R * (math.sin(nyaw) - math.sin(yaw))
                py = y + R * (math.cos(yaw) - math.cos(nyaw))
                pyaw = nyaw
            if not self._pose_free((px, py, pyaw), obstacles):
                return False
        return True

    def _path_free(self, path, obstacles):
        c2 = self.clearance * self.clearance
        for px, py, _ in path:
            for ox, oy in obstacles:
                dx = px - ox
                dy = py - oy
                if dx * dx + dy * dy < c2:
                    return False
        return True

    # -- 栅格化 --
    def _key(self, pose):
        xi = int(round(pose[0] / self.xy_res))
        yi = int(round(pose[1] / self.xy_res))
        ti = int(round(pose[2] / self.yaw_res))
        return (xi, yi, ti)

    def _is_goal(self, pose, goal):
        dx = pose[0] - goal[0]
        dy = pose[1] - goal[1]
        if dx * dx + dy * dy > self.goal_xy_tol * self.goal_xy_tol:
            return False
        return abs(mod2pi(pose[2] - goal[2])) <= self.goal_yaw_tol

    def _heuristic(self, pose, goal):
        h = dubins_length(pose, goal, self.rho)
        if math.isinf(h):
            h = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
        return h

    # -- 主规划 --
    def plan(self, start, goal, obstacles):
        obstacles = np.asarray(obstacles, dtype=np.float64).reshape(-1, 2)
        start = (float(start[0]), float(start[1]), mod2pi(start[2]))
        goal = (float(goal[0]), float(goal[1]), mod2pi(goal[2]))

        if not self._pose_free(start, obstacles):
            return None

        skey = self._key(start)
        g_score = {skey: 0.0}
        # node_data[key] = (pose, parent_key)
        node_data = {skey: (start, None)}
        counter = 0
        open_heap = [(self._heuristic(start, goal), 0, skey)]
        closed = set()

        while open_heap and counter < self.max_iter:
            f, _, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            closed.add(cur)
            counter += 1
            pose, _ = node_data[cur]

            if self._is_goal(pose, goal):
                return self._reconstruct(node_data, cur)

            # 解析扩展：Dubins 直连
            if counter % self.analytic_every == 0:
                dub = dubins_path(pose, goal, self.rho, step=min(0.1, self.step_len / 2.0))
                if dub is not None and self._path_free(dub, obstacles):
                    base = self._reconstruct(node_data, cur)
                    return np.vstack([base, dub[1:]])

            for steer in self.steers:
                npose = self._step(pose, steer)
                if not self._primitive_free(pose, steer, obstacles):
                    continue
                nkey = self._key(npose)
                if nkey in closed:
                    continue
                ng = g_score[cur] + self.step_len
                if ng < g_score.get(nkey, math.inf):
                    g_score[nkey] = ng
                    node_data[nkey] = (npose, cur)
                    heapq.heappush(open_heap, (ng + self._heuristic(npose, goal), counter, nkey))

        return None

    def _reconstruct(self, node_data, key):
        poses = []
        while key is not None:
            pose, parent = node_data[key]
            poses.append(pose)
            key = parent
        poses.reverse()
        return np.asarray(poses, dtype=np.float64)
