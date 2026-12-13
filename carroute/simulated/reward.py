"""奖励函数与终止判定（纯函数，无 CARLA 依赖，便于单测）。"""
import numpy as np


def compute_reward(prev_s, s, lateral, yaw_err, speed, v_target, collided,
                   prev_steer, steer, w):
    """计算单步奖励及其分量。

    参数:
      prev_s, s   上一步/当前沿参考路径弧长
      lateral     当前横向偏移（左正）
      yaw_err     航向误差（相对路径切线，弧度，已归一化）
      speed       当前车速 (m/s)
      v_target    目标车速 (m/s)
      collided    是否碰撞（碰桶/碰其他）
      prev_steer, steer  上一步/当前转向命令（用于平滑项）
      w           权重 dict（k_progress/k_lateral/k_heading/k_speed/k_smooth/k_collision/k_step）

    返回 (reward 标量, comps dict)。
    """
    comps = {
        "progress": w["k_progress"] * (s - prev_s),
        "lateral": -w["k_lateral"] * abs(lateral),
        "heading": -w["k_heading"] * abs(yaw_err),
        "speed": -w["k_speed"] * abs(speed - v_target),
        "smooth": -w["k_smooth"] * abs(steer - prev_steer),
        "collision": (-w["k_collision"]) if collided else 0.0,
        "step": -w["k_step"],
    }
    reward = float(sum(comps.values()))
    return reward, comps


def check_termination(s, lateral, collided, step, cfg, goal_arclength, max_steps):
    """判定是否终止。

    返回 (done, success, reason)。
    reason: 'collision' / 'success' / 'off_course' / 'timeout' / None。
    """
    if collided:
        return True, False, "collision"
    if s >= goal_arclength - cfg.get("goal_margin", 1.0):
        return True, True, "success"
    if abs(lateral) > cfg["max_lateral"]:
        return True, False, "off_course"
    if step >= max_steps:
        return True, False, "timeout"
    return False, False, None
