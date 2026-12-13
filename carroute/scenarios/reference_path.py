"""直角转弯参考路径（中心线）构造：直线 → 90° 圆弧 → 直线。"""
import numpy as np


def build_reference_path(entry_len, turn_radius, turn_direction, exit_len, ds=0.1):
    """构造「直线进 → 90° 拐 → 直线出」的参考中心线。

    入口沿 +x（航向 0），随后按 turn_direction 拐 90°：
      - 'left'  逆时针转到航向 +pi/2（出口沿 +y）
      - 'right' 顺时针转到航向 -pi/2（出口沿 -y）

    参数:
      entry_len      入口直道长度 (m)
      turn_radius    转弯半径 (m)
      turn_direction 'left' / 'right'
      exit_len       出口直道长度 (m)
      ds             采样分辨率 (m)

    返回 (path (N,2), tangent_yaw (N,))。
    """
    assert turn_radius > 0.0, "turn_radius 必须 > 0"
    assert turn_direction in ("left", "right")
    dir_ = 1.0 if turn_direction == "left" else -1.0

    # 入口直线：从 (0,0) 沿 +x 到 A=(entry_len,0)
    n_entry = max(2, int(round(entry_len / ds)) + 1)
    s_entry = np.linspace(0.0, entry_len, n_entry)
    entry = np.stack([s_entry, np.zeros_like(s_entry)], axis=1)
    A = np.array([entry_len, 0.0])

    # 圆心 C：A 处切线为 (1,0)，左侧 (0,1)；left 转圆心在左，right 在右
    C = A + dir_ * np.array([0.0, turn_radius])
    r0 = A - C  # 入口点相对圆心的半径向量
    ang0 = float(np.arctan2(r0[1], r0[0]))
    ang1 = ang0 + dir_ * (np.pi / 2.0)
    n_arc = max(3, int(round((np.pi / 2.0) * turn_radius / ds)) + 1)
    angs = np.linspace(ang0, ang1, n_arc)
    arc = C + turn_radius * np.stack([np.cos(angs), np.sin(angs)], axis=1)
    B = arc[-1]

    # 出口直线：从 B 沿出口航向走 exit_len
    exit_yaw = ang1 + dir_ * (np.pi / 2.0)  # 出口切线航向
    exit_yaw = float(np.arctan2(np.sin(exit_yaw), np.cos(exit_yaw)))
    n_exit = max(2, int(round(exit_len / ds)) + 1)
    s_exit = np.linspace(0.0, exit_len, n_exit)
    exit_ = B + np.outer(s_exit, np.array([np.cos(exit_yaw), np.sin(exit_yaw)]))

    # 拼接（去重关节点的重复坐标）
    path = np.vstack([entry[:-1], arc, exit_[1:]])

    # 切向航向用有限差分近似（对小 ds 足够精确）
    tangent = np.diff(path, axis=0)
    yaw = np.arctan2(tangent[:, 1], tangent[:, 0])
    yaw = np.append(yaw, yaw[-1])

    return path, yaw
