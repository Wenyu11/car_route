import numpy as np


class PISpeedController:
    def __init__(self, target_speed=3.0, kp=1.0, ki=0.1, dt=0.1, max_u=1.0):
        self.target = target_speed
        self.kp = kp
        self.ki = ki
        self.dt = dt
        self.max_u = max_u
        self.integral = 0.0

    def control(self, speed):
        """返回 throttle/brake 组合值 ∈ [-1,1]。"""
        err = self.target - speed
        self.integral = float(np.clip(self.integral + err * self.dt, -2.0, 2.0))
        u = self.kp * err + self.ki * self.integral
        return float(np.clip(u, -self.max_u, self.max_u))
