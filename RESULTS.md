> 历史记录。下文使用旧圆弧布局和旧出生点，不能用作严格直角弯成绩。当前结果见 [README](README.md) 和 [验收报告](results/)。

# 实验结果汇总（锥桶直角转弯 · BC + RL）

> 训练硬件：RTX 2060 6GB（CUDA 11.7，torch 2.0.1+cu117）　仿真：CARLA 0.9.15（Town04，四向路口）
> 环境：`turn_radius=5m`、走廊半宽 2.5m、锥桶间距 1.0m、车辆轴距 2.5m、最大前轮角 0.6rad

## 1. 训练（PPO，从 BC 权重热启动，8 并行环境）

| 指标 | 数值 |
|---|---|
| 总步数 | 200,000（13 个 rollout，8 envs） |
| 耗时 | ≈ 5,100 s（GPU，≈ 39 step/s/env，合计 ≈ 150 fps） |
| 回合平均回报 `ep_rew_mean` | -0.15 → **53.7** |
| 回合长度 `ep_len_mean` | 86 → **60** 步 |
| 近似 KL `approx_kl` | 0.02 – 0.05（稳定，无策略崩溃） |
| 探索 std | 0.50 → 0.41 |
| 价值解释方差 `explained_variance` | **0.985** |

曲线见 `artifacts/fig_training.png`，原始数据 `artifacts/rl_train_log.csv`。

## 2. 成功率评估（离线运动学环境，每方向 50 集 = 100 集）

| 策略 | 左转 | 右转 | 总体 | 平均回报(左/右) | 平均步数 | 平均最大侧偏 |
|---|---|---|---|---|---|---|
| BC（CARLA 示范，开环模仿） | 0/50 | 0/50 | **0/100** | -15.1 / -14.7 | 48 / 48 | 1.44 m |
| RL 5 万步（CPU） | 35/50 (70%) | 50/50 (100%) | **85/100** | -0.60 / 52.7 | 156 / 68 | 0.19 m |
| RL 20 万步（GPU） | 50/50 (100%) | 50/50 (100%) | **100/100** | 56.9 / 56.8 | 63 / 54 | 0.09 m |

柱状图见 `artifacts/fig_success.png`，轨迹图 `artifacts/fig_traj.png`，原始数据 `artifacts/eval_report.json`。

**结论**
- 纯 BC 开环模仿在闭环中因分布漂移全部失败 → 必须 BC+RL；
- RL 把左转从 70% 提到 100%、平均侧偏从 0.19m 收敛到 0.09m；
- 5 万步时左转仍有 30% 卡在起点的 timeout（策略未充分探索左转），20 万步后消失。

## 3. CARLA 真实环境评估

| 策略 | 结果 |
|---|---|
| 专家纯跟踪（CARLA 采集） | 左/右转 40/40 成功（`configs/scenario.yaml`，采集 1862 条 transition） |
| BC（CARLA 域） | CARLA 20/20 成功；跨到离线运动学环境 0/100（域差） |
| RL 5 万步 | CARLA 8/20（右转 8/8，左转 0/12） |
| RL 20 万步（GPU） | CARLA 20/20 成功（左 10/10、右 10/10） |

### 3.1 随机场景复现（`scripts/run_scenarios_carla.py`，seed=20241206）

在 CARLA 里随机 10 个「锥桶直角转弯」场景（随机化：左/右方向、转弯半径 5.0–6.0m、走廊半宽 2.4–2.7m、锥桶间距 0.9–1.1m、初始位姿噪声 0.02–0.06），RL 20 万步策略实测：

| 指标 | 结果 |
|---|---|
| 总体成功率 | **9/10（90%）** |
| 左转 | 7/7（100%） |
| 右转 | 2/3（67%，1 例转弯半径 5.43m 时侧碰锥桶 collision） |
| 成功集平均步数 | ≈ 53 步（终点弧长 s≈17–18m，横向偏差 ≈0.4–1.0m） |

轨迹图见 `artifacts/fig_scenarios.png`，逐场景明细 `artifacts/scenarios.json`。

> 专家控制器在同样 10 个随机场景下 10/10（100%），可作为该批场景的「参考上限」。

## 4. 部署开销

| 指标 | 数值 |
|---|---|
| 策略参数量 | 1.33 M |
| 模型文件 | 16.5 MB（`artifacts/rl_carla_gpu.zip`） |
| 单帧推理（CPU，含 numpy→tensor） | **2.16 ms**（≈460 Hz，实时余量充足） |
| 单帧推理（GPU，batch=1） | 7.86 ms（小 batch kernel 启动开销为主，实时控制推荐 CPU 推理） |

## 5. 复现命令

```powershell
# 离线环境：采集专家示范 → BC → RL → 评估 → 出图
python -m scripts.train_bc
python -m carroute.train.rl --config configs/rl.yaml --bc artifacts/bc_carla.pt --checkpoint artifacts/rl_carla_gpu
python -m scripts.eval_report --episodes 50
python -m scripts.plot_results

# CARLA 环境（引擎需先启动，见 README §5）
python -m scripts.collect_carla
python -m scripts.eval_carla --rl artifacts/rl_carla_gpu.zip --episodes 20

# 随机复现 10 个场景（RL 20 万步策略，出图）
python -m scripts.run_scenarios_carla --n 10 --seed 20241206 --policy rl --rl artifacts/rl_carla_gpu.zip --plot
# 同一批场景用专家参考解复现
python -m scripts.run_scenarios_carla --n 10 --seed 20241206 --policy expert --plot
```
