> 旧版 BEV 训练笔记。环境路径、命令、旧权重和成绩仅作历史记录。严格直角场景请使用[当前说明](../README.md)。

# CarRoute — 锥桶车辆直角转弯仿真（BC + RL 规划器）

基于 CARLA 的锥桶直角转弯仿真场景，训练一个**端到端规划器**（输入锥桶坐标 + 自车状态，
直接输出转向/油门刹车），采用业内成熟的 **BC（行为克隆）+ RL（强化学习，PPO 从 BC 热启动）**
范式，参考 *Learning by Cheating (LbC, CoRL 2020)* 与 *Roach (RAL 2022)* 的「专家示范 → 模仿 →
强化」三阶段思路。

> 定位：只做**策略层（规划器）**。感知已由上游模块完成，本项目的输入就是感知产出的
> **锥桶坐标（ego 系）+ 自车状态**，不在此复现检测/跟踪。

---

## 1. 架构

```
锥桶坐标(ego系) ──► BEV 栅格化(96×96) ──► BevEncoder(CNN) ─┐
自车状态[v,steer,throttle] ────────────► StateEncoder(MLP) ─┤► 动作 [steer, throttle/brake]∈[-1,1]
```

- **观测**：`{"bev": (1,96,96) 占据图, "state": [v/vmax, steer, throttle]}`
- **动作**：连续 `[steer∈[-1,1], throttle/brake∈[-1,1]]`（>0 油门、<0 刹车）
- **奖励**：进度 +1 / 横向偏移 -1 / 航向误差 -0.5 / 速度偏差 -0.1 / 转向平滑 -0.1 /
  碰撞 -10 / 步长 -0.01 / 成功 +50；终止 = 成功 / 碰撞 / 冲出走廊 / 超时
- **sim2real 噪声**：锥桶坐标叠加 σ 噪声、漏检、量程 20m、FOV（见 `configs`）

三阶段训练（`carroute/train/`）：
1. **专家示范** `data/collect.py`：纯跟踪（pure-pursuit）+ PI 速度在环境里 rollout（离线/CARLA 统一）
2. **BC** `train/bc.py`：`build_model` 构造策略（bev_cnn / mlp / gru 可切），MSE 回归专家动作
3. **RL** `train/rl.py`：SB3 `PPO(MultiInputPolicy)`，特征提取器从 BC 权重**热启动**
4. **DAgger** `train/dagger.py`：策略 rollout + 专家重标注，聚合增广后重训 BC

五大模块：
- `model` 策略架构（`--arch bev_cnn|mlp|gru`，`configs/model.yaml`）
- `train` 训练方法（BC / RL / DAgger，`train/registry.py`）
- `eval` 评估（MSE/MAE/RMSE/R² + 闭环成功率 + 曲线图）
- `simulated` 仿真（车型 / 场景预设 / 双后端 kinematic|carla）
- `data` 数据管理（训练/DAgger 增广/实车三类分区 + 统一 schema）

---

## 2. 目录结构

```
carroute/
  common/       config.py(默认配置)  geometry.py(几何)  registry.py(注册表基类)
  model/        base.py(策略接口)  registry.py(bev_cnn/mlp/gru)  bev_cnn.py  mlp.py  gru.py
                features.py(SB3 特征提取器)
  train/        base.py(Trainer 接口)  registry.py(bc/rl/dagger)  bc.py  rl.py  dagger.py  callbacks.py
  eval/         metrics.py(MSE/MAE/RMSE/R²)  runner.py(统一评估)  report.py(JSON)  plot.py(曲线图)
  simulated/    scenario.py  sensor.py  reward.py  kinematic_env.py  carla_backend.py
                server.py  carla_env.py  reference_path.py  controller.py  collect_demo.py
                vehicle.py(车型注册表)  scenarios.py(场景预设)  registry.py(后端工厂)  history.py(时序观测)
  data/         schema.py  dataset.py  store.py  collect.py  ingest_real.py
configs/        scenario.yaml  bc.yaml  rl.yaml  eval.yaml  model.yaml  dagger.yaml
scripts/       smoke.py(离线冒烟)  train_bc.py(BC基线)  debug_expert.py(专家跟踪诊断)
               collect_carla.py(CARLA采集示范)  eval_carla.py(CARLA评估)  test_env_expert.py(专家端到端)
               eval_report.py(批量评估出 JSON)  plot_results.py(出效果图)  eval_carla_traj.py(CARLA轨迹)
               run_scenarios_carla.py(随机场景复现)  run_offline.ps1  install_carla.ps1  run_server.ps1  smoke_carla.py
tests/         无 pytest 依赖的单测（python -m tests.run_all，60 项）
data/          数据根目录（raw/{training,dagger,real}/ + processed/ + manifest.json）
artifacts/     模型/图表/日志（不入库）
```

---

## 3. 环境说明（本机）

- 工作目录 `D:\CarRoute`
- Python 3.9，项目虚拟环境 `.venv\Scripts\python.exe`：已装 `torch 2.0.1+cu117`（CUDA 可用）、
  `stable-baselines3 2.0.0`、`gymnasium 0.28.1`、numpy、opencv-python、carla 0.9.15
- 系统 `D:\Python39\python.exe` 仅有 `torch 1.12.0+cpu`（无 gymnasium/SB3），
  跑本项目请统一用 `.venv`
- 网络：仅 aliyun pip 源可用；**github / carla 官方源被阻断**，故 CARLA 需用户提供包

---

## 4. 快速开始（离线，无需 CARLA）

1. 创建 venv 并装依赖（首次）：
   ```powershell
   D:\Python39\python.exe -m venv --system-site-packages .venv
   .venv\Scripts\python.exe -m pip install "stable-baselines3==2.0.0" "gymnasium==0.28.1" pyyaml opencv-python -i http://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
   ```
2. 跑单测：
   ```powershell
   .venv\Scripts\python.exe -m tests.run_all      # 或 D:\Python39\python.exe -m tests.run_all
   ```
3. 离线冒烟（小规模跑通 采集→BC→RL→评估 全链路）：
   ```powershell
   .venv\Scripts\python.exe -m scripts.smoke
   ```
4. 完整离线训练 + 评估：
   ```powershell
   powershell -File scripts/run_offline.ps1
   ```

---

## 5. 接入 CARLA（0.9.15，本机已跑通）

本机已完整接入 CARLA 0.9.15 并跑通端到端（服务端解压到
`carla_0.9.15\WindowsNoEditor\`）。要点与踩坑：

1. **客户端 wheel**：用户包的 `PythonAPI/carla/dist/` 只有 cp37 wheel，本机 Python 3.9 装不上。
   改从 aliyun 镜像装 cp39 wheel：
   ```powershell
   .venv\Scripts\python.exe -m pip install --no-deps --force-reinstall ^
     http://mirrors.aliyun.com/pypi/packages/65/26/5bff24e0cd2e5dfc10c2c3e505efba2ebdd2a32881ca55fd118e6b38f59c/carla-0.9.15-cp39-cp39-win_amd64.whl
   ```

2. **第三方注入导致崩溃/卡死**（本机 Alienware，必须处理）：
   - Nahimic 音频 OSD：停用服务 `NahimicService`、计划任务 `NahimicSvc32Run`/`NahimicSvc64Run`/`NahimicTask32`，
     并把 `C:\ProgramData\A-Volute\DellInc.AlienwareSoundCenter\Modules\ScheduledModules\{,x64}\NahimicOSD.dll`
     等注入 DLL 改名 `.disabled`（否则引擎崩于 NahimicOSD.dll 0xc0000005）。
   - NVIDIA GeForce Experience 覆盖层：停用 `NvContainerLocalSystem`（`NVIDIA Share.exe`/`nvsphelper64.exe`
     注入 GFN 运行时会让引擎运行数分钟后无日志「干净退出」）。
   - 搜狗输入法 TSF 也会注入，但实测不影响。

3. **必须用窗口模式**（机器有显示器）。离屏 `-RenderOffScreen` 与 `-nullrhi` 在本 Shipping 构建
   首启 shader 编译阶段卡死或崩（ntdll.dll）。启动命令：
   ```powershell
   .\carla_0.9.15\WindowsNoEditor\CarlaUE4-Win64-Shipping.exe `
     -carla-rpc-port=2000 -quality-level=Low -windowed -ResX=800 -ResY=600 -dx11 -nosound
   ```
   引擎进程是 `CarlaUE4-Win64-Shipping.exe`（`CarlaUE4.exe` 只是 193KB 启动器）。

4. **0.9.15 cp39 客户端 API 局限**（已按此适配 `server.py`，默认纯异步模式）：
   `get_world()` 世界就绪前抛空 `RuntimeError`；`get_map()`/`apply_settings()` 恒抛空 `RuntimeError`
   且 `apply_settings` 会触发世界重载（actors 归零 ~20s）——所以**绝不调用 apply_settings**。

5. **坐标系实测结论**（已写入 `carroute/simulated/carla_backend.py`）：`CARLA_Y_SIGN=-1.0`、
   `CARLA_YAW_SIGN=-1.0`，且 `carla_env.py` 里 steering 取反（planner +steer=左转，CARLA +steer=右转）。

6. **场景 spawn 点**（`carroute/common/config.py` 的 `carla.spawn_origin`，默认 `{x:500,y:179,yaw:90}`）：Town04 原点 (0,0) 是建筑，
   已用 `scripts/find_4way.py` 实测找到四向路口 **CARLA (500,-190)**，场景原点放路口以南 11m
   （规划坐标 `(500,179)`、`yaw=90` 朝北驶入），左右转各 18m 开放。左转需四向路口——
   单侧支路的 T 字口只能右转。

7. **走廊半宽**：`corridor_half_width` 已从 1.75 加宽到 **2.5**（CARLA 实车模型3 转弯时前角
   外摆 ~1.4m，1.75 会碰外侧锥桶）。

CARLA 环境 `carroute/simulated/carla_env.py` 与离线 `carroute/simulated/kinematic_env.py` 实现**同一 gymnasium 接口**，
离线验证通过的训练代码可直接切换 CARLA 后端（仅物理引擎不同）。CARLA 专用脚本：
`scripts/collect_carla.py`（采集示范）、`scripts/eval_carla.py`（评估 BC/RL 策略）。

---

## 6. 坐标系约定

- **规划器**：右手系，`x` 东、`y` 北、`z` 上；`yaw` 弧度、逆时针、0 = 东(+x)；
  ego 系 `x` 前、`y` 左（ISO 8855）。
- **CARLA**：Unreal 左手系；换算集中在 `carroute/simulated/carla_backend.py`，
  装好 CARLA 跑冒烟后按实测校准 `CARLA_Y_SIGN`/`CARLA_YAW_SIGN`。

## 7. sim2real 提示

- 训练时已叠加锥桶检测噪声（σ、漏检、量程、FOV），仿真学到的策略对实车点云更鲁棒。
- 动作量纲（steer 归一化、throttle/brake 归一化）、`max_steer_angle`、`wheelbase` 等
  车辆几何现由 `configs/*.yaml` 的 `vehicle.type` 选择（`simulated/vehicle.py` 注册表，
  也可在 `env` 段显式覆盖），实车落地时按车况标定即可。
- 实车部署时，把感知模块输出的锥桶坐标 + 自车状态按同样归一化喂给训练好的
  `ActionNet`（或 RL 策略），即可直接输出控制指令。

## 8. 已验证结果

**离线环境**（纯 numpy 运动学模型，非 CARLA）：

| 项目 | 结果 |
| --- | --- |
| 单元测试 | 60/60 通过（含 model/train/eval/simulated/data 五模块新测试） |
| 专家控制器（纯跟踪+PI，左/右转） | 各 10/10 完成 |
| BC（40 集示范 + 50 epochs） | 评估 50/50 成功，平均回报 60.6 |

**CARLA 0.9.15 端到端**（Town04 四向路口，左/右直角转弯）：

| 项目 | 结果 |
| --- | --- |
| 专家控制器（纯跟踪+PI） | 左/右转均成功（终态 yaw≈∓90°） |
| 专家示范采集 | 40/40 完成，1862 transitions |
| BC（40 集示范 + 100 epochs） | CARLA 评估 **20/20 成功**（左/右转各半） |
| RL（PPO，BC 全网络热启动，5 万步演示预算） | 离线 92/100；CARLA 右转 8/8、左转待加预算 |
| **RL（PPO，BC 全网络热启动，20 万步 GPU）** | 离线 **100/100**（左 50/50、右 50/50），平均回报 56.9/56.8 |

**离线成功率对比**（每方向 50 集，`artifacts/eval_report.json` + `artifacts/fig_success.png`）：

| 策略 | 左转 | 右转 | 总体 | 平均最大侧偏 |
| --- | --- | --- | --- | --- |
| BC（仅 CARLA 域示范，开环） | 0% | 0% | **0%** | 1.44 m |
| RL 5 万步（CPU） | 70% | 100% | **85%** | 0.19 m |
| RL 20 万步（GPU） | 100% | 100% | **100%** | 0.09 m |

> 完整数据（训练曲线、成功率、轨迹图、推理耗时、复现命令）见 **[RESULTS.md](RESULTS.md)**。
> 效果图：`artifacts/fig_training.png`（训练曲线）、`artifacts/fig_success.png`（成功率对比）、
> `artifacts/fig_traj.png`（左右转轨迹，按车速着色）。
> 推理开销：策略 1.33M 参数、模型 16.5MB、CPU 单帧 2.16ms / GPU 7.86ms（batch=1）。

> RL 说明（BC→RL 热启动的关键）：`carroute/train/rl.py` 的 `warmstart` 把 BC 的**特征提取器 +
> 动作头 + 价值函数**一起复制进 PPO（`net_arch` 与 `ActionNet.head` 对齐，末层 Tanh 由 SB3 的
> TanhBijector 承担），并把 `log_std` 收紧到 std≈0.5、价值函数置常数≈成功回报，避免随机价值
> 函数产生野 advantage 把热启动策略拉崩（早期 std=0.2 会 KL 爆炸至 100+，std=0.5 + 价值初始化后
> KL≈0.02、explained_variance≈0.95）。
> 演示预算 5 万步（CPU）已跑通：右转 100%、左转偏弱；**完整训练用 `total_timesteps=200000`**
> （`configs/rl.yaml`）在 CPU 约 1.5–2 小时、或装 GPU 后显著提速。CARLA 内直接 RL 可用
> `carla_env.CarRouteEnv` + SB3 VecEnv（接口相同，但 CARLA 异步每步 ~0.1s，建议离线 RL 热启动后
> 再 CARLA 微调）。

## 9. GPU 加速（已在本机跑通）

本机 RTX 2060 6GB 已装好 CUDA 版 torch，20 万步 GPU 训练约 85 分钟（CPU 单进程仅 ~20 步/s）。
关键坑：**PyPI 上的 Windows torch 轮子是 CPU-only**，CUDA 轮子要从 aliyun 镜像的 PyTorch 官方仓库取：

```powershell
# 1) 下载 CUDA 轮子（2.23GB，aliyun 镜像 pytorch-wheels）
curl.exe -L -C - -o .tmp_torch\torch-2.0.1+cu117-cp39-cp39-win_amd64.whl `
  "http://mirrors.aliyun.com/pytorch-wheels/cu117/torch-2.0.1%2Bcu117-cp39-cp39-win_amd64.whl"
# 2) 安装（--ignore-installed 避免动系统 D:\Python39 的 torch；pip 装完可能空转，可手动结束）
.venv\Scripts\python.exe -m pip install --ignore-installed --no-deps .tmp_torch\torch-2.0.1+cu117-cp39-cp39-win_amd64.whl
# 3) 补 torch 2.0.1 的 import 依赖（系统没有 sympy 等，从 aliyun 下轮子后 --no-index 安装）
.venv\Scripts\python.exe -m pip install --no-index --no-deps --find-links .tmp_deps `
  sympy mpmath filelock networkx jinja2 MarkupSafe
# 验证
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 4) GPU 训练（8 并行环境）
.venv\Scripts\python.exe -m carroute.train.rl --config configs/rl.yaml `
  --bc artifacts/bc_carla.pt --checkpoint artifacts/rl_carla_gpu
```
