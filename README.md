# CarRoute · CARLA 严格直角弯

**[轨迹工作台](docs/studio.md)** · [维护指南](docs/maintenance.md) · [实车数据离线操作手册](docs/real-data.md) · [新增场景与车型示例](configs/examples/) · [训练与验收协议](docs/square.md) · [模型元数据](checkpoints/square/metadata.json)

在 CARLA Town04 中驾驶 Tesla Model 3 通过两排锥桶组成的 **90° 直角走廊**。内边界、外边界和中心线各由两段正交直线组成，拐点保留锥桶。车辆按物理约束连续转弯。

**CARLA 验收通过 60/60**。30 个随机布局各测左、右一次，左转 30/30，右转 30/30。PPO 转向网络使用两排已分组、按行驶方向排序的仿真锥桶坐标，加入标准差 5 cm 的位置噪声。PI 控制油门与制动，目标速度 3 m/s。模型未使用相机图像。成绩只适用于本次仿真条件，未证明新地图、锥桶缺失或实车中的通过率。

![Town04 首组验收轨迹。橙点为锥桶，虚线为直角中心线，绿色为车辆轨迹与近似车身轮廓](docs/square.png)

## 实测结果

| 阶段 | 模型 | 通过 | 记录 |
|---|---|---:|---|
| 离线验证 | BC | 33/64（51.56%） | [训练摘要](checkpoints/square/training.json) |
| 离线验证 | BC → PPO | 60/64（93.75%） | [训练摘要](checkpoints/square/training.json) |
| CARLA 验收，种子 70000–70019 | PPO + PI | 40/40 | [逐集记录](results/holdout.json) |
| CARLA 复核，种子 71000–71009 | 同一权重 | 20/20 | [逐集记录](results/confirm.json) |

两批 CARLA 测试中，每集最大绝对横偏的均值为 1.110 m，最大值为 1.138 m。横偏相对于直角中心线计算。离线环境采用随机化的自行车模型和矩形车身碰撞近似，CARLA 采用车辆物理和碰撞传感器。两者应分别解读。详见[训练、输入假设与复核协议](docs/square.md)。

重构回归在相同 30 个布局、相同权重下再次通过 [40/40](results/refactor_holdout.json) 和 [20/20](results/refactor_confirm.json)。这是复测，不能按 120 个独立样本解读。回归样本见 [tests/square_baseline.json](tests/square_baseline.json)。

## 1. 安装与离线验证

以下命令使用 Windows PowerShell 和 Python 3.9 x64。训练与离线验证使用单线程 CPU，无需 CARLA 引擎或原始训练数据。测试环境为 Python 3.9.9、PyTorch 2.0.1+cu117、NumPy 1.26.4、Stable-Baselines3 2.0.0。

~~~powershell
git clone https://github.com/Wenyu11/car_route.git
Set-Location car_route
py -3.9 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m carroute check-square
~~~

最后一条命令加载仓库中的 [bc.npz](checkpoints/square/bc.npz) 和 [ppo.npz](checkpoints/square/ppo.npz)，输出 64 集离线评分与 SHA-256。发布版 PPO 摘要为

~~~text
0a0fc2a933bb1b92557a029593ac9dfd741ccd1be50b02b62da5e371d430ee1b
~~~

## 2. 在 CARLA 中观看和验收

单独安装 [CARLA 0.9.15 引擎](https://github.com/carla-simulator/carla/releases/tag/0.9.15)。在另一个终端从引擎目录运行 `./CarlaUE4.exe Town04 -quality-level=Low -windowed -ResX=960 -ResY=540 -carla-rpc-port=2000`。保持异步模式和路口空闲。等待地图加载完毕，回到项目窗口安装 Python 客户端，再跟车观看一组左右弯。

~~~powershell
& $py -m pip install carla==0.9.15
& $py -m carroute eval-square --pairs 1 --watch --traces --out artifacts/demo.json
~~~

正式验收时关闭跟车视角，分开保存两批结果。

~~~powershell
& $py -m carroute eval-square --seed 70000 --pairs 20 --min-rate 0.90 --traces --out artifacts/holdout.json
& $py -m carroute eval-square --seed 71000 --pairs 10 --min-rate 0.90 --traces --out artifacts/confirm.json
& $py -m scripts.plot_square artifacts/holdout.json --out artifacts/turns.png
~~~

每个 pair 含左右各一次。低于指定的整体通过率时命令返回非零退出码。异步物理的帧间隔和运行负载会影响轨迹，重复测试可能得到不同结果。评估会创建车辆、锥桶和传感器，结束后清理本次创建的对象。

## 3. 从头训练

想先看轨迹再选样本，可用[本地轨迹工作台](docs/studio.md)。安装基础依赖及 Node.js 24 后，在项目根目录执行以下命令。首次安装、构建后，只需执行最后一行，等待服务启动并打开 [127.0.0.1:8765](http://127.0.0.1:8765/)。

~~~powershell
& $py -m pip install -r requirements-studio.txt
npm.cmd --prefix studio ci
npm.cmd --prefix studio run build
& $py -m carroute studio
~~~

[![工作台中筛选通过的离线示范，逐帧对照车身、锥桶和专家转向标签](docs/studio.png)](docs/studio.md)

默认展示 192 条离线示范。可以按轨迹保存训练集、启动 BC 和 PPO、查看任务进度、对照不同模型的离线验证轨迹。CARLA 轨迹须用 `--report` 显式加载，只可回放。工作台不会读取实车数据目录。

如需直接复现原始全量训练，运行以下命令。

~~~powershell
& $py -m carroute train-square --config configs/square.yaml --out artifacts/square
& $py -m carroute check-square --directory artifacts/square
& $py -m carroute eval-square --weights artifacts/square/ppo.npz --seed 72000 --pairs 2 --out artifacts/retrained.json
~~~

最后一条命令需要 CARLA。前两条也可通过 scripts/run_offline.ps1 执行。训练自动生成示范与纠偏样本，先做行为克隆，再用 PPO 微调。输出包含 bc.npz、ppo.npz、training.json 和 metadata.json。默认不会覆盖仓库中的权重。在本机独立训练两次，两个阶段的权重哈希均一致。跨平台浮点计算可能不同。

## 4. 代码与测试

| 文件 | 作用 |
|---|---|
| [配置](configs/square.yaml) | 入口和出口长度、出生点、控速、训练与评估周期 |
| [场景](carroute/scenarios/square_turn.py) · [随机化](carroute/scenarios/layouts.py) | 锥桶间距、直线长度、宽度、初始扰动 |
| [感知](carroute/perception/cone_fitting.py) · [网络](carroute/model/square.py) · [权重](carroute/model/checkpoint.py) | 角点拟合、镜像归一化、网络推理与文件校验 |
| [环境基类](carroute/simulated/base.py) · [规划](carroute/planning/square_expert.py) · [控制](carroute/control/) | 赛道接口、专家示范、PI 控速和路径跟踪 |
| [训练环境](carroute/simulated/square.py) · [训练](carroute/train/square.py) | 车辆代理模型、专家示范、BC 和 PPO |
| [CARLA 评估](carroute/eval/square.py) | 配对复测、跟车视角、轨迹与成功率 |

运行全部单元测试和离线冒烟测试

~~~powershell
& $py -m tests.run_all
~~~

旧版 BEV、GRU、Hybrid A*、DAgger 和数据处理代码仍保留。[旧版使用笔记](docs/legacy.md)、[V2 排查过程](CLOSED_LOOP.md)和[早期结果](RESULTS.md)记录了此前的场景与实验。旧圆弧成绩不计入严格直角验收，旧权重未随仓库分发。
