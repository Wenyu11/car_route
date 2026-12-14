# CarRoute 维护指南

[回到首页](../README.md) · [实车数据离线操作手册](real-data.md) · [训练与验收协议](square.md) · [回归测试](../tests/test_maintenance.py)

## 先选对入口

命令在仓库根目录的 PowerShell 下执行。安装步骤见首页。再次打开终端后，先设置 Python 路径。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m carroute --help
& $py -m carroute eval-square --help
~~~

| 要做的事 | 命令或文件 | 注意事项 |
|---|---|---|
| 看发布模型左右各跑一遍 | `& $py -m carroute eval-square --pairs 1 --watch` | 先启动空闲的 Town04 0.9.15 异步实例 |
| 不启动 CARLA 检查权重 | `& $py -m carroute check-square` | 默认每个模型 64 集 |
| 查看和筛选直角示范 | [工作台安装和使用](studio.md) · `& $py -m carroute studio` | 可保存整集清单，CARLA 回放与离线评估均为只读 |
| 复现筛选后的训练 | `& $py -m carroute train-square --selection configs/examples/square_passed.json --out artifacts/filtered` | [示例清单](../configs/examples/square_passed.json)仅含通过的仿真示范，原发布权重保持不变 |
| 采集通用 BEV 数据 | `& $py -m carroute collect --help` | 默认运动学环境，动作来自专家 |
| 使用自己的训练结果 | `check-square --directory` 或 `eval-square --weights` | 前者传文件夹，后者传具体 NPZ |
| 新增通用场地 | [直道示例](../carroute/scenarios/straight.py)和[场景注册表](../carroute/scenarios/registry.py) | 首先用运动学环境验证几何 |
| 修改车身尺寸与控制器 | [车型配置](../configs/vehicles/model3_square.yaml)和[实验配置](../configs/square.yaml) | 长度为米，角度为弧度，速度为米每秒 |
| 修改网络宽度、深度 | [紧凑模型](../configs/examples/square_compact.yaml) | BC 与 PPO 共用同一层结构 |
| 运行测试 | `& $py -m tests.run_all` | 不连接 CARLA |

**两条训练路线有不同的输入。** 严格直角策略使用相对角点的 3 个特征，输出 1 维转向，配合 PI 控速。通用 BEV 路线输入栅格与车辆状态，支持 CNN、MLP、GRU。即使后缀都是 NPZ，BEV 示范数据也不能作为转向权重加载。旧命令 `python -m carroute.train.square`、`python -m carroute.eval.square`、`python -m scripts.check_square` 仍可使用。

## 1. 阅读和覆盖配置

[加载器](../carroute/common/config.py)先复制 DEFAULTS，再依次合并 include 指向的 YAML，最后应用当前文件的值。文件路径相对**声明 include 的 YAML** 解析。字典逐键合并，列表整体替换。循环引用会报错。

举例，在 configs/examples 下创建一份配置，保留已有实验参数，单独改一个值。

~~~yaml
include: [../square.yaml]
square:
  hidden: [64, 32]
~~~

检查实际生效的配置和车型，定位覆盖来源。

~~~powershell
& $py -c "from carroute.common.config import load_config; from carroute.simulated.vehicle import vehicle_from_config; c=load_config('configs/square.yaml'); print(vehicle_from_config(c)); print(c['square'])"
~~~

新实验写入独立目录，例如 artifacts/run_002。保持发布目录 checkpoints/square 只读。配置中涉及车型、感知噪声、控制周期的改动都会影响闭环结果，比较模型时应固定它们。

## 2. 修改直角弯或新增场景

### 调整现有直角弯

[固定窄道示例](../configs/examples/square_narrow.yaml)把半宽设为 2.4 m，桶距设为 0.95–1.00 m。Square 训练器和 CARLA 配对评估都从 `scenario.layout_ranges` 取值。固定一个随机量时，写成两个相同端点。仅修改 `corridor_half_width` 不能覆盖随机采样。

~~~powershell
& $py -m carroute check-square --config configs/examples/square_narrow.yaml --episodes 2
& $py -m carroute eval-square --config configs/examples/square_narrow.yaml --seed 74000 --pairs 2 --traces --out artifacts/narrow.json
& $py -m scripts.plot_square artifacts/narrow.json --out artifacts/narrow.png
~~~

窄道是压力测试。默认权重在上述前两集离线测试中未通过，不能套用原来的通过率。用新的配置重新训练时，把相同的 `--config` 传给 train-square、check-square 和 eval-square。

保留 `strict_corner: true`。因历史兼容，`turn_radius` 在严格模式中表示入口和出口各增加的直线长度。两排边界均包含直角顶点。每排锥桶由入口向出口排列，前五个点应位于入口直线，角点拟合至少需要每排 9 个点。修改长度、桶距后请检查实际锥桶数量。新增场地也要在 Town04 选取合适的道路原点。

### 新增不同形状

仓库已提供一个完整的直道例子，可以先执行以下命令。

~~~powershell
& $py -m carroute collect --config configs/examples/straight.yaml --episodes 2 --out artifacts/example_straight.npz
~~~

1. 参考 [straight.py](../carroute/scenarios/straight.py)，在 carroute/scenarios 下新建模块，提供接收 scenario 字典的生成函数。可复用 [geometry.py](../carroute/scenarios/geometry.py) 做直线重采样。
2. 在 [registry.py](../carroute/scenarios/registry.py) 的 BUILDERS 中注册函数。复制 [straight.yaml](../configs/examples/straight.yaml)，把 `scenario.type` 改为注册名。
3. 使用场景局部坐标，车头沿 +x、左侧为 +y，起点位于原点。按下表返回几何数据。通用环境目前从原点加扰动出生，改变 entry_pose 本身不会移动出生位置。
4. 增加几何测试，运行 collect 检查专家轨迹，再用 `train-bc` 和 `eval-bev` 训练与评估适合该场景的策略。新场景若涉及非单调进度或倒车，还需检查路径投影、终点和奖励。

| 字段 | 约定 |
|---|---|
| reference_path | N×2 中心线，按行驶顺序排列，至少两点 |
| tangent_yaw | N 个切线航向，弧度 |
| left_edge、right_edge | 左右有序边界各 M×2，点数可以不同 |
| cones | 先左后右纵向拼接，按左排长度拆分 |
| entry_pose、goal_arclength | 初始 x/y/yaw 与中心线总弧长 |
| direction | 可选，直道使用 straight |

直道示例接入通用运动学和 CARLA 赛道环境。SquareEnv 则专门训练单个直角弯，配套的特征提取和专家依赖这个几何假设。S 弯、掉头或泊车需要对应的模型输入和训练逻辑。

## 3. 切换和新增车型

已注册 model3、audi_a2。前者在历史 BEV 实验中使用名义尺寸，严格直角实验通过 [model3_square.yaml](../configs/vehicles/model3_square.yaml) 覆盖为实际标定值。

~~~powershell
& $py -m carroute collect --config configs/examples/audi_offline.yaml --episodes 2 --out artifacts/example_audi.npz
& $py -m carroute collect --config configs/examples/custom_vehicle.yaml --episodes 2 --out artifacts/example_custom.npz
~~~

- 切换已有车型可参考 [audi_offline.yaml](../configs/examples/audi_offline.yaml)。新增车型可直接复制 [custom_vehicle.yaml](../configs/examples/custom_vehicle.yaml)。新名称必须给全 VehicleSpec 的必填参数。示例 lab_car 使用 Model 3 蓝图和示例尺寸，仅演示加载方式。
- 跨实验复用时，把 vehicle 段保存为 configs/vehicles 下的独立 YAML，在实验里 include。若多处都要按名称查找，可在 [VEHICLE_REGISTRY](../carroute/simulated/vehicle.py) 增加预设。
- 切换到其他车型时要替换原车型配置文件。只覆盖 type 会让上级 YAML 中原车型的尺寸继续生效。通用环境中已显式配置的 env.wheelbase、env.max_steer_angle、env.max_accel 和 env.car_half_width 具有优先权。
- CARLA 的蓝图决定实际物理行为，修改 YAML 车长不会缩放引擎车辆。请测量轴距、半宽、车长、车辆原点至后轴距离和转向响应，检查 spawn_z 及着地姿态。SquareEnv 的转向增益、滞后、步进距离和专家跟踪参数需另行校准。
- 离线 SquareEnv 用矩形车身与圆形桶近似碰撞。CARLA 保留物理碰撞传感器和车心距离兜底。发布实验的车身半宽 1.082 m，车心距离阈值为 0.9 + 0.3 m。更换车型时要分别核对这两处，不能通过放宽碰撞条件提高得分。

## 4. 换用新权重或训练新模型

### 严格直角转向网络

先复制 [square_compact.yaml](../configs/examples/square_compact.yaml)。它只把隐藏层从 [64, 64] 改成 [64, 32]，其他参数仍来自主实验。支持多层、每层宽度为 1–4096 的全连接 ReLU 网络。相同配置用于 BC、PPO 和加载器。

~~~powershell
& $py -m carroute train-square --config configs/examples/square_compact.yaml --out artifacts/example_compact
& $py -m carroute check-square --config configs/examples/square_compact.yaml --directory artifacts/example_compact
& $py -m carroute eval-square --config configs/examples/square_compact.yaml --weights artifacts/example_compact/ppo.npz --seed 74000 --pairs 2 --out artifacts/compact_smoke.json
~~~

本次紧凑模型离线 BC 36/64、PPO 63/64，CARLA 冒烟验证 4/4。它是新结构示例，尚未完成发布权重相同规模的闭环验收。仅想检查读写流程时可用 [square_small.yaml](../configs/examples/square_small.yaml)，它只有 4 条示范和 256 步 PPO，不能用来判断过弯能力。

每次训练会生成以下文件，迁移时请一起复制。

| 文件 | 用途 |
|---|---|
| bc.npz | 行为克隆转向权重 |
| ppo.npz | 微调后转向权重 |
| training.json | 示范统计、验证种子和评分的相关参数，验证种子起点为 seed + 10000 |
| metadata.json | 格式版本、网络层、输入顺序与缩放、配置快照、两个文件的 SHA-256 |

有 metadata.json 时，加载器检查结构、文件名与校验和，不匹配时应从同一训练目录取回完整文件。旧目录没有元数据时，可按张量形状读取旧 NPZ，缺少完整性校验。权重文件只包含推理网络，不能恢复优化器和 PPO 价值网络。评估器不会自动套用训练快照，请使用匹配的 YAML。

如果要改变 3 维输入、归一化、激活函数或输出语义，先定义新版本，保留旧版本及其测试。依次修改 [特征提取](../carroute/perception/cone_fitting.py)、[网络](../carroute/model/square.py)、[初始化与训练](../carroute/train/square.py)、[权重格式](../carroute/model/checkpoint.py)和[推理入口](../carroute/eval/square.py)。特别检查镜像后的转向符号，以及 BC 输出层与 PPO 动作头是否逐层一致。

### 其他场景的 BEV 网络

直道的短流程示例，先采集、再训练、最后测试。3 轮训练仅用于检查接口。

~~~powershell
& $py -m carroute collect --config configs/examples/straight.yaml --episodes 2 --out artifacts/example_straight.npz
& $py -m carroute train-bc --config configs/examples/straight_mlp.yaml --dataset artifacts/example_straight.npz --checkpoint artifacts/straight_mlp.pt
& $py -m carroute eval-bev --config configs/examples/straight_mlp.yaml --bc artifacts/straight_mlp.pt --episodes 2
~~~

切换已有结构时，修改 [示例](../configs/examples/straight_mlp.yaml) 的 model.arch 为 bev_cnn、mlp 或 gru，训练和评估必须使用相同配置。新增网络时参考 [MLPPolicy](../carroute/model/mlp.py)，实现 from_config 和 forward，接收含 bev 与 state 的字典，输出形状为批大小 × 动作维度。在 [MODEL_REGISTRY](../carroute/model/registry.py) 注册唯一名称，补上单帧推理和批量训练测试。GRU 需要另行确认历史序列构造。旧版 train-rl 的权重迁移专门匹配 BEV CNN，不能直接接收任意新网络。

## 5. 维护边界

| 要修改的行为 | 首先查看 |
|---|---|
| 共用 reset、场景选择、观测、奖励和终止 | [RouteEnv](../carroute/simulated/base.py) |
| 物理位置、车辆生成和视角 | [CARLA 后端](../carroute/simulated/carla_env.py) |
| 通用自行车模型 | [运动学后端](../carroute/simulated/kinematic_env.py) |
| 严格直角离线训练动力学 | [SquareEnv](../carroute/simulated/square.py) |
| 示范外摆、入弯与出弯 | [SquareExpert](../carroute/planning/square_expert.py) |
| PI 控速与路径跟踪 | [control](../carroute/control/) |
| 命令注册、训练器、环境工厂 | [CLI](../carroute/__main__.py)、[训练注册表](../carroute/train/registry.py)、[后端注册表](../carroute/simulated/registry.py) |

新增后端时继承 RouteEnv，实现 _spawn、_advance、ego_pose、speed，按需增加碰撞事件与 close 清理。评估代码使用 ego_pose()、speed()、direction、steps、cone_rows() 和 with_speed_control()，避免读写私有字段。通过 reset 的 options 指定单集 direction 和 layout，不修改共享配置。只训练三维角点特征的 SquareEnv 有独立的观测、奖励与碰撞近似，不应与 BEV 互换。

## 6. 提交改动前的检查

~~~powershell
& $py -m tests.run_all
& $py -m carroute check-square
& $py -m carroute eval-square --seed 70000 --pairs 20 --min-rate 0.90 --traces --out artifacts/holdout.json
& $py -m carroute eval-square --seed 71000 --pairs 10 --min-rate 0.90 --traces --out artifacts/confirm.json
& $py -m scripts.plot_square artifacts/holdout.json --out artifacts/turns.png
~~~

- 只改代码结构时，[基线样本](../tests/square_baseline.json)应保持不动。测试检查旧权重、固定噪声输入、出弯控制及关键仿真步骤。若确实要发布新算法，新增版本和基准，保留原基准用于对比。
- 对照 seed、direction、layout、reason 和模型摘要，先确认测试条件相同，再看成功率。两批验收应分别得到 40 和 20 条完整记录。异步 CARLA 不要求每帧一致。
- 离线通过但 CARLA 碰撞时，先查蓝图尺寸、出生点与路面高度、速度、转向正负号、实际控制间隔，再查训练分布。看到 timeout 时检查步数、车速与目标位置。输出 report 后若命令返回 1，检查是否低于 --min-rate。
- 手动调整过的场景属于开发集。比较候选版本时保持同一组布局，另留未用于调参的种子做独立验收。
