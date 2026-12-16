# CarRoute · 锥桶感知、轨迹预测与转向仿真

[V2 训练与转向手册](docs/v2.md) · [5380 对照试验](reports/carla-0.9.16/v2/README.md) · [工作台图文使用手册](docs/studio.md) · [实车数据接入](docs/real-data.md) · [维护与评估](docs/maintenance.md) · [5380 mm 车型复测与回放](reports/carla-0.9.16/README.md)

**默认轨迹预测**每帧输入同一 DR 平面坐标系中的无序锥桶中心和自车后轴位姿。按 10 Hz 采样，用过去及当前共 4 帧预测未来 2 秒的 20 个后轴位置。监督来自后续 DR 位姿，无需 CAN 转向信号。模型不连接实车执行器。

训练和仿真共用输入对齐、鸟瞰栅格和后轴轨迹契约，可选择 CNN + GRU 或池化 + MLP。按完整行程划分训练、验证和独立测试集。严格直角弯的边界与中心线均为正交线段，车辆轨迹允许连续转向。

| 想完成的任务 | 入口 |
|---|---|
| 导出标准 ONNX，用 Python 或 C++ 回放锥桶散点 | [工作台导出](docs/studio.md#导出-onnx) · [Orin 与 ONNX Runtime SDK](sdk/README.md) |
| 直接输出逐轮请求角、聚合纠正样本、训练 PPO | [V2 训练与回放](docs/v2.md) · [评估结果](reports/carla-0.9.16/v2/README.md) |
| 搜索严格直角弯尺寸并撤销修改 | [场地预检](docs/v2.md#先确认场地能否通过) |
| 首次安装，筛选行程，训练与微调 | [工作台手册](docs/studio.md) · [车型与试跑配置](docs/profiles.md) |
| 查看拟合曲线、对比模型、复现 5380 正式验收 | [评估指标与验收记录](docs/evaluation.md) |
| 添加车型、场景、网络或接入接口 | [框架设计与扩展契约](docs/architecture.md) |
| 检查代码、构建和端到端流程 | [本地及持续集成检查](docs/architecture.md#交付检查) |

## 本地模型开发工作台

在同一页面管理实车与仿真行程、检查单条预测、保存数据集版本、训练并登记模型、发起离线或 CARLA 评估。可从评估回放重新生成同场景专家示范，供下一轮训练筛选。按[安装与数据管理说明](docs/studio.md)准备环境后，执行 `.\scripts\start_studio.ps1` 打开[本机工作台](http://127.0.0.1:8767/)。实车数据须存放在仓库外的受控工作区。

**[从一份 JSON 复现闭环训练](docs/profiles.md)**。在“车型与场景”点“导入试跑配置”，选择 [4900 四轮离线示例](configs/examples/4900-four.json)，核对参数后点“开始训练并评估”。无需启动 CARLA。也可以从模板创建新车型，调整严格直角弯尺寸，训练仅前轮或四轮转向模型，复用已登记的权重继续微调。

## 5380 mm 四轮独立转向

短入口严格直角弯使用 [四轮配置](configs/four_wheel.yaml)。训练、评估和轨迹工作台均传入 `--config configs/four_wheel.yaml`。该配置含四个车轮的实际转角与变化速度限制，保留 10 Hz 后轴 DR 输入。见[四轮模型、复现命令和边界测试](docs/four-wheel.md)。下文的默认配置及原车型 YAML 使用前轮转向。

## 快速开始

本机验证环境为 Windows x64、Python 3.10、CARLA 0.9.16。项目不包含引擎。用 PowerShell 在仓库根目录执行以下命令。

~~~powershell
py -3.10 -m venv .venv-carla916
$py = ".\.venv-carla916\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m tests.run_all
& $py -m carroute evaluate --offline --start align --weights checkpoints/dr/trajectory.npz --pairs 2 --out artifacts/offline.json
~~~

如果使用 uv，可用 `uv venv --python 3.10 .venv-carla916` 和 `uv pip install --python .venv-carla916/Scripts/python.exe -r requirements.txt`。输出报告和训练目录需要使用新名称。

## CARLA 0.9.16

从[官方发行页](https://github.com/carla-simulator/carla/releases/tag/0.9.16)下载 Windows 引擎。启动一个空闲的异步实例。以下示例使用独立端口，已有服务时按实际情况修改 `--host`、`--port`。

~~~powershell
.\carla_0.9.16\CarlaUE4.exe -carla-rpc-port=2190 -quality-level=Low -windowed -ResX=960 -ResY=540 -nosound
& $py -m carroute check-map --port 2190
& $py -m carroute evaluate --port 2190 --town Town10HD_Opt --weights checkpoints/dr/trajectory.npz --start align --seed 90000 --pairs 30 --min-rate 0.90 --out artifacts/corner.json
~~~

默认沿用当前世界。指定地图只做校验。程序创建、回读和清理本次锥桶，按后轴运动学推进车身，按车身矩形判碰。加 `--watch` 在 CARLA 中跟看等尺寸线框。车身运动由本地几何模型计算，不含原生整车动力学、轮胎、悬架或真实感知器。每帧检测从 CARLA 锥桶位置模拟，使用逻辑采样时间。只通过仿真无法证明实车通过率。

默认几何为虚构示例。复测已发布的 [5380 mm 车型](configs/vehicles/vehicle_5380.yaml)时，给评估命令加上 `--vehicle configs/vehicles/vehicle_5380.yaml`。同一批 30 组镜像布局中，中心起步加对齐及跟踪调整通过 60/60，中心起步直接跟踪通过 18/60。详见[完整条件和逐帧报告](reports/carla-0.9.16/README.md)。其他未授权公开的车型请使用仓库外的本地文件，见[车型字段与验收定义](docs/maintenance.md)。

## 从头训练

~~~powershell
& $py -m carroute train --sim 60 --epochs 7 --out artifacts/run01
& $py -m carroute evaluate --offline --weights artifacts/run01/trajectory.npz --start align --pairs 3 --out artifacts/run01-check.json
~~~

[发布权重](checkpoints/dr/trajectory.npz)只使用新生成的合成行程。训练编号 1000–1047，验证编号 1048–1059，CPU 3 线程、随机种子 321、批大小 32。验证集 1,300 个窗口，平均位置误差 0.0168 m，末点平均误差 0.0438 m。[原始指标](checkpoints/dr/metrics.json)包含匀速直行基线。合成示范采用同一轨迹族，误差不能直接推算闭环成功率。

~~~text
SHA-256  5a58e748a130fdd3c3dc65a5980d22b7a1575b356686db6f2e225db6af0f3ccd
~~~

如需筛选训练数据，先按[工作台说明](docs/studio.md)构建本地网页。实车日志仅在受控环境中显式传入。
