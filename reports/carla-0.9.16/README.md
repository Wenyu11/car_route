# 5380 mm 车型 · CARLA 0.9.16 复测

[项目首页](../../README.md) · [车型 YAML](../../configs/vehicles/vehicle_5380.yaml) · [评估定义](../../docs/maintenance.md) · [工作台](../../docs/studio.md)

## 同起点对照

CARLA 0.9.16、Town10HD_Opt、异步空场。90000–90029 共 30 组布局，每组左弯和右弯各一次。两组报告的车型、权重、场景配置、对应锥桶坐标和第一帧均相同。所有起点在通道中心附近，带 ±6 cm 横向扰动。

| 方案 | 左转 | 右转 | 合计 | 逐帧报告 |
|---|---:|---:|---:|---|
| 中心起步，对齐后跟踪 | 30/30 | 30/30 | 60/60 | [align_accept916.json](align_accept916.json) |
| 中心起步，直接跟踪 | 13/30 | 5/30 | 18/60 | [center_live916.json](center_live916.json) |

对齐方案用前四帧无序散点估计通道中心和出口方向，在仿真中向弯道外侧调整约 0.43 m，右弯按检测到的方向镜像。对齐组使用 7 帧延迟和 1.10 跟踪增益，直接跟踪组为 5 帧和 1.07。多项参数同时变化，不能把差值全部归因于对齐。对齐组最小车身净距 0.03689 m，最小轮心净距 0.18189 m。轮心距离不含轮胎半径。

**适用范围**　车型长、宽、高为 5380、2020、1838 mm，轴距 3400 mm，前后轮距 1736、1730 mm。前后悬各 990 mm 为等分近似。后轴中心到车身几何中心 1.70 m。假设最大内前轮角 42°、无后轮转向、匀速 1.5 m/s。车高用于绘制线框。边界和中心线为严格直角，车辆轨迹允许曲线。CARLA 提供锥桶位置，车辆运动和碰撞检测使用本地几何模型。所有帧由仿真生成，没有使用实车日志或同款原生物理蓝图。成绩只适用于本次仿真。

## 直接回放

按[工作台说明](../../docs/studio.md)安装依赖并构建前端，在仓库根目录用 PowerShell 运行。回放不需要引擎，也无需重新训练。

~~~powershell
$py = ".\.venv-carla916\Scripts\python.exe"
& $py -m carroute studio --sim 0 --report reports/carla-0.9.16/align_accept916.json --report reports/carla-0.9.16/center_live916.json --port 8765
~~~

打开 [本机工作台](http://127.0.0.1:8765/)，选择「闭环评估」。`eval/1/1` 和 `eval/2/1` 是同一布局的两种方案。第 1 组为对齐，第 2 组为直接跟踪。每帧记录相对时间、后轴位姿、模拟检测到的无序锥桶中心。工作台紫色线为后续实迹。

## 从头复测

按[首页](../../README.md)准备 Python 环境、0.9.16 引擎和空闲的 Town10HD_Opt 实例。若已启动服务器，只需修改端口。以下命令使用仓库中的[合成数据训练权重](../../checkpoints/dr/trajectory.npz)，新报告输出到本地 artifacts。

~~~powershell
$py = ".\.venv-carla916\Scripts\python.exe"
& $py -m carroute check-map --port 2190 --town Town10HD_Opt
& $py -m carroute evaluate --port 2190 --town Town10HD_Opt --vehicle configs/vehicles/vehicle_5380.yaml --weights checkpoints/dr/trajectory.npz --start align --seed 90000 --pairs 30 --min-rate 0.90 --out artifacts/align_repeat.json
& $py -m carroute evaluate --port 2190 --town Town10HD_Opt --vehicle configs/vehicles/vehicle_5380.yaml --weights checkpoints/dr/trajectory.npz --start center --seed 90000 --pairs 30 --out artifacts/center_repeat.json
~~~

## 其他仿真记录

这些记录用于诊断和调参，不能合并到上方验收样本中。早期报告可能没有 `start` 字段，跟踪参数也与发布版不同。原始报告完整保留，不保证当前默认参数重现所有早期试验。

| 条件 | 结果 | 文件 |
|---|---|---|
| 初始跟踪，30000–30003 | 5/8 | [initial916.json](initial916.json) |
| 第一次调整，70000–70014 | 26/30 | [holdout916.json](holdout916.json) |
| 起步预偏置 0.80 m，80000–80029 | 60/60，最小车身净距 0.00540 m | [accept916.json](accept916.json) |
| 直接中心起步，80000–80009 | 9/20 | [center916.json](center916.json) |
| 短距离横移 0.80 m，车头外摆，80000–80009 | 0/20 | [aligned916.json](aligned916.json) |
| 同种子离线对照，90000–90029 | 18/60 | [center_control916.json](center_control916.json) |
| 后悬 0.89、0.99、1.09 m，固定起步偏置，80000–80009 | 离线各 20/20 | [overhang916.json](overhang916.json) |

前后悬敏感性文件只有汇总和逐集指标，不传给 `studio --report`。其余八份报告可独立回放。
