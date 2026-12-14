# 5380 mm 四轮独立转向仿真

## 使用已发布权重

仓库包含[四轮模型权重](../checkpoints/four-wheel/trajectory.npz)、[合成行程划分和训练指标](../checkpoints/four-wheel/run.json)、[60 次 CARLA 回放](../reports/carla-0.9.16/four-wheel/4ws-town10.json)和[40 次边界对照](../reports/carla-0.9.16/four-wheel/4ws-sweep.csv)。在仓库根目录按 [README](../README.md) 安装依赖后，可直接运行离线评估。第二条命令需要先按[工作台说明](studio.md)安装依赖并构建网页。

~~~powershell
$py = ".\.venv-carla916\Scripts\python.exe"
& $py -m carroute evaluate --config configs/four_wheel.yaml --weights checkpoints/four-wheel/trajectory.npz --offline --seed 91000 --pairs 2 --out artifacts/4ws-quick.json
& $py -m carroute studio --config configs/four_wheel.yaml --sim 60 --report reports/carla-0.9.16/four-wheel/4ws-town10.json --port 8766 --out artifacts/studio-4ws
~~~

![四轮转向闭环回放](../reports/carla-0.9.16/four-wheel/4ws-playback.png)

## 复现

在项目根目录按 [README](../README.md) 安装 Python 依赖。以下命令只读取合成数据，输出目录及报告文件须使用新名称。旧版单前轴样例的 --vehicle 参数不适用于此配置。

~~~powershell
$py = ".\.venv-carla916\Scripts\python.exe"
$cfg = "configs/four_wheel.yaml"
& $py -m tests.run_all
& $py -m carroute train --config $cfg --sim 60 --epochs 7 --out artifacts/4ws-run
$net = "artifacts/4ws-run/trajectory.npz"
& $py -m carroute evaluate --config $cfg --weights $net --offline --seed 91000 --pairs 30 --out artifacts/4ws-offline.json
& $py -m carroute.eval.steering_sweep --weights $net --out artifacts/4ws-boundaries.csv
~~~

已有本机独立 CARLA 0.9.16 异步实例时，运行以下命令。更换地图时可以用 `--town auto`。先确认地图有足够的平地，命令只创建并清理本次的锥桶。

~~~powershell
& $py -m carroute check-map --config $cfg --port 2190
& $py -m carroute evaluate --config $cfg --weights $net --port 2190 --town Town10HD_Opt --seed 91000 --pairs 30 --min-rate 0.90 --out artifacts/4ws-carla.json
~~~

需要在 CARLA 中观察车身时加 `--watch`。若要看四轮转角，按[工作台说明](studio.md)构建网页并安装工作台依赖。也可以把 --report 指向离线评估报告。

~~~powershell
& $py -m carroute studio --config $cfg --sim 60 --report artifacts/4ws-carla.json --out artifacts/studio-4ws --port 8766
~~~

打开 http://127.0.0.1:8766 ，选择“闭环评估”。车身下的深色短条表示轮向，蓝色虚线为网络预测，紫色为后续实迹，半透明矩形每 3 帧绘制一次。播放条下显示 FL 左前、FR 右前、RL 左后、RR 右后的当前轮角和最小净距。评估行程只读，训练集从仿真或实车行程中选取。轮向图标只示意角度。

## 配置和信号

[配置](../configs/four_wheel.yaml)内的尺寸单位为米。车长 5.38，宽 2.02，高 1.838，轴距 3.4，前后轮距 1.736 / 1.730。前后悬各 0.99 为近似值。控制器没有使用参考点尚未确认的 4.25 m 转弯半径。

- 后轴中心为原点，X 向前，Y 向左，航向从 DR 正 X 轴逆时针为正。每帧输入是后轴 DR 位姿和未分左右的锥桶 DR 中心，采样 10 Hz。网络预测后轴在当前车体系内未来 20 个位置。训练标签仍由后续 DR 位姿生成。
- 四个车轮的 min_deg / max_deg 各自限制实际轮角，左正右负。rate_deg_s 是轮角变化速度上限。当前四轮均设为 −20° 到 +25°，30°/s 为待标定值。没有引入执行器通信延迟或额外指令排队。仅凭后轴 DR 和锥桶数据不能直接验证各轮实际响应。
- 入口按首个锥桶至内侧列直角顶点量取 4.60–5.30 m。中心线交点至第一排的距离另加半宽。两列锥桶中心距 4.75–4.98 m。转角严格为 90°，每段按标称间距 0.51 m 四舍五入取整段数后均匀分布，保证两端和顶点有桶。碰撞半径假设 0.30 m。
- speed 是车体系纵向速度，默认 1.5 m/s。后轴中心初始横向偏差均匀采样 ±0.06 m。history_before_entry=3 时从首排前 0.45 m 开始采集，抵达首排即有 4 帧。改为 0 可复测冷启动。调节车速或轮速后应重新生成专家数据并验证。
- 替换车型时复制整个配置并修改 vehicle。若单独替换评估几何，--vehicle 必须提供含四个 steering 子项的完整车型文件。四轮场景支持中心起步，使用独立训练输出目录，避免与原单前轴权重混淆。

## 模型与边界

[运动学](../carroute/simulated/four_wheel.py)用 k 表示横摆角速度除以纵向速度，v 表示后轴横向速度除以纵向速度。轮心 (x,y) 的滚动方向为 atan2(v + x k, 1 − y k)。四轮共享刚体运动。from_angles 可接收按 FL、FR、RL、RR 排列的四个协调角，拒绝需要侧滑才能实现的组合。lock 求各轮可行角度范围内的最大有符号横摆响应。step 在可行运动之间推进，每个子步按四轮中最先达到的角速度限制缩短变化量。积分步长不超过 10 ms，按车身最远点运动上界进一步细分至每步最多 2 cm。间隙判定采用这些采样点的车身矩形到锥桶圆盘距离。

[控制器](../carroute/scenarios/four_wheel.py)为单个直角弯枚举可执行的转向时序。候选动作为直行、前后轮反相达到极限、回正。入弯前滚动选择起转时间，接近出弯时重算回正时间，中间共同的满舵段直接执行。评分考虑观测锥桶净距、出口航向误差及网络预测轨迹偏差。prediction_weight=0 时去掉网络评分项，仍检查感知历史并保存预测。该策略没有搜索所有可能的四轮动作，某个组合碰撞不能证明车辆在该条件下无解。

[闭环](../carroute/eval/four_wheel.py)从最近 4 帧散点识别开放侧并评分。真实布局和方向只用于生成观测、判碰和终点评价。合成训练示范可访问干净布局，遇到碰撞或未完成时拒绝生成该批训练数据。闭环报告的 wheel_deg 为当前轮角，target_deg 为本帧后请求的目标，predicted_xy 为网络输出。最小车身净距按整段采样，wheel_center_gap_m 仅在 10 Hz 帧上统计。成功要求净距始终为正，后轴沿出口方向达到 9 m，横向位置加半车宽小于本次走廊半宽，航向误差小于 15°。

## 一次复测记录

CPU 训练 7 轮，仿真行程 1000–1047 用于训练，1048–1059 用于验证。验证窗口 1022 个，平均位置误差 0.00513 m，末点平均误差 0.00722 m。此指标仅覆盖同类仿真示范。

CARLA 0.9.16，Town10HD_Opt，种子 91000–91029，每个布局各跑左右弯。锥桶检测位置噪声标准差 0.05 m，独立漏检概率 8%。左转 30/30，最小净距 0.0717 m，右转 30/30，最小净距 0.1439 m。CARLA 提供锥桶实体与回读位置，车辆由本地运动学推进。未建模轮胎滑移、悬架、突出物、DR 漂移或真实执行器延迟。

[边界测试](../carroute/eval/steering_sweep.py)固定种子 93000、初始横向偏差 0，枚举两档入口长度、两档宽度和左右转。每种设置共 8 次。

| 轮角变化速度 | 提前帧数 | 网络评分权重 | 通过 |
|---|---:|---:|---:|
| 30°/s | 3 | 0.15 | 8/8 |
| 30°/s | 0 | 0.15 | 5/8 |
| 20°/s | 3 | 0.15 | 6/8 |
| 45°/s | 3 | 0.15 | 8/8 |
| 30°/s | 3 | 0 | 8/8 |

默认条件最短最窄右弯最小净距约 7.02 cm。移除网络评分项后这 8 条轨迹的最小净距相同。以上数据反映控制器与模型共同运行的仿真结果，无法证明网络独立增益或实车通过率。
