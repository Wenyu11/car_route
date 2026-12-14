# 保密行程的离线接入

[首页](../README.md) · [工作台](studio.md)

## 数据边界

仅在获准环境处理真实数据。原始日志、标定参数、行程清单、轨迹截图、模型权重、评估报告和日志都存放在仓库以外的受控目录。关闭外部同步。优先在无敏感数据的环境准备依赖，按组织流程转入隔离工作站。不要将保密内容粘贴到聊天、诊断工单或 Git。工作台只监听本机回环地址，同机其他程序仍可能访问，不提供多用户权限隔离。

## JSONL 接口

内部解析程序先完成时间对齐、坐标标定和脱敏。每行一帧，仅需传入锥桶中心及同坐标系的自车位姿。以下数值完全虚构。

~~~json
{"episode_id":100,"ts_us":0,"pose_ts_us":0,"rear_pose_dr":[100,200,90],"cones_dr":[[98,205],[103,207]]}
{"episode_id":100,"ts_us":100000,"pose_ts_us":100000,"rear_pose_dr":[100,200.15,90],"cones_dr":[[103,207],[98,205],[98,209]]}
~~~

- 行程整数编号在实车库内唯一。DR 重定位后更换编号，防止跨断点生成窗口。一个行程保存在一份文件中，时间戳严格递增。允许行程间重启时钟。
- 时间戳为整数微秒，名义帧率 10 Hz。`pose_ts_us` 省略表示调用方已完成同步。若提供，必须等于测量时间。重复和逆序帧在训练时会报错，超过 150 ms 的间隔会截断窗口。
- 位姿为后轴中心 X、Y（米）、航向（度）。沿 DR +X 为 0°，逆时针为正。锥桶是同一 DR 系的无序全局中心，允许每帧点数不同。二维或已调平的三维点均可，忽略第三列。不要用整段日志事后融合的地图作为输入。
- 沿车头向前为局部 X，左为局部 Y。例中首帧第一个锥桶应在前方 5 m、左侧 2 m。空列表代表没有检测，不能补零。不同坐标原点的散点和姿态不可直接混用。
- 没有 CAN 转向时，后续位姿提供监督。若连自车位姿都没有，只有静态锥桶点无法还原实际行驶轨迹。不要伪造转向、速度或 DR。

每个有效样本需要当前及过去 4 帧完整观测和未来 2 s 位置。规则采样下至少需要连续 24 帧。未来标签按时间插值到 20 个预测点，并投影到当前后轴系。输入按采集时能看到的点生成，标签不参与推理。空点帧清除输入历史，但有效位姿仍可用于此前窗口的标签。

## 本地流程

1. 检查行程时间连续性、转向正负、点数、坐标单位和重复编号。原始数据保留只读副本。标记人工接管、倒车或异常段，按完整采集行程划分训练、验证、独立测试。关联片段、重复采集和增强副本必须在同一组。工具只能检查编号，无法识别同一日志的改名副本。
2. 使用[工作台](studio.md)显式传入已脱敏 JSONL。启动前确认输入输出路径均位于受控目录。独立测试集不用于模型挑选。程序把文件读入内存，建议先按小批次核对。
3. 先观察输入方向与断点，再保存训练版本。实车训练必须显式选定完整行程。每次评估分别报告来源、场景、有效窗口量、平均距离误差 ADE 和末点距离误差 FDE。不要把位置误差换算成实车通过率。

## 逐帧推理

~~~python
from carroute.common.config import load_config
from carroute.data.trajectory import TrajectorySpec
from carroute.model.trajectory import RearTrajectory

sensor = load_config()["sensor"]
spec = TrajectorySpec()
stream = spec.stream(sensor)
model = RearTrajectory(sensor, spec).restore("checkpoints/dr/trajectory.npz")
# rows 由本地解析器提供，只含上文接口字段
for row in rows:
    observation = stream.push_dr(**row, heading_format=spec.heading_format)
    prediction = model.predict(observation)
    if prediction is None:
        continue
    assert prediction.shape == (20, 2)
~~~

一个行程使用独立的 stream。在线重复或迟到帧会被忽略。未凑齐历史、空帧、不同步或无有效输入时不会产生可用预测。预测结果仅用于离线分析和仿真。
