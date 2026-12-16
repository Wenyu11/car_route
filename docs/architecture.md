# CarRoute 框架与扩展契约

[首页](../README.md) · [工作台操作](studio.md) · [新增车型与复现](profiles.md) · [评估与判定](evaluation.md) · [实车数据](real-data.md)

## 模块如何协作

工作台以车型和场景组成的方案为单位隔离行程、数据集、模型和验收规则。Vue 页面管理交互，FastAPI 校验输入，Python 核心负责生成、训练与评估。命令行复用核心模块，浏览器不需要实现车辆运动学或计算验收结果。

| 环节 | 入口 | 主要责任 |
|---|---|---|
| 车型与场地 | [profiles.py](../carroute/studio/profiles.py) · [Profiles.vue](../studio/src/Profiles.vue) | 方案校验、左右预检、保存与选择工作区 |
| 数据与划分 | [library.py](../carroute/studio/library.py) · [drives.py](../carroute/data/drives.py) | 行程来源、归档、分组、指纹、版本和训练快照 |
| 感知与监督 | [cone_stream.py](../carroute/perception/cone_stream.py) · [trajectory.py](../carroute/data/trajectory.py) | DR 对齐、鸟瞰栅格、连续窗口与未来目标 |
| 网络与训练 | [模型注册表](../carroute/model/registry.py) · [训练循环](../carroute/train/trajectory.py) · [制图](../carroute/train/figures.py) | 架构选择、权重读写、验证、独立测试及导出 |
| 闭环 | [场景注册表](../carroute/scenarios/registry.py) · [四轮运动学](../carroute/simulated/four_wheel.py) · [评估器](../carroute/eval/four_wheel.py) | 同一场景生成示范、执行闭环、提供回放 |
| 任务与报告 | [workflow.py](../carroute/studio/workflow.py) · [acceptance.py](../carroute/eval/acceptance.py) · [ReportReview.vue](../studio/src/ReportReview.vue) | 任务状态、微调来源、报告统计与比较、正式验收 |
| 本地接口 | [server.py](../carroute/studio/server.py) · [contracts.py](../carroute/studio/contracts.py) · [workspace.js](../studio/src/workspace.js) | 请求校验、方案路由、前端状态和下载 |

**数据边界**。按完整行程先分组，再生成滑动窗口。保存版本时校验数据指纹，仿真同种子的镜像及补充示范视为同一布局。微调沿父模型链核对已用分组，防止已训练布局进入验证、测试布局回流训练和已知布局复用为闭环考题。实车记录间的潜在关联仍需采集方核实。工作台面向本机单用户，一次执行一个后台任务。

**复现边界**。试跑配置描述从头训练的合成数据实验。自选数据和微调还要保留行程、分组、父模型、权重与 run.json。正式验收保存执行时的参数和权重摘要。报告按场景、实现、地图、种子等条件判定是否可比，开环再核对分组指纹。修改契约时为不兼容格式分配新版本，避免把旧数据按新含义解释。

## 添加车型或更改转向方式

1. 车辆仍符合低速刚体四轮运动学时，用 **车型与场景** 复制模板或修改 [5380 示例](../configs/examples/5380-four-fit.json) 的 profile。尺寸单位为米。前悬由车长减去轴距和后悬得到。前后轮距是对应车轴左右轮中心距离。
2. mode 取 four 或 front。轮位使用 FL、FR、RL、RR。每个转向轮配置 min_deg、max_deg、rate_deg_s，左转为正。仅前轮模式锁定后轮，参考[前轮配置](../configs/examples/5380-front-wide.json)。场地填写两列锥桶中心的全宽，Profile.build 转成内部半宽。
3. 先预检两个方向，再另存为新方案，生成少量示范并回放。核对前后悬、左右角度符号、轮角限幅和几何碰撞。随后用独立种子验收。若要引入侧滑、时延或另一种底盘，需要扩展运动学、示范与闭环实现，并在报告中区分运动模型。

## 开发一个新场景

V1 面向每个布局都能测左、右两个方向的任务。按 [Scenario 协议与运行时检查](../carroute/scenarios/contracts.py) 实现以下接口。

| 成员 | 约定 |
|---|---|
| kind、title | 唯一带版本的字符串 ID 和工作台名称 |
| expert(cfg, seed, *, replay_side) | 生成一条完整专家行程。replay_side 为 None 时按场景确定方向，+1 和 −1 分别强制左、右 |
| rollout(cfg, net, seed, sign, scene) | 以同一几何与观测规则执行闭环。sign 为 +1 或 −1，scene 为 None 表示离线，CARLA 适配器提供 place、observe、draw |

**专家帧**只有四个字段。episode_id 等于 seed，ts_us 从 0 开始每次加 100000，rear_pose_dr 为后轴中心的全局 [x, y, 航向角]，cones_dr 是无序全局锥桶中心列表。坐标为米，角度从 DR 正 X 向正 Y 逆时针增加。允许某帧没有锥桶。每条示范至少 24 帧，禁止向输入追加未来真值或控制标签。

**闭环结果**返回 Episode，包含 seed、direction（left 或 right）、reason、min_gap_m、wheel_center_gap_m、cones 和 frames。回放行程编号为 2 × seed，右转再加 1。可附上 predicted_xy、wheel_deg、target_deg。终止原因限 success、collision、off_course、timeout、missing_history、ambiguous_entry。成功场次要求车身净距为正。

**扩展示例**。在[场景注册表](../carroute/scenarios/registry.py)查看 ShortRangeCorner。它继承 StrictCorner，在模拟噪声和漏检后仅保留 9 m 内的检测，物理锥桶保持不变。专家示范和闭环评估共用 observe。新类实例加入 SCENARIOS 的注册循环，重启服务后用 [4900 短视距示例](../configs/examples/4900-short-fit.json) 替换 scene.kind 并试跑。检查同种子可复现、两侧回放正确、场景切换后历史记录隔离。

转为 S 弯或其他拓扑时还需定义新的几何参数、合法性检查、示范器、入口和终点、碰撞及超时判定、CARLA 放置逻辑。同步更新 Profile.scene 对应的 Corner 数据结构和 Profiles.vue 表单。若无法按左右配对，先定义新的采样和验收协议。直接沿用直角弯验收会改变通过率的含义。

## 开发一个新网络

1. 按 [PooledMLP 示例](../carroute/model/pooled_mlp.py) 继承 [TrajectoryModel](../carroute/model/trajectory.py)，设置唯一的 architecture（例如 my_network_v1）和 title。构造函数接收 sensor、spec，先调用 super().__init__(sensor, spec)，随后定义可训练层。
2. 实现 forecast(bev_history, motion)。保留基类 forward 的检查及 predict 的历史预热逻辑。历史按从旧到新排列，全部对齐到当前后轴坐标系，X 向前，Y 向左。B 是批大小，H、W 来自 sensor。
3. 在[模型注册表](../carroute/model/registry.py)导入类并加入 MODELS 的注册循环。重启后在训练参数中选择新架构，或修改试跑文件的 trial.settings.architecture。用同一版行程和评估种子从头训练，比较开环误差和闭环表现。

| 张量 | 默认形状 | 语义 |
|---|---|---|
| bev_history | [B, 4, 1, H, W] | float32 占用栅格 |
| motion | [B, 4, 5] | float32 相对位移 x、y，航向差的 sin、cos，相对当前帧的时间差（秒） |
| 返回值 | [B, 20, 2] | 同设备有限 float32，当前坐标系中未来 0.1 至 2 秒的后轴位置（米），各点均相对当前原点 |

NPZ 权重携带架构、栅格、采样和预测时刻契约，加载禁用 pickle。微调要求架构和输入输出契约一致。变更预测目标或时间范围时同时修改采样、数据窗口、训练指标、控制器和回放，重新训练并测试不兼容权重的拒绝路径。

[扩展测试](../tests/test_extensions.py)遍历注册表，检查梯度、保存与重载、异常输出、确定性和左右弯。再补一条专门覆盖新行为的测试及一份不含保密数据的复现实例。

## 训练阶段和输出接口

参阅 [V2 使用手册](v2.md)和[可执行测试](../tests/test_v2.py)。每个训练任务同时有学习目标、算法顺序、模型架构与优化器。切换 Adam 和 AdamW 只改变优化器。训练入口为 [Pipeline](../carroute/train/algorithms.py)，[工作台](../carroute/studio/workflow.py)与[命令行](../carroute/train/recipe.py)均在创建任务前校验。

| 组件 | 责任与约束 |
|---|---|
| [algorithms.py](../carroute/train/algorithms.py) | 定义算法、组合、参数范围、父权重兼容性、种子隔离。保留 97000–97029 和 98000–98029。 |
| [pipeline.py](../carroute/train/pipeline.py) | 依次训练，每轮 DAgger 形成独立阶段。用 on_event 报告进度，check 响应停止，publish 登记完成的中间阶段。旧版轨迹 BC 入口保留。 |
| [dagger.py](../carroute/train/dagger.py) | 从仿真第 3 帧开始，每隔 12 帧在访问到的状态查询专家。搜索延迟、转向和回正，逐步检查碰桶与出口。选择执行专家或学习者动作。不可恢复的状态计入跳过。 |
| [转向监督](../carroute/train/steering.py) | 用相同仿真编号和方向重建示范，逐帧核对后才配对请求、上次请求与实际轮角。只给训练集尝试较小转幅增强，必须完整通过。验证和测试上一请求来自模型自身。 |
| [转向网络](../carroute/model/steering.py) | 输入张量分别为 B×4×1×96×96、B×4×5 和 B×4。输出四轮目标角，顺序 FL、FR、RL、RR，单位度。用可行运动状态的凸组合保证轮间协调。载入时校验车型、采样和传感器。 |
| [ppo.py](../carroute/train/ppo.py) | Gymnasium 二值动作。9 维观测为是否已起转、默认建议、归一化计数，以及两个动作各自的候选净距、航向误差和评分。干净几何只用于计算仿真奖励与判定。部署包只含冻结轨迹网络和数值策略参数。 |
| [评估循环](../carroute/eval/four_wheel.py) | 轨迹网络用 predict，规划策略另有 choose，直接转向用 request 并跳过轨迹评分。车身推进、10 Hz 输入、执行轮角限速和碰撞判定共用。 |
| [诊断](../carroute/diagnostics.py) | 分开统计请求和实际角度。累计请求变化为相邻帧各轮绝对差之和。距角度边界 0.1° 内计为接近限位，固定后轮不进入分母。P95 测量模型调用时间，排除通信、观测处理与几何搜索。 |

**新增训练方法**时，先在 algorithms.py 写严格的配置模型、算法名称、组合顺序和兼容规则。在独立训练模块实现采集或优化逻辑，再在 pipeline.py 加入明确的调度分支。保持训练与推理分离，禁止在模型输入加入未来标签、真实布局或转弯答案。更新 [TrainingPlan.vue](../studio/src/TrainingPlan.vue) 中的目标过滤、默认值和可编辑参数，[StageCharts.vue](../studio/src/StageCharts.vue) 只展示该算法实际产生的指标。若引入新的输出语义，另设权重格式标识，在 [load_controller](../carroute/eval/report.py) 和闭环循环中实现对应接口。最后补充可导入配置、单阶段和组合训练、加载及隔离测试。

**文件与恢复**。中间阶段位于最终目录同级的 -s1、-s2 等目录。每阶段保存 trajectory.npz 和 run.json。V2 记录包含算法、实际训练设置、父模型及哈希、数据分组指纹、额外采样种子、运行环境、指标和纠正文件摘要。命名沿用统一权重路径，格式由 NPZ 内 contract.format 决定。转向和策略训练另有 history.csv，纠正阶段有 corrections.json。重启后根据任务记录和 SHA-256 恢复已完成模型。缺失的中间权重不会登记，未完成的训练需重新提交。全量工作区可能含敏感数据，不用于公开分发。

## 推理部署契约

`POST /api/models/{model}/export/{kind}` 使用工作台原有的本机请求头和方案作用域。kind 取 zip 或 onnx，仅从已登记权重导出。训练任务运行时禁止导出。依赖可用性和架构标识在 `/api/state` 的 deployment 字段中。

`carroute/deploy/graph.py` 将直接转向网络的单层 GRU 按四帧展开，使用标准 ONNX opset 17。输入输出语义由 `contract.py` 管理，嵌入模型并写入 manifest。Python 复用训练时的散点预处理，C++ 的 `sdk/src/window.cpp` 独立实现同一逻辑。变更栅格、时间窗口、轮序或角度单位时须更新格式版本、两端校验和[接口说明](../sdk/README.md)。新增可导出架构需要提供明确的张量映射和参考输出，不能只放开工作台按钮。

安装开发与部署依赖后运行 `.\scripts\check.ps1 -Deploy`。设置环境变量 `CARROUTE_REPLAY` 为编译好的 carroute_replay.exe 绝对路径可同时对照 C++ 前轮及四轮回放。额外安装 PPO 和 Chromium 后加 `-Ppo -Browser` 可检查训练后下载流程。

## 本地 API

用以下命令打印 JSON Schema，服务运行时也可读取 GET /api/contracts。请求体为 JSON。写入请求带 X-CarRoute 值 studio，按方案操作时带 X-CarRoute-Profile 值为方案 ID。未指定方案使用默认方案。下载链接也可带 profile 查询参数。

~~~powershell
$py = ".\.venv-carla916\Scripts\python.exe"
& $py -m carroute.studio.contracts
~~~

| 方法与路径 | 请求或返回 |
|---|---|
| GET /api/state | 当前方案、数据指纹、行程、版本、模型、报告、任务、规则与注册项 |
| POST /api/profiles/preview、/api/profiles | Profile 预检、保存 |
| POST /api/sizes | SizeRequest 包含 profile、step、margin、length_limit、width_limit，返回搜索 id |
| GET /api/sizes/{key}、POST /api/sizes/{key}/cancel | 读取进度及推荐、取消搜索。新搜索替代前一搜索，不修改已存方案 |
| GET /api/corrections/{model} | 返回当前方案中该阶段的仿真采集帧和纠正点 |
| POST /api/recipes/prepare | carroute-trial-v1 或 carroute-trial-v2 配置，返回方案 id 和 trial，等待调用方启动 |
| POST /api/trial | 在对应方案提交 Trial，生成示范、训练并评估 |
| POST /api/sets | Selection 包含 fingerprint、train、validation、holdout 和可选名称，holdout 缺省为空列表 |
| POST /api/train/{version} | Experiment 可选择父权重、训练参数及普通评估计划 |
| POST /api/evaluate/{model} | TestPlan 使用 offline 或 carla，提供 seed 和 pairs |
| POST /api/release-plan、/api/release/{model} | 分别保存规则、按提交的 ReleasePlan 执行验收。mode 可为 offline、carla 或 both，pairs 为 1–100，threshold 为整数百分数 1–100 |
| GET /api/models/{model}/{file} | 有拟合记录时下载 fit.svg 或 history.csv |
| GET /api/reports/{key}/{file} | 下载 summary.json 或 cases.csv |

下面在已启动的本机服务导入并执行一份小型离线试跑。可重复读取 state 查看任务结果。

~~~powershell
$base = 'http://127.0.0.1:8767/api'
$headers = @{ 'X-CarRoute' = 'studio' }
$recipe = Get-Content configs/examples/4900-short-fit.json -Encoding utf8 -Raw
$prepared = Invoke-RestMethod "$base/recipes/prepare" -Method Post -Headers $headers -ContentType 'application/json; charset=utf-8' -Body $recipe
$headers['X-CarRoute-Profile'] = $prepared.id
$trial = $prepared.trial | ConvertTo-Json -Depth 12
Invoke-RestMethod "$base/trial" -Method Post -Headers $headers -ContentType 'application/json; charset=utf-8' -Body $trial
Invoke-RestMethod "$base/state" -Headers $headers
~~~

## 交付检查

在干净目录准备 Windows x64、Python 3.10 和 Node.js 24。首次安装需要网络。以下检查只使用合成数据，浏览器测试使用临时工作区。

~~~powershell
py -3.10 -m venv .venv-carla916
$py = ".\.venv-carla916\Scripts\python.exe"
& $py -m pip install -r requirements-dev.txt -r requirements-ppo.txt
npm.cmd --prefix studio ci
.\studio\node_modules\.bin\playwright.cmd install chromium
.\scripts\check.ps1 -Python $py -Browser -Ppo
~~~

[检查脚本](../scripts/check.ps1)依次执行 Ruff、Prettier、Vite 构建、核心测试、工作台 API 与工作流测试和验收规则测试。加 -Browser 会再跑三组 Chromium 流程，覆盖行程管理、车型与网络切换、训练、微调、隔离、配置重放、图表下载、正式验收和报告对比。加 -Ppo 会再验证尺寸预检和撤销、直接转向、DAgger 纠正回放与 PPO 训练，需安装 requirements-ppo.txt。任一步失败脚本返回非零退出码。

[GitHub Actions](../.github/workflows/quality.yml) 在推送、拉取请求或手动触发时运行同一套离线检查。引擎测试独立进行，按[评估手册](evaluation.md)运行并保存实际地图、权重摘要与逐场记录。
