# 5380 严格直角弯 · V2 训练对照

2026-12-15 · [工作台使用手册](../../../docs/v2.md) · [正式验收 CSV](release.csv) · [九组压力测试 CSV](comparison.csv) · [9 m 专项 CSV](short.csv)

**结论**　保留原轨迹方案作为默认方案。直接输出请求角的加长训练在两个验收批次都达到 59/60，首组要求满分，不能替换基准。9 m 感知范围内，专门训练的 PPO 相对冻结轨迹父模型显著减少了碰桶。默认 14 m 下没有观察到 PPO 收益。不要用一个场景的结果替代另一个场景的验收。

![九组压力测试和短视距专项通过数](pass-rates.svg)

## 条件与统计口径

车型长宽高 5.380 / 2.020 / 1.838 m，轴距 3.400 m，轮距 1.736 / 1.730 m。前后悬各 0.990 m。四轮逐轮限制 −20° 到 +25°，左转为正，速率假设 30°/s。车速 1.5 m/s，采样 10 Hz，默认提前缓存 3 帧。内侧入口 4.60–5.30 m，走廊两排锥桶中心距 4.75–4.98 m，间距 0.51 m，锥桶半径 0.30 m，出口 10 m。严格直角，未放宽场地。默认感知模拟包含 5 cm 噪声、8% 漏检和起始横向偏差 ±6 cm。

使用 0.9.16 客户端和服务端，异步 Town10HD_Opt。CARLA 负责锥桶放置和回读，其余使用本地仿真。车身由低速无侧滑模型推进，扫掠检测碰桶，检查驶出位置和航向。每项 30 个布局各跑左右两次，表格显示通过场数，分母均为 60。离线与 CARLA 使用相同布局，左右弯也相关，不能合并推算独立成功概率。

92 份摘要中共有 5,520 场执行记录。复核了每份的权重哈希、60 个唯一的种子和方向组合、场地尺寸、通过计数、最小净距及策略动作变化次数。主试验和 9 m 专项分批运行，专项增加推理耗时和限位统计，组内各模型的条件指纹一致。纯几何对照单独将预测评分权重设成零。

## 原始场地验收

| 模型 | 97000 离线 | 97000 CARLA | 98000 离线 | 98000 CARLA | 两组最小净距 |
|---|---:|---:|---:|---:|---:|
| 原轨迹基准 | 60 | 60 | 60 | 60 | 10.85 / 4.13 cm |
| 轨迹 BC → DAgger → PPO | 60 | 60 | 60 | 60 | 10.85 / 4.13 cm |
| 直接转向 7 轮 BC + 2 次 DAgger | 59 | 59 | 59 | 59 | −0.73 / −0.26 cm |

- 97000–97029 要求 60/60，98000–98029 要求至少 54/60。任一环境不满足即该组未通过。直接转向两组都超过 90%，在第一组未达到基准。碰桶位于 **97018 右转** 和 **98026 左转**。如要复现，选择该模型，将普通评估种子设为对应编号，对数设为 1。
- 轨迹三阶段模型的两组 PPO 策略分别在 392 和 395 个可选时刻中改变了 0 次默认建议。原轨迹基准与三阶段模型的数据量不同，验收用于检查退化。单个算法的作用应看父模型对照。
- 直接转向加长训练在另一组 95020–95049 上也为 59/60。验证请求角 MAE 为 0.357°，独立测试 MAE 为 0.425°，最大误差 23.30°。较小的平均误差可能掩盖关键时刻的大偏差。

## 困难场景对照

每列模型在同一行使用相同布局和扰动。每行单独改变一项条件，使用不同的种子段。五个轨迹或规划方案的通过数在下列九组均相同，单列显示，逐项净距及决策数见 [完整 CSV](comparison.csv)。

| 条件 | 起始种子 | 几何、轨迹 BC、轨迹 DAgger、两种 PPO | 转向 BC | 转向 BC + DAgger | 转向加长训练 |
|---|---:|---:|---:|---:|---:|
| 原始场景 | 99000 | 60 | 35 | 49 | 60 |
| 横向偏移 ±15 cm | 99100 | 60 | 35 | 44 | 55 |
| 横向偏移 ±30 cm | 99200 | 59 | 29 | 35 | 43 |
| 漏检 15% | 99300 | 60 | 35 | 51 | 60 |
| 漏检 30% | 99400 | 60 | 37 | 53 | 58 |
| 噪声 10 cm | 99500 | 60 | 33 | 44 | 58 |
| 噪声 15 cm | 99600 | 60 | 36 | 52 | 57 |
| 无提前缓存 | 99700 | 44 | 27 | 26 | 32 |
| 9 m 短视距 | 99800 | 2 | 19 | 6 | 3 |

纯几何仍执行轨迹推理，但关闭预测对候选评分的影响。两种 PPO 分别从轨迹 BC 和轨迹 BC → DAgger 的权重开始。转向 BC 和第一次 DAgger 共享 20 条示范和相同的 3 轮 BC。第一次纠正改善常规场景和漏检，短视距下退化。加长训练还改变了 BC 轮数、纠正轮数和布局数量，不能将全部变化归因于 DAgger。

## 9 m 专项复核

在目标视距重新训练轨迹 BC，冻结该网络，训练 256 个 PPO 决策步。在同一组布局比较父模型的几何建议与确定性 PPO。以下结果为独立闭环评估。训练图中的交互通过率使用探索动作。

| 布局 | BC 离线 / CARLA | BC → PPO 离线 / CARLA | PPO 改变建议次数，每个环境 | PPO 最小净距 |
|---|---:|---:|---:|---:|
| 95200–95229 | 4 / 4 | 60 / 60 | 180 / 419 | 3.87 cm |
| 99800–99829 | 6 / 6 | 60 / 60 | 179 / 410 | 5.60 cm |

两组分别提升 93.3 和 90.0 个百分点。99800 批次也是先前发现短视距问题的压力测试集，不能当作全新盲测。结果只代表本次训练种子和这两组布局，未验证跨车型、跨视距泛化或真实车辆表现。最小净距仍低于尺寸搜索示例中的 10 cm 目标。正式验收按碰桶和驶出判定，不包含额外的 10 cm 要求。

## 复现

按[安装步骤](../../../docs/v2.md)准备 Python、工作台和 PPO 依赖。使用新的输出目录。命令中 `--short` 和 `--release` 都需要本机 2190 端口运行 Town10HD_Opt。正式验收未通过时，命令写完所有结果后以非零状态退出。命令行试验固定种子，硬件和线程数可能导致浮点末位及权重哈希变化。单独重复 PPO 时冻结轨迹哈希相同，观察到策略张量最大差异约 1.2×10⁻⁷。CSV 对应首轮实测权重。

~~~powershell
$py = ".\.venv-carla916\Scripts\python.exe"
$recipes = @{
  ref = "5380-four-fit"
  plan = "5380-planning-bc_dagger_ppo"
  policy = "5380-planning-bc_ppo"
  direct = "5380-steering-bc_dagger"
  longer = "5380-steering-extended"
  short = "5380-short-ppo"
}
foreach ($key in $recipes.Keys) {
  & $py -m carroute.train.recipe "configs/examples/$($recipes[$key]).json" --out "artifacts/repro-$key"
  if ($LASTEXITCODE) { throw "Training failed for $key" }
}
& $py -m carroute.eval.benchmark --out artifacts/repro-stress `
  --model geometry=artifacts/repro-plan-s1/trajectory.npz --model BC=artifacts/repro-plan-s1/trajectory.npz `
  --model DAgger=artifacts/repro-plan-s2/trajectory.npz --model PPO=artifacts/repro-policy/trajectory.npz `
  --model DAggerPPO=artifacts/repro-plan/trajectory.npz --model directBC=artifacts/repro-direct-s1/trajectory.npz `
  --model directDAgger=artifacts/repro-direct/trajectory.npz --model extended=artifacts/repro-longer/trajectory.npz
& $py -m carroute.eval.benchmark --short --out artifacts/repro-nine `
  --model shortBC=artifacts/repro-short-s1/trajectory.npz --model shortPPO=artifacts/repro-short/trajectory.npz
& $py -m carroute.eval.benchmark --release --out artifacts/repro-release `
  --model baseline=artifacts/repro-ref/trajectory.npz --model DAggerPPO=artifacts/repro-plan/trajectory.npz `
  --model extended=artifacts/repro-longer/trajectory.npz
~~~

CSV 中 min_gap、p05 和 mean_gap 单位为米，left 和 right 为各方向通过数。每场摘要的 onset、release 分别为首个超过 1° 的请求帧、最后一次超过 1° 的下一帧，未起转记为 −1。slew 为逐轮相邻请求角绝对差之和，单位度。changed 是相对当前轨迹评分建议改变动作的次数。
