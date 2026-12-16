# 用 ONNX Runtime 回放四轮请求角

交付文件是标准 `steering.onnx`。同一份文件可由 Python 或 C++ 加载。工作台的“导出部署包”同时提供以下文件。所有示例从解压后的根目录执行。

- `manifest.json` 保存车型、传感器、输入输出定义、原权重与 ONNX 的 SHA-256、导出版本和 CPU 校验误差。
- `replay.json` 是人工生成的两段 DR 场景和 PyTorch 参考输出，不含采集行程。
- `carroute/` 是独立 Python 推理模块。运行回放无需 PyTorch、CARLA、训练集或原始权重。
- `sdk/` 包含 C++17 库、示例和测试。第三方运行库需按目标平台安装。

## Python 快速验证

在独立的 Python 3.10 CPU 环境中执行以下命令。已有 Orin 加速版运行库时跳过第一行，避免被 CPU 包覆盖。

~~~sh
python -m pip install -r sdk/requirements.txt
python -c "import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())"
python -m carroute.deploy.replay . --provider cpu
~~~

接入上游时，每个独立数据流创建一个实例，按时间顺序调用。下面用包中第一段合成帧演示。

~~~python
import json
from pathlib import Path
from carroute.deploy.runtime import ConeReplay, OnnxSteering

stream = ConeReplay(OnnxSteering.open(".", provider="cpu"))
for row in json.loads(Path("replay.json").read_bytes()):
    frame = row["frame"]
    result = stream.push(
        episode_id=frame["episode_id"],
        ts_us=frame["ts_us"],
        pose_ts_us=frame["pose_ts_us"],
        rear_pose_dr=frame["rear_pose_dr"],
        cones_dr=frame["cones_dr"],
    )
    if result["valid"]:
        print(result["ts_us"], result["target_deg"])
    else:
        print(result["ts_us"], result["status"])
~~~

## Orin 加速选项

按板端操作系统、架构及已装的 CUDA、cuDNN、TensorRT 版本选用支持对应执行后端的 ONNX Runtime 构建。参考 [CUDA 兼容表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) 和 [TensorRT 注册与兼容表](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)。无需预先生成 .ort 或 .plan 文件。

~~~sh
python -m carroute.deploy.replay . --provider cuda
python -m carroute.deploy.replay . --provider tensorrt
~~~

两套 SDK 都支持 `cpu`、`cuda`、`tensorrt`。选择 CUDA 时优先 CUDA，其余算子可交给 CPU。选择 TensorRT 时依次使用 TensorRT、CUDA、CPU。所选加速后端缺失时会报错。注册成功仍可能存在 CPU 算子，需要通过 ORT profiling 查看实际分配。先在目标机核对每帧状态与误差，再单独测冷启动、预热后延迟、内存及持续吞吐。

## 散点输入和状态

| 字段 | 约定 |
|---|---|
| episode_id | 整数行程号。DR 重置时换号或显式调用 reset() |
| ts_us / pose_ts_us | 感知与位姿时间戳，整数微秒。必须同步，只有上游已对齐时才可省略位姿时间戳 |
| rear_pose_dr | 后轴中心 [X 米, Y 米, 航向度]，沿 DR +X 为零，逆时针向 +Y 为正 |
| cones_dr | 同一 DR 系下的无序锥桶中心列表，每项 [X 米, Y 米]，无需分左右 |

SDK 将历史散点转换到当前后轴坐标系，X 朝前，Y 朝左。标称 10 Hz，连续第 4 帧开始输出。间隔超过 150 ms 或换行程会重新累计。乱序或重复帧返回 late 且不推进状态。不同步、空帧、无效点、全部在范围外分别返回 unsynced、empty、invalid、outside，并清除历史。预热返回 warming_up。无有效结果时 Python 返回 None，C++ 返回空 optional。调用方应处理异常及无效状态，不能沿用旧请求。

## 直接加载 ONNX 的接口

如果上游已实现相同的预处理，可以只下载 ONNX，用 [InferenceSession](https://onnxruntime.ai/docs/api/python/api_summary.html) 加载。单独的图接收下表中的定长 FP32 张量。可变长散点转换在 SDK 中完成。模型元数据 `carroute.contract` 给出栅格范围、采样和车型等信息。

| 名称 | 形状 | 语义 |
|---|---|---|
| bev_history | [1,4,1,96,96] | 从旧到新，当前后轴系中的二值占据栅格。行从 X 最大值向后，列从 Y 最小值向左 |
| motion | [1,4,5] | 每帧相对当前帧的 dx、dy、sin(航向差)、cos(航向差)、时间差秒 |
| previous_target_deg | [1,4] | 上一次有效网络请求，重置后首次推理用四个零 |
| target_deg | [1,4] | 唯一输出，左前、右前、左后、右后，单位度，正值左转。仅前轮模型的后轮为零 |

网络输出为目标请求角。模拟执行器另行施加变化速率限制。实测轮角、方向盘角与上次网络请求含义不同。SDK 不读写 CAN，不包含实车执行器、标定或故障接管逻辑。

## C++17

示例使用 CMake 3.16+，Linux 需要 OpenSSL 开发包与 nlohmann-json3-dev。将 ORT_ROOT 指向目标架构 ONNX Runtime 的开发目录，含 include 和 lib。也可用 `-DCARROUTE_JSON_INCLUDE=/path/to/headers` 指定 json.hpp 所在目录。

~~~sh
export ORT_ROOT=/opt/onnxruntime
cmake -S sdk -B build -DORT_ROOT="$ORT_ROOT" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
(cd build && ctest --output-on-failure)
./build/carroute_replay . cpu
~~~

Windows 使用对应的 x64 开发包和编译器，构建时加 `--config Release`，执行 `.\build\Release\carroute_replay.exe . cpu`。最后一个参数也可用 cuda 或 tensorrt。集成时链接 `carroute_ort`，包含 `carroute/steering.hpp`。创建 `carroute::Steering model(".", "cpu")`，逐帧传入 `carroute::Frame`，用 `auto result = model.push(frame)` 和 `result.valid()` 判断结果，再读取 `*result.target_deg`。构造器第三个参数可指定独立保存的可信模型 SHA-256。

## 通过条件与边界

合成回放共 46 帧，预期 30 次有效推理。逐帧状态须与参考一致，四轮最大绝对误差分别不超过 0.0001°。导出检查使用相同的上一帧请求，SDK 回放再把自己的输出送回下一帧。延迟统计只覆盖少量有效帧，适合安装检查。包内摘要用于检查文件一致性，请从可信渠道取得模型和代码。

当前已在 Windows x64 的 ONNX Runtime 1.20.1 CPU 上验证。Orin 的 CUDA 和 TensorRT 性能、数值一致性及实车表现尚未验证。仅供仿真和离线回放使用。
