# 轨迹工作台

[首页](../README.md) · [保密行程接口](real-data.md)

在仓库根目录执行，需先按首页准备 Python 环境，再安装 Node.js 24。

~~~powershell
$py = ".\.venv-carla916\Scripts\python.exe"
& $py -m pip install -r requirements-studio.txt
npm.cmd --prefix studio ci
npm.cmd --prefix studio run build
& $py -m carroute studio --port 8765
~~~

打开 [本机工作台](http://127.0.0.1:8765/)。默认展示 60 个合成行程。可用以下命令替换启动命令，显式加入真实数据或仿真报告。真实数据示例中的路径需要替换为内部受控位置。可多次提供 `--real` 或 `--report`。只指定 `--real` 时默认不加载合成行程。

仓库已有 [5380 mm 车型的两组闭环报告](../reports/carla-0.9.16/README.md)，可直接回放 120 次测试，无需启动 CARLA。

~~~powershell
& $py -m carroute studio --real E:\controlled\frames.jsonl --out E:\controlled\review --sim 60
& $py -m carroute studio --report artifacts/corner.json
~~~

1. 按全部、仿真、实车或闭环评估筛选。橙点为当前检测，绿色线为完整后轴轨迹，紫色线为之后 2 s 内的实际位置。箭头表示当前航向。回放按每秒 10 帧播放。闭环报告额外显示场地锥桶、车身矩形、四个轮心与全程最小净距。
2. 可按编号搜索，批量分配当前筛选结果，或逐行设为训练、验证、未选。分配会替换该行已有分组。切换筛选会保留其他行的选择。编号同时包含来源，实车和仿真同号行程不会相互覆盖。评估记录和没有有效窗口的行程只读。
3. 两组都至少有一条有效行程才能保存。保存后才可开始训练。已保存版本关联当前库内容指纹。刷新后可重新选择已保存的版本。验证指标为全部有效窗口的平均值。任务结束后保存网络与训练记录。
4. 默认输出目录为 `artifacts/studio-dr/<指纹前16位>/`。实际使用 `--out` 时输出到其下的指纹目录。`sets/<版本号>.json` 保存分组，`runs/<任务号>/` 保存 `trajectory.npz` 和 `run.json`。评估记录只读，不写入训练清单。使用真实行程必须指定项目外的受控输出目录。

命令行复现时保持相同的输入文件和合成行程数量，传入对应的版本清单。下面是含实车数据的路径占位示例。

~~~powershell
& $py -m carroute train --real E:\controlled\frames.jsonl --sim 60 --selection E:\controlled\review\<指纹>\sets\<版本号>.json --out E:\controlled\run02
~~~

维护时运行 `python -m unittest tests.test_studio_api`。浏览器测试先准备 Playwright Chromium，在仅包含合成行程的默认工作台旁运行 `npm.cmd --prefix studio test`。更换端口时设置环境变量 `STUDIO_PORT`。
