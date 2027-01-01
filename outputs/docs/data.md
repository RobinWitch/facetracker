# 数据契约与时间轴

[Tracker API](../facetracker/README.md) · [对比工具](comparison.md)

## 单路跟踪 CSV

[Export_Tracker.cmd](../Export_Tracker.cmd) 与 `python -m facetracker.export` 生成同一种 UTF-8 CSV。表头以 10 个元数据字段开头，随后按 `tracker.names` 排列表情。MetaHuman 文件共 261 列，ARKit 文件共 62 列。

| 字段 | 约定 |
|---|---|
| `frame` | 源视频帧号，从 0 开始。校准未完成或丢脸时跳过，后续帧号不重排。 |
| `time_seconds` | `frame / fps`，起点为源视频第 0 帧。按标称帧率计算，建议恒定帧率输入。 |
| `confidence` | HeadPoseTracker 的人脸观测分数。 |
| `position_x_cm`、`position_y_cm`、`position_z_cm` | UE Performance 根节点绝对平移，单位厘米。 |
| `rotation_x`、`rotation_y`、`rotation_z`、`rotation_w` | UE Performance 根节点绝对旋转四元数。 |
| `CTRL_expressions_*` 或 52 个 lowerCamelCase 名称 | MetaHuman raw 为原模型值，ARKit 取值在 0 到 1 之间。左、右沿用表演者的解剖侧。 |

**对齐用源帧号。** 以 15 fps 为例，B 用 8 个连续正脸帧校准，源帧 7 即可得到第一个有效结果。若 A 从帧 0 开始，两份 CSV 的第一行数据相差 7 帧。跨片段比较时还应确认视频标识和帧率。

```python
import csv

def by_frame(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return {int(row["frame"]): row for row in csv.DictReader(stream)}

a = by_frame("arkit_a.csv")
b = by_frame("arkit_b.csv")
for index in sorted(a.keys() & b.keys()):
    print(index, float(a[index]["jawOpen"]), float(b[index]["jawOpen"]))
```

## 其他 CSV 的区别

| 来源 | 表情与头姿 | 时间基准 |
|---|---|---|
| `Export_Tracker.cmd` | 251 或 52 个表情，另含绝对位置和四元数 | 保留源帧号和从片头开始的秒数 |
| `mh_to_arkit.py` | 52 个表情，只做基础反解 | `frame`、`time_seconds`。优先保留输入时间列 |
| `Run_AB.cmd` 输出 `A.csv`、`B_first.csv`、`B.csv` | Live Link Face 格式。`Timecode`、`BlendShapeCount=61`，随后为 52 个表情和 9 个旋转通道 | 相对首个有效帧，由 [livelink.py](../facetracker/offline/livelink.py) 按 30 fps 时基编码，帧号保留三位小数 |

Live Link Face 文件里的头部三轴旋转相对首个有效姿态，数值按半圈归一化。左右眼的 yaw 和 pitch 由方向系数估计，roll 为零。需要原始绝对头姿时请读单路 CSV 或 `curves.npz`。

## 离线对比目录

每次运行 [Run_AB.cmd](../Run_AB.cmd) 新建一个目录，默认在 `outputs/runs/<时间戳>/`。

- `comparison.mp4` 为无声四路对比。`--no-video` 时省略。视频重采样到 30 fps，按源帧定位请用数据文件。
- `data/<序号_片名>/curves.npz` 保存 `raw[T,251]`、`A[T,52]`、`B_first[T,52]`、`B[T,52]`，以及 `raw_names`、`arkit_names`、`frame`、`fps`、`t_sec`、`rotation_xyzw`、`position_cm`、`confidence`。T 为有效跟踪帧数。
- `data/frames.csv` 的联合键是 `clip` 与 `frame_zero_based`。`calibration=1` 表示用于脸型和静态残差校准的帧。离线批处理完成校准后可回算片头，故这里包含校准帧。单路流式接口不会回填。
- `data/metrics.json` 保存方法级和分片统计。`B0` 表示首轮，`B` 表示 UE 顶点反馈后的结果。`*_NME_pct` 为预留点平均投影误差除以外眼角间距再乘 100。`*_raw_face_delta_mm` 是与原始 MetaHuman 白模的几何差异。

`python -m facetracker.track 视频 --out 中间目录` 另存 `track0.npz` 等诊断数据。`valid` 是源帧号，`xy` 是 1,573 个像素点，`q` 是 XYZW 四元数，`A` 是曲线反解，`current` 是[历史规则映射](../facetracker/offline/reference.py)的诊断对照值。该命令只提取 B 的输入，不运行白模拟合。

## 实时录制目录

按 `V` 后才会在 `outputs/recordings/<时间戳>/` 创建会话。`input.mp4` 包含完整背景，`preview.mp4` 包含四路预览。两个视频共用毫秒时间轴，均不录音。镜像、裁剪与帮助层不改变原片。

| 文件 | 取数方式 |
|---|---|
| `session.json` | 看 `state`、写入帧数、标记数与 `record_skips`。编码队列满时整对丢弃，跳帧仅统计录制队列。 |
| `markers.csv` | `frame` 是从 1 开始的录制帧号，`time_ms` 是录制毫秒，`source_frame` 是采集帧号。按 F 标记最近一次提交的画面。 |
| `frames.csv` | 同一 `frame` 对应的状态、校准编号、算法版本、开关、`dt_ms`、采集帧号和置信度。 |
| `tracks_000001.npz` 等 | 每 300 帧一块，后缀为该块的首个录制帧号。`xy`、`raw`、`rotation`（3×3 矩阵）、`position_cm` 和各阶段系数。不可用观测用 NaN 表示。 |
| `neutral_001.npz` 等 | `frames.csv` 的正数 `calibration` 对应该编号。包含对应点、个人几何偏移、眼睛开度和输出零点。 |

格式版本 2 中，`A_inverse` 为基础反解，`A_raw` 为当前算法未减中性的 A，`A` 为实际输出。`B_first` 为首轮，`B_raw` 为当前选择的首轮或二次拟合结果，`B` 为实际输出。`revised=1` 表示启用口眼修正。旧录制可能缺少部分新增字段。

读取标记帧可以直接使用录制编号。下例在录制目录执行。

```python
import csv
import json
from pathlib import Path
import numpy as np

block = json.loads(Path("session.json").read_text(encoding="utf-8"))["block_frames"]
with open("markers.csv", newline="", encoding="utf-8") as stream:
    for mark in csv.DictReader(stream):
        frame = int(mark["frame"])
        start = 1 + ((frame - 1) // block) * block
        with np.load(f"tracks_{start:06d}.npz", allow_pickle=False) as data:
            i = frame - start
            assert data["frame"][i] == frame
            assert data["time_ms"][i] == int(mark["time_ms"])
            print(frame, data["A"][i], data["B"][i])
```

对原片重新解码时，片头不一定包含当时的中性校准，且录制时间间隔可能变化。复查某次实际输出优先读取录制的 `A`、`B` 和开关记录。
