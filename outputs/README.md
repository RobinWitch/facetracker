# facetracker · 单目表情跟踪 · MetaHuman 与 ARKit 52

从单目 BGR 帧估计单人表情和头姿，供数字人驱动管线使用。项目提供两个逐帧 Tracker，**先按目标 Rig 选择输出格式**。目标为 ARKit 52 时，再选曲线反解或关键点拟合。

| 输出格式 | Python 入口 | 解算路径 | 运行时 UE |
|---|---|---|---|
| MetaHuman | `MetaHumanTracker()` | GenericRigSolver 和 Rig 映射输出 251 条 `CTRL_expressions_*` 原始控制曲线 | 无需 |
| ARKit 52 | `ARKit52Tracker(method="curve")` | A 从 MetaHuman 原始控制反解 52 个系数 | 无需 |
| ARKit 52 | `ARKit52Tracker(method="landmark")` | B 用 2D 关键点、头姿和标准表情变形基拟合 52 个系数 | 首轮无需，二次反馈需要 UE 5.8 |

```text
BGR → 人脸检测、关键点、头姿
       ├─ GenericRigSolver → 174 GUI → 251 raw
       │                               ├─ MetaHuman Tracker
       │                               └─ A 曲线反解 → ARKit 52 Tracker
       └─ 2D 关键点 + 头姿 + 变形基 → B 几何拟合 → 可选 UE 反馈 → ARKit 52 Tracker
```

**选 A** 可以复用已有的 MetaHuman 表演，也可以直接转换已有 raw 曲线。**选 B** 可以围绕眼睑、唇缝、下巴等观测调节几何约束。A 和 B 使用相同的 52 通道顺序。两者输出的是单目估计值，项目没有同步的 iPhone 真值。

## 接入

在仓库根目录运行一次 [Setup.cmd](../Setup.cmd)，再进入 `outputs`。脚本会使用仓库内的模型和状态文件，无需配置其他工程路径。以下命令均在 `outputs` 目录执行。

```powershell
.\Check_Environment.cmd --target trackers
.\Export_Tracker.cmd .\take.mp4 --format metahuman --csv .\mh.csv
.\Export_Tracker.cmd .\take.mp4 --format arkit52 --method curve --csv .\arkit_a.csv
.\Export_Tracker.cmd .\take.mp4 --format arkit52 --method landmark --first --csv .\arkit_b.csv
```

用实际视频替换 `take.mp4`。只使用一种解算时，给预检命令加上 `--target metahuman`、`--target curve` 或 `--target landmark` 即可。单路导出不会启动四路窗口。省略 `--csv` 会在 `runs` 里新建时间戳目录。输出文件已存在时停止写入。B 和开启 `--subtract-neutral` 的 A 需要一段连续的正脸中性帧，建议片头预留约半秒。

## 逐帧接口

`method="landmark"` 的 `refine=False` 对应 `--first`，使用仓库内 172 个对应点的标准变形基。`refine=True` 对应 `--refine`，需要按[运行环境](docs/runtime.md)配置 UE 5.8。两者都省略时，程序在检测到 UE 编辑器和人脸标注文件时使用二次反馈，否则使用内置变形基。命令行会打印实际选择。

下面的例子按视频标称帧率传入 `dt`。接入现有采集管线时，直接把 BGR 帧和相邻帧的时间间隔交给 `step`。同一路视频只需创建一次 Tracker。

```python
import cv2
from facetracker import ARKit52Tracker, MetaHumanTracker

tracker = ARKit52Tracker(method="landmark", refine=False)
# tracker = ARKit52Tracker(method="curve")
# tracker = MetaHumanTracker()

cap = cv2.VideoCapture("take.mp4")
try:
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise ValueError("无法读取输入视频或帧率")
    with tracker:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            result = tracker.step(bgr, dt=1 / fps)
            if result is None:
                continue  # tracker.state 为 calibrating 或 lost
            curves = result.as_dict()
            print(len(curves), result.rotation_xyzw, result.position_cm)
finally:
    cap.release()
```

`result.names[i]` 对应 `result.values[i]`。`position_cm`、`rotation_xyzw` 与 `confidence` 独立于表情向量。换人或切片时调用 `tracker.reset()`。已有 251 条曲线的程序可以直接用 [CurveTracker](facetracker/tracking/curve.py) 跳过图像推理。

## 工程导航

| 工作 | 入口 |
|---|---|
| 集成两种 Tracker，确认坐标系、时序和状态 | [Python 接口和求解实现](facetracker/README.md) |
| 配置模型、UE、Python 和路径 | [运行环境与预检](docs/runtime.md) |
| 读单路 CSV、Live Link Face CSV、录制分块与标记 | [数据契约](docs/data.md) |
| 对比两种 ARKit 解算，定位某一帧 | [四路预览和离线回归](docs/comparison.md) |
| 已有 MetaHuman 动画序列或 raw CSV | [独立转换脚本](使用说明.md) |

[Live_AB_Calibrated.cmd](Live_AB_Calibrated.cmd) 和 [Run_AB.cmd](Run_AB.cmd) 是对比工具。前者为实时验证提供同一帧的输入、MetaHuman、ARKit A 和 ARKit B。后者分别跑两条 ARKit 路线，导出白模对比、Live Link Face CSV 和重投影误差。
