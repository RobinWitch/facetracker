# facetracker

单目 RGB 视频表情跟踪，提供 **MetaHuman 251** 和 **ARKit 52** 两种输出格式。两个 Tracker 都接收 OpenCV BGR 帧，返回命名表情系数、头部位姿和置信度。按目标 Rig 选择输出格式，使用 ARKit 52 时再指定解算方式。

| 目标 Rig | Tracker | 入口 |
|---|---|---|
| MetaHuman | `MetaHumanTracker()` | [251 条 raw 控制](outputs/facetracker/trackers/metahuman.py) |
| ARKit 52 | `ARKit52Tracker(method="curve")` | [A · 从 MetaHuman 曲线反解](outputs/facetracker/tracking/curve.py) |
| ARKit 52 | `ARKit52Tracker(method="landmark")` | [B · 从关键点与头姿拟合](outputs/facetracker/tracking/landmark.py) |

两种 ARKit 解算共享同一份 [52 通道定义](outputs/facetracker/tracking/channels.py)。A 复用 MetaHuman 的表情曲线。B 利用中性帧校正个人脸型，再根据关键点重投影误差拟合系数。两者输出的都是单目估计值。

## 运行

使用 Windows x64、Python 3.11+ 和 DirectML。先按[运行环境](outputs/docs/runtime.md)配置 [EpicMonoLive](https://github.com/RobinWitch/metahuman_facetracker/tree/611b30688a56d79085f84c2552cde2854c90440a/outputs/EpicMonoLive) 与本机路径。B 和白模对比还需要 UE 5.8、MetaHuman 资产及 C++ 编译环境。本仓库只包含跟踪、解算、导出和验证工具的源码与配置模板。

从仓库根目录进入 `outputs`，将 `take.mp4` 换成实际视频。B 需要片头约半秒的正脸中性表情。

```powershell
Set-Location .\outputs
.\Check_Environment.cmd --target curve
.\Export_Tracker.cmd .\take.mp4 --format arkit52 --method curve --csv .\arkit.csv
```

## 接入现有图像流

在 `outputs` 目录导入，或把该目录加入 Python 模块搜索路径。每路视频使用独立实例。`step` 在校准或跟踪丢失时返回 `None`，可读取 `tracker.state` 区分。

```python
from facetracker import ARKit52Tracker, MetaHumanTracker

def track(frames, fps):
    with ARKit52Tracker(method="curve") as tracker:
        for index, bgr in enumerate(frames):
            frame = tracker.step(bgr, dt=1 / fps)
            if frame is not None:
                yield index, frame.as_dict(), frame.position_cm, frame.rotation_xyzw
```

将构造函数换为 `MetaHumanTracker()` 或 `ARKit52Tracker(method="landmark")` 即可切换路径。[完整视频示例与命令](outputs/README.md)覆盖三种选择。

在仓库根目录执行 `python -m pytest -q` 可运行合成数据测试。测试依赖 NumPy、SciPy 和 pytest，无需摄像头、模型或 UE。

[依赖和路径](outputs/docs/runtime.md) · [逐帧接口](outputs/facetracker/README.md) · [文件和坐标约定](outputs/docs/data.md) · [四路验证](outputs/docs/comparison.md)
