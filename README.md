# facetracker

单目 RGB 视频表情跟踪，提供 **MetaHuman 251** 和 **ARKit 52** 两种输出格式。两个 Tracker 都接收 OpenCV BGR 帧，返回命名表情系数、头部位姿和置信度。按目标 Rig 选择输出格式，使用 ARKit 52 时再指定解算方式。

| 目标 Rig | Tracker | 入口 |
|---|---|---|
| MetaHuman | `MetaHumanTracker()` | [251 条 raw 控制](outputs/facetracker/trackers/metahuman.py) |
| ARKit 52 | `ARKit52Tracker(method="curve")` | [A · 从 MetaHuman 曲线反解](outputs/facetracker/tracking/curve.py) |
| ARKit 52 | `ARKit52Tracker(method="landmark")` | [B · 从关键点与头姿拟合](outputs/facetracker/tracking/landmark.py) |

两种 ARKit 解算共享同一份 [52 通道定义](outputs/facetracker/tracking/channels.py)。A 复用 MetaHuman 的表情曲线。B 利用中性帧校正个人脸型，再根据关键点重投影误差拟合系数。两者输出的都是单目估计值。

## 从干净环境运行

**只需克隆这一个仓库。** [推理模块](outputs/facetracker/inference/)、[模型与默认状态](outputs/facetracker/inference/models/)、[Win64 原生库和源码](outputs/facetracker/inference/native/) 均随项目提供。MetaHuman、ARKit A 和 B 首轮拟合都可以脱离 UE 编辑器运行。B 二次反馈与四路白模对比额外使用本机 UE 5.8。

准备 Windows x64、支持 DirectML 的 GPU、Python 3.13 x64、Git 和 Git LFS。三份主模型通过 Git LFS 获取。首次安装需要网络，跟踪时在本机推理。

```powershell
git lfs install
git clone https://github.com/RobinWitch/facetracker.git
Set-Location .\facetracker
.\Setup.cmd
Set-Location .\outputs
.\Export_Tracker.cmd .\take.mp4 --format metahuman --csv .\mh.csv
.\Export_Tracker.cmd .\take.mp4 --format arkit52 --method curve --csv .\a.csv
.\Export_Tracker.cmd .\take.mp4 --format arkit52 --method landmark --first --csv .\b.csv
```

将 `take.mp4` 换成实际视频，B 需要片头约半秒的正脸中性表情。`Setup.cmd` 在仓库根目录创建 `.venv`，校验模型并安装依赖。若权重文件只有一百多字节，请在仓库根目录运行 `git lfs pull`。参见[安装、预检和 UE 可选配置](outputs/docs/runtime.md)。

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

将构造函数换为 `MetaHumanTracker()` 或 `ARKit52Tracker(method="landmark", refine=False)` 即可切换路径。B 省略 `refine` 时按本机 UE 和资产自动选择，可读 `tracker.refine` 确认。需要跨机器复现实验时显式指定。[完整视频示例与命令](outputs/README.md)覆盖三种选择。

在仓库根目录执行 `.\.venv\Scripts\python.exe -m pytest -q` 可运行合成数据与状态文件测试，无需摄像头、UE 或个人录像。

[依赖和路径](outputs/docs/runtime.md) · [逐帧接口](outputs/facetracker/README.md) · [文件和坐标约定](outputs/docs/data.md) · [四路验证](outputs/docs/comparison.md)
