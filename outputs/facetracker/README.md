# facetracker · Tracker API 与解算实现

[项目入口](../README.md) · [环境](../docs/runtime.md) · [数据契约](../docs/data.md) · [对比工具](../docs/comparison.md)

## 1. 统一接口

从 `facetracker` 导入 [MetaHumanTracker](trackers/metahuman.py)、[ARKit52Tracker](trackers/arkit52.py) 和 [TrackerFrame](trackers/frame.py)。它们的输入是单目图像。`tracking/` 里的 `CurveTracker` 和 `LandmarkTracker` 是已知曲线或几何观测时使用的底层解算器。

```python
from facetracker import ARKit52Tracker, MetaHumanTracker

mh = MetaHumanTracker()
a = ARKit52Tracker(method="curve", subtract_neutral=False)
b = ARKit52Tracker(method="landmark", correct_shape=True, refine=False)
```

进入 `with tracker:` 时加载[仓库内的模型和默认状态](inference/models/)，退出时释放资源。B 仅在启用二次反馈时启动 FaceBench。三个实例各有独立的模型和时序状态，同时比较时请用现有四路工具共享观测。

| 接口 | 语义 |
|---|---|
| `step(bgr, dt=1/30)` | 按时间顺序输入单帧 `uint8[H,W,3]`，通道顺序 BGR。`dt` 是正的有限秒数。一个实例对应一路流，由单一线程调用。 |
| `tracker.names` | 打开后可读的通道名元组，顺序与结果向量一致。 |
| `tracker.state` | `closed` 未打开或已关闭，`ready` 等待首帧，`calibrating` 正在采集中性，`tracking` 有输出，`lost` 当前无有效人脸或解算不可用。 |
| `reset()` | 换人、跳转片段时显式重置模型历史和个人校准。图像尺寸变化时自动重置。 |
| `close()` | 结束流并释放模型和 UE 资源。优先使用上下文管理器。 |

`step` 成功返回 `TrackerFrame`，校准中或观测丢失时返回 `None`。丢失时清空未完成的校准、时序先验和舌头滤波，保留已经完成的个人校准。遇到 `None` 时由上层选择保持、衰减或跳过。结果数组可以跨帧持有。

| 字段 | 类型 / 形状 | 说明 |
|---|---|---|
| `format`、`method` | 字符串与可空字符串 | `metahuman / None`、`arkit52 / curve` 或 `arkit52 / landmark` |
| `names`、`values` | 元组、`[251]` 或 `[52]` | `as_dict()` 只返回表情。按名字绑定 Rig，勿假定两个格式的索引可互换。 |
| `position_cm` | `[3]` | UE Performance 根节点绝对平移，单位厘米。 |
| `rotation_xyzw` | `[4]` | 同一根节点的绝对旋转四元数，分量次序 X、Y、Z、W。 |
| `confidence` | 标量 | 人脸观测分数。单个 blend shape 没有单独的置信度。 |

## 2. MetaHuman Tracker

[metahuman.py](trackers/metahuman.py) 使用 [MonoSolver](inference/solver.py)。HeadPoseTracker 给出 1,573 个图像点和头姿。GenericRigSolver 输出 174 个 GUI 控制量，经过 [Rig 映射](inference/rig.py)与时序滤波得到 251 条 raw 曲线。对外暴露模型原生的 `CTRL_expressions_*` 名称和数值，保留原始幅度，不施加 ARKit 的扣中性、合唇或舌头覆盖。

## 3. ARKit 52 Tracker

两种实现共享 [OUTPUT_KEYS](tracking/channels.py)、头姿定义和输出格式。图像跟踪时，[口部分类器](inference/tongue.py)估计舌头可见性，再经 [TongueFilter](tracking/tongue.py) 处理得到 `tongueOut`。仅转换已有的 raw 曲线时没有嘴部图像，直接保留反解值。两条路线均满足 `mouthClose ≤ jawOpen`。

### A · `method="curve"`

[CurveTracker](tracking/curve.py) 绑定 raw 名称后，使用 [mh_to_arkit.py](../mh_to_arkit.py) 中由 PA / AS 标定的投影矩阵，求带 0–1 边界的最小二乘解。51 个命名姿势参与投影，`mouthClose` 从张嘴量和四条合唇量单独估计。A 的处理次序为基础反解、可选减中性、视线行程与聚唇补偿。使用已有曲线时可以绕开图像模型。

```python
from facetracker.tracking import CurveTracker, OUTPUT_KEYS, RestCoefficients

names = ["CTRL_expressions_jawOpen", "CTRL_expressions_eyeBlinkL"]
solver = CurveTracker(names)
rest = RestCoefficients([solver.estimate(raw).inverse for raw in ([0.1, 0.0], [0.1, 0.0])])
estimate = solver.estimate([0.6, 0.3])
weights = estimate.weights(rest=rest)
print(dict(zip(OUTPUT_KEYS, weights, strict=True))["jawOpen"])  # 约 0.5
```

### B · `method="landmark"`

独立 B 通过 [MonoSolver](inference/solver.py) 的 `landmarks_only=True` 路径使用检测、关键点与头姿。该模式跳过 GenericRigSolver 的加载和预热，拟合不读取 GUI、251 条 raw 或 A 的表情预测。

1. [basis.py](tracking/basis.py) 使用 `SKM_Face` 的中性和 52 个通道的 3 档响应，共 157 个姿势。内置变形基只保留 172 个对应点。首轮用 0.45 的有限差分，反馈阶段按首轮幅度混入 0.85 的局部响应，0.15 留给诊断。`mouthClose` 探针会同步打开下巴。
2. [geometry.py](tracking/geometry.py) 将 172 个对应点分为 4 个眼角锚点、112 个拟合点和 56 个评估点。头部局部坐标用厘米，图像坐标用像素。校准期用投影雅可比估计固定的个人形状偏移，拟合时叠加到参考点。
3. [landmark.py](tracking/landmark.py) 构造加权投影残差、唇缝与眼睑点对残差，加入幅度和时间先验后做非负最小二乘。自由张嘴量和合唇下移量在输出时合成为 `jawOpen`、`mouthClose`。虹膜可见性、下巴位移等约束见 [motion.py](tracking/motion.py)。
4. `refine=False` 直接使用内置状态，首轮结束即返回。`refine=True` 通过 FaceBench 在本机采样完整探针，并用首轮权重驱动 UE，取得蒙皮顶点后再拟合一次残差。`refine=None` 时按编辑器和人脸标注文件是否存在来选择。可读取 `tracker.refine` 确认实际模式。

| 参数 | 默认值 | 作用域 |
|---|---|---|
| `method` | 必填 | `curve` 或 `landmark` |
| `subtract_neutral` | `False` | A 和 B 各自扣除输出空间的中性基线。B 的首轮与反馈基线独立。 |
| `correct_shape` | `True` | 仅 B。对齐个人中性几何，作用在拟合之前。 |
| `refine` | `None` | 仅 B。自动选择。`False` 固定内置首轮，`True` 强制 UE 反馈。 |
| `revised` | `True` | 启用收嘴和眼部修正。设为 `False` 可对照原实现。 |

B 以及开启减中性的 A 会采集连续正脸帧，目标帧数为 `clip(round(0.5 / dt), 8, 20)`。转头过多或丢脸会中断采集。**完成校准的当帧即产生第一条输出**。B 即使关闭脸型校正也需要建立点位、相机与基线参考。

### 直接接已有的二维点

`Observations(steps, sections, ids, landmark_json, xy, quat, hw, fps)` 的 `xy` 为 `[T,1573,2]` 像素，`quat` 为 `[T,4]` 的 XYZW 四元数，`hw=(height,width)`。点序必须和该 HeadPoseTracker 一致。`steps`、`sections`、`ids` 来自同一套 UE 白模。批处理入口见 [offline/batch.py](offline/batch.py)。

```python
from facetracker.tracking import LandmarkTracker, Observations


def fit_first_pass(rig, landmark_json, xy, quat, hw, fps):
    obs = Observations(rig.steps, rig.sections, rig.ids, landmark_json, xy, quat, hw, fps)
    solver = LandmarkTracker(obs, rig.steps, correct_shape=True)
    weights, milliseconds = solver.run()
    return weights, milliseconds
```

流式求解用中性片段构建 `Observations`，随后调用 `solver.step(points, rotation, hw, fps, history=history, feedback=rig.feedback)`。此处 `rotation` 是 `3×3` 矩阵。`history` 初始化为 `(None, None)`，成功时保存 `result.history()`，跟踪中断时清空。`result.weights` 为最终权重。输出减中性只用于下游，不写回求解历史。

## 4. 模块边界

- [inference/](inference/) 提供检测、关键点、头姿、GUI 控制推理、通道映射和口部分类。[models/](inference/models/) 保存权重及标准状态，[native/](inference/native/) 提供 Windows x64 原生库及其构建源码。
- [trackers/](trackers/) 负责图像输入、状态、资源生命周期和对外返回值。[tracking/](tracking/) 负责数值求解，不持有摄像头。
- [ue/](ue/) 管理引擎进程、文件与共享内存。[FaceBench.cpp](RigBench/Plugins/FaceBench/Source/FaceBench/Private/FaceBench.cpp) 把 raw 或 PA 映射得到的控制送进后处理蓝图与 RigLogic，输出 LOD0 顶点。实时共享缓冲区会被下一次请求覆盖。
- [live/](live/) 的四路预览共享一份图像模型观测。暂停时只重算选项，保持输入和历史不变。[offline/](offline/) 独立解码两遍并核对源帧号，供回归评测。
- [tests/](tests/) 使用合成数据和替身模型。运行 `python -m pytest -q facetracker/tests`，无需摄像头、UE 或个人录像。
