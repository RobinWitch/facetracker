# 模型与标准状态

这些文件由 [assets.py](../assets.py) 以包内相对路径读取。每次加载时对照 [manifest.json](manifest.json) 校验大小和 SHA-256。首次检出可在仓库根目录运行以下命令，无需先安装 NumPy 或 UE。

```powershell
git lfs pull
python -B -S .\outputs\facetracker\check_env.py --target assets
```

## 图像推理

| 文件 | 大小 | 用途 |
|---|---:|---|
| `FaceDetector.onnx` | 12.73 MB | 初始化及丢失后的单人脸检测 |
| `HeadPoseTracker.onnx` | 64.49 MB | 1,573 个关键点、置信度、头姿与关节投影 |
| `GenericRigSolver.onnx` | 47.46 MB | 从对齐后的人脸裁片估计 174 个 GUI 控制 |
| `tongue_keypoint.onnx` | 2.33 MB | 从 32 × 32 灰度嘴部裁片估计舌头可见性 |

前三个网络对应 Epic Games UE 5.8.1 的 `GenericTracker/FaceDetector`、`RealtimeMono/HeadPoseTracker` 和 `RealtimeMono/GenericRigSolver`，原始 ONNX 权重由 Git LFS 保存。独立 B 不加载第三个网络。

口部模型来自 [ExVR 的固定版本](https://github.com/xiaofeiyu0723/ExVR/blob/bc1180a7aca1ab6fb9e322107a8491a111a328b3/modules/tongue_keypoint.onnx)，权重保持原样，随附[该版本的许可文件](EXVR-LICENSE.txt)。口部裁剪和推理见 [tongue.py](../tongue.py)，滞回、短时丢帧和闭唇处理见 [TongueFilter](../../tracking/tongue.py)。

## 标准状态

- [rig.json](rig.json) 包含 GUI 与 raw 名称及顺序、映射分段、控制范围和 265 点标准头部模板。单位为厘米。
- [smoothing.json](smoothing.json) 保存每条原始控制曲线的滤波方式和参数。历史窗口属于各自的 Tracker 实例。
- `landmark_basis.npz` 由 FaceBench 在 UE 5.8.1 的 `SKM_Face` 上按 [make_steps](../../tracking/basis.py) 采样，用 [correspondence](../../tracking/geometry.py) 筛选 172 个点。`steps[157,172,3]` 包含中性与三档单通道姿势，`levels` 为 0.45、0.85、0.15。`indices` 指向输入关键点，`groups` 为解剖分组，`fit` 区分拟合点和其他点，`channels` 存储 52 通道顺序。文件不含三角形、贴图或个人脸型。

运行时的中性参考、姿态和滤波历史只在当前流内更新。`reset()` 会重新采集个人参考。按 V 主动保存的会话单独存放在 `outputs/recordings`。

## Win64 原生库

[native/](../native/) 提供已编译的 `sampling.dll` 和 `gpu_tracker.dll`。前者负责 AVX2 图像采样及头部平移求解，后者用 D3D12 和 DirectML 调度裁剪与推理。ONNX Runtime 与 DirectML 运行库从当前 Python 环境加载。

仅重编原生库时需要 MSVC、Windows SDK 和本机 UE 5.8 提供的 Eigen 与 ONNX Runtime 头文件。设置 `UE_ENGINE_ROOT` 指向 `Engine` 目录，分别运行 [BuildSampler.cmd](../native/BuildSampler.cmd) 和 [BuildGpuTracker.cmd](../native/BuildGpuTracker.cmd)。常规跟踪使用随仓库提供的 DLL。
