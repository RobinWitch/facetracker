# 运行环境与预检

[项目入口](../README.md) · [Tracker API](../facetracker/README.md)

## 按目标选择依赖

| 目标 | 所需组件 |
|---|---|
| MetaHuman 251 | Windows x64、Python 3.11+、NumPy、SciPy、EpicMonoLive、DirectML。命令行视频解码使用 OpenCV。 |
| ARKit 52 · A | MetaHuman 图像推理所需组件和本包的 `mh_to_arkit.py`。已有 raw 数据可直接调用 `CurveTracker`。 |
| ARKit 52 · B | EpicMonoLive 的 GPU 关键点分支、pywin32、UE 5.8、MetaHuman 资产、FaceBench。 |
| 四路预览 | 完整图像推理、UE 白模、pywin32、OpenCV、Pillow、ModernGL、Numba、微软雅黑。保存录制时使用 PyAV 和 libx264。 |
| 离线 A/B 评测 | 独立 GPU 关键点分支和 UE。生成对比视频还需绘制组件和 PATH 中带 libx264 的 FFmpeg。`--no-video` 省略绘制和编码。 |
| 仅处理 raw CSV | [mh_to_arkit.py](../mh_to_arkit.py) 可单文件使用，只依赖 Python 标准库。 |

验证环境使用 Windows、Python 3.13、UE 5.8.1、NumPy 2.4.4、SciPy 1.17.1、OpenCV 4.13 和 ONNX Runtime DirectML 1.24.4。实际部署请让 EpicMonoLive 运行库与解释器架构和 Python ABI 匹配。

## 外部组件

图像跟踪依赖 [RobinWitch/metahuman_facetracker 的 EpicMonoLive](https://github.com/RobinWitch/metahuman_facetracker/tree/611b30688a56d79085f84c2552cde2854c90440a/outputs/EpicMonoLive)。本仓库不含模型缓存、原生运行库、UE 资产或录像。已有兼容后端时可直接配置其路径。

首次使用可在 **facetracker 仓库根目录** 运行以下命令。需要 Git 和 Git LFS。这里只检出用到的后端目录，提交号对应本项目验证过的版本。

```powershell
git clone --filter=blob:none --sparse https://github.com/RobinWitch/metahuman_facetracker.git arkit_tracker
git -C arkit_tracker checkout --detach 611b30688a56d79085f84c2552cde2854c90440a
git -C arkit_tracker sparse-checkout set outputs/EpicMonoLive
git -C arkit_tracker lfs pull --include="outputs/EpicMonoLive/Models.zip"
```

`repo` 可指向含 `solver.py` 的 EpicMonoLive 目录，也可指向后端仓库根目录。默认布局如下。

```text
arkit_tracker/
└─ outputs/EpicMonoLive/
   ├─ solver.py, epic_assets.py, gpu_models.py, smoothing.json
   ├─ sampling.dll, gpu_tracker.dll
   ├─ Models.zip
   ├─ capture.py                                     四路预览
   ├─ arkit.py                                       可选诊断对照
   ├─ arkit_tongue.py, Models/tongue_keypoint.onnx    可选舌头分类
   └─ .venv/Lib/site-packages/                       可选兼容运行库
```

- 本包调用 `solver.MonoSolver`、`model.step`、`model.head_pose`、`model.gpu.landmarks` 等接口。任意 2D 关键点网络需要先适配点序、头姿和相机模型。
- 公开版后端即可运行两种格式、四路预览和离线对比。`arkit.py` 仅供 `facetracker.track` 额外记录旧映射。Live Link Face CSV 由本项目直接写出。
- 公开版没有单独的舌头分类器。未安装时，A 保留曲线反解的 `tongueOut`，独立 B 的该通道为零。兼容后端同时提供 `arkit_tongue.py` 和 `Models/tongue_keypoint.onnx` 时自动启用图像分类。
- `Models.zip` 需要 `rig.json`、`GenericTracker/FaceDetector.onnx`、`RealtimeMono/HeadPoseTracker.onnx`、`RealtimeMono/GenericRigSolver.onnx`。如外部工程缺少缓存，按其说明设置 `UE_ENGINE_ROOT`，在 EpicMonoLive 环境运行自带的 `epic_assets.py`。预检按已有缓存判断就绪状态。
- 人脸初始化和头姿求解使用 `sampling.dll`。独立 B 及离线评测还要求 `gpu_tracker.dll` 和 DirectML GPU 分支可用。GPU 分支准备失败时，原后端可能回退到 CPU 裁剪，此时 MetaHuman 和 A 仍可用，独立 B 会报错。
- 若 `.venv/Lib/site-packages` 存在，适配器会把它加入模块路径。一个 Python 进程只绑定一个 EpicMonoLive 工程，切换工程请重启进程。
- B 与白模工具使用 `MetaHumanCharacter/Content/Face` 下的 `SKM_Face`、`PA_MetaHuman_ARKit_Mapping`、`ABP_Face_PostProcess` 及 `IdentityTemplate/face_landmarks.json`。首次运行会把 [RigBench](../facetracker/RigBench/) 复制到工作目录并编译 FaceBench。需配置 UE 可用的 MSVC 和 Windows SDK。更换引擎版本时用新的工作目录，或通过 `Run_AB.cmd 视频路径 --build` 强制编译。

## 路径配置

从 **facetracker 仓库根目录** 进入 `outputs` 后，在独立的 Python 环境内安装依赖。确保该环境使用 `onnxruntime-directml`，避免同时安装共享 `onnxruntime` 导入名的 CPU 版。已有本机配置时保留原文件。

```powershell
Set-Location .\outputs
python -m pip install -r .\requirements.txt
if (-not (Test-Path .\paths.local.ini)) { Copy-Item .\paths.example.ini .\paths.local.ini }
```

编辑 `paths.local.ini`。按上面方式检出后端时保留 `repo=..\arkit_tracker`，使用其他位置时改为实际路径。运行 B 或白模工具前先设置 `engine`。`.cmd` 读取 `python`，直接执行 `python -m` 时使用终端当前解释器。以下示例展示如何指定其他绝对路径。

```ini
[paths]
python=D:\envs\faces\python.exe
repo=D:\tracking\EpicMonoLive
engine=D:\Epic Games\UE_5.8\Engine
work=..\work
```

| 配置项 | 环境变量 | 用途 |
|---|---|---|
| `python` | `MH_AB_PYTHON` | 启动脚本所用 `python.exe` 的绝对路径。未指定时依次查找 `outputs/.venv`、项目根目录 `.venv`、PATH。 |
| `repo` | `MH_AB_REPO` | EpicMonoLive 或对应工程根目录。未配置时尝试同级 `EpicMonoLive` 和项目根目录下的 `arkit_tracker`。 |
| `engine` | `MH_AB_ENGINE` | UE 的 `Engine` 目录，应包含 `Binaries/Win64/UnrealEditor-Cmd.exe`。 |
| `work` | `MH_AB_WORK` | 可写工作目录，保存编译缓存、临时网格与日志。默认 `../work`。 |
| `samples` | `MH_AB_SAMPLES` | 可选。仅供无参数启动 `Run_AB.cmd` 时查找三段固定回归片段。 |

构造参数或命令行参数覆盖环境变量，环境变量覆盖本地配置。`repo`、`engine`、`work` 与 `samples` 的配置文件相对路径均以 `outputs` 为基准。环境变量建议用绝对路径。启动脚本在 UTF-8 配置里读取单行 `python=完整路径`，不需要引号。

## 检查与定位

```powershell
.\Check_Environment.cmd --target metahuman
.\Check_Environment.cmd --target curve
.\Check_Environment.cmd --target landmark
python -m pytest -q .\facetracker\tests
```

省略 `--target` 会同时检查两种 Tracker、四路预览和离线对比。预检对所选目标返回退出码 0 或 1，仅检查文件和 Python 模块可发现性，不打开摄像头，不验证 GPU 实际推理。单元测试使用合成数据。部署验收还应使用一段已知视频执行[单路导出](../README.md)。

| 现象 | 核查位置 |
|---|---|
| 找不到 `solver.py` | `repo` 层级与 `Check_Environment.cmd` 打印的实际解析目录。 |
| 找不到 DLL 或 DirectML 初始化失败 | 解释器架构、`onnxruntime/capi` 下的 `onnxruntime.dll` 与 `DirectML.dll`、EpicMonoLive 原生库和驱动。 |
| UE 文件缺失或编译失败 | `engine` 指向 Engine 层，检查 MetaHuman 资产与 C++ 工具链。命令行启动可查看编译器输出。 |
| 预览退出或白模无响应 | `work/live_preview.log`（窗口启动）、`work/live_ue.log` 和离线运行目录下的 `failure.log`。 |
| B 一直没有有效帧 | 先看 `tracker.state`。`calibrating` 需要连续正脸中性参考，`lost` 需检查遮挡、图像质量与人脸可见度。 |
| 只有录制失败 | 检查 PyAV、libx264 和磁盘可用空间。实时预览和单路 CSV 导出不需要录制编码器。 |
