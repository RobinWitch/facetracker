# 安装、模型与可选 UE 环境

[项目入口](../README.md) · [Tracker API](../facetracker/README.md) · [数据格式](data.md)

## 首次安装

只需要当前仓库。推荐 Windows 10/11 x64、Python 3.13 x64、支持 AVX2 的 CPU、支持 DirectML 的 GPU 以及 Microsoft Visual C++ x64 运行库。安装 Git 和 Git LFS 后，从准备存放项目的目录运行。

```powershell
git lfs install
git clone https://github.com/RobinWitch/facetracker.git
Set-Location .\facetracker
.\Setup.cmd
```

[Setup.cmd](../../Setup.cmd) 在仓库根目录创建 `.venv`，拉取尚未检出的 LFS 模型，核对文件，安装 [requirements.txt](../requirements.txt)，然后检查三条独立跟踪路径。首次创建环境时可以显式指定解释器，例如 `.\Setup.cmd "D:\Python313\python.exe"`。如果已有完整权重的离线源码包，解压后直接运行安装脚本即可。首次安装 Python 包需要网络或本机可用的 wheel 缓存。

以下命令从仓库根目录执行。把 `take.mp4` 换成一段开头约半秒为自然正脸的视频。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
Set-Location .\outputs
.\Check_Environment.cmd --target trackers
.\Export_Tracker.cmd .\take.mp4 --format metahuman --csv .\mh.csv
.\Export_Tracker.cmd .\take.mp4 --format arkit52 --method curve --csv .\a.csv
.\Export_Tracker.cmd .\take.mp4 --format arkit52 --method landmark --first --csv .\b.csv
```

从 `outputs` 调用 Python 模块时，使用 `..\.venv\Scripts\python.exe -m facetracker.export --help`。若已有独立的 Python 环境，可以在该环境中运行 `python -m pip install -r .\requirements.txt`，再配置启动脚本使用的解释器。请让 `onnxruntime-directml` 独占 `onnxruntime` 导入名，避免和 CPU 或 CUDA 发行包同时安装。

## 权重和默认状态

[推理模块](../facetracker/inference/) 只从包内相对路径加载资源。推理过程无需联网。程序会对照 [manifest.json](../facetracker/inference/models/manifest.json) 检查文件长度与 SHA-256。进入 Git 仓库根目录运行 `git lfs ls-files` 可看到三份主模型。若收到指针文件，执行 `git lfs pull` 后再预检。

| 文件 | 保存方式 | 使用方 |
|---|---|---|
| `FaceDetector.onnx`、`HeadPoseTracker.onnx` | Git LFS | 三条路径共用的人脸检测、1,573 个点和头姿 |
| `GenericRigSolver.onnx` | Git LFS | MetaHuman 和 A 的 174 维 GUI 控制推理 |
| `tongue_keypoint.onnx` | Git | A、B 共用的口部分类器 |
| `rig.json`、`smoothing.json` | Git | 标准头部模板、GUI 到 251 条 raw 的映射和默认滤波参数 |
| `landmark_basis.npz` | Git | B 首轮拟合的标准探针、通道名、点序和拟合掩码 |
| `sampling.dll`、`gpu_tracker.dll` | Git | Win64 图像采样、头部平移求解和 D3D12 裁剪 |

标准探针来自 UE 5.8.1 的参考白模。个人中性参考在跟踪时根据输入重新建立。录像、个人校准、UE 编译缓存和本机配置均不随仓库分发。权重来源及文件结构见[模型说明](../facetracker/inference/models/README.md)。

## 可选的 UE 5.8 反馈与白模工具

| 任务 | 运行条件 |
|---|---|
| MetaHuman、A、B 首轮 | 上面的 Python 与 DirectML 环境，无需 UE |
| B 二次反馈 | UE 5.8、MetaHuman 资产、MSVC、Windows SDK、pywin32 |
| [四路白模预览](comparison.md) | 上述 UE 环境及 Pillow、ModernGL、Numba、微软雅黑。按 V 录制还需要 PyAV 与 libx264 |
| [离线对比](comparison.md) | 上述 UE 环境。对比视频需要 PATH 中带 libx264 的 FFmpeg，`--no-video` 可省略编码 |
| [已有 raw CSV 转换](../使用说明.md) | `mh_to_arkit.py` 可以单文件使用，只依赖 Python 标准库 |

B 单路默认检测 `UnrealEditor-Cmd.exe` 和 `face_landmarks.json`。两者都存在时启用二次反馈，否则使用内置变形基。明确指定 `--first` 或 `refine=False` 会固定使用内置变形基。指定 `--refine` 或 `refine=True` 会强制启用 UE，缺少环境时直接报告错误。四路预览及离线评测还要渲染或测量真实白模，始终需要 UE。

UE 需包含 `MetaHumanCharacter/Content/Face` 下的 `SKM_Face`、`PA_MetaHuman_ARKit_Mapping`、`ABP_Face_PostProcess` 和 `IdentityTemplate/face_landmarks.json`。首次运行会把 [RigBench](../facetracker/RigBench/) 的源码复制到工作目录并编译 FaceBench。更换引擎后请切换工作目录或使用 `Run_AB.cmd 视频路径 --build`。

## 可选本机配置

正常运行三条独立跟踪路径无需配置文件。若要指定非默认 UE 位置或其他解释器，在 `outputs` 目录把 [paths.example.ini](../paths.example.ini) 复制为 `paths.local.ini`，取消需要的行前面的注释并填写路径。保存为 UTF-8，路径不加引号。升级已有安装时，若本地 `python` 指向旧环境，可以删去这一行，让启动脚本自动选用 `.venv`。

```ini
[paths]
engine=D:\Epic Games\UE_5.8\Engine
work=..\work
```

| 配置项 | 环境变量 | 作用 |
|---|---|---|
| `python` | `MH_AB_PYTHON` | 供 CMD 启动脚本使用。未指定时依次查找 `outputs/.venv`、根目录 `.venv`、PATH |
| `engine` | `MH_AB_ENGINE` | UE 的 `Engine` 目录。未指定时读取 `UE_ENGINE_ROOT`，再尝试 Program Files 中的 UE 5.8 |
| `work` | `MH_AB_WORK` | 可写工作目录，保存编译缓存、临时网格和日志，默认 `../work` |
| `samples` | `MH_AB_SAMPLES` | 可选，仅供无参数启动 `Run_AB.cmd` 时查找三段回归片段 |

命令行或构造参数优先于环境变量，环境变量优先于配置文件。相对目录以 `outputs` 为基准，`python` 请填绝对路径。

## 定位问题

在 `outputs` 目录运行 `.\Check_Environment.cmd --target 目标`。`assets` 只校验仓库资源，`trackers` 检查三条独立跟踪路径，`all` 额外检查 UE、预览和离线视频。支持单独指定 `metahuman`、`curve`、`landmark`、`refine`、`preview` 或 `batch`。省略目标时，根据本机 UE 可用性选择 `all` 或 `trackers`。预检不会开启摄像头或推理，实际验收请用已知视频。

| 现象 | 建议检查 |
|---|---|
| 权重只有约 130 字节 | Git LFS 未检出大文件。运行 `git lfs pull` 和 `.\Check_Environment.cmd --target assets` |
| 加载 DLL 或 DirectML 失败 | 检查解释器是否为 x64、`onnxruntime/capi` 下的 `DirectML.dll` 与 `onnxruntime.dll`、VC++ 运行库和显卡驱动 |
| UE 编译失败 | 核对 `engine` 指向 Engine 层、MetaHuman 资产、MSVC 和 Windows SDK。单路导出可用 `--first` |
| B 暂时没有输出 | 查看 `tracker.state`。`calibrating` 需要连续正脸中性帧，`lost` 需检查遮挡和图像质量 |
| 预览或离线评测退出 | 查看 `work/live_preview.log`、`work/live_ue.log` 和离线目录的 `failure.log` |
