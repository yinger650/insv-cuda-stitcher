# X5 独立拼接与防抖

程序从一个 INSV 文件里读取两路鱼眼视频、镜头标定、陀螺仪、加速度计和逐帧曝光数据。输出为带等距柱状投影标记的 HEVC MP4，使用世界坐标固定的防抖模式。编译和导出都无需原厂 SDK、原厂 PTX、Python、Frida、OpenCV、EGL 或 AI 模型。

## 依赖与安装

| 阶段 | 所需环境 |
| --- | --- |
| 硬件 | NVIDIA 显卡，支持同时解码两路 HEVC，并能按输出全景宽度编码 HEVC |
| 编译 | Linux x86-64、Git、GNU Make、C++17 编译器、pkg-config、含 `nvcc` 的 CUDA Toolkit |
| FFmpeg | `libavformat`、`libavcodec`、`libavutil` 的头文件、库和 `.pc` 文件。所用的 FFmpeg 构建须支持 CUDA 硬解 HEVC 和 `hevc_nvenc` 硬编码 |
| 运行 | NVIDIA 驱动、CUDA 运行库，以及构建时链接的动态库 |
| 可选验证 | Python 3 标准库、`ffmpeg` 和 `ffprobe` 命令行工具 |

实测环境为 Ubuntu 22.04、GCC 11、CUDA 12.1、RTX 4060 8 GB，FFmpeg 的三个开发库版本依次为 62.6.103、62.19.100、60.17.100。独立版直接调用编解码库，无需安装仓库根目录 `requirements.txt` 中的旧实验依赖。

先安装与显卡匹配的 NVIDIA 驱动和 CUDA Toolkit。在 Ubuntu 上可使用以下命令安装编译工具和 FFmpeg 开发包。已有带 NVIDIA 支持的 FFmpeg 和配套开发库时，跳过最后一行。

```bash
sudo apt-get update
sudo apt-get install -y git build-essential pkg-config
sudo apt-get install -y ffmpeg libavformat-dev libavcodec-dev libavutil-dev
```

检查驱动、CUDA 编译器和 FFmpeg。将 `CUDA_HOME` 改成实际安装目录，最后两行应分别出现 `cuda` 和 `hevc_nvenc`。

```bash
nvidia-smi
export CUDA_HOME=/usr/local/cuda
"$CUDA_HOME/bin/nvcc" --version
pkg-config --modversion libavformat libavcodec libavutil
ffmpeg -hide_banner -h decoder=hevc 2>&1 | grep -w cuda
ffmpeg -hide_banner -encoders 2>&1 | grep -w hevc_nvenc
```

## 编译和运行

请克隆完整仓库，编译会用到 `reconstruction/stitch/cuda` 下的共用源码。从仓库根目录运行以下命令。

```bash
git clone https://github.com/yinger650/insv-cuda-stitcher.git
cd insv-cuda-stitcher
make -C standalone -j4
./build/insv-stitch --help
```

将 `input.insv` 换成自己的 X5 源片。第一条命令只导出前 120 帧，第二条导出整段。防抖默认开启。

```bash
./build/insv-stitch input.insv preview.mp4 --frames 120
./build/insv-stitch input.insv panorama.mp4
```

- 单进程使用第一个可见 GPU。用 `CUDA_VISIBLE_DEVICES=1 ./build/insv-stitch input.insv output.mp4` 选择第二张卡。多张卡可以分别处理不同文件。
- 输出路径必须尚未存在。程序先在同目录写入临时文件，正常结束后才生成指定文件。3 分 22 秒、154 Mbps 的样片约需 3.9 GB。
- 每路 2880×2880 会输出 5760×2880，每路 3840×3840 会输出 7680×3840。不会把 5.7K 片源放大成 8K。NVENC 的 VBR 目标按两路 HEVC 平均码率求和设置，短片的实际码率可能偏离目标。

## 自定义安装路径与常见问题

默认使用 `/usr/local/cuda` 和 `CUDA_ARCH=native`。Makefile 会查找当前 `ffmpeg` 可执行文件所属安装目录下的 `lib/pkgconfig`。编译机没有可见 GPU，或编译和运行的机器不同，可以显式指定目标架构。下面以 RTX 4060 为例，更换工具链或架构后先清理旧构建。

```bash
export CUDA_HOME=/usr/local/cuda
export PKG_CONFIG_PATH="/opt/ffmpeg/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --variable=prefix libavcodec
make -C standalone clean
make -C standalone -j4 CUDA_ARCH=sm_89
```

| 现象 | 处理方法 |
| --- | --- |
| `nvcc` 找不到 | 检查 `$CUDA_HOME/bin/nvcc`，确认已安装完整的 CUDA Toolkit |
| `linked FFmpeg has no hevc_nvenc` | 系统版开发包可能没有硬件编码支持。即使命令行能使用 NVENC，也要确认 pkg-config 指向对应的 NVIDIA 版开发库。按上例修改路径并重新编译 |
| 运行时找不到 `.so` | 用 `ldd ./build/insv-stitch` 检查缺失的库。按上例路径可设置 `export LD_LIBRARY_PATH="$CUDA_HOME/lib64:/opt/ffmpeg/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"` |
| `output already exists` | 指定新的输出文件名。程序不会覆盖现有文件 |
| `expected two HEVC tracks in one X5 INSV` | 用 `ffprobe -hide_banner input.insv` 核对同一文件中是否有两路 HEVC 视频 |

## 当前实现

| 模块 | 处理内容 |
| --- | --- |
| [insv.cpp](insv.cpp) | 校验 V3 文件尾与索引，按字段读取 V6 标定、传感器裁剪、轨道顺序、原始 IMU 和曝光时序。分别计算传感器归一化中心与像素坐标。 |
| [stabilize.cpp](stabilize.cpp) | 静止检测和陀螺仪零偏修正，梯形积分，重力窗口及双向低通，保持水平并插值各扫描行姿态。每帧根据曝光时间、延迟和读出时长生成 51 个四元数。 |
| [stitch.cu](stitch.cu) | 按标定生成双镜头投影、重叠带和机身遮挡遮罩。按投影行位置迭代滚动快门校正。对光流校正后的坐标重新计算遮挡与融合权重。 |
| [seam.cu](seam.cu) | 在重叠带做局部亮度补偿，计算两层双向稠密逆搜索光流。低视差区域按纹理调整搜索，静止区域平滑历史位移，运动区域更新位移。 |
| [main.cpp](main.cpp) | 用 FFmpeg 通过 NVDEC 解码，在 GPU 上拼接、投影并送入 NVENC。按源视频时间戳封装，复制首条 AAC 音轨，写入全景标记。 |

程序复用仓库里自行实现的[滚动快门投影](../reconstruction/stitch/cuda/rolling_projection.cuh)、[采样](../reconstruction/stitch/cuda/line_sampling.cuh)、[时域中值滤波](../reconstruction/stitch/cuda/temporal_median.cu)和[CUDA 渲染](../reconstruction/stitch/cuda/render_stitch.cu)。这些模块直接编译进可执行文件。运行时只需要源片和系统运行库，所有参数由源文件和算法计算，未使用样片的录制时长、帧数、标定表或姿态缓存。

## 适用范围

已验证的输入是单文件 Insta360 X5，包含两路同步、等尺寸、正方形、恒定帧率、8 位 HEVC 视频，V3 尾部索引、双镜头 V6 标定、原始 IMU 和逐帧曝光记录。使用标准镜头的遮挡模型，防抖采用 `kStill`，未开启方向锁定。没有实现多文件拼接、10 位 HDR、其他机型、保护镜专用标定或其他防抖模式。输出是常规全景 MP4，不包含可供二次编辑的原始 INSV 传感器尾部。

## 验证方法

```bash
make -C standalone check
python3 standalone/verify.py input.insv panorama.mp4
python3 standalone/verify.py input.insv panorama.mp4 --reference reference.mp4 --cuda
```

第一条只需要 Make 和 C++17 编译器，用生成的元数据和运动轨迹检查解析、裁剪、曝光对齐、转动、水平校正和异常输入。第二条使用 Python 标准库、ffprobe 和 ffmpeg，检查完整输出的视频包时间戳、编码、分辨率、球面投影标记、音频包时间戳和 AAC 数据 SHA-256。验证时使用完整导出，不要加 `--frames`。

第三条可选。传入已有的参考 MP4，验证脚本会核对共同帧的时间戳和分辨率，对解码视频逐帧计算 PSNR 和 SSIM。去掉 `--cuda` 可用 CPU 解码。原厂参考片重复了一帧结尾，比较时只使用与输入对应的帧。PSNR 和 SSIM 衡量两个编码结果的相似度，不能单独证明所有场景的视觉质量相同。重点检查运动物体穿越接缝、近距离细线、相机正下方与地平线。

可以只运行 CUDA 算法的合成测试。它使用自行生成的标定信息和不同亮度的两路 NV12 缓冲区，不调用视频编解码器。检查点包括半球方向、180° 转动、恒定输入接缝、时域历史和行尾内存。

```bash
make -C standalone check-gpu
work=$(mktemp -d)
${CUDA_HOME:-/usr/local/cuda}/bin/compute-sanitizer --tool memcheck \
    ./build/standalone/test-gpu "$work/camera.insv"
rmdir "$work"
```

## 本机验证记录

在 RTX 4060 8 GB 上导出同一段 X5 夜间球场视频，时长 201.6014 秒，含 12,084 对 2880×2880 画面。输出为 5760×2880、60000/1001 fps、HEVC 全范围 BT.709。单进程墙钟耗时 164.74 秒，约 73.35 帧/秒，包含元数据、解码、拼接、防抖、编码、音频复制和写盘。目标视频码率 154,121,975 bit/s，实测 154,431,661 bit/s。所有视频 PTS 与两路原片一致，AAC 包时间戳及数据 SHA-256 一致。

在 12,084 帧共同时间轴上，用 FFmpeg 比较最终成片与先前已核对为与原厂逐字节相同的参考成片。平均 PSNR 为 **39.7656 dB**，单帧范围 38.9714–46.4398 dB。整体 SSIM 为 **0.969514**，亮度 SSIM 为 0.958316。两个输出逐像素有差异。

为检查接缝附近的细节与稳定性，分别从第 102 秒和第 143 秒起各取 240 帧。对两块 960×540 的亮度区域计算 3×3 Sobel 梯度模长均值，并对相邻帧使用 Hann 窗相位相关估计平移。各片段首帧没有前一帧，统计时跳过，合计 478 个样本。坐标为左上角像素。数值会受到纹理、物体运动和编码噪声影响，只适用于该样片。

| 区域 | 平均梯度，原厂 / 独立版 | 相邻帧平均位移，原厂 / 独立版 |
| --- | ---: | ---: |
| 侧面球网 (960, 1160) | 108.126 / 108.118 | 0.0132 / 0.0136 px |
| 底部球网 (2784, 2340) | 56.134 / 56.132 | 0.0497 / 0.0509 px |

独立版与原厂参考姿态的对照使用相同的世界固定模式和曝光时刻。每帧取 51 个姿态，共 616,284 个四元数。以两四元数在单位球面上的距离换算小角度差，最大约 0.00000182°。原片是固定机位。另将含三轴运动的合成 IMU 轨迹放入本地副本，与原厂计算结果对照前 1,120 帧，转动峰值约 47.43°，最大姿态差约 0.00000036°。该测试只检查姿态计算，无法替代手持剧烈运动的实拍验证。

另外用两路生成的 3840×3840 视频和本地 X5 元数据做了 36 帧 8K 通路测试，输出为 7680×3840，时间戳一致。尚未用 8K 原机素材核对标定、防抖、接缝和持续吞吐。

### 运行依赖与诊断

- 将独立版和共用的 CUDA 源文件单独复制到干净目录中，清空环境变量后编译并导出前 12 帧，与仓库内构建的成片片段 SHA-256 相同。文件调用跟踪只在源片处访问样片目录，未加载原厂 SDK、外置 PTX、Frida 或缓存映射表。
- CUDA 合成测试通过 Compute Sanitizer 的 memcheck、initcheck、synccheck 和 racecheck。包含硬件编解码器的完整程序在 memcheck 下出现来自 `libnvcuvid.so.1` 的 `cuArrayGetPlane` 参数告警，单独用 FFmpeg 硬件转码同一输入也可复现。此次导出与解码验证均成功，尚未确定驱动告警的根因。
- 测试机上的 FFmpeg 封装时提示 `Unsupported stereo 3d metadata. eyes not written.`。本项目输出单目全景。ffprobe 确认成片含 `Stereo 3D: 2D` 和 `Spherical Mapping: equirectangular` 标记。
