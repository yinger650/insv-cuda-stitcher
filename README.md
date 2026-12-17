# insv-cuda-stitcher

**Insta360 X5 · INSV · CUDA · 360° stitching and stabilization** · [中文安装和使用说明](standalone/README.md)

Export a dual-fisheye X5 recording to a stabilized 2:1 equirectangular MP4 on Linux. The standalone executable reads camera calibration, exposure and IMU data directly from the INSV. It uses NVIDIA hardware decoding and encoding, CUDA optical flow and rolling-shutter correction. It runs without Insta360 MediaSDK, vendor PTX, Frida, OpenGL, captured maps or model weights.

**独立版可直接读取 X5 双轨 INSV，完成拼接、防抖和全景 MP4 导出。** 编译和运行都不需要原厂 SDK。默认按原片两路视频的宽度之和输出，保留帧率、视频时间戳和首条 AAC 音轨。HEVC 使用两路平均码率之和作为 VBR 目标，实际码率会随内容浮动。

**RTX 4060 · 5.7K** — The standalone exporter was **1.26× as fast as Insta360 MediaSDK** on one X5 clip with stabilization enabled. [Benchmark](#rtx-4060-benchmark) · [4090 复测方法](standalone/README.md#rtx-4090-复测)

## Dependencies / 运行环境

| Component | Requirement |
| --- | --- |
| System | Linux x86-64, tested on Ubuntu 22.04 |
| GPU | An NVIDIA GPU and driver supporting two HEVC NVDEC inputs and HEVC NVENC at the full panorama width |
| Build tools | Git, GNU Make, a C++17 compiler, pkg-config and the CUDA Toolkit with `nvcc` |
| FFmpeg | Development headers, libraries and pkg-config files for `libavformat`, `libavcodec` and `libavutil`. The linked build must support CUDA HEVC decoding and `hevc_nvenc`. |
| Runtime | NVIDIA driver libraries, CUDA runtime and any shared FFmpeg libraries used at link time |

The standalone executable calls FFmpeg libraries directly. Python, `requirements.txt`, the FFmpeg CLI and ffprobe are optional for export. The commands below use the CLI for diagnostics and verification.

### Install and check / 安装和检查

Install the NVIDIA driver and CUDA Toolkit first. On Ubuntu, install the remaining build tools and FFmpeg packages with the following commands. If you already have an NVIDIA-enabled FFmpeg build with development files, skip the second install command.

```bash
sudo apt-get update
sudo apt-get install -y git build-essential pkg-config
sudo apt-get install -y ffmpeg libavformat-dev libavcodec-dev libavutil-dev
```

Check the active installation before building. The last two commands should show `cuda` and `hevc_nvenc` respectively.

```bash
nvidia-smi
export CUDA_HOME=/usr/local/cuda
"$CUDA_HOME/bin/nvcc" --version
pkg-config --modversion libavformat libavcodec libavutil
ffmpeg -hide_banner -h decoder=hevc 2>&1 | grep -w cuda
ffmpeg -hide_banner -encoders 2>&1 | grep -w hevc_nvenc
```

**Check which FFmpeg libraries you link.** Distribution packages may lack NVIDIA support. A working `ffmpeg` command can coexist with a different set of development libraries. If your NVIDIA-enabled FFmpeg is installed in a separate prefix, set `PKG_CONFIG_PATH` as shown [below](#custom-build).

## Build and run / 编译和运行

Clone the whole repository. The standalone build uses shared CUDA source files under `reconstruction/stitch/cuda`.

```bash
git clone https://github.com/yinger650/insv-cuda-stitcher.git
cd insv-cuda-stitcher
make -C standalone -j4
./build/insv-stitch --help
```

Run from the repository root. Replace `input.insv` with a supported recording and choose unused output paths. The first command exports a short preview. Omit `--frames` to process the whole file.

```bash
./build/insv-stitch input.insv preview.mp4 --frames 120
./build/insv-stitch input.insv panorama.mp4
```

The output retains the source frame rate and timestamps, copies the first AAC track when present and targets the sum of both video bitrates with HEVC VBR. Allow around 3.9 GB for a 202-second recording at 154 Mbps. To select one GPU on a multi-GPU machine, prefix the command with `CUDA_VISIBLE_DEVICES=1` for the second card.

### Custom build

The defaults are `CUDA_HOME=/usr/local/cuda` and `CUDA_ARCH=native`. Set `CUDA_ARCH` explicitly when compiling without a visible GPU or targeting a different machine. This example targets the tested RTX 4060. Replace the two installation paths as needed. Clean the previous build when changing CUDA or FFmpeg.

```bash
export CUDA_HOME=/usr/local/cuda
export PKG_CONFIG_PATH="/opt/ffmpeg/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --variable=prefix libavcodec
make -C standalone clean
make -C standalone -j4 CUDA_ARCH=sm_89
```

If the loader reports missing shared libraries, check `ldd ./build/insv-stitch`. Add the appropriate CUDA and FFmpeg library directories to the runtime search path. For example, with the paths above, use `export LD_LIBRARY_PATH="$CUDA_HOME/lib64:/opt/ffmpeg/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`.

## Supported recordings

| Input | Output |
| --- | --- |
| Two 2880×2880 HEVC tracks | 5760×2880 HEVC, verified with an X5 recording |
| Two 3840×3840 HEVC tracks | 7680×3840 HEVC, synthetic pipeline test only |

The tested profile is a single-file X5 V3 recording with V6 calibration, raw IMU, per-frame exposure data and synchronized 8-bit constant-frame-rate HEVC tracks. Stabilization uses the world-fixed (`kStill`) profile. Other camera models, split recordings, 10-bit inputs, custom protectors and other stabilization profiles are unverified. The program reports an error when it detects an unsupported layout.

[实现与测试说明](standalone/README.md) · [INSV 解析](standalone/insv.cpp) · [防抖](standalone/stabilize.cpp) · [接缝光流](standalone/seam.cu) · [拼接与遮罩](standalone/stitch.cu)

## RTX 4060 benchmark

On one 201.60 s X5 recording, the standalone exporter processed **25.6% more frame pairs per second** than Insta360 MediaSDK 3.1.5. It saved **41.57 s (20.4%)** on the full export.

| 5.7K stabilized export | Wall time | Input pairs/s | Throughput vs SDK |
| --- | ---: | ---: | ---: |
| Insta360 MediaSDK 3.1.5 (`MediaSDKTest`) | 204.05 s | 59.22 | 1.00× |
| Standalone `insv-stitch` (`ea86bc8`) | **162.48 s** | **74.37** | **1.26×** |

- **Setup** — Intel i7-13700, one desktop RTX 4060 8 GB, Linux. Both runs used the same fixed-camera clip with 12,084 pairs of 2880×2880 HEVC frames at 60000/1001 fps. Both exported 5760×2880 HEVC via NVENC at a 154.12 Mbps target with world-fixed stabilization (`kStill`).
- **Timing** — One run per exporter on separate occasions, both writing to `/dev/shm`. Throughput is 12,084 divided by whole-process wall time, including source reads, decode, stitching, stabilization, encoding, audio and MP4 output. Build and verification are excluded.
- **Output differences** — The SDK re-encoded AAC, repeated the last video frame and reported `free(): invalid pointer` during shutdown after writing a decodable MP4. The standalone exporter copied AAC and preserved all source timestamps. A separate standalone export to disk took 164.74 s (73.35 pairs/s) and matched the standalone memory-backed output byte for byte.

### Benchmark on an RTX 4090

No RTX 4090 results are available yet. Build on the target machine, then run from the repository root with your own `input.insv`. This example uses GNU time (Ubuntu package `time`), `ffprobe` and about 3.9 GB of free space in `/dev/shm` per run for the clip above.

```bash
git rev-parse --short HEAD
nvidia-smi --query-gpu=name,driver_version --format=csv
df -h /dev/shm
input=input.insv
run=$(mktemp -d /dev/shm/insv-bench.XXXXXXXX) &&
  echo "$run" &&
  LC_ALL=C /usr/bin/time -f '%e' -o "$run/seconds.txt" \
    ./build/insv-stitch "$input" "$run/panorama.mp4" &&
  pairs=$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames \
    -of default=nw=1:nk=1 "$input") &&
  LC_ALL=C awk -v n="$pairs" '{printf "Wall %.2f s, %.2f pairs/s\n", $1, n/$1}' "$run/seconds.txt"
```

Each run prints a fresh output directory. If space is limited, use the same disk for both exporters. To measure the speedup on a 4090, run each exporter three times on that card with the same clip and settings, one export at a time. Divide the median SDK time by the median standalone time.

## Standalone validation

The standalone export averaged 154.43 Mbps for a 154.12 Mbps video target. All source timestamps and the AAC payload matched.

The comparison against the original export scored **39.77 dB PSNR and 0.9695 SSIM** across all 12,084 shared frames. Maximum orientation difference across 616,284 rolling-shutter samples was below 0.000002°. The encodes differ at pixel level. Handheld footage and real 8K recordings still need testing. [Details and diagnostic warnings](standalone/README.md).

Run the CPU and GPU tests without a recording. The CPU tests need only Make and a C++17 compiler.

```bash
make -C standalone check
make -C standalone check-gpu
```

For a **complete export**, Python 3, ffprobe and ffmpeg can verify both lens timelines, spherical metadata and copied AAC packets. The second command also computes PSNR and SSIM against an existing reference recording. Omit `--cuda` to decode the comparison on the CPU.

```bash
python3 standalone/verify.py input.insv panorama.mp4
python3 standalone/verify.py input.insv panorama.mp4 --reference reference.mp4 --cuda
```

## Earlier SDK comparison harness

The following section is for reproducing the original SDK experiment only. Everything required for standalone export is documented above.

<details>
<summary>Legacy build, results and verification commands</summary>

[中文实验记录与复现步骤](reconstruction/stitch/cuda/README.md) · [CUDA 渲染](reconstruction/stitch/cuda/render_stitch.cu) · [防抖校正图](reconstruction/stitch/cuda/sdk_flowstate_map.cu) · [导出验证](reconstruction/stitch/cuda/verify_live_export.sh)

### Earlier RTX 4060 runs with the SDK

One X5 recording, 12,084 pairs of 2880×2880 HEVC frames at 60000/1001 fps, Intel i7-13700 and a desktop RTX 4060 8 GB. All runs used FlowState in `kStill` mode without direction lock. The 5760×2880 HEVC export targeted the sum of the two lens bitrates, 154.12 Mbps, and averaged 154.42 Mbps.

| 5.7K export | Wall time | Input frame pairs/s |
| --- | ---: | ---: |
| MediaSDK reference | 204.05 s | 59.22 |
| CUDA run | 163.64 s | 73.85 |
| CUDA repeat after rebuilding | 180.32 s | 67.01 |

The timer includes reading the source and writing the MP4 to memory-backed storage. It excludes compilation, geometry capture, verification and optional audio remuxing. Both CUDA exports matched the reference MP4 byte for byte on this recording. The SDK duplicated the last frame, giving 12,085 output timestamps over 201.618 seconds.

The SDK reported an exposure-timing warning on this sample. The reference and one CUDA run also reported a memory deallocation error during SDK shutdown. The second CUDA run exited normally. The output comparison checks reproducibility, and leaves the cause of those warnings open.

### Run the tests

Python 3.11+ and a C++17 compiler are required. Run from the repository root. These tests work without MediaSDK or a recording. Tests using a local PTX reference are skipped when it is absent.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
./scripts/check.sh
```

With an NVIDIA GPU and the CUDA toolkit, run the projection tests and synthetic map updates as well. The tested toolkit was CUDA 12.1.

```bash
CUDA_HOME=/usr/local/cuda CUDA_ARCH=sm_89 ./scripts/check.sh --cuda
```

### Reproduce the export experiment

Export through this legacy harness requires a compatible Linux MediaSDK installation, the matching recording, FFmpeg with ffprobe, NVIDIA drivers, CUDA, EGL, GNU time, pkg-config and the NVIDIA codec headers. The optimized inverse search also uses an external PTX reference. The verification scripts use Frida in a newly launched local SDK process. Native bindings and code offsets depend on the exact SDK binary.

| Variable | Local input |
| --- | --- |
| `X5_SDK_DIR` | SDK directory containing `bin/MediaSDKTest` and `lib/libMediaSDK.so` |
| `X5_INPUT` | Path to the matching dual-track X5 recording |
| `X5_INVERSE_PTX` | Matching `libMediaSDK.197.sm_87.ptx` from that build |

Use absolute paths. The sample itself is private. The tests above are the starting point for a fresh checkout. With the matching inputs available, the following command reproduces the verified profile. The CPU list reflects the test host's eight physical performance cores. Choose an unused output directory and allow at least 10 GB of space.

```bash
export X5_SDK_DIR=/path/to/MediaSDK-3.1.5-linux
export X5_INPUT=/path/to/x5.insv
export X5_INVERSE_PTX=/path/to/libMediaSDK.197.sm_87.ptx

X5_FLOWSTATE=1 X5_SOURCE_QUALITY=1 X5_MP4_ONLY=1 \
X5_CPUS=0,2,4,6,8,10,12,14 X5_TBB_THREADS=8 X5_AHEAD=64 \
X5_NVDEC_TRACK0=0 X5_NVDEC_TRACK1=0 X5_NVDEC_MAPPED=44 X5_NVDEC_EARLY=1 \
X5_WAVEFRONT=1 ./reconstruction/stitch/cuda/verify_live_export.sh /dev/shm/x5-export
```

The output directory contains `native/stitched.mp4`, `candidate/stitched.mp4`, `comparison.txt` and timing reports. Set `X5_FLOWSTATE_MAP=verify` to additionally compare each CUDA correction map with the SDK CPU implementation. The [experiment notes](reconstruction/stitch/cuda/README.md) include the 1920×960 baseline, queue tuning, and a command to copy the original AAC track after verification.

</details>

This is an independent research project. Insta360 and FlowState are names used to identify the tested hardware and software.
