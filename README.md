# insv-cuda-stitcher

**Insta360 X5 · INSV · CUDA · 360° video stitching**

A Linux research project for stitching dual-fisheye Insta360 X5 video into an equirectangular panorama. It accelerates selected MediaSDK stages with CUDA, uses NVDEC and NVENC, and checks the result against the original export. The 5.7K path preserves the SDK's FlowState pose filtering and runs rolling-shutter correction and per-frame spherical projection on the GPU.

## 适用范围

本项目基于 Insta360 X5 双鱼眼 INSV 的拼接与防抖实验，面向 Linux x86-64 和指定的 MediaSDK 3.1.5 构建。当前验证流程依赖固定样片的帧数、时间戳、标定和投影。其他 INSV 文件需要重新适配与验证。仓库只包含项目源码、测试和说明，完整导出所需的原厂 SDK、PTX 和样片由使用者在本地提供。

[中文实验记录与复现步骤](reconstruction/stitch/cuda/README.md) · [CUDA 渲染](reconstruction/stitch/cuda/render_stitch.cu) · [防抖校正图](reconstruction/stitch/cuda/sdk_flowstate_map.cu) · [导出验证](reconstruction/stitch/cuda/verify_live_export.sh)

## RTX 4060 results

One X5 recording, 12,084 pairs of 2880×2880 HEVC frames at 60000/1001 fps, Intel i7-13700 and a desktop RTX 4060 8 GB. All runs used FlowState in `kStill` mode without direction lock. The 5760×2880 HEVC export targeted the sum of the two lens bitrates, 154.12 Mbps, and averaged 154.42 Mbps.

| 5.7K export | Wall time | Input frame pairs/s |
| --- | ---: | ---: |
| MediaSDK reference | 204.05 s | 59.22 |
| CUDA run | 163.64 s | 73.85 |
| CUDA repeat after rebuilding | 180.32 s | 67.01 |

The timer includes reading the source and writing the MP4 to memory-backed storage. It excludes compilation, geometry capture, verification and optional audio remuxing. Both CUDA exports matched the reference MP4 byte for byte on this recording. The SDK duplicated the last frame, giving 12,085 output timestamps over 201.618 seconds.

The SDK reported an exposure-timing warning on this sample. The reference and one CUDA run also reported a memory deallocation error during SDK shutdown. The second CUDA run exited normally. The output comparison checks reproducibility, and leaves the cause of those warnings open.

## Run the tests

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

## Reproduce the export experiment

Full export requires a compatible Linux MediaSDK installation, the matching recording, FFmpeg with ffprobe, NVIDIA drivers, CUDA, EGL, GNU time, pkg-config and the NVIDIA codec headers. The optimized inverse search also uses an external PTX reference. The verification scripts use Frida in a newly launched local SDK process. Native bindings and code offsets depend on the exact SDK binary.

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

This is an independent research project. Insta360 and FlowState are names used to identify the tested hardware and software.
