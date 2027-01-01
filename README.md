# Motiq

**Motiq** is a Windows-first AI video frame interpolation (VFI), super-resolution, and fast clip cutting desktop application built with **Rust**, **Tauri v2**, **React**, **TypeScript**, and **Tailwind CSS**.

Designed primarily for anime and 3D game footage, Motiq focuses on clean motion warping, accurate color preservation, low overhead, and fast batch workflows.

## Key Features

- **AI Frame Interpolation (Render Studio)**
  - Multi-backend GPU inference: **Vulkan FP16 (`ncnn`)**, **DirectML**, **CUDA / TensorRT**, and CPU fallback with automatic hardware detection.
  - Supports **RIFE v4.26**, **RIFE v4.22**, and **RIFE v4.25 Lite** with configurable flow scale, FP16 precision, TTA ensemble mode, duplicate frame handling, scene-cut detection, and 3D game static HUD protection.
  - Flexible frame-rate multiplier (`1x` to `16x`) or direct target FPS input, plus NTSC exact rate preservation (`24000/1001`, `30000/1001`, `60000/1001`).
  - Batch render queue with shared or per-video settings, non-overwriting output naming, chunk checkpoint/resume (auto-expires after 48 hours), and live/saved interpolation logs.
  - Accurate color metadata preservation (BT.709 / BT.2020 / HDR / 10-bit) with hardware and software FFmpeg encoders (`libx264`, `libx265`, `prores_ks`, NVENC, AMF, QSV).

- **Super-Resolution & Media Toolbox**
  - Integrated AI upscaling (`RealESR-AnimeVideo-v3`, `Real-CUGAN`) with tiled inference.
  - Built-in utilities for quick trimming, container remuxing, image sequence export, and GIF conversion.

- **Clip Cutter**
  - Dual playback modes: **GPU** (native embedded `libmpv` hardware-decoded playback with instant file open and frame-stepping) and **Cache** (proxy quality options + persistent Green Bar disk cache with 48-hour auto-cleanup and 8 GB LRU cap).
  - Left-hand cutting workflow (`Q` In, `E` Out, `Space` Save Cut, `W` Play/Pause, `A`/`D` +-1 frame, `Shift+A`/`D` +-2s, `C`/`M` Mute, `Z`/`X` Speed, `F` Export).
  - Lossless stream copy or re-encoded clip export with configurable codec, CRF, resolution, audio mode, and output FPS, plus one-click send to Render Studio.

## Architecture

```text
.
├── apps/
│   └── motiq-desktop/      # Tauri v2 desktop app (React + TypeScript + Tailwind + Rust backend)
├── crates/
│   ├── motiq-cli/          # Command-line interface for headless VFI rendering
│   ├── motiq-core/         # Job config, presets, rational FPS, and color metadata types
│   ├── motiq-gpu/          # GPU adapter probing (Vulkan / DXGI) and vendor detection
│   ├── motiq-infer/        # Model registry, Vulkan ncnn, and ONNX Runtime inference engines
│   ├── motiq-media/        # FFmpeg/FFprobe wrappers, color pipeline, and media utilities
│   └── motiq-pipeline/     # Multi-threaded decode -> infer -> encode pipeline & chunk checkpoints
└── models/
    └── models.toml         # Model registry manifest (model weights downloaded/stored locally)
```

## Development Setup (Windows)

### Prerequisites
- **Rust** (1.80+ with `cargo`)
- **Node.js** (20+) & `npm`
- **FFmpeg** & **FFprobe** available on `PATH` (or bundled under `ffmpeg/`)
- Optional runtime libraries placed in `runtime/` for local testing:
  - `libmpv-2.dll` (LGPL x86_64) for native GPU Clip Cutter playback
  - `onnxruntime.dll` for ONNX Runtime inference

### Build & Run

```powershell
# 1. Install frontend dependencies and build web assets
cd apps/motiq-desktop
npm install
npm run build

# 2. Run Rust tests
cd ../..
cargo test -p motiq-desktop

# 3. Build release desktop executable (with embedded frontend assets)
cargo build --release -p motiq-desktop --features tauri/custom-protocol
```

## Releases (Installer & Portable)

Prebuilt Windows x64 installer (`Motiq-v1.3.4-win64-Setup.exe`) and portable (`Motiq-v1.3.4-win64.zip`) packages (bundling FFmpeg, `libmpv-2.dll`, ONNX Runtime, and default RIFE models) are distributed via **GitHub Releases** rather than committed directly to Git.

## Creator & Support

Created by **Em Faisal**

- TikTok: [@em.n.ef](https://www.tiktok.com/@em.n.ef)
- Support / Donate: [SociaBuzz Tribe](https://sociabuzz.com/emef/tribe)

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**.
You may use, study, modify, and redistribute this software under the terms of
the license. If you distribute a modified version or a work covered by the
GPL, you must comply with its source-code, notice, and same-license
requirements.

See [LICENSE](./LICENSE) for the complete license text.

Copyright (C) 2026 Em Faisal (EmEF), for the original portions of this project.

Bundled third-party components (`FFmpeg`, `libmpv`, `ncnn`, `ONNX Runtime`, and AI model weights) remain subject to their respective licenses.
