import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { open, save } from "@tauri-apps/plugin-dialog";
import type {
  AeCacheChunkEvent,
  AeCacheSessionPayload,
  BenchReport,
  ClearCacheResult,
  CutterExportRequest,
  CutterExportResult,
  CutterMediaPayload,
  CutterPreviewQuality,
  CutterProgressEvent,
  DetectExportProgress,
  DetectExportRequest,
  DetectExportResult,
  DetectRoiRequest,
  DetectRoiResult,
  DetectScanProgress,
  DetectScanRequest,
  DetectScanResult,
  HardwareProbeResponse,
  InspectResponse,
  LogFileInfo,
  ModelItem,
  MpvAvailableInfo,
  MpvBounds,
  MpvLoadedPayload,
  MpvStateEvent,
  PipelineSummary,
  Preset,
  ProxyCacheInfo,
  RenderRequestPayload,
  ResumeCacheInfo,
  SceneExportProgress,
  SceneExportRequest,
  SceneExportResult,
  SceneScanProgress,
  SceneScanResult,
  SyntheticClipInfo,
  TelemetrySnapshot,
  UpdateCheckResult,
} from "@/types/motiq";

declare global {
  interface Window {
    __TAURI_INTERNALS__?: unknown;
  }
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && Boolean(window.__TAURI_INTERNALS__);
}

export const FALLBACK_PRESETS: Preset[] = [
  {
    id: "anime-2s3s-60",
    name: "Anime 2s/3s Clean 60fps",
    profile: "anime",
    description:
      "Multi-pass deduplication for anime on twos/threes with sharp scene-cut protection and NTSC Safe FPS.",
    target_nominal_fps: 60,
    safe_fps: true,
    slow_motion_factor: 1.0,
    vfi_model_id: "rife-v4.26",
    flow_scale: 0.5,
    fp16: true,
    dedup: { anime_cadence: { threshold: 0.65, max_pass: 3 } },
    scene_detect: { mode: "adaptive", adaptive_threshold: 12.0, fixed_threshold: 65.0, action: "hold" },
  },
  {
    id: "anime-smooth-60",
    name: "Anime Smooth 60fps",
    profile: "anime",
    description: "Balanced anime interpolation skipping static frames and duplicate holds.",
    target_nominal_fps: 60,
    safe_fps: true,
    slow_motion_factor: 1.0,
    vfi_model_id: "rife-v4.26",
    flow_scale: 0.5,
    fp16: true,
    dedup: { single_threshold: { threshold: 0.45 } },
    scene_detect: { mode: "adaptive", adaptive_threshold: 12.0, fixed_threshold: 65.0, action: "hold" },
  },
  {
    id: "game3d-120",
    name: "3D Game High-FPS 120",
    profile: "game3d",
    description:
      "Tuned for 3D gameplay with fast camera tolerance; pair with HUD Mask to keep UI sharp.",
    target_nominal_fps: 120,
    safe_fps: false,
    slow_motion_factor: 1.0,
    vfi_model_id: "rife-v4.26",
    flow_scale: 0.5,
    fp16: true,
    dedup: { static_skip: { threshold: 0.15 } },
    scene_detect: { mode: "adaptive", adaptive_threshold: 16.0, fixed_threshold: 78.0, action: "hold" },
  },
  {
    id: "game3d-slowmo-4x",
    name: "3D Game Slow-Mo 4x",
    profile: "game3d",
    description: "Generates 4x temporal frames at 60fps playback (0.25x speed) for fluid montages.",
    target_nominal_fps: 60,
    safe_fps: false,
    slow_motion_factor: 0.25,
    vfi_model_id: "rife-v4.26",
    flow_scale: 0.5,
    fp16: true,
    dedup: "off",
    scene_detect: { mode: "adaptive", adaptive_threshold: 15.0, fixed_threshold: 75.0, action: "hold" },
  },
];

export async function probeHardware(): Promise<HardwareProbeResponse> {
  if (!isTauriRuntime()) {
    throw new Error(
      "Hardware probing (wgpu, ONNX Runtime DirectML, FFmpeg) requires the Motiq desktop app."
    );
  }
  return invoke<HardwareProbeResponse>("probe_hardware");
}

export async function getPresets(): Promise<Preset[]> {
  if (!isTauriRuntime()) {
    return FALLBACK_PRESETS;
  }
  return invoke<Preset[]>("get_presets");
}

export async function getModels(): Promise<ModelItem[]> {
  if (!isTauriRuntime()) {
    throw new Error("Local model registry (models/models.toml) requires the Motiq desktop app.");
  }
  return invoke<ModelItem[]>("get_models");
}

export async function inspectMedia(
  path: string,
  targetFps: number,
  safeFps: boolean
): Promise<InspectResponse> {
  if (!isTauriRuntime()) {
    throw new Error("Media probing via ffprobe requires the Motiq desktop app.");
  }
  return invoke<InspectResponse>("inspect_media", { path, targetFps, safeFps });
}

export async function getUniqueOutputPath(
  path: string,
  isImageSequence: boolean
): Promise<string> {
  if (!isTauriRuntime()) {
    return path;
  }
  return invoke<string>("get_unique_output_path", { path, isImageSequence });
}

export async function extractPreviewFrame(
  path: string,
  timestampSec: number
): Promise<{ dataUrl: string; timestampSec: number }> {
  if (!isTauriRuntime()) {
    throw new Error("Frame extraction via FFmpeg requires the Motiq desktop app.");
  }
  return invoke<{ dataUrl: string; timestampSec: number }>("extract_preview_frame", {
    path,
    timestampSec,
  });
}

export async function startRender(request: RenderRequestPayload): Promise<void> {
  if (!isTauriRuntime()) {
    throw new Error("Vulkan FP16 / DirectML & FFmpeg rendering runs only inside the Motiq desktop app.");
  }
  return invoke<void>("start_render", { request });
}

export async function cancelRender(): Promise<void> {
  if (!isTauriRuntime()) {
    return;
  }
  return invoke<void>("cancel_render");
}

export async function runModelBenchmark(
  modelId: string,
  width: number,
  height: number,
  iters: number,
  provider: string
): Promise<BenchReport> {
  if (!isTauriRuntime()) {
    throw new Error("ONNX DirectML/CUDA/CPU benchmarking requires the Motiq desktop app.");
  }
  return invoke<BenchReport>("run_model_benchmark", {
    modelId,
    width,
    height,
    iters,
    provider,
  });
}

export async function downloadModel(modelId: string): Promise<string> {
  if (!isTauriRuntime()) {
    throw new Error("Model downloads require the Motiq desktop app.");
  }
  return invoke<string>("download_model", { modelId });
}

export async function getAppVersion(): Promise<string> {
  if (!isTauriRuntime()) {
    return "1.3.3";
  }
  return invoke<string>("get_app_version");
}

export async function checkAppUpdate(): Promise<UpdateCheckResult> {
  if (!isTauriRuntime()) {
    return {
      currentVersion: "1.3.3",
      latestVersion: "1.3.3",
      updateAvailable: false,
      noReleasesYet: true,
      releaseName: "",
      releaseNotes: "",
      releaseUrl: "https://github.com/EmFaisal-code/Motiq/releases",
      installerUrl: null,
      portableUrl: null,
      publishedAt: null,
    };
  }
  return invoke<UpdateCheckResult>("check_app_update");
}

export async function openExternalUrl(url: string): Promise<void> {
  if (!isTauriRuntime()) {
    window.open(url, "_blank", "noopener,noreferrer");
    return;
  }
  return invoke<void>("open_external_url", { url });
}

export async function revealInExplorer(path: string): Promise<void> {
  if (!isTauriRuntime()) {
    return;
  }
  return invoke<void>("reveal_in_explorer", { path });
}

export async function openModelsFolder(): Promise<string> {
  if (!isTauriRuntime()) {
    throw new Error("Opening the models folder requires the Motiq desktop app.");
  }
  return invoke<string>("open_models_folder");
}

export async function openLogsFolder(): Promise<string> {
  if (!isTauriRuntime()) {
    throw new Error("Opening the logs folder requires the Motiq desktop app.");
  }
  return invoke<string>("open_logs_folder");
}

export async function openCacheFolder(): Promise<string> {
  if (!isTauriRuntime()) {
    throw new Error("Opening the checkpoint cache folder requires the Motiq desktop app.");
  }
  return invoke<string>("open_cache_folder");
}

export async function getResumeCacheInfo(): Promise<ResumeCacheInfo> {
  if (!isTauriRuntime()) {
    return { cacheDir: "", totalBytes: 0, jobCount: 0, maxAgeHours: 48 };
  }
  return invoke<ResumeCacheInfo>("get_resume_cache_info");
}

export async function clearResumeCache(): Promise<ClearCacheResult> {
  if (!isTauriRuntime()) {
    return { freedBytes: 0, removedJobs: 0 };
  }
  return invoke<ClearCacheResult>("clear_resume_cache");
}

export async function deleteJobCheckpoint(jobKey: string): Promise<number> {
  if (!isTauriRuntime()) {
    return 0;
  }
  return invoke<number>("delete_job_checkpoint", { jobKey });
}

export async function listLogFiles(): Promise<LogFileInfo[]> {
  if (!isTauriRuntime()) {
    return [];
  }
  return invoke<LogFileInfo[]>("list_log_files");
}

export async function readLogFile(path: string): Promise<string> {
  if (!isTauriRuntime()) {
    throw new Error("Reading saved log files requires the Motiq desktop app.");
  }
  return invoke<string>("read_log_file", { path });
}

export async function trimVideoClip(
  inputPath: string,
  outputPath: string,
  startSec: number,
  endSec: number
): Promise<string> {
  if (!isTauriRuntime()) {
    throw new Error("Clip trimming requires the Motiq desktop app.");
  }
  return invoke<string>("trim_video_clip", { inputPath, outputPath, startSec, endSec });
}

export async function remuxMediaContainer(
  inputPath: string,
  outputPath: string,
  audioMode: "copy" | "encode_aac" | "mute"
): Promise<string> {
  if (!isTauriRuntime()) {
    throw new Error("Container remuxing requires the Motiq desktop app.");
  }
  return invoke<string>("remux_media_container", { inputPath, outputPath, audioMode });
}

export async function generateSyntheticClips(): Promise<SyntheticClipInfo[]> {
  if (!isTauriRuntime()) {
    throw new Error("Synthetic clip generation requires the Motiq desktop app.");
  }
  return invoke<SyntheticClipInfo[]>("generate_synthetic_clips");
}

export async function extractImageSequence(
  inputPath: string,
  outDir: string,
  format: "png" | "jpg"
): Promise<string> {
  if (!isTauriRuntime()) {
    throw new Error("Image sequence extraction requires the Motiq desktop app.");
  }
  return invoke<string>("extract_image_sequence", { inputPath, outDir, format });
}

export async function convertVideoToGif(
  inputPath: string,
  outputPath: string,
  fps: number,
  width: number
): Promise<string> {
  if (!isTauriRuntime()) {
    throw new Error("GIF conversion requires the Motiq desktop app.");
  }
  return invoke<string>("convert_video_to_gif", { inputPath, outputPath, fps, width });
}

export async function prepareCutterMedia(
  sourcePath: string,
  previewQuality: CutterPreviewQuality = "full",
  windowCenterSec: number | null = null
): Promise<CutterMediaPayload> {
  if (!isTauriRuntime()) {
    throw new Error("Clip Cutter preview proxy requires the Motiq desktop app.");
  }
  return invoke<CutterMediaPayload>("prepare_cutter_media", {
    sourcePath,
    previewQuality,
    windowCenterSec,
  });
}

export async function cancelCutterPrepare(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("cancel_cutter_prepare");
}

export async function inspectCutterAeCache(
  sourcePath: string,
  quality: "quarter" | "half" = "quarter"
): Promise<AeCacheSessionPayload> {
  if (!isTauriRuntime()) {
    throw new Error("AE disk cache requires the Motiq desktop app.");
  }
  return invoke<AeCacheSessionPayload>("inspect_cutter_ae_cache", { sourcePath, quality });
}

export async function startCutterAeCache(
  sourcePath: string,
  quality: "quarter" | "half" = "quarter",
  priorityChunk = 0
): Promise<AeCacheSessionPayload> {
  if (!isTauriRuntime()) {
    throw new Error("AE disk cache requires the Motiq desktop app.");
  }
  return invoke<AeCacheSessionPayload>("start_cutter_ae_cache", {
    sourcePath,
    quality,
    priorityChunk,
  });
}

export async function setCutterAePriority(chunkIndex: number): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("set_cutter_ae_priority", { chunkIndex });
}

export async function stopCutterAeCache(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("stop_cutter_ae_cache");
}

export async function subscribeCutterAeChunks(
  handler: (event: AeCacheChunkEvent) => void
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<AeCacheChunkEvent>("motiq://cutter-ae-chunk", (ev) => handler(ev.payload));
}

export async function getMpvStatus(): Promise<MpvAvailableInfo> {
  if (!isTauriRuntime()) {
    return { available: false, dllPath: null, apiVersion: null };
  }
  return invoke<MpvAvailableInfo>("mpv_status");
}

export async function mpvLoadFile(
  sourcePath: string,
  bounds: MpvBounds,
  muted: boolean
): Promise<MpvLoadedPayload> {
  if (!isTauriRuntime()) {
    throw new Error("Native libmpv playback requires the Motiq desktop app.");
  }
  return invoke<MpvLoadedPayload>("mpv_load_file", { sourcePath, bounds, muted });
}

export async function mpvSetBounds(bounds: MpvBounds): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("mpv_set_bounds", { bounds });
}

export async function mpvCommand(
  action:
    | "play"
    | "pause"
    | "toggle_pause"
    | "seek_exact"
    | "seek_fast"
    | "seek_rel_fast"
    | "frame_step"
    | "frame_back_step"
    | "set_speed"
    | "set_mute"
    | "stop",
  value?: number,
  flag?: boolean
): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("mpv_command", {
    action,
    value: value ?? null,
    flag: flag ?? null,
  });
}

export async function subscribeMpvState(
  handler: (event: MpvStateEvent) => void
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<MpvStateEvent>("motiq://mpv-state", (ev) => handler(ev.payload));
}

export async function subscribeCutterProgress(
  handler: (event: CutterProgressEvent) => void
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<CutterProgressEvent>("motiq://cutter-progress", (ev) => handler(ev.payload));
}

export async function exportCutterClip(
  request: CutterExportRequest
): Promise<CutterExportResult> {
  if (!isTauriRuntime()) {
    throw new Error("Clip export requires the Motiq desktop app.");
  }
  return invoke<CutterExportResult>("export_cutter_clip", { request });
}

export async function getProxyCacheInfo(): Promise<ProxyCacheInfo> {
  if (!isTauriRuntime()) {
    return { cacheDir: "", totalBytes: 0, fileCount: 0, maxAgeHours: 48 };
  }
  return invoke<ProxyCacheInfo>("get_proxy_cache_info");
}

export async function clearProxyCache(): Promise<number> {
  if (!isTauriRuntime()) {
    return 0;
  }
  return invoke<number>("clear_proxy_cache");
}

export async function scanDetectFrames(
  request: DetectScanRequest
): Promise<DetectScanResult> {
  if (!isTauriRuntime()) {
    throw new Error("Detect Frame scanning requires the Motiq desktop app.");
  }
  return invoke<DetectScanResult>("scan_detect_frames", { request });
}

export async function reanalyzeDetectRoi(
  request: DetectRoiRequest
): Promise<DetectRoiResult> {
  if (!isTauriRuntime()) {
    throw new Error("Detect Frame ROI analysis requires the Motiq desktop app.");
  }
  return invoke<DetectRoiResult>("reanalyze_detect_roi", { request });
}

export async function cancelDetectScan(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("cancel_detect_scan");
}

export async function cancelDetectExport(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("cancel_detect_export");
}

export async function ensureDetectPreviewFrame(
  sessionId: string,
  frameIndex: number
): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("ensure_detect_preview_frame", { sessionId, frameIndex });
}

export async function exportDetectCleanedVideo(
  request: DetectExportRequest
): Promise<DetectExportResult> {
  if (!isTauriRuntime()) {
    throw new Error("Detect Frame export requires the Motiq desktop app.");
  }
  return invoke<DetectExportResult>("export_detect_cleaned_video", { request });
}

export async function subscribeDetectProgress(
  handler: (event: DetectScanProgress) => void
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) return () => {};
  return listen<DetectScanProgress>("motiq://detect-progress", (ev) =>
    handler(ev.payload)
  );
}

export async function subscribeDetectExportProgress(
  handler: (event: DetectExportProgress) => void
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) return () => {};
  return listen<DetectExportProgress>("motiq://detect-export-progress", (ev) =>
    handler(ev.payload)
  );
}

export async function scanVideoScenes(
  request: {
    sourcePath: string;
    scanMode?: "full" | "fast";
    rangeStartSec?: number | null;
    rangeEndSec?: number | null;
  }
): Promise<SceneScanResult> {
  if (!isTauriRuntime()) {
    throw new Error("Scene Split scanning requires the Motiq desktop app.");
  }
  return invoke<SceneScanResult>("scan_video_scenes", { request });
}

export async function cancelSceneScan(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("cancel_scene_scan");
}

export async function stopSceneScanKeep(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("stop_scene_scan_keep");
}

export async function ensureSceneFrames(
  sessionId: string,
  frameIndices: number[]
): Promise<number[]> {
  if (!isTauriRuntime() || frameIndices.length === 0) return [];
  return invoke<number[]>("ensure_scene_frames", { sessionId, frameIndices });
}

export async function prepareScenePreviewClip(
  sessionId: string,
  startFrame: number,
  endFrame: number
): Promise<string> {
  if (!isTauriRuntime()) {
    throw new Error("Scene preview clip requires the Motiq desktop app.");
  }
  return invoke<string>("prepare_scene_preview_clip", {
    sessionId,
    startFrame,
    endFrame,
  });
}

export async function refineSceneGops(
  sessionId: string,
  items: { index: number; startFrame: number; endFrame: number }[]
): Promise<{
  metrics: import("@/types/motiq").SceneFrameMetric[];
  cachedThumbs: number[];
  decodedGops: number;
}> {
  if (!isTauriRuntime() || items.length === 0) {
    return { metrics: [], cachedThumbs: [], decodedGops: 0 };
  }
  return invoke("refine_scene_gops", { sessionId, items });
}

export async function resolveSceneTimeRange(
  sessionId: string,
  startFrame: number,
  endFrame: number
): Promise<[number, number]> {
  if (!isTauriRuntime()) return [0, 0];
  return invoke<[number, number]>("resolve_scene_time_range", {
    sessionId,
    startFrame,
    endFrame,
  });
}

export async function exportSelectedScenes(
  request: SceneExportRequest
): Promise<SceneExportResult> {
  if (!isTauriRuntime()) {
    throw new Error("Scene Split export requires the Motiq desktop app.");
  }
  return invoke<SceneExportResult>("export_selected_scenes", { request });
}

export async function cancelSceneExport(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("cancel_scene_export");
}

export async function subscribeSceneScanProgress(
  handler: (event: SceneScanProgress) => void
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) return () => {};
  return listen<SceneScanProgress>("motiq://scene-scan-progress", (ev) =>
    handler(ev.payload)
  );
}

export async function subscribeSceneLiveChunk(
  handler: (event: import("@/types/motiq").SceneLiveChunk) => void
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) return () => {};
  return listen<import("@/types/motiq").SceneLiveChunk>("motiq://scene-live-chunk", (ev) =>
    handler(ev.payload)
  );
}

export async function subscribeSceneExportProgress(
  handler: (event: SceneExportProgress) => void
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) return () => {};
  return listen<SceneExportProgress>("motiq://scene-export-progress", (ev) =>
    handler(ev.payload)
  );
}

export async function pickVideoFiles(): Promise<string[]> {
  if (!isTauriRuntime()) {
    return [];
  }
  const selected = await open({
    multiple: true,
    filters: [
      {
        name: "Video Files",
        extensions: ["mkv", "mp4", "mov", "webm", "avi", "ts", "m2ts"],
      },
    ],
  });
  if (Array.isArray(selected)) {
    return selected.filter((item): item is string => typeof item === "string");
  }
  return typeof selected === "string" ? [selected] : [];
}

export async function pickVideoFile(): Promise<string | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const selected = await open({
    multiple: false,
    filters: [
      {
        name: "Video Files",
        extensions: ["mkv", "mp4", "mov", "webm", "avi", "ts", "m2ts"],
      },
    ],
  });
  return typeof selected === "string" ? selected : null;
}

export async function pickOutputFile(defaultPath?: string): Promise<string | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const selected = await save({
    defaultPath,
    filters: [
      { name: "MP4 Video (Recommended)", extensions: ["mp4"] },
      { name: "Matroska Video (ASS Subtitles)", extensions: ["mkv"] },
      { name: "QuickTime MOV (ProRes)", extensions: ["mov"] },
    ],
  });
  return selected ?? null;
}

export async function pickGifOutputFile(defaultPath?: string): Promise<string | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const selected = await save({
    defaultPath,
    filters: [{ name: "Animated GIF", extensions: ["gif"] }],
  });
  return selected ?? null;
}

export async function pickDirectory(): Promise<string | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const selected = await open({ directory: true, multiple: false });
  return typeof selected === "string" ? selected : null;
}

export async function subscribeRenderEvents(handlers: {
  onTelemetry: (jobId: string, snapshot: TelemetrySnapshot) => void;
  onFinished: (jobId: string, summary: PipelineSummary) => void;
  onCancelled: (jobId: string) => void;
  onError: (jobId: string, message: string) => void;
  onLog?: (payload: {
    jobId: string;
    logPath: string;
    time: string;
    elapsedMs: number;
    level: "info" | "warn" | "error";
    stage: string;
    message: string;
  }) => void;
  onCheckpoint?: (payload: {
    jobId: string;
    jobKey: string;
    completedChunks: number;
    totalChunksEst: number | null;
    cachedBytes: number;
    cleared: boolean;
  }) => void;
}): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }

  const unTelemetry = await listen<{ jobId: string; snapshot: TelemetrySnapshot }>(
    "motiq://telemetry",
    (ev) => handlers.onTelemetry(ev.payload.jobId, ev.payload.snapshot)
  );
  const unFinished = await listen<{ jobId: string; summary: PipelineSummary }>(
    "motiq://job-finished",
    (ev) => handlers.onFinished(ev.payload.jobId, ev.payload.summary)
  );
  const unCancelled = await listen<{ jobId: string }>(
    "motiq://job-cancelled",
    (ev) => handlers.onCancelled(ev.payload.jobId)
  );
  const unError = await listen<{ jobId: string; message: string }>("motiq://job-error", (ev) =>
    handlers.onError(ev.payload.jobId, ev.payload.message)
  );
  const unLog = await listen<{
    jobId: string;
    logPath: string;
    time: string;
    elapsedMs: number;
    level: "info" | "warn" | "error";
    stage: string;
    message: string;
  }>("motiq://log", (ev) => {
    handlers.onLog?.(ev.payload);
  });
  const unCheckpoint = await listen<{
    jobId: string;
    jobKey: string;
    completedChunks: number;
    totalChunksEst: number | null;
    cachedBytes: number;
    cleared: boolean;
  }>("motiq://checkpoint", (ev) => {
    handlers.onCheckpoint?.(ev.payload);
  });

  return () => {
    unTelemetry();
    unFinished();
    unCancelled();
    unError();
    unLog();
    unCheckpoint();
  };
}
