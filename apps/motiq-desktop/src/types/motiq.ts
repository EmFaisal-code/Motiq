export type WorkspaceTab = "studio" | "cutter" | "models" | "toolbox" | "config";
export type OutputNamingTemplate = "fps" | "mult_fps" | "codec_fps";
export type PostRenderAction = "none" | "open_folder";

export interface ActivityLogEntry {
  id: string;
  time: string;
  level: "info" | "success" | "warn" | "error";
  message: string;
}

export interface RenderLogEntry {
  id: string;
  jobId: string;
  jobLabel: string;
  logPath: string;
  time: string;
  elapsedMs: number;
  level: "info" | "warn" | "error";
  stage: string;
  message: string;
}

export interface LogFileInfo {
  name: string;
  path: string;
  sizeBytes: number;
  modifiedEpochMs: number;
}

export interface ResumeCacheInfo {
  cacheDir: string;
  totalBytes: number;
  jobCount: number;
  maxAgeHours: number;
}

export interface ClearCacheResult {
  freedBytes: number;
  removedJobs: number;
}

export interface JobCheckpointState {
  jobKey: string;
  completedChunks: number;
  totalChunksEst: number | null;
  cachedBytes: number;
}

export interface RenderSettingsSnapshot {
  qualityBalance: number;
  modelId: string;
  srModelId: string | null;
  targetFps: number;
  safeFps: boolean;
  slowMotionFactor: number;
  flowScale: number;
  fp16: boolean;
  ttaEnsemble: boolean;
  provider: string;
  inferenceThreads: number;
  gpuCpuOverlap: boolean;
  containerFormat: ContainerFormat;
  outputImageSequence: boolean;
  imageFormat: "png" | "jpg";
  encoderBackend: EncoderBackendChoice;
  codecChoice: CodecChoice;
  rateControl: RateControlMode;
  crf: number;
  targetBitrateMbps: number;
  encodePreset: EncodeSpeedPreset;
  colorOverride: ColorProfileOverride;
  audioMode: AudioMode;
  keepSubtitles: boolean;
  keepAlpha: boolean;
  geometry: OutputGeometryConfig;
  ramBudgetMb: number;
  dedup: DedupMode;
  sceneDetect: SceneDetectConfig;
  roiMask: RoiMask;
}

export interface PersistedConfig extends RenderSettingsSnapshot {
  autoSave: boolean;
  namingTemplate: OutputNamingTemplate;
  defaultOutputDir: string;
  postRenderAction: PostRenderAction;
  resumeEnabled: boolean;
  chunkFrames: number;
}
export type ThemeMode = "dark" | "light";
export type InspectorMode = "basic" | "advanced";
export type AdvancedSubTab = "motion" | "cuts" | "size" | "encode";

export type ContainerFormat = "mkv" | "mp4" | "mov";
export type RateControlMode = "crf" | "bitrate";
export type EncodeSpeedPreset = "fast" | "balanced" | "slow";
export type ColorProfileOverride = "auto" | "rec709" | "hdr10_pq" | "hlg";
export type AudioMode = "copy" | "encode_aac" | "mute";
export type SceneCutAction = "hold" | "blend";
export type EncoderBackendChoice = "auto" | "amf" | "nvenc" | "qsv" | "cpu";
export type CodecChoice =
  | "auto"
  | "h264_8"
  | "hevc_8"
  | "hevc_10"
  | "av1_8"
  | "av1_10"
  | "prores";

export interface OutputGeometryConfig {
  width: number;
  height: number;
  crop_x: number;
  crop_y: number;
  pad_to_fit: boolean;
}

export interface GpuAdapterInfo {
  name: string;
  vendor_id: number;
  vendor_name: string;
  device_id: number;
  device_type: string;
  backend: string;
  driver: string;
  driver_info: string;
  max_texture_dimension_2d: number;
  max_buffer_size_mb: number;
}

export interface ProviderStatus {
  name: string;
  compiled: boolean;
  available: boolean;
  detail: string;
}

export interface OrtProbeReport {
  dylib_path: string | null;
  runtime_loaded: boolean;
  load_error: string | null;
  providers: ProviderStatus[];
}

export interface RecommendedCodecs {
  hw_decode: string | null;
  fast_h264_encode: string;
  fast_hevc_encode: string;
  archival_10bit_encode: string;
}

export interface FfmpegCapabilities {
  ffmpeg_version: string;
  ffprobe_version: string;
  hwaccels: string[];
  hw_encoders: string[];
  sw_encoders: string[];
  recommended: RecommendedCodecs;
}

export interface HardwareProbeResponse {
  cpuBrand: string;
  logicalCores: number;
  totalRamGb: number;
  availableRamGb: number;
  recommendedRamPoolMb: number;
  gpuAdapters: GpuAdapterInfo[];
  ort: OrtProbeReport;
  ffmpeg: FfmpegCapabilities | null;
  ffmpegError: string | null;
  workspaceRoot: string;
}

export interface RationalFps {
  num: number;
  den: number;
}

export interface ColorMetadata {
  pixel_format: string;
  bit_depth: number;
  color_space: string | null;
  color_transfer: string | null;
  color_primaries: string | null;
  color_range: "unknown" | "limited" | "full";
  mastering_display: string | null;
  content_light_level: string | null;
}

export interface MediaInfo {
  path: string;
  format_name: string;
  duration_sec: number | null;
  width: number;
  height: number;
  codec_name: string;
  r_frame_rate: RationalFps;
  avg_frame_rate: RationalFps | null;
  is_vfr: boolean;
  estimated_frames: number | null;
  color: ColorMetadata;
  audio_streams: number;
  subtitle_streams: number;
  attachment_streams: number;
}

export interface InspectResponse {
  media: MediaInfo;
  safeTargetFps: string;
  safeTargetFpsFloat: number;
  sourceFpsLabel: string;
  suggestedOutputPath: string;
}

export interface NormalizedRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface RoiMask {
  enabled: boolean;
  regions: NormalizedRect[];
  feather_px: number;
}

export type DedupMode =
  | "off"
  | { static_skip: { threshold: number } }
  | { single_threshold: { threshold: number } }
  | { anime_cadence: { threshold: number; max_pass: number } };

export interface SceneDetectConfig {
  mode: "disabled" | "adaptive" | "fixed";
  adaptive_threshold: number;
  fixed_threshold: number;
  action: SceneCutAction;
}

export interface Preset {
  id: string;
  name: string;
  profile: "anime" | "game3d" | "custom";
  description: string;
  target_nominal_fps: number;
  safe_fps: boolean;
  slow_motion_factor: number;
  vfi_model_id: string;
  flow_scale: number;
  fp16: boolean;
  dedup: DedupMode;
  scene_detect: SceneDetectConfig;
}

export interface ModelItem {
  id: string;
  name: string;
  family: string;
  kind: "vfi" | "sr";
  recommendedFor: string[];
  filename: string;
  fullPath: string;
  installed: boolean;
  hasOnnx: boolean;
  downloadUrl: string;
  scale: number | null;
  precision: string;
  paddingOrTile: number;
  notes: string;
}

export interface TelemetrySnapshot {
  rpt_ms: number;
  infer_ms: number;
  wpt_ms: number;
  queue_decode_len: number;
  queue_encode_len: number;
  decode_pressure: number;
  render_pressure: number;
  output_fps: number;
  completed_frames: number;
  total_frames_est: number | null;
  current_chunk: number;
  vram_used_mb: number | null;
  eta_sec: number | null;
  scene_cuts_detected: number;
  duplicates_skipped: number;
}

export interface PipelineSummary {
  input_path: string;
  output_path: string;
  width: number;
  height: number;
  source_fps: RationalFps;
  output_fps: RationalFps;
  provider_used: string;
  encoder_used: string;
  input_frames: number;
  output_frames: number;
  passthrough_frames: number;
  interpolated_frames: number;
  scene_cuts_detected: number;
  duplicates_skipped: number;
  elapsed_sec: number;
  avg_output_fps: number;
  avg_infer_ms: number;
}

export interface BenchReport {
  model_path: string;
  dylib_path: string;
  provider_used: string;
  width: number;
  height: number;
  iterations: number;
  avg_ms_per_frame: number;
  throughput_fps: number;
  input_names: string[];
  output_names: string[];
}

export interface SyntheticClipInfo {
  name: string;
  path: string;
  purpose: string;
}

export interface QueueVideoItem {
  id: string;
  inputPath: string;
  fileName: string;
  fileSizeBytes: number | null;
  outputPath: string;
  outputPathManual: boolean;
  inspect: InspectResponse | null;
  inspectLoading: boolean;
  inspectError: string | null;
  status: "queued" | "running" | "completed" | "cancelled" | "failed";
  telemetry: TelemetrySnapshot | null;
  summary: PipelineSummary | null;
  errorMessage: string | null;
  overrides?: Partial<RenderSettingsSnapshot>;
  checkpoint?: JobCheckpointState | null;
}

export interface RenderJobItem {
  id: string;
  inputPath: string;
  outputPath: string;
  presetName: string;
  fpsTransition: string;
  status: "running" | "completed" | "cancelled" | "failed";
  telemetry: TelemetrySnapshot | null;
  summary: PipelineSummary | null;
  errorMessage: string | null;
  overrides?: Partial<RenderSettingsSnapshot>;
  checkpoint?: JobCheckpointState | null;
}

export interface RenderRequestPayload {
  jobId: string;
  inputPath: string;
  outputPath: string;
  presetId: string | null;
  targetFps: number;
  safeFps: boolean;
  slowMotionFactor: number;
  modelId: string;
  srModelId: string | null;
  provider: string;
  encoder: string;
  crf: number;
  rateControl: RateControlMode;
  targetBitrateMbps: number;
  encodePreset: EncodeSpeedPreset;
  force10bit: boolean;
  keepAlpha: boolean;
  colorOverride: ColorProfileOverride;
  audioMode: AudioMode;
  keepSubtitles: boolean;
  outputImageSequence: boolean;
  imageFormat: "png" | "jpg";
  geometry: OutputGeometryConfig;
  flowScale: number;
  fp16: boolean;
  ttaEnsemble: boolean;
  inferenceThreads: number;
  gpuCpuOverlap: boolean;
  resumeEnabled: boolean;
  chunkFrames: number;
  ramBudgetMb: number;
  dedup: DedupMode;
  sceneDetect: SceneDetectConfig;
  roiMask: RoiMask;
}

export type CutterEncodeMode = "lossless_copy" | "lightweight" | "high_quality" | "custom";

export interface CutterEncodeSettings {
  mode: CutterEncodeMode;
  container: ContainerFormat;
  codec: "auto" | "h264" | "hevc" | "prores";
  encoderBackend: EncoderBackendChoice;
  crf: number;
  targetHeight: number;
  targetFps: number;
  audioMode: AudioMode;
  preserveColor: boolean;
}

export type CutterPreviewQuality =
  | "full"
  | "ae_quarter"
  | "ae_half"
  | "half"
  | "quarter"
  | "quarter_window";

export interface AeCacheSessionPayload {
  cacheId: string;
  sourcePath: string;
  quality: "quarter" | "half";
  chunkSec: number;
  durationSec: number;
  totalChunks: number;
  cachedChunks: number[];
  hasAudio: boolean;
  mimeCodec: string;
  chunkBaseUrl: string;
  totalCacheBytes: number;
}

export interface AeCacheChunkEvent {
  cacheId: string;
  chunkIndex: number;
  cachedCount: number;
  totalChunks: number;
  chunkBytes: number;
  totalCacheBytes: number;
  running: boolean;
}

export interface CutterMediaPayload {
  mediaId: string;
  sourcePath: string;
  previewUrl: string;
  isProxy: boolean;
  previewMode: "direct" | "remux" | "proxy";
  previewQuality: CutterPreviewQuality;
  previewOffsetSec: number;
  proxyPath: string | null;
  proxySizeBytes: number;
  sourceSizeBytes: number;
  media: MediaInfo;
  sourceFpsFloat: number;
  sourceExt: string;
}

export interface CutterProgressEvent {
  stage: "remux" | "proxy";
  targetQuality: CutterPreviewQuality;
  percent: number;
  fps: number;
  speed: string;
  message: string;
}

export interface CutterExportRequest {
  sourcePath: string;
  outputDir: string;
  index: number;
  startSec: number;
  endSec: number;
  settings: CutterEncodeSettings;
}

export interface CutterExportResult {
  outputPath: string;
  sizeBytes: number;
  durationSec: number;
  encoderUsed: string;
}

export interface CutterSegment {
  id: string;
  index: number;
  startSec: number;
  endSec: number;
  status: "pending" | "exporting" | "saved" | "error";
  outputPath: string | null;
  sizeBytes: number | null;
  encoderUsed: string | null;
  errorMessage: string | null;
}

export interface ProxyCacheInfo {
  cacheDir: string;
  totalBytes: number;
  fileCount: number;
  maxAgeHours: number;
}

export interface MpvAvailableInfo {
  available: boolean;
  dllPath: string | null;
  apiVersion: string | null;
}

export interface MpvBounds {
  x: number;
  y: number;
  width: number;
  height: number;
  visible: boolean;
}

export interface MpvLoadedPayload {
  sourcePath: string;
  sourceSizeBytes: number;
  sourceFpsFloat: number;
  sourceExt: string;
  media: MediaInfo;
}

export interface MpvStateEvent {
  timePos: number;
  duration: number;
  paused: boolean;
  speed: number;
  muted: boolean;
  eof: boolean;
  seeking: boolean;
  hwdec: string;
  fileLoaded: boolean;
}
