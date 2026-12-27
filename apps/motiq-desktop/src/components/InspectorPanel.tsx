import { useState } from "react";
import * as Tabs from "@radix-ui/react-tabs";
import { ArrowCounterClockwise, FolderSimple, Play, Square } from "@phosphor-icons/react";
import { Slider } from "@/components/ui/Slider";
import { Switch } from "@/components/ui/Switch";
import { useI18n } from "@/lib/i18n";
import type {
  AdvancedSubTab,
  AudioMode,
  CodecChoice,
  ColorProfileOverride,
  ContainerFormat,
  DedupMode,
  EncodeSpeedPreset,
  EncoderBackendChoice,
  GpuAdapterInfo,
  InspectorMode,
  ModelItem,
  OutputGeometryConfig,
  RateControlMode,
  RoiMask,
  SceneCutAction,
  SceneDetectConfig,
} from "@/types/motiq";

interface InspectorPanelProps {
  mode: InspectorMode;
  onModeChange: (mode: InspectorMode) => void;
  perVideoMode: boolean;
  onChangePerVideoMode: (enabled: boolean) => void;
  canTogglePerVideo: boolean;
  selectedItemName: string | null;
  selectedHasOverrides: boolean;
  onResetItemOverrides: () => void;
  qualityBalance: number;
  onChangeQualityBalance: (level: number) => void;
  models: ModelItem[];
  modelId: string;
  onChangeModelId: (id: string) => void;
  srModelId: string | null;
  onChangeSrModelId: (id: string | null) => void;
  gpuAdapters: GpuAdapterInfo[];
  sourceFpsNominal: number | null;
  sourceFpsDisplay: string | null;
  safeTargetFpsDisplay: string | null;
  targetFps: number;
  onChangeTargetFps: (fps: number) => void;
  safeFps: boolean;
  onChangeSafeFps: (safe: boolean) => void;
  slowMotionFactor: number;
  onChangeSlowMotionFactor: (factor: number) => void;
  flowScale: number;
  onChangeFlowScale: (scale: number) => void;
  fp16: boolean;
  onChangeFp16: (enabled: boolean) => void;
  ttaEnsemble: boolean;
  onChangeTtaEnsemble: (enabled: boolean) => void;
  provider: string;
  onChangeProvider: (ep: string) => void;
  inferenceThreads: number;
  onChangeInferenceThreads: (threads: number) => void;
  gpuCpuOverlap: boolean;
  onChangeGpuCpuOverlap: (enabled: boolean) => void;
  containerFormat: ContainerFormat;
  onChangeContainerFormat: (fmt: ContainerFormat) => void;
  outputImageSequence: boolean;
  onChangeOutputImageSequence: (enabled: boolean) => void;
  imageFormat: "png" | "jpg";
  onChangeImageFormat: (fmt: "png" | "jpg") => void;
  encoderBackend: EncoderBackendChoice;
  onChangeEncoderBackend: (b: EncoderBackendChoice) => void;
  codecChoice: CodecChoice;
  onChangeCodecChoice: (c: CodecChoice) => void;
  rateControl: RateControlMode;
  onChangeRateControl: (rc: RateControlMode) => void;
  crf: number;
  onChangeCrf: (crf: number) => void;
  targetBitrateMbps: number;
  onChangeTargetBitrateMbps: (mbps: number) => void;
  encodePreset: EncodeSpeedPreset;
  onChangeEncodePreset: (p: EncodeSpeedPreset) => void;
  colorOverride: ColorProfileOverride;
  onChangeColorOverride: (c: ColorProfileOverride) => void;
  audioMode: AudioMode;
  onChangeAudioMode: (m: AudioMode) => void;
  keepSubtitles: boolean;
  onChangeKeepSubtitles: (keep: boolean) => void;
  keepAlpha: boolean;
  onChangeKeepAlpha: (keep: boolean) => void;
  geometry: OutputGeometryConfig;
  onChangeGeometry: (g: OutputGeometryConfig) => void;
  ramBudgetMb: number;
  recommendedRamPoolMb: number;
  totalRamGb: number | null;
  onChangeRamBudgetMb: (mb: number) => void;
  dedup: DedupMode;
  onChangeDedup: (d: DedupMode) => void;
  sceneDetect: SceneDetectConfig;
  onChangeSceneDetect: (cfg: SceneDetectConfig) => void;
  roiMask: RoiMask;
  onChangeRoiMask: (mask: RoiMask) => void;
  onResetMotion: () => void;
  onResetCuts: () => void;
  onResetSize: () => void;
  onResetEncode: () => void;
  outputPath: string;
  onChangeOutputPath: (path: string) => void;
  onBrowseOutput: () => void;
  onStartRender: () => void;
  onStopRender: () => void;
  queuedCount: number;
  isRendering: boolean;
  validationError: string | null;
  isTauri: boolean;
}

const MULTIPLIER_OPTIONS = [2, 3, 4, 5, 6, 8, 10, 12, 16];

const RESOLUTION_PRESETS: Array<{ id: string; label: string; w: number; h: number }> = [
  { id: "source", label: "Original (100%)", w: 0, h: 0 },
  { id: "720p", label: "720p (1280 x 720)", w: 1280, h: 720 },
  { id: "1080p", label: "1080p (1920 x 1080)", w: 1920, h: 1080 },
  { id: "1440p", label: "1440p (2560 x 1440)", w: 2560, h: 1440 },
  { id: "4k", label: "4K UHD (3840 x 2160)", w: 3840, h: 2160 },
  { id: "custom", label: "Custom Size", w: -1, h: -1 },
];

function dedupKey(dedup: DedupMode): string {
  if (dedup === "off") return "off";
  if ("static_skip" in dedup) return "static_skip";
  if ("single_threshold" in dedup) return "single_threshold";
  return dedup.anime_cadence.max_pass <= 2 ? "anime_2s" : "anime_2s3s";
}

function dedupThreshold(dedup: DedupMode): number {
  if (dedup === "off") return 0.5;
  if ("static_skip" in dedup) return dedup.static_skip.threshold;
  if ("single_threshold" in dedup) return dedup.single_threshold.threshold;
  return dedup.anime_cadence.threshold;
}

function currentResolutionPresetId(g: OutputGeometryConfig): string {
  if (g.width === 0 && g.height === 0) return "source";
  const found = RESOLUTION_PRESETS.find((p) => p.w === g.width && p.h === g.height);
  return found ? found.id : "custom";
}

export function InspectorPanel({
  mode,
  onModeChange,
  perVideoMode,
  onChangePerVideoMode,
  canTogglePerVideo,
  selectedItemName,
  selectedHasOverrides,
  onResetItemOverrides,
  qualityBalance,
  onChangeQualityBalance,
  models,
  modelId,
  onChangeModelId,
  srModelId,
  onChangeSrModelId,
  gpuAdapters,
  sourceFpsNominal,
  sourceFpsDisplay,
  safeTargetFpsDisplay,
  targetFps,
  onChangeTargetFps,
  safeFps,
  onChangeSafeFps,
  slowMotionFactor,
  onChangeSlowMotionFactor,
  flowScale,
  onChangeFlowScale,
  fp16,
  onChangeFp16,
  ttaEnsemble,
  onChangeTtaEnsemble,
  provider,
  onChangeProvider,
  inferenceThreads,
  onChangeInferenceThreads,
  gpuCpuOverlap,
  onChangeGpuCpuOverlap,
  containerFormat,
  onChangeContainerFormat,
  outputImageSequence,
  onChangeOutputImageSequence,
  imageFormat,
  onChangeImageFormat,
  encoderBackend,
  onChangeEncoderBackend,
  codecChoice,
  onChangeCodecChoice,
  rateControl,
  onChangeRateControl,
  crf,
  onChangeCrf,
  targetBitrateMbps,
  onChangeTargetBitrateMbps,
  encodePreset,
  onChangeEncodePreset,
  colorOverride,
  onChangeColorOverride,
  audioMode,
  onChangeAudioMode,
  keepSubtitles,
  onChangeKeepSubtitles,
  keepAlpha,
  onChangeKeepAlpha,
  geometry,
  onChangeGeometry,
  ramBudgetMb,
  recommendedRamPoolMb,
  totalRamGb,
  onChangeRamBudgetMb,
  dedup,
  onChangeDedup,
  sceneDetect,
  onChangeSceneDetect,
  roiMask,
  onChangeRoiMask,
  onResetMotion,
  onResetCuts,
  onResetSize,
  onResetEncode,
  outputPath,
  onChangeOutputPath,
  onBrowseOutput,
  onStartRender,
  onStopRender,
  queuedCount,
  isRendering,
  validationError,
  isTauri,
}: InspectorPanelProps) {
  const [advTab, setAdvTab] = useState<AdvancedSubTab>("motion");
  const { tx } = useI18n();

  const vfiModels = models.filter((m) => m.kind === "vfi");
  const srModels = models.filter((m) => m.kind === "sr");
  const needsOnnxModel =
    provider === "cuda" ||
    provider === "tensorrt" ||
    provider === "directml" ||
    provider === "cpu";
  const effectiveBaseFps = sourceFpsNominal && sourceFpsNominal > 0 ? sourceFpsNominal : 30;
  const currentMultiplier = Number((targetFps / effectiveBaseFps).toFixed(2));
  const selectedMultiplierOption = MULTIPLIER_OPTIONS.find(
    (m) => Math.abs(currentMultiplier - m) < 0.05
  );
  const ramSliderMax = Math.max(
    3072,
    Math.min(4096, Math.ceil((recommendedRamPoolMb * 2) / 512) * 512)
  );
  const resPresetId = currentResolutionPresetId(geometry);
  const canKeepAlpha = outputImageSequence || codecChoice === "prores";

  const applyMultiplier = (mult: number) => {
    const clampedMult = Math.max(1, Math.min(16, mult));
    const computedFps = Math.max(1, Math.min(1000, Math.round(effectiveBaseFps * clampedMult)));
    onChangeTargetFps(computedFps);
  };

  const updateDedupThreshold = (nextVal: number) => {
    const clamped = Math.max(0.05, Math.min(5.0, nextVal));
    if (dedup === "off") return;
    if ("static_skip" in dedup) onChangeDedup({ static_skip: { threshold: clamped } });
    else if ("single_threshold" in dedup)
      onChangeDedup({ single_threshold: { threshold: clamped } });
    else
      onChangeDedup({
        anime_cadence: { threshold: clamped, max_pass: dedup.anime_cadence.max_pass },
      });
  };

  const primaryGpuLabel =
    gpuAdapters.find((g) => g.device_type === "Discrete GPU")?.name ??
    gpuAdapters.find((g) => g.device_type === "Integrated GPU")?.name ??
    "Default System GPU";

  const qualityLabel =
    qualityBalance <= 0
      ? tx("Fast", "Cepat")
      : qualityBalance === 1
        ? tx("Balanced", "Seimbang")
        : tx("High Quality", "Kualitas Tinggi");
  const qualityMeta =
    qualityBalance <= 0
      ? "v4.25 Lite / 25% flow / CRF 19"
      : qualityBalance === 1
        ? "v4.26 / Auto 50% flow / CRF 16"
        : "v4.26 / 100% flow / CRF 14";

  return (
    <aside
      aria-label="Render settings inspector"
      className="flex w-full shrink-0 flex-col border-t lg:min-h-0 lg:w-[368px] lg:border-t-0 lg:border-l"
      style={{
        backgroundColor: "var(--bg-surface)",
        borderColor: "var(--border-subtle)",
      }}
    >
      <Tabs.Root
        value={mode}
        onValueChange={(v) => onModeChange(v as InspectorMode)}
        className="flex flex-col lg:min-h-0 lg:flex-1"
      >
        {/* Top Basic / Advanced Switcher */}
        <div
          className="flex items-center justify-between border-b px-4 py-2.5"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <span
            className="text-[11px] font-semibold tracking-[0.06em] uppercase"
            style={{ color: "var(--text-secondary)" }}
          >
            {tx("Settings", "Pengaturan")}
          </span>

          <Tabs.List
            aria-label="Settings view mode"
            className="inline-flex rounded-[6px] border p-0.5"
            style={{
              backgroundColor: "var(--bg-canvas)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <Tabs.Trigger
              value="basic"
              className="rounded-[4px] px-3 py-1 text-[12px] font-medium transition-colors duration-150"
              style={{
                backgroundColor: mode === "basic" ? "var(--bg-active)" : "transparent",
                color: mode === "basic" ? "var(--text-primary)" : "var(--text-secondary)",
              }}
            >
              {tx("Basic", "Dasar")}
            </Tabs.Trigger>
            <Tabs.Trigger
              value="advanced"
              className="rounded-[4px] px-3 py-1 text-[12px] font-medium transition-colors duration-150"
              style={{
                backgroundColor: mode === "advanced" ? "var(--bg-active)" : "transparent",
                color: mode === "advanced" ? "var(--text-primary)" : "var(--text-secondary)",
              }}
            >
              {tx("Advanced", "Lanjutan")}
            </Tabs.Trigger>
          </Tabs.List>
        </div>

        {/* Per-Video vs All-Videos Batch Settings Switch */}
        <div
          className="flex items-center justify-between gap-2.5 border-b px-4 py-2"
          style={{
            backgroundColor: perVideoMode ? "var(--accent-subtle)" : "var(--bg-canvas)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2">
              <label
                htmlFor="inspector-per-video-switch"
                className="text-[12px] font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {tx("Per-Video Settings", "Pengaturan Per-Video")}
              </label>
              {selectedHasOverrides && (
                <button
                  type="button"
                  onClick={onResetItemOverrides}
                  className="text-[11px] font-medium underline underline-offset-2"
                  style={{ color: "var(--accent-highlight)" }}
                >
                  {tx("Use Shared", "Pakai Bersama")}
                </button>
              )}
            </div>
            <p
              className="truncate text-[11px]"
              style={{ color: perVideoMode ? "var(--accent-highlight)" : "var(--text-muted)" }}
              title={perVideoMode && selectedItemName ? selectedItemName : undefined}
            >
              {perVideoMode && selectedItemName
                ? `${tx("Editing", "Mengatur")}: ${selectedItemName}`
                : tx("All videos share these settings", "Semua video memakai pengaturan ini")}
            </p>
          </div>
          <Switch
            id="inspector-per-video-switch"
            checked={perVideoMode}
            disabled={!canTogglePerVideo}
            onCheckedChange={onChangePerVideoMode}
          />
        </div>

        {/* Scrollable Body */}
        <div className="px-4 py-3.5 lg:min-h-0 lg:flex-1 lg:overflow-y-auto">
          {/* ================= BASIC MODE ================= */}
          <Tabs.Content value="basic" className="flex flex-col gap-5 outline-none">
            {/* 1. Quality Tier */}
            <div>
              <div className="mb-2 flex items-center justify-between">
                <h2
                  className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("Quality Mode", "Mode Kualitas")}
                </h2>
                <span
                  className="font-mono-tabular text-[11px] font-medium"
                  style={{ color: "var(--accent-highlight)" }}
                >
                  {qualityLabel}
                </span>
              </div>

              <div
                role="group"
                aria-label="Quality mode"
                className="grid grid-cols-3 gap-1 rounded-[7px] border p-1"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                {[
                  { level: 0, label: tx("Fast", "Cepat") },
                  { level: 1, label: tx("Balanced", "Seimbang") },
                  { level: 2, label: tx("High", "Tinggi") },
                ].map((tier) => {
                  const active = qualityBalance === tier.level;
                  return (
                    <button
                      key={tier.level}
                      type="button"
                      onClick={() => onChangeQualityBalance(tier.level)}
                      aria-pressed={active}
                      className="h-8 rounded-[5px] text-[12px] font-medium transition-colors duration-150"
                      style={{
                        backgroundColor: active ? "var(--bg-active)" : "transparent",
                        color: active ? "var(--text-primary)" : "var(--text-secondary)",
                        boxShadow: active ? "inset 0 0 0 1px var(--border-strong)" : "none",
                      }}
                    >
                      {tier.label}
                    </button>
                  );
                })}
              </div>

              <div className="mt-3">
                <Slider
                  id="basic-quality-slider"
                  value={qualityBalance}
                  min={0}
                  max={2}
                  step={1}
                  onValueChange={onChangeQualityBalance}
                  ariaLabel="Speed versus quality balance"
                />
                <p
                  className="font-mono-tabular mt-1.5 text-[11px]"
                  style={{ color: "var(--text-muted)" }}
                >
                  {qualityMeta}
                </p>
              </div>
            </div>

            {/* 1b. Processing Pace (Relaxed vs Max Speed overlap) */}
            <div className="border-t pt-4" style={{ borderColor: "var(--border-subtle)" }}>
              <div className="mb-2 flex items-center justify-between">
                <span
                  className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("Processing Pace", "Kecepatan Proses")}
                </span>
                <span
                  className="font-mono-tabular text-[11px] font-medium"
                  style={{
                    color: gpuCpuOverlap ? "var(--accent-highlight)" : "var(--text-secondary)",
                  }}
                >
                  {gpuCpuOverlap ? tx("Max Speed", "Maksimal") : tx("Relaxed", "Santai")}
                </span>
              </div>

              <div
                role="group"
                aria-label="Processing pace"
                className="grid grid-cols-2 gap-1 rounded-[7px] border p-1"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                {[
                  { value: false, label: tx("Relaxed", "Santai") },
                  { value: true, label: tx("Max Speed", "Maksimal") },
                ].map((opt) => {
                  const active = gpuCpuOverlap === opt.value;
                  return (
                    <button
                      key={opt.label}
                      type="button"
                      onClick={() => onChangeGpuCpuOverlap(opt.value)}
                      aria-pressed={active}
                      className="h-8 rounded-[5px] text-[12px] font-medium transition-colors duration-150"
                      style={{
                        backgroundColor: active ? "var(--bg-active)" : "transparent",
                        color: active ? "var(--text-primary)" : "var(--text-secondary)",
                        boxShadow: active ? "inset 0 0 0 1px var(--border-strong)" : "none",
                      }}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
              <p className="mt-1.5 text-[11px]" style={{ color: "var(--text-muted)" }}>
                {gpuCpuOverlap
                  ? "Overlaps GPU flow + CPU warp (1-pair prefetch, faster)."
                  : "Runs GPU then CPU in turns (cooler, gentler for multitasking)."}
              </p>
            </div>

            {/* 2. Frame Rate (Multiplier 2x-16x + Custom Target FPS) */}
            <div className="border-t pt-4" style={{ borderColor: "var(--border-subtle)" }}>
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <span
                  className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Frame Rate
                </span>
                <span
                  className="font-mono-tabular text-[11px]"
                  style={{ color: "var(--text-muted)" }}
                >
                  {sourceFpsDisplay ? `Source: ${sourceFpsDisplay}` : "Base: 30 fps"}
                </span>
              </div>

              <div className="flex flex-col gap-2.5">
                <div>
                  <label
                    htmlFor="basic-multiplier-select"
                    className="mb-1 block text-[11px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    Multiplier Preset
                  </label>
                  <select
                    id="basic-multiplier-select"
                    value={selectedMultiplierOption ? String(selectedMultiplierOption) : "custom"}
                    onChange={(e) => {
                      const val = e.target.value;
                      if (val !== "custom") {
                        applyMultiplier(Number(val));
                      }
                    }}
                    className="motiq-select font-mono-tabular h-9 w-full rounded-[6px] px-2.5 text-[12px]"
                  >
                    {MULTIPLIER_OPTIONS.map((mult) => (
                      <option key={mult} value={String(mult)}>
                        {mult}x ({Math.round(effectiveBaseFps * mult)} fps)
                      </option>
                    ))}
                    <option value="custom">Custom ({currentMultiplier}x)</option>
                  </select>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label
                      htmlFor="basic-multiplier-input"
                      className="mb-1 block text-[11px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Multiplier (1x-16x)
                    </label>
                    <input
                      id="basic-multiplier-input"
                      type="number"
                      min={1}
                      max={16}
                      step={0.5}
                      value={currentMultiplier}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        if (Number.isFinite(val) && val >= 1) applyMultiplier(val);
                      }}
                      className="motiq-input font-mono-tabular h-9 w-full rounded-[6px] px-2.5 text-[13px]"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="basic-target-fps-input"
                      className="mb-1 block text-[11px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Target FPS
                    </label>
                    <input
                      id="basic-target-fps-input"
                      type="number"
                      min={1}
                      max={1000}
                      step={1}
                      value={targetFps}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        if (Number.isFinite(val) && val >= 1) {
                          onChangeTargetFps(Math.max(1, Math.min(1000, Math.round(val))));
                        }
                      }}
                      className="motiq-input font-mono-tabular h-9 w-full rounded-[6px] px-2.5 text-[13px]"
                    />
                  </div>
                </div>
              </div>

              <p
                className="font-mono-tabular mt-1.5 text-[11px]"
                style={{ color: "var(--text-secondary)" }}
              >
                {sourceFpsNominal
                  ? `${Number(sourceFpsNominal.toFixed(3))} fps x ${currentMultiplier}x = ${safeTargetFpsDisplay ?? targetFps} fps`
                  : `Output: ${targetFps} fps (${currentMultiplier}x of 30 fps)`}
              </p>
            </div>

            {/* 3. Output Format & Streams */}
            <div
              className="flex flex-col gap-3 border-t pt-4"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <h2
                className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                style={{ color: "var(--text-secondary)" }}
              >
                Output & Tracks
              </h2>

              <div className="flex items-center justify-between gap-3">
                <label
                  htmlFor="basic-container"
                  className="text-[13px] font-medium"
                  style={{ color: "var(--text-primary)" }}
                >
                  Container Format
                </label>
                <select
                  id="basic-container"
                  value={containerFormat}
                  disabled={outputImageSequence}
                  onChange={(e) => onChangeContainerFormat(e.target.value as ContainerFormat)}
                  className="font-mono-tabular h-8 w-28 rounded-[6px] border px-2 text-[12px] uppercase"
                  style={{
                    backgroundColor: "var(--bg-canvas)",
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-primary)",
                  }}
                >
                  <option value="mp4">MP4</option>
                  <option value="mkv">MKV</option>
                  <option value="mov">MOV</option>
                </select>
              </div>

              <div className="flex items-center justify-between gap-3">
                <label htmlFor="basic-keep-audio" className="text-[13px]">
                  Keep Audio
                </label>
                <Switch
                  id="basic-keep-audio"
                  checked={audioMode !== "mute"}
                  disabled={outputImageSequence}
                  onCheckedChange={(checked) =>
                    onChangeAudioMode(checked ? "copy" : "mute")
                  }
                />
              </div>

              <div className="flex items-center justify-between gap-3">
                <label htmlFor="basic-keep-subs" className="text-[13px]">
                  Keep Subtitles & Fonts (MKV)
                </label>
                <Switch
                  id="basic-keep-subs"
                  checked={keepSubtitles}
                  disabled={outputImageSequence || containerFormat !== "mkv"}
                  onCheckedChange={onChangeKeepSubtitles}
                />
              </div>

              <div className="flex items-center justify-between gap-3">
                <label htmlFor="basic-img-seq" className="text-[13px]">
                  Export Image Sequence
                </label>
                <Switch
                  id="basic-img-seq"
                  checked={outputImageSequence}
                  onCheckedChange={onChangeOutputImageSequence}
                />
              </div>

              {outputImageSequence && (
                <div className="flex items-center justify-between gap-3">
                  <label
                    htmlFor="basic-img-fmt"
                    className="text-[12px]"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    Image Format
                  </label>
                  <select
                    id="basic-img-fmt"
                    value={imageFormat}
                    onChange={(e) => onChangeImageFormat(e.target.value as "png" | "jpg")}
                    className="h-8 w-28 rounded-[6px] border px-2 text-[12px]"
                    style={{
                      backgroundColor: "var(--bg-canvas)",
                      borderColor: "var(--border-subtle)",
                      color: "var(--text-primary)",
                    }}
                  >
                    <option value="png">PNG (Lossless)</option>
                    <option value="jpg">JPG (Fast)</option>
                  </select>
                </div>
              )}
            </div>
          </Tabs.Content>

          {/* ================= ADVANCED MODE ================= */}
          <Tabs.Content value="advanced" className="flex flex-col gap-4 outline-none">
            {/* Clean 4-Section Sub-Navigation */}
            <div
              role="tablist"
              aria-label="Advanced settings sections"
              className="grid grid-cols-4 gap-1 rounded-[6px] border p-0.5"
              style={{
                backgroundColor: "var(--bg-canvas)",
                borderColor: "var(--border-subtle)",
              }}
            >
              {(
                [
                  { id: "motion", label: "Motion" },
                  { id: "cuts", label: "Cuts" },
                  { id: "size", label: "Size" },
                  { id: "encode", label: "Encode" },
                ] as Array<{ id: AdvancedSubTab; label: string }>
              ).map((tab) => {
                const active = advTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setAdvTab(tab.id)}
                    className="h-7 rounded-[4px] text-[12px] font-medium transition-colors duration-150"
                    style={{
                      backgroundColor: active ? "var(--bg-active)" : "transparent",
                      color: active ? "var(--text-primary)" : "var(--text-secondary)",
                    }}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>

            {/* SUB-TAB 1: MOTION / INTERPOLATION */}
            {advTab === "motion" && (
              <div className="flex flex-col gap-4">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Motion & Backend
                  </span>
                  <button
                    type="button"
                    onClick={onResetMotion}
                    className="btn-quiet inline-flex h-7 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium"
                  >
                    <ArrowCounterClockwise size={12} aria-hidden="true" />
                    <span>Reset</span>
                  </button>
                </div>

                <div className="flex flex-col gap-3">
                  <div>
                    <label
                      htmlFor="adv-model"
                      className="mb-1 block text-[12px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Interpolation Model
                    </label>
                    <select
                      id="adv-model"
                      value={modelId}
                      onChange={(e) => onChangeModelId(e.target.value)}
                      className="h-9 w-full rounded-[6px] border px-2.5 text-[13px]"
                      style={{
                        backgroundColor: "var(--bg-canvas)",
                        borderColor: "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    >
                      {vfiModels.length > 0 ? (
                        vfiModels.map((m) => {
                          const tag = !m.installed
                            ? " (Not installed)"
                            : needsOnnxModel && !m.hasOnnx
                              ? " (Vulkan only)"
                              : "";
                          return (
                            <option key={m.id} value={m.id}>
                              {m.name}
                              {tag}
                            </option>
                          );
                        })
                      ) : (
                        <option value="rife-v4.26">
                          RIFE v4.26 (Smooth Vulkan FP16 - Default)
                        </option>
                      )}
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="adv-flow-scale"
                      className="mb-1 block text-[12px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Optical Flow Scale
                    </label>
                    <select
                      id="adv-flow-scale"
                      value={String(flowScale)}
                      onChange={(e) => onChangeFlowScale(Number(e.target.value))}
                      className="h-9 w-full rounded-[6px] border px-2.5 text-[12px]"
                      style={{
                        backgroundColor: "var(--bg-canvas)",
                        borderColor: "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    >
                      <option value="0">Auto (50% HD/2K, 100% SD - Recommended)</option>
                      <option value="1">100% (1.0x - Full Flow Resolution)</option>
                      <option value="0.5">50% (0.5x - Fast HD / 2K, Full-Res Warp)</option>
                      <option value="0.25">25% (0.25x - Ultra Fast / 4K, Full-Res Warp)</option>
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="adv-dedup"
                      className="mb-1 block text-[12px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Duplicate Handling
                    </label>
                    <select
                      id="adv-dedup"
                      value={dedupKey(dedup)}
                      onChange={(e) => {
                        const v = e.target.value;
                        if (v === "off") onChangeDedup("off");
                        else if (v === "static_skip")
                          onChangeDedup({ static_skip: { threshold: 0.15 } });
                        else if (v === "single_threshold")
                          onChangeDedup({ single_threshold: { threshold: 0.45 } });
                        else if (v === "anime_2s")
                          onChangeDedup({ anime_cadence: { threshold: 0.65, max_pass: 2 } });
                        else
                          onChangeDedup({ anime_cadence: { threshold: 0.65, max_pass: 3 } });
                      }}
                      className="h-9 w-full rounded-[6px] border px-2 text-[12px]"
                      style={{
                        backgroundColor: "var(--bg-canvas)",
                        borderColor: "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    >
                      <option value="off">Off (Interpolate Every Frame)</option>
                      <option value="static_skip">
                        Skip Static / Dropped Frames (3D Games & Default)
                      </option>
                      <option value="single_threshold">Single Threshold (General AnyFPS)</option>
                      <option value="anime_2s">Anime On Twos (2D Anime Only)</option>
                      <option value="anime_2s3s">Anime On Twos & Threes (2D Anime Only)</option>
                    </select>
                    <p className="mt-1 text-[11px]" style={{ color: "var(--text-muted)" }}>
                      Use Static Skip (0.15%) or Off for 3D games. Use Anime 2s/3s only for
                      hand-drawn 2D anime.
                    </p>
                  </div>

                  {dedup !== "off" && (
                    <div>
                      <div className="mb-1 flex items-center justify-between text-[12px]">
                        <label htmlFor="adv-dedup-thresh" style={{ color: "var(--text-secondary)" }}>
                          Duplicate Threshold (%)
                        </label>
                        <span className="font-mono-tabular" style={{ color: "var(--text-primary)" }}>
                          {dedupThreshold(dedup).toFixed(2)}%
                        </span>
                      </div>
                      <Slider
                        id="adv-dedup-thresh"
                        value={dedupThreshold(dedup)}
                        min={0.05}
                        max={2.5}
                        step={0.05}
                        onValueChange={updateDedupThreshold}
                        ariaLabel="Duplicate frame luminance threshold"
                      />
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label
                        htmlFor="adv-slowmo"
                        className="mb-1 block text-[12px] font-medium"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        Playback Speed
                      </label>
                      <select
                        id="adv-slowmo"
                        value={String(slowMotionFactor)}
                        onChange={(e) => onChangeSlowMotionFactor(Number(e.target.value))}
                        className="font-mono-tabular h-9 w-full rounded-[6px] border px-2 text-[12px]"
                        style={{
                          backgroundColor: "var(--bg-canvas)",
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-primary)",
                        }}
                      >
                        <option value="1">1.0x (Normal)</option>
                        <option value="0.5">0.5x (2x Slow-Mo)</option>
                        <option value="0.25">0.25x (4x Slow-Mo)</option>
                      </select>
                    </div>

                    <div>
                      <label
                        htmlFor="adv-threads"
                        className="mb-1 block text-[12px] font-medium"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        Worker Threads
                      </label>
                      <input
                        id="adv-threads"
                        type="number"
                        min={0}
                        max={32}
                        value={inferenceThreads}
                        onChange={(e) =>
                          onChangeInferenceThreads(
                            Math.max(0, Math.min(32, Number(e.target.value) || 0))
                          )
                        }
                        title="0 = Automatic"
                        className="font-mono-tabular h-9 w-full rounded-[6px] border px-2.5 text-[13px]"
                        style={{
                          backgroundColor: "var(--bg-canvas)",
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-primary)",
                        }}
                      />
                    </div>
                  </div>

                  <div className="flex items-center justify-between gap-3 pt-1">
                    <div>
                      <label htmlFor="adv-safe-fps" className="block text-[13px] font-medium">
                        Safe FPS (NTSC Exact)
                      </label>
                      <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                        Keeps 24000/1001 -&gt; 60000/1001 to prevent audio drift.
                      </p>
                    </div>
                    <Switch
                      id="adv-safe-fps"
                      checked={safeFps}
                      onCheckedChange={onChangeSafeFps}
                    />
                  </div>

                  <div className="flex items-center justify-between gap-3">
                    <div>
                      <label htmlFor="adv-fp16" className="block text-[13px] font-medium">
                        Half-Precision (FP16)
                      </label>
                      <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                        Applies to Vulkan FP16 and NVIDIA TensorRT backends.
                      </p>
                    </div>
                    <Switch id="adv-fp16" checked={fp16} onCheckedChange={onChangeFp16} />
                  </div>

                  <div className="flex items-center justify-between gap-3">
                    <div>
                      <label htmlFor="adv-tta" className="block text-[13px] font-medium">
                        Ensemble Mode (TTA Flip)
                      </label>
                      <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                        Averages normal + mirrored pass for cleaner motion (2x slower).
                      </p>
                    </div>
                    <Switch
                      id="adv-tta"
                      checked={ttaEnsemble}
                      onCheckedChange={onChangeTtaEnsemble}
                    />
                  </div>
                </div>

                {/* Hardware & Memory */}
                <div
                  className="flex flex-col gap-3 border-t pt-3.5"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  <div className="flex items-center justify-between text-[12px]">
                    <span style={{ color: "var(--text-secondary)" }}>Detected GPU</span>
                    <span
                      className="max-w-[200px] truncate font-medium"
                      style={{ color: "var(--text-primary)" }}
                      title={primaryGpuLabel}
                    >
                      {primaryGpuLabel}
                    </span>
                  </div>

                  <div>
                    <label
                      htmlFor="adv-provider"
                      className="mb-1 block text-[12px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Inference Backend
                    </label>
                    <select
                      id="adv-provider"
                      value={provider}
                      onChange={(e) => onChangeProvider(e.target.value)}
                      className="h-9 w-full rounded-[6px] border px-2 text-[12px]"
                      style={{
                        backgroundColor: "var(--bg-canvas)",
                        borderColor: "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    >
                      <option value="auto">Auto (Best Available GPU)</option>
                      <option value="vulkan">Vulkan FP16 (ncnn - AMD / Intel / NVIDIA)</option>
                      <option value="tensorrt">TensorRT FP16 (NVIDIA ONNX)</option>
                      <option value="cuda">CUDA (NVIDIA ONNX)</option>
                      <option value="directml">DirectML (Windows DX12 ONNX)</option>
                      <option value="cpu">CPU Only</option>
                    </select>
                  </div>

                  <div className="flex items-center justify-between gap-3 pt-0.5">
                    <div>
                      <label
                        htmlFor="adv-overlap"
                        className="block text-[12px] font-medium"
                        style={{ color: "var(--text-primary)" }}
                      >
                        GPU + CPU Overlap
                      </label>
                      <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                        Prefetch next pair on GPU while CPU warps current pair. Turn off to stay
                        cooler while multitasking.
                      </p>
                    </div>
                    <Switch
                      id="adv-overlap"
                      checked={gpuCpuOverlap}
                      onCheckedChange={onChangeGpuCpuOverlap}
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex items-center justify-between text-[12px]">
                      <label htmlFor="adv-ram" style={{ color: "var(--text-secondary)" }}>
                        Frame Pool RAM Limit
                      </label>
                      <span className="font-mono-tabular" style={{ color: "var(--text-primary)" }}>
                        {ramBudgetMb} MB
                      </span>
                    </div>
                    <Slider
                      id="adv-ram"
                      value={ramBudgetMb}
                      min={256}
                      max={ramSliderMax}
                      step={128}
                      onValueChange={onChangeRamBudgetMb}
                      ariaLabel="Frame pool RAM memory budget"
                    />
                    <div className="mt-1 flex items-center justify-between gap-2 text-[11px]">
                      <span className="font-mono-tabular" style={{ color: "var(--text-muted)" }}>
                        Recommended: {recommendedRamPoolMb} MB
                        {totalRamGb ? ` (${totalRamGb.toFixed(1)} GB RAM)` : ""}
                      </span>
                      {ramBudgetMb !== recommendedRamPoolMb && (
                        <button
                          type="button"
                          onClick={() => onChangeRamBudgetMb(recommendedRamPoolMb)}
                          className="text-[11px] font-medium underline underline-offset-2"
                          style={{ color: "var(--accent-highlight)" }}
                        >
                          Use Recommended
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                <div
                  className="flex flex-col gap-2 border-t pt-3.5"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  <label
                    htmlFor="adv-hud-preset"
                    className="block text-[12px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    3D Game Static HUD Protection
                  </label>
                  <select
                    id="adv-hud-preset"
                    value={
                      !roiMask.enabled || roiMask.regions.length === 0
                        ? "off"
                        : roiMask.regions[0].x > 0.6
                          ? "top_right"
                          : roiMask.regions[0].y > 0.7
                            ? "bottom_bar"
                            : "top_left"
                    }
                    onChange={(e) => {
                      const v = e.target.value;
                      if (v === "off") {
                        onChangeRoiMask({ enabled: false, regions: [], feather_px: 4 });
                      } else if (v === "top_right") {
                        onChangeRoiMask({
                          enabled: true,
                          regions: [{ x: 0.78, y: 0.02, width: 0.2, height: 0.26 }],
                          feather_px: 6,
                        });
                      } else if (v === "top_left") {
                        onChangeRoiMask({
                          enabled: true,
                          regions: [{ x: 0.02, y: 0.02, width: 0.2, height: 0.26 }],
                          feather_px: 6,
                        });
                      } else {
                        onChangeRoiMask({
                          enabled: true,
                          regions: [{ x: 0.15, y: 0.84, width: 0.7, height: 0.14 }],
                          feather_px: 6,
                        });
                      }
                    }}
                    className="h-9 w-full rounded-[6px] border px-2 text-[12px]"
                    style={{
                      backgroundColor: "var(--bg-canvas)",
                      borderColor: "var(--border-subtle)",
                      color: "var(--text-primary)",
                    }}
                  >
                    <option value="off">Off (Interpolate Full Frame)</option>
                    <option value="top_right">Top-Right Minimap Zone</option>
                    <option value="top_left">Top-Left Minimap Zone</option>
                    <option value="bottom_bar">Bottom Action / Skill Bar</option>
                  </select>
                </div>
              </div>
            )}

            {/* SUB-TAB 2: SCENE CUTS */}
            {advTab === "cuts" && (
              <div className="flex flex-col gap-4">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Scene Detection
                  </span>
                  <button
                    type="button"
                    onClick={onResetCuts}
                    className="btn-quiet inline-flex h-7 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium"
                  >
                    <ArrowCounterClockwise size={12} aria-hidden="true" />
                    <span>Reset</span>
                  </button>
                </div>

                <div className="flex items-center justify-between gap-3">
                  <div>
                    <label htmlFor="adv-scd-enable" className="block text-[13px] font-medium">
                      Scene Cut Detection
                    </label>
                    <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                      Ignores bright VFX flashes and fast whips; prevents warping across hard cuts.
                    </p>
                  </div>
                  <Switch
                    id="adv-scd-enable"
                    checked={sceneDetect.mode !== "disabled"}
                    onCheckedChange={(enabled) =>
                      onChangeSceneDetect({
                        ...sceneDetect,
                        mode: enabled ? "adaptive" : "disabled",
                      })
                    }
                  />
                </div>

                {sceneDetect.mode !== "disabled" && (
                  <>
                    <div className="flex items-center justify-between gap-3">
                      <div>
                        <label htmlFor="adv-scd-fixed" className="block text-[13px] font-medium">
                          Fixed Threshold Mode
                        </label>
                        <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                          Use a constant score cutoff instead of adaptive motion ratio.
                        </p>
                      </div>
                      <Switch
                        id="adv-scd-fixed"
                        checked={sceneDetect.mode === "fixed"}
                        onCheckedChange={(fixed) =>
                          onChangeSceneDetect({
                            ...sceneDetect,
                            mode: fixed ? "fixed" : "adaptive",
                          })
                        }
                      />
                    </div>

                    {sceneDetect.mode === "adaptive" && (
                      <div>
                        <div className="mb-1 flex items-center justify-between text-[12px]">
                          <label htmlFor="adv-scd-sens" style={{ color: "var(--text-secondary)" }}>
                            Cut Sensitivity (lower = stricter)
                          </label>
                          <span className="font-mono-tabular" style={{ color: "var(--text-primary)" }}>
                            {sceneDetect.adaptive_threshold.toFixed(1)}
                          </span>
                        </div>
                        <Slider
                          id="adv-scd-sens"
                          value={sceneDetect.adaptive_threshold}
                          min={5}
                          max={30}
                          step={0.5}
                          onValueChange={(v) =>
                            onChangeSceneDetect({ ...sceneDetect, adaptive_threshold: v })
                          }
                          ariaLabel="Adaptive scene cut sensitivity"
                        />
                      </div>
                    )}

                    <div>
                      <div className="mb-1 flex items-center justify-between text-[12px]">
                        <label htmlFor="adv-scd-max" style={{ color: "var(--text-secondary)" }}>
                          Max Cut Threshold
                        </label>
                        <span className="font-mono-tabular" style={{ color: "var(--text-primary)" }}>
                          {Math.round(sceneDetect.fixed_threshold)}
                        </span>
                      </div>
                      <Slider
                        id="adv-scd-max"
                        value={sceneDetect.fixed_threshold}
                        min={25}
                        max={95}
                        step={1}
                        onValueChange={(v) =>
                          onChangeSceneDetect({ ...sceneDetect, fixed_threshold: v })
                        }
                        ariaLabel="Maximum fixed scene cut threshold"
                      />
                    </div>

                    <div>
                      <label
                        htmlFor="adv-scd-action"
                        className="mb-1 block text-[12px] font-medium"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        On Scene Cut
                      </label>
                      <select
                        id="adv-scd-action"
                        value={sceneDetect.action}
                        onChange={(e) =>
                          onChangeSceneDetect({
                            ...sceneDetect,
                            action: e.target.value as SceneCutAction,
                          })
                        }
                        className="h-9 w-full rounded-[6px] border px-2.5 text-[12px]"
                        style={{
                          backgroundColor: "var(--bg-canvas)",
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-primary)",
                        }}
                      >
                        <option value="hold">Sharp Cut (Hold Source Frame)</option>
                        <option value="blend">Cross-Fade Blend</option>
                      </select>
                    </div>
                  </>
                )}
              </div>
            )}

            {/* SUB-TAB 3: RESOLUTION & CROP */}
            {advTab === "size" && (
              <div className="flex flex-col gap-4">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Resolution & Upscale
                  </span>
                  <button
                    type="button"
                    onClick={onResetSize}
                    className="btn-quiet inline-flex h-7 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium"
                  >
                    <ArrowCounterClockwise size={12} aria-hidden="true" />
                    <span>Reset</span>
                  </button>
                </div>

                <div>
                  <label
                    htmlFor="adv-res-preset"
                    className="mb-1 block text-[12px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    Output Resolution
                  </label>
                  <select
                    id="adv-res-preset"
                    value={resPresetId}
                    onChange={(e) => {
                      const picked = RESOLUTION_PRESETS.find((p) => p.id === e.target.value);
                      if (!picked) return;
                      if (picked.w >= 0) {
                        onChangeGeometry({ ...geometry, width: picked.w, height: picked.h });
                      } else if (geometry.width === 0 && geometry.height === 0) {
                        onChangeGeometry({ ...geometry, width: 1920, height: 1080 });
                      }
                    }}
                    className="h-9 w-full rounded-[6px] border px-2.5 text-[12px]"
                    style={{
                      backgroundColor: "var(--bg-canvas)",
                      borderColor: "var(--border-subtle)",
                      color: "var(--text-primary)",
                    }}
                  >
                    {RESOLUTION_PRESETS.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="adv-sr-model"
                    className="mb-1 block text-[12px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    AI Super-Resolution (Optional Upscale)
                  </label>
                  <select
                    id="adv-sr-model"
                    value={srModelId ?? ""}
                    onChange={(e) => onChangeSrModelId(e.target.value || null)}
                    className="h-9 w-full rounded-[6px] border px-2.5 text-[12px]"
                    style={{
                      backgroundColor: "var(--bg-canvas)",
                      borderColor: "var(--border-subtle)",
                      color: "var(--text-primary)",
                    }}
                  >
                    <option value="">Off (Keep Resolution)</option>
                    {srModels.map((m) => (
                      <option key={m.id} value={m.id} disabled={!m.installed}>
                        {m.name}
                        {m.scale ? ` [${m.scale}x]` : ""}
                        {m.installed ? "" : " (Not installed)"}
                      </option>
                    ))}
                  </select>
                  <p className="mt-1 text-[11px]" style={{ color: "var(--text-muted)" }}>
                    Real-ESRGAN 4x uses DirectML/CUDA GPU. Real-CUGAN 2x runs CPU-capped threads
                    on AMD/Intel so your cursor stays smooth.
                  </p>
                </div>

                {resPresetId !== "source" && (
                  <>
                    <div className="grid grid-cols-2 gap-2.5">
                      <div>
                        <label
                          htmlFor="adv-out-w"
                          className="mb-1 block text-[11px] font-medium"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          Width (px)
                        </label>
                        <input
                          id="adv-out-w"
                          type="number"
                          min={0}
                          max={7680}
                          step={2}
                          value={geometry.width}
                          onChange={(e) =>
                            onChangeGeometry({
                              ...geometry,
                              width: Math.max(0, Math.min(7680, Number(e.target.value) || 0)),
                            })
                          }
                          className="font-mono-tabular h-9 w-full rounded-[6px] border px-2.5 text-[13px]"
                          style={{
                            backgroundColor: "var(--bg-canvas)",
                            borderColor: "var(--border-subtle)",
                            color: "var(--text-primary)",
                          }}
                        />
                      </div>
                      <div>
                        <label
                          htmlFor="adv-out-h"
                          className="mb-1 block text-[11px] font-medium"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          Height (px)
                        </label>
                        <input
                          id="adv-out-h"
                          type="number"
                          min={0}
                          max={4320}
                          step={2}
                          value={geometry.height}
                          onChange={(e) =>
                            onChangeGeometry({
                              ...geometry,
                              height: Math.max(0, Math.min(4320, Number(e.target.value) || 0)),
                            })
                          }
                          className="font-mono-tabular h-9 w-full rounded-[6px] border px-2.5 text-[13px]"
                          style={{
                            backgroundColor: "var(--bg-canvas)",
                            borderColor: "var(--border-subtle)",
                            color: "var(--text-primary)",
                          }}
                        />
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-3">
                      <label htmlFor="adv-pad-fit" className="text-[13px]">
                        Pad to Fit Aspect Ratio
                      </label>
                      <Switch
                        id="adv-pad-fit"
                        checked={geometry.pad_to_fit}
                        onCheckedChange={(checked) =>
                          onChangeGeometry({ ...geometry, pad_to_fit: checked })
                        }
                      />
                    </div>
                  </>
                )}

                <div
                  className="flex flex-col gap-2.5 border-t pt-3.5"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  <span
                    className="text-[12px] font-semibold uppercase"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    Symmetrical Crop (Black Bars)
                  </span>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label
                        htmlFor="adv-crop-x"
                        className="mb-1 block text-[11px] font-medium"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        Left & Right (px)
                      </label>
                      <input
                        id="adv-crop-x"
                        type="number"
                        min={0}
                        max={2000}
                        step={2}
                        value={geometry.crop_x}
                        onChange={(e) =>
                          onChangeGeometry({
                            ...geometry,
                            crop_x: Math.max(0, Math.min(2000, Number(e.target.value) || 0)),
                          })
                        }
                        className="font-mono-tabular h-9 w-full rounded-[6px] border px-2.5 text-[13px]"
                        style={{
                          backgroundColor: "var(--bg-canvas)",
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-primary)",
                        }}
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="adv-crop-y"
                        className="mb-1 block text-[11px] font-medium"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        Top & Bottom (px)
                      </label>
                      <input
                        id="adv-crop-y"
                        type="number"
                        min={0}
                        max={2000}
                        step={2}
                        value={geometry.crop_y}
                        onChange={(e) =>
                          onChangeGeometry({
                            ...geometry,
                            crop_y: Math.max(0, Math.min(2000, Number(e.target.value) || 0)),
                          })
                        }
                        className="font-mono-tabular h-9 w-full rounded-[6px] border px-2.5 text-[13px]"
                        style={{
                          backgroundColor: "var(--bg-canvas)",
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-primary)",
                        }}
                      />
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* SUB-TAB 4: ENCODE & COLOR */}
            {advTab === "encode" && (
              <div className="flex flex-col gap-3.5">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Encoder & Color
                  </span>
                  <button
                    type="button"
                    onClick={onResetEncode}
                    className="btn-quiet inline-flex h-7 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium"
                  >
                    <ArrowCounterClockwise size={12} aria-hidden="true" />
                    <span>Reset</span>
                  </button>
                </div>

                {/* Rate Control Toggle */}
                <div>
                  <span
                    className="mb-1.5 block text-[12px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    Rate Control
                  </span>
                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      aria-pressed={rateControl === "crf"}
                      onClick={() => onChangeRateControl("crf")}
                      className="h-8 rounded-[6px] border text-[12px] font-medium"
                      style={{
                        backgroundColor:
                          rateControl === "crf" ? "var(--bg-active)" : "var(--bg-canvas)",
                        borderColor:
                          rateControl === "crf"
                            ? "var(--accent-highlight)"
                            : "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    >
                      Quality (CRF / CQ)
                    </button>
                    <button
                      type="button"
                      aria-pressed={rateControl === "bitrate"}
                      onClick={() => onChangeRateControl("bitrate")}
                      className="h-8 rounded-[6px] border text-[12px] font-medium"
                      style={{
                        backgroundColor:
                          rateControl === "bitrate" ? "var(--bg-active)" : "var(--bg-canvas)",
                        borderColor:
                          rateControl === "bitrate"
                            ? "var(--accent-highlight)"
                            : "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    >
                      Target Bitrate
                    </button>
                  </div>
                </div>

                {rateControl === "crf" ? (
                  <div>
                    <div className="mb-1 flex items-center justify-between text-[12px]">
                      <label htmlFor="adv-crf" style={{ color: "var(--text-secondary)" }}>
                        Quality Value (lower = sharper)
                      </label>
                      <span className="font-mono-tabular" style={{ color: "var(--text-primary)" }}>
                        {crf}
                      </span>
                    </div>
                    <Slider
                      id="adv-crf"
                      value={crf}
                      min={10}
                      max={28}
                      step={1}
                      onValueChange={onChangeCrf}
                      ariaLabel="Encoder CRF or CQ quality value"
                    />
                  </div>
                ) : (
                  <div>
                    <label
                      htmlFor="adv-bitrate"
                      className="mb-1 block text-[12px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Target Bitrate (Mbps)
                    </label>
                    <input
                      id="adv-bitrate"
                      type="number"
                      min={2}
                      max={300}
                      step={1}
                      value={targetBitrateMbps}
                      onChange={(e) =>
                        onChangeTargetBitrateMbps(
                          Math.max(2, Math.min(300, Number(e.target.value) || 40))
                        )
                      }
                      className="font-mono-tabular h-9 w-full rounded-[6px] border px-2.5 text-[13px]"
                      style={{
                        backgroundColor: "var(--bg-canvas)",
                        borderColor: "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    />
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label
                      htmlFor="adv-backend"
                      className="mb-1 block text-[12px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Encoder
                    </label>
                    <select
                      id="adv-backend"
                      value={encoderBackend}
                      onChange={(e) =>
                        onChangeEncoderBackend(e.target.value as EncoderBackendChoice)
                      }
                      className="h-9 w-full rounded-[6px] border px-2 text-[12px]"
                      style={{
                        backgroundColor: "var(--bg-canvas)",
                        borderColor: "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    >
                      <option value="auto">Auto (Compatible x264 SDR / x265 HDR)</option>
                      <option value="amf">AMD AMF</option>
                      <option value="nvenc">NVIDIA NVENC</option>
                      <option value="qsv">Intel QSV</option>
                      <option value="cpu">CPU Software</option>
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="adv-codec"
                      className="mb-1 block text-[12px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Video Codec
                    </label>
                    <select
                      id="adv-codec"
                      value={codecChoice}
                      onChange={(e) => onChangeCodecChoice(e.target.value as CodecChoice)}
                      className="h-9 w-full rounded-[6px] border px-2 text-[12px]"
                      style={{
                        backgroundColor: "var(--bg-canvas)",
                        borderColor: "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    >
                      <option value="auto">Auto (Match Bit Depth)</option>
                      <option value="h264_8">H.264 (8-bit)</option>
                      <option value="hevc_8">H.265 / HEVC (8-bit)</option>
                      <option value="hevc_10">H.265 / HEVC (10-bit)</option>
                      <option value="av1_8">AV1 (8-bit)</option>
                      <option value="av1_10">AV1 (10-bit)</option>
                      <option value="prores">Apple ProRes</option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label
                      htmlFor="adv-speed-preset"
                      className="mb-1 block text-[12px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Encode Speed
                    </label>
                    <select
                      id="adv-speed-preset"
                      value={encodePreset}
                      onChange={(e) => onChangeEncodePreset(e.target.value as EncodeSpeedPreset)}
                      className="h-9 w-full rounded-[6px] border px-2 text-[12px]"
                      style={{
                        backgroundColor: "var(--bg-canvas)",
                        borderColor: "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    >
                      <option value="fast">Fast</option>
                      <option value="balanced">Balanced</option>
                      <option value="slow">Slow (Best Quality)</option>
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="adv-color-profile"
                      className="mb-1 block text-[12px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Color Profile
                    </label>
                    <select
                      id="adv-color-profile"
                      value={colorOverride}
                      onChange={(e) =>
                        onChangeColorOverride(e.target.value as ColorProfileOverride)
                      }
                      className="h-9 w-full rounded-[6px] border px-2 text-[12px]"
                      style={{
                        backgroundColor: "var(--bg-canvas)",
                        borderColor: "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    >
                      <option value="auto">Auto (Match Source)</option>
                      <option value="rec709">Rec.709 (SDR)</option>
                      <option value="hdr10_pq">HDR10 (PQ)</option>
                      <option value="hlg">HLG (Rec.2020)</option>
                    </select>
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="adv-audio-mode"
                    className="mb-1 block text-[12px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    Audio Track
                  </label>
                  <select
                    id="adv-audio-mode"
                    value={audioMode}
                    onChange={(e) => onChangeAudioMode(e.target.value as AudioMode)}
                    className="h-9 w-full rounded-[6px] border px-2.5 text-[12px]"
                    style={{
                      backgroundColor: "var(--bg-canvas)",
                      borderColor: "var(--border-subtle)",
                      color: "var(--text-primary)",
                    }}
                  >
                    <option value="copy">Copy Original (Lossless)</option>
                    <option value="encode_aac">Re-encode AAC (192 kbps)</option>
                    <option value="mute">No Audio (Video Only)</option>
                  </select>
                </div>

                <div className="flex items-center justify-between gap-3 pt-1">
                  <div>
                    <label htmlFor="adv-alpha" className="block text-[13px] font-medium">
                      Keep Alpha Channel
                    </label>
                    <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                      Available with ProRes or PNG Image Sequence.
                    </p>
                  </div>
                  <Switch
                    id="adv-alpha"
                    checked={keepAlpha && canKeepAlpha}
                    disabled={!canKeepAlpha}
                    onCheckedChange={onChangeKeepAlpha}
                  />
                </div>
              </div>
            )}
          </Tabs.Content>
        </div>

        {/* Sticky Output Path & Primary Action Footer */}
        <div
          className="flex flex-col gap-2.5 border-t px-4 py-3"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <div>
            <label
              htmlFor="output-path-input"
              className="mb-1 block text-[12px] font-medium"
              style={{ color: "var(--text-secondary)" }}
            >
              {outputImageSequence
                ? tx("Output Folder (Image Sequence)", "Folder Output (Urutan Gambar)")
                : tx("Output File", "File Output")}
            </label>
            <div className="flex gap-1.5">
              <input
                id="output-path-input"
                type="text"
                value={outputPath}
                onChange={(e) => onChangeOutputPath(e.target.value)}
                placeholder={
                  outputImageSequence
                    ? tx("Choose output directory for frames", "Pilih folder output untuk frame")
                    : tx("Choose output path (.mp4 / .mkv / .mov)", "Pilih lokasi output (.mp4 / .mkv / .mov)")
                }
                className="font-mono-tabular h-9 min-w-0 flex-1 rounded-[6px] border px-2.5 text-[12px]"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-primary)",
                }}
              />
              {isTauri && (
                <button
                  type="button"
                  onClick={onBrowseOutput}
                  aria-label="Browse output location"
                  className="flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px] border"
                  style={{
                    backgroundColor: "var(--bg-elevated)",
                    borderColor: "var(--border-strong)",
                    color: "var(--text-primary)",
                  }}
                >
                  <FolderSimple size={16} aria-hidden="true" />
                </button>
              )}
            </div>
          </div>

          {validationError && (
            <p
              role="alert"
              className="rounded-[6px] border px-2.5 py-1.5 text-[12px]"
              style={{
                backgroundColor: "var(--status-error-bg)",
                borderColor: "var(--status-error)",
                color: "var(--status-error)",
              }}
            >
              {validationError}
            </p>
          )}

          {isRendering ? (
            <button
              type="button"
              onClick={onStopRender}
              className="flex h-10 w-full items-center justify-center gap-2 rounded-[6px] border px-4 text-[13px] font-semibold transition-colors duration-150"
              style={{
                backgroundColor: "var(--status-error-bg)",
                borderColor: "var(--status-error)",
                color: "var(--status-error)",
              }}
            >
              <Square size={15} weight="fill" aria-hidden="true" />
              <span>{tx("Stop Render", "Hentikan Render")}</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onStartRender}
              className="btn-primary flex h-10 w-full items-center justify-center gap-2 rounded-[7px] px-4 text-[13px] font-semibold"
            >
              <Play size={16} weight="fill" aria-hidden="true" />
              <span>
                {queuedCount > 1
                  ? tx(`Start Queue (${queuedCount} Videos)`, `Mulai Antrean (${queuedCount} Video)`)
                  : tx("Start Render", "Mulai Render")}
              </span>
            </button>
          )}
        </div>
      </Tabs.Root>
    </aside>
  );
}
