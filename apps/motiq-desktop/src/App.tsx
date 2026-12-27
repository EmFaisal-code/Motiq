import { useCallback, useEffect, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { AppShell } from "@/components/AppShell";
import { ClipCutterView } from "@/components/ClipCutterView";
import { ConfigView } from "@/components/ConfigView";
import { DetectFrameView } from "@/components/DetectFrameView";
import { ViewErrorBoundary } from "@/components/ErrorBoundary";
import { InspectorPanel } from "@/components/InspectorPanel";
import { ModelsHardwareView } from "@/components/ModelsHardwareView";
import { SceneSplitView } from "@/components/SceneSplitView";
import { ToolboxView } from "@/components/ToolboxView";
import { VideoQueueStage } from "@/components/VideoQueueStage";
import {
  cancelRender,
  checkAppUpdate,
  deleteJobCheckpoint,
  getAppVersion,
  getModels,
  getUniqueOutputPath,
  inspectMedia,
  isTauriRuntime,
  openExternalUrl,
  pickDirectory,
  pickOutputFile,
  pickVideoFiles,
  probeHardware,
  revealInExplorer,
  startRender,
  subscribeRenderEvents,
} from "@/lib/backend";
import type {
  ActivityLogEntry,
  AudioMode,
  CodecChoice,
  ColorProfileOverride,
  ContainerFormat,
  DedupMode,
  DetectClipHandoff,
  EncodeSpeedPreset,
  EncoderBackendChoice,
  HardwareProbeResponse,
  InspectorMode,
  ModelItem,
  OutputGeometryConfig,
  OutputNamingTemplate,
  PersistedConfig,
  PostRenderAction,
  QueueVideoItem,
  RateControlMode,
  RenderLogEntry,
  RenderSettingsSnapshot,
  RoiMask,
  SceneDetectConfig,
  ThemeMode,
  UpdateCheckResult,
  WorkspaceTab,
} from "@/types/motiq";

function resolveItemSettings(
  shared: RenderSettingsSnapshot,
  item: QueueVideoItem | null | undefined
): RenderSettingsSnapshot {
  if (!item?.overrides) return shared;
  return { ...shared, ...item.overrides };
}

function resolveEncoderAndDepth(
  backend: EncoderBackendChoice,
  codec: CodecChoice,
  hardware: HardwareProbeResponse | null,
  sourceIsHdr: boolean
): { encoder: string; force10bit: boolean } {
  if (codec === "prores") {
    return { encoder: "prores_ks", force10bit: true };
  }
  if (backend === "auto" && codec === "auto") {
    return { encoder: "auto", force10bit: false };
  }

  const effectiveBackend: Exclude<EncoderBackendChoice, "auto"> = (() => {
    if (backend !== "auto") return backend;
    const fast = hardware?.ffmpeg?.recommended.fast_h264_encode ?? "";
    if (fast.includes("nvenc")) return "nvenc";
    if (fast.includes("amf")) return "amf";
    if (fast.includes("qsv")) return "qsv";
    return "cpu";
  })();

  const effectiveCodec = codec === "auto" ? (sourceIsHdr ? "hevc_10" : "h264_8") : codec;
  const force10bit = effectiveCodec === "hevc_10" || effectiveCodec === "av1_10";

  if (effectiveCodec === "h264_8") {
    const map = { amf: "h264_amf", nvenc: "h264_nvenc", qsv: "h264_qsv", cpu: "libx264" };
    return { encoder: map[effectiveBackend], force10bit: false };
  }
  if (effectiveCodec === "hevc_8" || effectiveCodec === "hevc_10") {
    const map = { amf: "hevc_amf", nvenc: "hevc_nvenc", qsv: "hevc_qsv", cpu: "libx265" };
    return { encoder: map[effectiveBackend], force10bit };
  }
  const av1Map = { amf: "av1_amf", nvenc: "av1_nvenc", qsv: "av1_qsv", cpu: "libsvtav1" };
  return { encoder: av1Map[effectiveBackend], force10bit };
}

const CONFIG_STORAGE_KEY = "motiq-config-v1";

function loadSavedConfig(): Partial<PersistedConfig> | null {
  try {
    const raw = window.localStorage.getItem(CONFIG_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? (parsed as Partial<PersistedConfig>) : null;
  } catch {
    return null;
  }
}

function nowTimeLabel(): string {
  const d = new Date();
  return d.toTimeString().slice(0, 8);
}

function codecShortLabel(codec: CodecChoice): string {
  if (codec === "h264_8") return "h264";
  if (codec === "hevc_8" || codec === "hevc_10") return "hevc";
  if (codec === "av1_8" || codec === "av1_10") return "av1";
  if (codec === "prores") return "prores";
  return "auto";
}

function sourceNominalFps(item: QueueVideoItem | null | undefined): number | null {
  const media = item?.inspect?.media;
  if (!media) return null;
  if (media.r_frame_rate.den === 1001) return media.r_frame_rate.num / 1000;
  return media.r_frame_rate.num / media.r_frame_rate.den;
}

function buildSuggestedPath(
  sourcePath: string,
  targetFps: number,
  container: ContainerFormat,
  isImageSeq: boolean,
  opts?: {
    namingTemplate?: OutputNamingTemplate;
    defaultOutputDir?: string;
    sourceFpsNominal?: number | null;
    codecChoice?: CodecChoice;
  }
): string {
  const withoutExt = sourcePath.replace(/\.[^.\\/]+$/, "");
  const match = withoutExt.match(/^(.*?)([\\/])([^\\/]+)$/);
  const sourceDir = match ? match[1] : "";
  const sep = match ? match[2] : "/";
  const stem = match ? match[3] : withoutExt;

  const trimmedOutDir = (opts?.defaultOutputDir ?? "").trim().replace(/[\\/]+$/, "");
  const baseDir = trimmedOutDir || sourceDir;
  const outSep = trimmedOutDir.includes("\\") ? "\\" : sep;
  const prefix = baseDir ? `${baseDir}${outSep}` : "";

  const tpl = opts?.namingTemplate ?? "fps";
  let taggedStem = `${stem}_motiq_${targetFps}fps`;
  if (tpl === "mult_fps") {
    const src = opts?.sourceFpsNominal ?? null;
    if (src && src > 0) {
      const mult = Math.max(1, Math.round((targetFps / src) * 100) / 100);
      taggedStem = `${stem}_${mult}x_${targetFps}fps`;
    }
  } else if (tpl === "codec_fps") {
    taggedStem = `${stem}_${codecShortLabel(opts?.codecChoice ?? "auto")}_${targetFps}fps`;
  }

  if (isImageSeq) {
    return `${prefix}${taggedStem}_frames`;
  }
  return `${prefix}${taggedStem}.${container}`;
}

function dedupePathAgainstSet(
  candidate: string,
  takenLower: Set<string>,
  isImageSeq: boolean
): string {
  if (!takenLower.has(candidate.toLowerCase())) {
    return candidate;
  }

  let stem = candidate;
  let ext = "";
  if (!isImageSeq) {
    const match = candidate.match(/^(.*?)(\.[^.\\/]+)$/);
    if (match) {
      stem = match[1];
      ext = match[2];
    }
  }

  for (let idx = 2; idx <= 100000; idx += 1) {
    const next = `${stem}_${idx}${ext}`;
    if (!takenLower.has(next.toLowerCase())) {
      return next;
    }
  }

  return `${stem}_${Date.now()}${ext}`;
}

function extractFileName(fullPath: string): string {
  const parts = fullPath.split(/[\\/]/);
  return parts[parts.length - 1] || fullPath;
}

let nextItemSeq = 1;
function makeQueueId(): string {
  const id = `item-${Date.now()}-${nextItemSeq}`;
  nextItemSeq += 1;
  return id;
}

export function App() {
  const isTauri = isTauriRuntime();

  const [activeTab, setActiveTab] = useState<WorkspaceTab>("studio");
  const activeTabRef = useRef<WorkspaceTab>(activeTab);
  activeTabRef.current = activeTab;
  const [cutterDropRequest, setCutterDropRequest] = useState<{ path: string; seq: number } | null>(
    null
  );
  const [sceneDropRequest, setSceneDropRequest] = useState<{ path: string; seq: number } | null>(
    null
  );
  const [detectIncomingRequest, setDetectIncomingRequest] = useState<{
    clips: DetectClipHandoff[];
    seq: number;
  } | null>(null);
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = window.localStorage.getItem("motiq-theme");
    return saved === "light" ? "light" : "dark";
  });
  const [railCollapsed, setRailCollapsed] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [inspectorMode, setInspectorMode] = useState<InspectorMode>("basic");

  // Hardware & Models
  const [hardware, setHardware] = useState<HardwareProbeResponse | null>(null);
  const [hardwareLoading, setHardwareLoading] = useState(false);
  const [hardwareError, setHardwareError] = useState<string | null>(null);

  const [models, setModels] = useState<ModelItem[]>([]);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [modelsError, setModelsError] = useState<string | null>(null);

  const [initialCfg] = useState<Partial<PersistedConfig>>(() => loadSavedConfig() ?? {});
  const autoSaveDefault = initialCfg.autoSave !== false;
  const loadedCfg: Partial<PersistedConfig> = autoSaveDefault ? initialCfg : {};

  // Center Video Queue (Zero Thumbnails)
  const [queueItems, setQueueItems] = useState<QueueVideoItem[]>([]);
  const [selectedItemId, setSelectedItemId] = useState<string | null>(null);
  const [batchRunning, setBatchRunning] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  // Workflow & Config Preferences
  const [autoSave, setAutoSave] = useState<boolean>(autoSaveDefault);
  const [perVideoMode, setPerVideoMode] = useState<boolean>(false);
  const [resumeEnabled, setResumeEnabled] = useState<boolean>(
    loadedCfg.resumeEnabled !== false
  );
  const [chunkFrames, setChunkFrames] = useState<number>(
    typeof loadedCfg.chunkFrames === "number" && loadedCfg.chunkFrames >= 30
      ? loadedCfg.chunkFrames
      : 300
  );
  const [namingTemplate, setNamingTemplate] = useState<OutputNamingTemplate>(
    loadedCfg.namingTemplate === "mult_fps" || loadedCfg.namingTemplate === "codec_fps"
      ? loadedCfg.namingTemplate
      : "fps"
  );
  const [defaultOutputDir, setDefaultOutputDir] = useState<string>(
    typeof loadedCfg.defaultOutputDir === "string" ? loadedCfg.defaultOutputDir : ""
  );
  const [postRenderAction, setPostRenderAction] = useState<PostRenderAction>(
    loadedCfg.postRenderAction === "open_folder" ? "open_folder" : "none"
  );
  const [logs, setLogs] = useState<ActivityLogEntry[]>([]);
  const [renderLogs, setRenderLogs] = useState<RenderLogEntry[]>([]);
  const [logPanelOpen, setLogPanelOpen] = useState(false);
  const [logJobFilter, setLogJobFilter] = useState("all");

  // App Version & GitHub Releases Update Checker
  const [appVersion, setAppVersion] = useState<string>("1.3.2");
  const [autoCheckUpdates, setAutoCheckUpdates] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem("motiq.autoCheckUpdates") !== "false";
    } catch {
      return true;
    }
  });
  const [dismissedUpdateVersion, setDismissedUpdateVersion] = useState<string>(() => {
    try {
      return window.localStorage.getItem("motiq.dismissedUpdateVersion") ?? "";
    } catch {
      return "";
    }
  });
  const [updateInfo, setUpdateInfo] = useState<UpdateCheckResult | null>(null);
  const [updateChecking, setUpdateChecking] = useState(false);
  const [updateError, setUpdateError] = useState<string | null>(null);

  const launchingRef = useRef(false);
  const hasSavedRamRef = useRef(
    autoSaveDefault &&
      typeof loadedCfg.ramBudgetMb === "number" &&
      Number.isFinite(loadedCfg.ramBudgetMb) &&
      loadedCfg.ramBudgetMb >= 256
  );
  const lastEnqueueRef = useRef<{ key: string; ts: number }>({ key: "", ts: 0 });
  const queueItemsRef = useRef<QueueVideoItem[]>([]);
  queueItemsRef.current = queueItems;
  const namingTemplateRef = useRef(namingTemplate);
  namingTemplateRef.current = namingTemplate;
  const defaultOutputDirRef = useRef(defaultOutputDir);
  defaultOutputDirRef.current = defaultOutputDir;
  const postRenderActionRef = useRef(postRenderAction);
  postRenderActionRef.current = postRenderAction;

  // Render Parameters
  const [qualityBalance, setQualityBalance] = useState<number>(
    typeof loadedCfg.qualityBalance === "number" ? loadedCfg.qualityBalance : 1
  );
  const [modelId, setModelId] = useState(
    typeof loadedCfg.modelId === "string" && loadedCfg.modelId ? loadedCfg.modelId : "rife-v4.26"
  );
  const [srModelId, setSrModelId] = useState<string | null>(
    typeof loadedCfg.srModelId === "string" ? loadedCfg.srModelId : null
  );
  const [targetFps, setTargetFps] = useState(
    typeof loadedCfg.targetFps === "number" && loadedCfg.targetFps >= 1 ? loadedCfg.targetFps : 60
  );
  const [safeFps, setSafeFps] = useState(loadedCfg.safeFps !== false);
  const [slowMotionFactor, setSlowMotionFactor] = useState(
    typeof loadedCfg.slowMotionFactor === "number" && loadedCfg.slowMotionFactor > 0
      ? loadedCfg.slowMotionFactor
      : 1.0
  );
  const [flowScale, setFlowScale] = useState<number>(
    typeof loadedCfg.flowScale === "number" ? loadedCfg.flowScale : 0
  ); // 0 = Auto by resolution
  const [fp16, setFp16] = useState(loadedCfg.fp16 !== false);
  const [ttaEnsemble, setTtaEnsemble] = useState(loadedCfg.ttaEnsemble === true);
  const [provider, setProvider] = useState(
    typeof loadedCfg.provider === "string" && loadedCfg.provider ? loadedCfg.provider : "auto"
  );
  const [inferenceThreads, setInferenceThreads] = useState(
    typeof loadedCfg.inferenceThreads === "number" ? loadedCfg.inferenceThreads : 0
  );
  const [gpuCpuOverlap, setGpuCpuOverlap] = useState<boolean>(
    loadedCfg.gpuCpuOverlap !== false
  );
  const [containerFormat, setContainerFormat] = useState<ContainerFormat>(
    loadedCfg.containerFormat === "mkv" || loadedCfg.containerFormat === "mov"
      ? loadedCfg.containerFormat
      : "mp4"
  );
  const [outputImageSequence, setOutputImageSequence] = useState(
    loadedCfg.outputImageSequence === true
  );
  const targetFpsRef = useRef(targetFps);
  targetFpsRef.current = targetFps;
  const containerFormatRef = useRef(containerFormat);
  containerFormatRef.current = containerFormat;
  const outputImageSequenceRef = useRef(outputImageSequence);
  outputImageSequenceRef.current = outputImageSequence;
  const [imageFormat, setImageFormat] = useState<"png" | "jpg">(
    loadedCfg.imageFormat === "jpg" ? "jpg" : "png"
  );
  const [encoderBackend, setEncoderBackend] = useState<EncoderBackendChoice>(
    loadedCfg.encoderBackend === "amf" ||
      loadedCfg.encoderBackend === "nvenc" ||
      loadedCfg.encoderBackend === "qsv" ||
      loadedCfg.encoderBackend === "cpu"
      ? loadedCfg.encoderBackend
      : "auto"
  );
  const [codecChoice, setCodecChoice] = useState<CodecChoice>(
    loadedCfg.codecChoice ?? "auto"
  );
  const codecChoiceRef = useRef(codecChoice);
  codecChoiceRef.current = codecChoice;
  const [rateControl, setRateControl] = useState<RateControlMode>(
    loadedCfg.rateControl === "bitrate" ? "bitrate" : "crf"
  );
  const [crf, setCrf] = useState(
    typeof loadedCfg.crf === "number" ? loadedCfg.crf : 16
  );
  const [targetBitrateMbps, setTargetBitrateMbps] = useState(
    typeof loadedCfg.targetBitrateMbps === "number" ? loadedCfg.targetBitrateMbps : 40
  );
  const [encodePreset, setEncodePreset] = useState<EncodeSpeedPreset>(
    loadedCfg.encodePreset === "fast" || loadedCfg.encodePreset === "slow"
      ? loadedCfg.encodePreset
      : "balanced"
  );
  const [colorOverride, setColorOverride] = useState<ColorProfileOverride>(
    loadedCfg.colorOverride ?? "auto"
  );
  const [audioMode, setAudioMode] = useState<AudioMode>(
    loadedCfg.audioMode === "encode_aac" || loadedCfg.audioMode === "mute"
      ? loadedCfg.audioMode
      : "copy"
  );
  const [keepSubtitles, setKeepSubtitles] = useState(loadedCfg.keepSubtitles !== false);
  const [keepAlpha, setKeepAlpha] = useState(loadedCfg.keepAlpha === true);
  const [geometry, setGeometry] = useState<OutputGeometryConfig>(
    loadedCfg.geometry && typeof loadedCfg.geometry === "object"
      ? loadedCfg.geometry
      : {
          width: 0,
          height: 0,
          crop_x: 0,
          crop_y: 0,
          pad_to_fit: false,
        }
  );
  const [ramBudgetMb, setRamBudgetMb] = useState(
    hasSavedRamRef.current && typeof loadedCfg.ramBudgetMb === "number"
      ? loadedCfg.ramBudgetMb
      : 1024
  );
  const [dedup, setDedup] = useState<DedupMode>(
    loadedCfg.dedup ?? {
      static_skip: { threshold: 0.15 },
    }
  );
  const [sceneDetect, setSceneDetect] = useState<SceneDetectConfig>(
    loadedCfg.sceneDetect && typeof loadedCfg.sceneDetect === "object"
      ? loadedCfg.sceneDetect
      : {
          mode: "adaptive",
          adaptive_threshold: 12.0,
          fixed_threshold: 65.0,
          action: "hold",
        }
  );
  const [roiMask, setRoiMask] = useState<RoiMask>(
    loadedCfg.roiMask && typeof loadedCfg.roiMask === "object"
      ? loadedCfg.roiMask
      : {
          enabled: false,
          regions: [],
          feather_px: 4,
        }
  );

  const appendLog = useCallback((level: ActivityLogEntry["level"], message: string) => {
    setLogs((prev) => [
      { id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`, time: nowTimeLabel(), level, message },
      ...prev.slice(0, 99),
    ]);
  }, []);

  const handleChangeAutoCheckUpdates = useCallback((enabled: boolean) => {
    setAutoCheckUpdates(enabled);
    try {
      window.localStorage.setItem("motiq.autoCheckUpdates", enabled ? "true" : "false");
    } catch {
      // ignore storage quota errors
    }
  }, []);

  const handleDismissUpdateBanner = useCallback(() => {
    if (!updateInfo?.latestVersion) return;
    setDismissedUpdateVersion(updateInfo.latestVersion);
    try {
      window.localStorage.setItem("motiq.dismissedUpdateVersion", updateInfo.latestVersion);
    } catch {
      // ignore storage quota errors
    }
  }, [updateInfo]);

  const runUpdateCheck = useCallback(
    async (silent: boolean) => {
      setUpdateChecking(true);
      if (!silent) setUpdateError(null);
      try {
        const res = await checkAppUpdate();
        setUpdateInfo(res);
        setUpdateError(null);
        if (res.updateAvailable) {
          appendLog(
            "info",
            `Update available: Motiq v${res.latestVersion} (installed v${res.currentVersion}).`
          );
        } else if (!silent) {
          appendLog("info", `Motiq v${res.currentVersion} is up to date.`);
        }
      } catch (err) {
        if (!silent) {
          const msg = err instanceof Error ? err.message : String(err);
          setUpdateError(msg);
          appendLog("warn", msg);
        }
      } finally {
        setUpdateChecking(false);
      }
    },
    [appendLog]
  );

  const handleOpenExternalUrl = useCallback(
    (url: string) => {
      void openExternalUrl(url).catch((err) => {
        appendLog("error", err instanceof Error ? err.message : String(err));
      });
    },
    [appendLog]
  );

  useEffect(() => {
    let active = true;
    void getAppVersion()
      .then((ver) => {
        if (active && ver) setAppVersion(ver);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!isTauri || !autoCheckUpdates) return;
    const timer = window.setTimeout(() => {
      void runUpdateCheck(true);
    }, 2000);
    return () => window.clearTimeout(timer);
  }, [isTauri, autoCheckUpdates, runUpdateCheck]);

  const appendRenderLog = useCallback(
    (payload: {
      jobId: string;
      logPath: string;
      time: string;
      elapsedMs: number;
      level: "info" | "warn" | "error";
      stage: string;
      message: string;
    }) => {
      const matched = queueItemsRef.current.find((i) => i.id === payload.jobId);
      const jobLabel = matched?.fileName ?? payload.jobId;
      const entry: RenderLogEntry = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        jobId: payload.jobId,
        jobLabel,
        logPath: payload.logPath,
        time: payload.time,
        elapsedMs: payload.elapsedMs,
        level: payload.level,
        stage: payload.stage,
        message: payload.message,
      };
      setRenderLogs((prev) => (prev.length >= 1500 ? [...prev.slice(-1499), entry] : [...prev, entry]));
      if (payload.level === "error") {
        setLogPanelOpen(true);
      }
    },
    []
  );

  const buildPersistedConfig = useCallback(
    (): PersistedConfig => ({
      autoSave,
      namingTemplate,
      defaultOutputDir,
      postRenderAction,
      resumeEnabled,
      chunkFrames,
      qualityBalance,
      modelId,
      srModelId,
      targetFps,
      safeFps,
      slowMotionFactor,
      flowScale,
      fp16,
      ttaEnsemble,
      provider,
      inferenceThreads,
      gpuCpuOverlap,
      containerFormat,
      outputImageSequence,
      imageFormat,
      encoderBackend,
      codecChoice,
      rateControl,
      crf,
      targetBitrateMbps,
      encodePreset,
      colorOverride,
      audioMode,
      keepSubtitles,
      keepAlpha,
      geometry,
      ramBudgetMb,
      dedup,
      sceneDetect,
      roiMask,
    }),
    [
      autoSave,
      namingTemplate,
      defaultOutputDir,
      postRenderAction,
      resumeEnabled,
      chunkFrames,
      qualityBalance,
      modelId,
      srModelId,
      targetFps,
      safeFps,
      slowMotionFactor,
      flowScale,
      fp16,
      ttaEnsemble,
      provider,
      inferenceThreads,
      gpuCpuOverlap,
      containerFormat,
      outputImageSequence,
      imageFormat,
      encoderBackend,
      codecChoice,
      rateControl,
      crf,
      targetBitrateMbps,
      encodePreset,
      colorOverride,
      audioMode,
      keepSubtitles,
      keepAlpha,
      geometry,
      ramBudgetMb,
      dedup,
      sceneDetect,
      roiMask,
    ]
  );

  const sharedSettings: RenderSettingsSnapshot = {
    qualityBalance,
    modelId,
    srModelId,
    targetFps,
    safeFps,
    slowMotionFactor,
    flowScale,
    fp16,
    ttaEnsemble,
    provider,
    inferenceThreads,
    gpuCpuOverlap,
    containerFormat,
    outputImageSequence,
    imageFormat,
    encoderBackend,
    codecChoice,
    rateControl,
    crf,
    targetBitrateMbps,
    encodePreset,
    colorOverride,
    audioMode,
    keepSubtitles,
    keepAlpha,
    geometry,
    ramBudgetMb,
    dedup,
    sceneDetect,
    roiMask,
  };
  const sharedSettingsRef = useRef<RenderSettingsSnapshot>(sharedSettings);
  sharedSettingsRef.current = sharedSettings;

  useEffect(() => {
    try {
      if (autoSave) {
        window.localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(buildPersistedConfig()));
      } else {
        window.localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify({ autoSave: false }));
      }
    } catch {
      // Ignore quota / private browsing storage failures.
    }
  }, [autoSave, buildPersistedConfig]);

  const isRendering = batchRunning || queueItems.some((i) => i.status === "running");
  const queuedCount = queueItems.filter((i) => i.status === "queued").length;
  const selectedItem =
    queueItems.find((i) => i.id === selectedItemId) ?? queueItems[0] ?? null;
  const effectivePerVideo = perVideoMode && selectedItem !== null;
  const activeSettings = effectivePerVideo
    ? resolveItemSettings(sharedSettings, selectedItem)
    : sharedSettings;
  const selectedHasOverrides = Boolean(
    selectedItem?.overrides && Object.keys(selectedItem.overrides).length > 0
  );
  const selectedTargetFps = resolveItemSettings(sharedSettings, selectedItem).targetFps;
  const selectedSafeFps = resolveItemSettings(sharedSettings, selectedItem).safeFps;
  const overridesSignature = queueItems
    .map((i) => {
      const o = i.overrides;
      if (!o) return "";
      return `${i.id}:${o.targetFps ?? ""}:${o.containerFormat ?? ""}:${o.outputImageSequence ?? ""}:${o.codecChoice ?? ""}`;
    })
    .join("|");

  const applySharedPatch = useCallback((patch: Partial<RenderSettingsSnapshot>) => {
    if ("qualityBalance" in patch && patch.qualityBalance !== undefined)
      setQualityBalance(patch.qualityBalance);
    if ("modelId" in patch && patch.modelId !== undefined) setModelId(patch.modelId);
    if ("srModelId" in patch) setSrModelId(patch.srModelId ?? null);
    if ("targetFps" in patch && patch.targetFps !== undefined) setTargetFps(patch.targetFps);
    if ("safeFps" in patch && patch.safeFps !== undefined) setSafeFps(patch.safeFps);
    if ("slowMotionFactor" in patch && patch.slowMotionFactor !== undefined)
      setSlowMotionFactor(patch.slowMotionFactor);
    if ("flowScale" in patch && patch.flowScale !== undefined) setFlowScale(patch.flowScale);
    if ("fp16" in patch && patch.fp16 !== undefined) setFp16(patch.fp16);
    if ("ttaEnsemble" in patch && patch.ttaEnsemble !== undefined)
      setTtaEnsemble(patch.ttaEnsemble);
    if ("provider" in patch && patch.provider !== undefined) setProvider(patch.provider);
    if ("inferenceThreads" in patch && patch.inferenceThreads !== undefined)
      setInferenceThreads(patch.inferenceThreads);
    if ("gpuCpuOverlap" in patch && patch.gpuCpuOverlap !== undefined)
      setGpuCpuOverlap(patch.gpuCpuOverlap);
    if ("containerFormat" in patch && patch.containerFormat !== undefined)
      setContainerFormat(patch.containerFormat);
    if ("outputImageSequence" in patch && patch.outputImageSequence !== undefined)
      setOutputImageSequence(patch.outputImageSequence);
    if ("imageFormat" in patch && patch.imageFormat !== undefined)
      setImageFormat(patch.imageFormat);
    if ("encoderBackend" in patch && patch.encoderBackend !== undefined)
      setEncoderBackend(patch.encoderBackend);
    if ("codecChoice" in patch && patch.codecChoice !== undefined)
      setCodecChoice(patch.codecChoice);
    if ("rateControl" in patch && patch.rateControl !== undefined)
      setRateControl(patch.rateControl);
    if ("crf" in patch && patch.crf !== undefined) setCrf(patch.crf);
    if ("targetBitrateMbps" in patch && patch.targetBitrateMbps !== undefined)
      setTargetBitrateMbps(patch.targetBitrateMbps);
    if ("encodePreset" in patch && patch.encodePreset !== undefined)
      setEncodePreset(patch.encodePreset);
    if ("colorOverride" in patch && patch.colorOverride !== undefined)
      setColorOverride(patch.colorOverride);
    if ("audioMode" in patch && patch.audioMode !== undefined) setAudioMode(patch.audioMode);
    if ("keepSubtitles" in patch && patch.keepSubtitles !== undefined)
      setKeepSubtitles(patch.keepSubtitles);
    if ("keepAlpha" in patch && patch.keepAlpha !== undefined) setKeepAlpha(patch.keepAlpha);
    if ("geometry" in patch && patch.geometry !== undefined) setGeometry(patch.geometry);
    if ("ramBudgetMb" in patch && patch.ramBudgetMb !== undefined) {
      hasSavedRamRef.current = true;
      setRamBudgetMb(patch.ramBudgetMb);
    }
    if ("dedup" in patch && patch.dedup !== undefined) setDedup(patch.dedup);
    if ("sceneDetect" in patch && patch.sceneDetect !== undefined)
      setSceneDetect(patch.sceneDetect);
    if ("roiMask" in patch && patch.roiMask !== undefined) setRoiMask(patch.roiMask);
  }, []);

  const patchActiveSettings = useCallback(
    (patch: Partial<RenderSettingsSnapshot>) => {
      if (effectivePerVideo && selectedItem) {
        setQueueItems((prev) =>
          prev.map((item) =>
            item.id === selectedItem.id
              ? { ...item, overrides: { ...(item.overrides ?? {}), ...patch } }
              : item
          )
        );
      } else {
        applySharedPatch(patch);
      }
    },
    [effectivePerVideo, selectedItem, applySharedPatch]
  );

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    window.localStorage.setItem("motiq-theme", theme);
  }, [theme]);

  const loadHardware = useCallback(async () => {
    setHardwareLoading(true);
    setHardwareError(null);
    try {
      const report = await probeHardware();
      setHardware(report);
      if (!hasSavedRamRef.current) {
        setRamBudgetMb(report.recommendedRamPoolMb);
      }
    } catch (err) {
      setHardwareError(err instanceof Error ? err.message : String(err));
    } finally {
      setHardwareLoading(false);
    }
  }, []);

  const loadModels = useCallback(async () => {
    setModelsLoading(true);
    setModelsError(null);
    try {
      const list = await getModels();
      setModels(list);
      const firstInstalledVfi = list.find((m) => m.kind === "vfi" && m.installed);
      if (firstInstalledVfi) {
        setModelId((cur) =>
          list.some((m) => m.id === cur && m.installed) ? cur : firstInstalledVfi.id
        );
      }
    } catch (err) {
      setModelsError(err instanceof Error ? err.message : String(err));
    } finally {
      setModelsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHardware();
    loadModels();
  }, [loadHardware, loadModels]);

  // Add native filesystem paths into the center queue and probe lightweight metadata via ffprobe
  const enqueueNativePaths = useCallback(
    async (paths: string[]) => {
      const uniquePaths = Array.from(
        new Set(paths.map((p) => p.trim()).filter(Boolean))
      );
      if (uniquePaths.length === 0) return;

      // Guard against duplicate OS / WebView drop deliveries firing within 500ms.
      const batchKey = uniquePaths.map((p) => p.toLowerCase()).sort().join("\0");
      const now = Date.now();
      if (lastEnqueueRef.current.key === batchKey && now - lastEnqueueRef.current.ts < 500) {
        return;
      }
      lastEnqueueRef.current = { key: batchKey, ts: now };

      setValidationError(null);

      const taken = new Set(queueItemsRef.current.map((i) => i.outputPath.toLowerCase()));
      const created: QueueVideoItem[] = uniquePaths.map((fullPath) => {
        const rawOut = buildSuggestedPath(
          fullPath,
          targetFpsRef.current,
          containerFormatRef.current,
          outputImageSequenceRef.current,
          {
            namingTemplate: namingTemplateRef.current,
            defaultOutputDir: defaultOutputDirRef.current,
            codecChoice: codecChoiceRef.current,
          }
        );
        const uniqueOut = dedupePathAgainstSet(rawOut, taken, outputImageSequenceRef.current);
        taken.add(uniqueOut.toLowerCase());
        return {
          id: makeQueueId(),
          inputPath: fullPath,
          fileName: extractFileName(fullPath),
          fileSizeBytes: null,
          outputPath: uniqueOut,
          outputPathManual: false,
          inspect: null,
          inspectLoading: isTauri,
          inspectError: null,
          status: "queued",
          telemetry: null,
          summary: null,
          errorMessage: null,
        };
      });

      setQueueItems((prev) => [...prev, ...created]);
      setSelectedItemId((cur) => cur ?? created[0].id);

      if (!isTauri) return;

      for (const entry of created) {
        try {
          const info = await inspectMedia(
            entry.inputPath,
            targetFpsRef.current,
            safeFps
          );
          const srcNom =
            info.media.r_frame_rate.den === 1001
              ? info.media.r_frame_rate.num / 1000
              : info.media.r_frame_rate.num / info.media.r_frame_rate.den;
          const freshBase = buildSuggestedPath(
            entry.inputPath,
            targetFpsRef.current,
            containerFormatRef.current,
            outputImageSequenceRef.current,
            {
              namingTemplate: namingTemplateRef.current,
              defaultOutputDir: defaultOutputDirRef.current,
              sourceFpsNominal: srcNom,
              codecChoice: codecChoiceRef.current,
            }
          );
          const diskUnique = await getUniqueOutputPath(
            freshBase,
            outputImageSequenceRef.current
          );
          setQueueItems((prev) => {
            const otherTaken = new Set(
              prev.filter((i) => i.id !== entry.id).map((i) => i.outputPath.toLowerCase())
            );
            const finalOut = dedupePathAgainstSet(
              diskUnique,
              otherTaken,
              outputImageSequenceRef.current
            );
            return prev.map((item) =>
              item.id === entry.id
                ? {
                    ...item,
                    inspect: info,
                    outputPath: item.outputPathManual ? item.outputPath : finalOut,
                    inspectLoading: false,
                    inspectError: null,
                  }
                : item
            );
          });
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          setQueueItems((prev) =>
            prev.map((item) =>
              item.id === entry.id
                ? {
                    ...item,
                    inspectLoading: false,
                    inspectError: msg,
                  }
                : item
            )
          );
        }
      }
    },
    [isTauri, safeFps]
  );

  const enqueueNativePathsRef = useRef(enqueueNativePaths);
  enqueueNativePathsRef.current = enqueueNativePaths;

  // Native Tauri drag-and-drop listener registered once with StrictMode-safe async cleanup.
  useEffect(() => {
    if (!isTauri) return;
    let disposed = false;
    let unlistenDrop: (() => void) | undefined;

    listen<{ paths?: string[] }>("tauri://drag-drop", (event) => {
      const paths = (event.payload?.paths ?? []).filter((p) =>
        /\.(mkv|mp4|mov|webm|avi|ts|m2ts)$/i.test(p)
      );
      if (paths.length === 0) return;

      if (activeTabRef.current === "cutter") {
        setCutterDropRequest((prev) => ({ path: paths[0], seq: (prev?.seq ?? 0) + 1 }));
        if (paths.length > 1) {
          appendLog(
            "info",
            `Clip Cutter opened ${extractFileName(paths[0])} (first of ${paths.length} dropped videos).`
          );
        }
        return;
      }

      if (activeTabRef.current === "scenes") {
        setSceneDropRequest((prev) => ({ path: paths[0], seq: (prev?.seq ?? 0) + 1 }));
        return;
      }

      if (activeTabRef.current === "detect") {
        const incoming: DetectClipHandoff[] = paths.map((p, i) => ({
          id: `drop-${Date.now()}-${i}`,
          label: extractFileName(p),
          sourcePath: p,
          startSec: null,
          endSec: null,
        }));
        setDetectIncomingRequest((prev) => ({
          clips: incoming,
          seq: (prev?.seq ?? 0) + 1,
        }));
        return;
      }

      setActiveTab("studio");
      void enqueueNativePathsRef.current(paths);
    })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlistenDrop = fn;
        }
      })
      .catch(() => {});

    return () => {
      disposed = true;
      unlistenDrop?.();
    };
  }, [isTauri]);

  // Keep queued non-manual output paths unique against existing queue items and files on disk
  useEffect(() => {
    const shared = sharedSettingsRef.current;
    setQueueItems((prev) => {
      const taken = new Set<string>();
      for (const item of prev) {
        if (item.status !== "queued" || item.outputPathManual) {
          taken.add(item.outputPath.toLowerCase());
        }
      }
      return prev.map((item) => {
        if (item.status !== "queued" || item.outputPathManual) return item;
        const cfg = resolveItemSettings(shared, item);
        const base = buildSuggestedPath(
          item.inputPath,
          cfg.targetFps,
          cfg.containerFormat,
          cfg.outputImageSequence,
          {
            namingTemplate,
            defaultOutputDir,
            sourceFpsNominal: sourceNominalFps(item),
            codecChoice: cfg.codecChoice,
          }
        );
        const unique = dedupePathAgainstSet(base, taken, cfg.outputImageSequence);
        taken.add(unique.toLowerCase());
        return unique === item.outputPath ? item : { ...item, outputPath: unique };
      });
    });

    if (!isTauri) return;
    let cancelled = false;
    const queuedAuto = queueItemsRef.current.filter(
      (i) => i.status === "queued" && !i.outputPathManual
    );
    if (queuedAuto.length === 0) return;

    void (async () => {
      const resolved = new Map<string, string>();
      const used = new Set(
        queueItemsRef.current
          .filter((i) => i.status !== "queued" || i.outputPathManual)
          .map((i) => i.outputPath.toLowerCase())
      );

      for (const item of queuedAuto) {
        const cfg = resolveItemSettings(shared, item);
        const base = buildSuggestedPath(
          item.inputPath,
          cfg.targetFps,
          cfg.containerFormat,
          cfg.outputImageSequence,
          {
            namingTemplate,
            defaultOutputDir,
            sourceFpsNominal: sourceNominalFps(item),
            codecChoice: cfg.codecChoice,
          }
        );
        const preDeduped = dedupePathAgainstSet(base, used, cfg.outputImageSequence);
        const diskUnique = await getUniqueOutputPath(preDeduped, cfg.outputImageSequence);
        const finalOut = dedupePathAgainstSet(diskUnique, used, cfg.outputImageSequence);
        used.add(finalOut.toLowerCase());
        resolved.set(item.id, finalOut);
      }

      if (cancelled) return;
      setQueueItems((prev) =>
        prev.map((item) => {
          if (item.status !== "queued" || item.outputPathManual) return item;
          const next = resolved.get(item.id);
          return next && next !== item.outputPath ? { ...item, outputPath: next } : item;
        })
      );
    })();

    return () => {
      cancelled = true;
    };
  }, [
    isTauri,
    targetFps,
    containerFormat,
    outputImageSequence,
    namingTemplate,
    defaultOutputDir,
    codecChoice,
    overridesSignature,
  ]);

  useEffect(() => {
    if (!isTauri || !selectedItem) return;
    inspectMedia(selectedItem.inputPath, selectedTargetFps, selectedSafeFps)
      .then((info) => {
        setQueueItems((prev) =>
          prev.map((item) => (item.id === selectedItem.id ? { ...item, inspect: info } : item))
        );
      })
      .catch(() => {});
  }, [isTauri, selectedItem?.id, selectedItem?.inputPath, selectedTargetFps, selectedSafeFps]);

  // Subscribe to backend render telemetry, completion, cancellation, and error events
  useEffect(() => {
    let disposed = false;
    let cleanup: (() => void) | undefined;
    subscribeRenderEvents({
      onTelemetry: (jobId, snapshot) => {
        setQueueItems((prev) =>
          prev.map((item) => (item.id === jobId ? { ...item, telemetry: snapshot } : item))
        );
      },
      onFinished: (jobId, summary) => {
        launchingRef.current = false;
        setQueueItems((prev) =>
          prev.map((item) =>
            item.id === jobId
              ? {
                  ...item,
                  outputPath: summary.output_path,
                  status: "completed",
                  summary,
                  errorMessage: null,
                }
              : item
          )
        );
        appendLog(
          "success",
          `Rendered ${extractFileName(summary.output_path)} (${summary.avg_output_fps.toFixed(2)} fps avg)`
        );
        if (postRenderActionRef.current === "open_folder") {
          void revealInExplorer(summary.output_path).catch(() => {});
        }
      },
      onCancelled: (jobId) => {
        launchingRef.current = false;
        setBatchRunning(false);
        setQueueItems((prev) =>
          prev.map((item) =>
            item.id === jobId ? { ...item, status: "cancelled", errorMessage: null } : item
          )
        );
        appendLog("warn", `Render cancelled (${jobId}).`);
      },
      onError: (jobId, message) => {
        launchingRef.current = false;
        setQueueItems((prev) =>
          prev.map((item) =>
            item.id === jobId ? { ...item, status: "failed", errorMessage: message } : item
          )
        );
        appendLog("error", `Render failed: ${message}`);
        setLogPanelOpen(true);
      },
      onLog: (payload) => {
        appendRenderLog(payload);
      },
      onCheckpoint: (payload) => {
        setQueueItems((prev) =>
          prev.map((item) =>
            item.id === payload.jobId
              ? {
                  ...item,
                  checkpoint: payload.cleared
                    ? null
                    : {
                        jobKey: payload.jobKey,
                        completedChunks: payload.completedChunks,
                        totalChunksEst: payload.totalChunksEst,
                        cachedBytes: payload.cachedBytes,
                      },
                }
              : item
          )
        );
      },
    }).then((unlisten) => {
      if (disposed) {
        unlisten();
      } else {
        cleanup = unlisten;
      }
    });

    return () => {
      disposed = true;
      cleanup?.();
    };
  }, [appendLog, appendRenderLog]);

  // Sequential batch queue dispatcher: launches the next "queued" item whenever batchRunning is active
  useEffect(() => {
    if (!batchRunning || launchingRef.current) return;
    if (queueItems.some((i) => i.status === "running")) return;

    const nextQueued = queueItems.find((i) => i.status === "queued");
    if (!nextQueued) {
      setBatchRunning(false);
      return;
    }

    launchingRef.current = true;
    const cfg = resolveItemSettings(sharedSettingsRef.current, nextQueued);
    const nextColor = nextQueued.inspect?.media.color;
    const nextIsHdr =
      cfg.colorOverride === "hdr10_pq" ||
      cfg.colorOverride === "hlg" ||
      (cfg.colorOverride === "auto" &&
        (nextColor?.color_transfer === "smpte2084" ||
          nextColor?.color_transfer === "arib-std-b67"));
    const { encoder, force10bit } = resolveEncoderAndDepth(
      cfg.encoderBackend,
      cfg.codecChoice,
      hardware,
      nextIsHdr
    );

    void (async () => {
      let resolvedOut = nextQueued.outputPath;
      if (!nextQueued.outputPathManual) {
        const freshBase = buildSuggestedPath(
          nextQueued.inputPath,
          cfg.targetFps,
          cfg.containerFormat,
          cfg.outputImageSequence,
          {
            namingTemplate,
            defaultOutputDir,
            sourceFpsNominal: sourceNominalFps(nextQueued),
            codecChoice: cfg.codecChoice,
          }
        );
        const otherTaken = new Set(
          queueItemsRef.current
            .filter((i) => i.id !== nextQueued.id)
            .map((i) => i.outputPath.toLowerCase())
        );
        const preDeduped = dedupePathAgainstSet(freshBase, otherTaken, cfg.outputImageSequence);
        const diskUnique = isTauri
          ? await getUniqueOutputPath(preDeduped, cfg.outputImageSequence)
          : preDeduped;
        resolvedOut = dedupePathAgainstSet(diskUnique, otherTaken, cfg.outputImageSequence);
      }

      setSelectedItemId(nextQueued.id);
      setQueueItems((prev) =>
        prev.map((item) =>
          item.id === nextQueued.id
            ? {
                ...item,
                outputPath: resolvedOut,
                status: "running",
                telemetry: null,
                errorMessage: null,
              }
            : item
        )
      );

      await startRender({
        jobId: nextQueued.id,
        inputPath: nextQueued.inputPath,
        outputPath: resolvedOut,
        presetId: null,
        targetFps: cfg.targetFps,
        safeFps: cfg.safeFps,
        slowMotionFactor: cfg.slowMotionFactor,
        modelId: cfg.modelId,
        srModelId: cfg.srModelId,
        provider: cfg.provider,
        encoder,
        crf: cfg.crf,
        rateControl: cfg.rateControl,
        targetBitrateMbps: cfg.targetBitrateMbps,
        encodePreset: cfg.encodePreset,
        force10bit,
        keepAlpha: cfg.keepAlpha && (cfg.outputImageSequence || cfg.codecChoice === "prores"),
        colorOverride: cfg.colorOverride,
        audioMode: cfg.outputImageSequence ? "mute" : cfg.audioMode,
        keepSubtitles: !cfg.outputImageSequence && cfg.keepSubtitles,
        outputImageSequence: cfg.outputImageSequence,
        imageFormat: cfg.imageFormat,
        geometry: cfg.geometry,
        flowScale: cfg.flowScale,
        fp16: cfg.fp16,
        ttaEnsemble: cfg.ttaEnsemble,
        inferenceThreads: cfg.inferenceThreads,
        gpuCpuOverlap: cfg.gpuCpuOverlap,
        resumeEnabled,
        chunkFrames,
        ramBudgetMb: cfg.ramBudgetMb,
        dedup: cfg.dedup,
        sceneDetect: cfg.sceneDetect,
        roiMask: cfg.roiMask,
      });
    })().catch((err) => {
      launchingRef.current = false;
      const msg = err instanceof Error ? err.message : String(err);
      appendRenderLog({
        jobId: nextQueued.id,
        logPath: "",
        time: nowTimeLabel(),
        elapsedMs: 0,
        level: "error",
        stage: "launch",
        message: msg,
      });
      setQueueItems((prev) =>
        prev.map((item) =>
          item.id === nextQueued.id ? { ...item, status: "failed", errorMessage: msg } : item
        )
      );
      setBatchRunning(false);
    });
  }, [
    batchRunning,
    queueItems,
    isTauri,
    containerFormat,
    namingTemplate,
    defaultOutputDir,
    encoderBackend,
    codecChoice,
    hardware,
    targetFps,
    safeFps,
    slowMotionFactor,
    modelId,
    srModelId,
    provider,
    crf,
    rateControl,
    targetBitrateMbps,
    encodePreset,
    keepAlpha,
    outputImageSequence,
    colorOverride,
    audioMode,
    keepSubtitles,
    imageFormat,
    geometry,
    flowScale,
    fp16,
    ttaEnsemble,
    inferenceThreads,
    gpuCpuOverlap,
    resumeEnabled,
    chunkFrames,
    ramBudgetMb,
    dedup,
    sceneDetect,
    roiMask,
  ]);

  const handleAddNativeVideos = async () => {
    const picked = await pickVideoFiles();
    if (picked.length > 0) {
      await enqueueNativePaths(picked);
    }
  };

  const handleAddBrowserFiles = (files: File[]) => {
    if (files.length === 0) return;
    setValidationError(null);
    const taken = new Set(queueItemsRef.current.map((i) => i.outputPath.toLowerCase()));
    const created: QueueVideoItem[] = files.map((f) => {
      const base = buildSuggestedPath(f.name, targetFps, containerFormat, outputImageSequence, {
        namingTemplate,
        defaultOutputDir,
        codecChoice,
      });
      const unique = dedupePathAgainstSet(base, taken, outputImageSequence);
      taken.add(unique.toLowerCase());
      return {
        id: makeQueueId(),
        inputPath: f.name,
        fileName: f.name,
        fileSizeBytes: f.size,
        outputPath: unique,
        outputPathManual: false,
        inspect: null,
        inspectLoading: false,
        inspectError: null,
        status: "queued",
        telemetry: null,
        summary: null,
        errorMessage: null,
      };
    });
    setQueueItems((prev) => [...prev, ...created]);
    setSelectedItemId((cur) => cur ?? created[0].id);
  };

  const handleResetMotion = () => {
    const patch: Partial<RenderSettingsSnapshot> = {
      modelId: "rife-v4.26",
      provider: "auto",
      flowScale: 0,
      slowMotionFactor: 1.0,
      inferenceThreads: 0,
      gpuCpuOverlap: true,
      ramBudgetMb: hardware?.recommendedRamPoolMb ?? 1024,
      fp16: true,
      ttaEnsemble: false,
    };
    if (!effectivePerVideo) hasSavedRamRef.current = false;
    patchActiveSettings(patch);
    appendLog("info", "Reset Advanced > Motion settings to recommended defaults.");
  };

  const handleResetCuts = () => {
    patchActiveSettings({
      dedup: { static_skip: { threshold: 0.15 } },
      sceneDetect: {
        mode: "adaptive",
        adaptive_threshold: 12.0,
        fixed_threshold: 65.0,
        action: "hold",
      },
    });
    appendLog("info", "Reset Advanced > Cuts settings to recommended defaults.");
  };

  const handleResetSize = () => {
    patchActiveSettings({
      geometry: {
        width: 0,
        height: 0,
        crop_x: 0,
        crop_y: 0,
        pad_to_fit: false,
      },
      srModelId: null,
      roiMask: { enabled: false, regions: [], feather_px: 4 },
    });
    appendLog("info", "Reset Advanced > Size settings to recommended defaults.");
  };

  const handleResetEncode = () => {
    patchActiveSettings({
      encoderBackend: "auto",
      codecChoice: "auto",
      rateControl: "crf",
      crf: 16,
      targetBitrateMbps: 40,
      encodePreset: "balanced",
      colorOverride: "auto",
      audioMode: "copy",
      keepSubtitles: true,
      keepAlpha: false,
      imageFormat: "png",
    });
    appendLog("info", "Reset Advanced > Encode settings to recommended defaults.");
  };

  const handleResetAllSettings = () => {
    setNamingTemplate("fps");
    setDefaultOutputDir("");
    setPostRenderAction("none");
    setResumeEnabled(true);
    setChunkFrames(300);
    hasSavedRamRef.current = false;
    applySharedPatch({
      qualityBalance: 1,
      targetFps: 60,
      safeFps: true,
      containerFormat: "mp4",
      outputImageSequence: false,
      modelId: "rife-v4.26",
      provider: "auto",
      flowScale: 0,
      slowMotionFactor: 1.0,
      inferenceThreads: 0,
      gpuCpuOverlap: true,
      ramBudgetMb: hardware?.recommendedRamPoolMb ?? 1024,
      fp16: true,
      ttaEnsemble: false,
      dedup: { static_skip: { threshold: 0.15 } },
      sceneDetect: {
        mode: "adaptive",
        adaptive_threshold: 12.0,
        fixed_threshold: 65.0,
        action: "hold",
      },
      geometry: { width: 0, height: 0, crop_x: 0, crop_y: 0, pad_to_fit: false },
      srModelId: null,
      roiMask: { enabled: false, regions: [], feather_px: 4 },
      encoderBackend: "auto",
      codecChoice: "auto",
      rateControl: "crf",
      crf: 16,
      targetBitrateMbps: 40,
      encodePreset: "balanced",
      colorOverride: "auto",
      audioMode: "copy",
      keepSubtitles: true,
      keepAlpha: false,
      imageFormat: "png",
    });
    appendLog("info", "Reset all settings to recommended defaults.");
  };

  const handleExportConfig = (): string => {
    appendLog("info", "Exported configuration JSON.");
    return JSON.stringify(buildPersistedConfig(), null, 2);
  };

  const handleImportConfig = (jsonText: string): { ok: boolean; error?: string } => {
    try {
      const parsed = JSON.parse(jsonText);
      if (!parsed || typeof parsed !== "object") {
        return { ok: false, error: "JSON root must be an object." };
      }
      const c = parsed as Partial<PersistedConfig>;
      if (typeof c.autoSave === "boolean") setAutoSave(c.autoSave);
      if (c.namingTemplate === "fps" || c.namingTemplate === "mult_fps" || c.namingTemplate === "codec_fps") {
        setNamingTemplate(c.namingTemplate);
      }
      if (typeof c.defaultOutputDir === "string") setDefaultOutputDir(c.defaultOutputDir);
      if (c.postRenderAction === "none" || c.postRenderAction === "open_folder") {
        setPostRenderAction(c.postRenderAction);
      }
      if (typeof c.resumeEnabled === "boolean") setResumeEnabled(c.resumeEnabled);
      if (typeof c.chunkFrames === "number" && c.chunkFrames >= 30) {
        setChunkFrames(Math.round(c.chunkFrames));
      }
      if (typeof c.qualityBalance === "number") setQualityBalance(c.qualityBalance);
      if (typeof c.modelId === "string" && c.modelId) setModelId(c.modelId);
      if (c.srModelId === null || typeof c.srModelId === "string") setSrModelId(c.srModelId);
      if (typeof c.targetFps === "number" && c.targetFps >= 1) setTargetFps(c.targetFps);
      if (typeof c.safeFps === "boolean") setSafeFps(c.safeFps);
      if (typeof c.slowMotionFactor === "number" && c.slowMotionFactor > 0) {
        setSlowMotionFactor(c.slowMotionFactor);
      }
      if (typeof c.flowScale === "number") setFlowScale(c.flowScale);
      if (typeof c.fp16 === "boolean") setFp16(c.fp16);
      if (typeof c.ttaEnsemble === "boolean") setTtaEnsemble(c.ttaEnsemble);
      if (typeof c.provider === "string" && c.provider) setProvider(c.provider);
      if (typeof c.inferenceThreads === "number") setInferenceThreads(c.inferenceThreads);
      if (typeof c.gpuCpuOverlap === "boolean") setGpuCpuOverlap(c.gpuCpuOverlap);
      if (c.containerFormat === "mp4" || c.containerFormat === "mkv" || c.containerFormat === "mov") {
        setContainerFormat(c.containerFormat);
      }
      if (typeof c.outputImageSequence === "boolean") setOutputImageSequence(c.outputImageSequence);
      if (c.imageFormat === "png" || c.imageFormat === "jpg") setImageFormat(c.imageFormat);
      if (
        c.encoderBackend === "auto" ||
        c.encoderBackend === "amf" ||
        c.encoderBackend === "nvenc" ||
        c.encoderBackend === "qsv" ||
        c.encoderBackend === "cpu"
      ) {
        setEncoderBackend(c.encoderBackend);
      }
      if (c.codecChoice) setCodecChoice(c.codecChoice);
      if (c.rateControl === "crf" || c.rateControl === "bitrate") setRateControl(c.rateControl);
      if (typeof c.crf === "number") setCrf(c.crf);
      if (typeof c.targetBitrateMbps === "number") setTargetBitrateMbps(c.targetBitrateMbps);
      if (c.encodePreset === "fast" || c.encodePreset === "balanced" || c.encodePreset === "slow") {
        setEncodePreset(c.encodePreset);
      }
      if (c.colorOverride) setColorOverride(c.colorOverride);
      if (c.audioMode === "copy" || c.audioMode === "encode_aac" || c.audioMode === "mute") {
        setAudioMode(c.audioMode);
      }
      if (typeof c.keepSubtitles === "boolean") setKeepSubtitles(c.keepSubtitles);
      if (typeof c.keepAlpha === "boolean") setKeepAlpha(c.keepAlpha);
      if (c.geometry && typeof c.geometry === "object") setGeometry(c.geometry);
      if (typeof c.ramBudgetMb === "number" && c.ramBudgetMb >= 256) {
        setRamBudgetMb(c.ramBudgetMb);
        hasSavedRamRef.current = true;
      }
      if (c.dedup) setDedup(c.dedup);
      if (c.sceneDetect && typeof c.sceneDetect === "object") setSceneDetect(c.sceneDetect);
      if (c.roiMask && typeof c.roiMask === "object") setRoiMask(c.roiMask);
      appendLog("success", "Imported configuration JSON.");
      return { ok: true };
    } catch (err) {
      return { ok: false, error: err instanceof Error ? err.message : String(err) };
    }
  };

  const handleQualityBalance = (level: number) => {
    const patch: Partial<RenderSettingsSnapshot> = { qualityBalance: level };
    if (level <= 0) {
      patch.encodePreset = "fast";
      patch.flowScale = 0.25;
      patch.crf = 19;
      patch.ttaEnsemble = false;
      if (models.some((m) => m.id === "rife-v4.25-lite" && m.installed) || models.length === 0) {
        patch.modelId = "rife-v4.25-lite";
      }
    } else if (level === 1) {
      patch.encodePreset = "balanced";
      patch.flowScale = 0;
      patch.crf = 16;
      patch.ttaEnsemble = false;
      if (models.some((m) => m.id === "rife-v4.26" && m.installed) || models.length === 0) {
        patch.modelId = "rife-v4.26";
      }
    } else {
      patch.encodePreset = "slow";
      patch.flowScale = 1.0;
      patch.crf = 14;
      patch.ttaEnsemble = false;
      if (models.some((m) => m.id === "rife-v4.26" && m.installed)) {
        patch.modelId = "rife-v4.26";
      }
    }
    patchActiveSettings(patch);
  };

  const handleBrowseOutput = async () => {
    if (!selectedItem) return;
    const itemCfg = resolveItemSettings(sharedSettings, selectedItem);
    const picked = itemCfg.outputImageSequence
      ? await pickDirectory()
      : await pickOutputFile(selectedItem.outputPath || undefined);
    if (picked) {
      setQueueItems((prev) =>
        prev.map((item) =>
          item.id === selectedItem.id
            ? { ...item, outputPath: picked, outputPathManual: true }
            : item
        )
      );
      setValidationError(null);
    }
  };

  const handleStartRender = async () => {
    setValidationError(null);
    if (queueItems.length === 0) {
      setValidationError("Add at least one video file to the queue before starting.");
      return;
    }

    const emptyOutput = queueItems.find((i) => !i.outputPath.trim());
    if (emptyOutput) {
      setValidationError(`Choose an output path for ${emptyOutput.fileName}.`);
      return;
    }

    if (!isTauri) {
      setValidationError(
        "Vulkan FP16 / DirectML & FFmpeg rendering runs inside the Motiq desktop app, not in browser preview."
      );
      return;
    }

    // If no items are currently queued, clone the selected completed item with a fresh unique
    // filename (keeping prior completed output intact), or re-queue a failed/cancelled item.
    const hasQueued = queueItems.some((i) => i.status === "queued");
    if (!hasQueued && selectedItem) {
      const selCfg = resolveItemSettings(sharedSettings, selectedItem);
      if (selectedItem.status === "completed") {
        const base = buildSuggestedPath(
          selectedItem.inputPath,
          selCfg.targetFps,
          selCfg.containerFormat,
          selCfg.outputImageSequence,
          {
            namingTemplate,
            defaultOutputDir,
            sourceFpsNominal: sourceNominalFps(selectedItem),
            codecChoice: selCfg.codecChoice,
          }
        );
        const taken = new Set(queueItems.map((i) => i.outputPath.toLowerCase()));
        const preDeduped = dedupePathAgainstSet(base, taken, selCfg.outputImageSequence);
        const diskUnique = await getUniqueOutputPath(preDeduped, selCfg.outputImageSequence);
        const finalOut = dedupePathAgainstSet(diskUnique, taken, selCfg.outputImageSequence);
        const cloned: QueueVideoItem = {
          id: makeQueueId(),
          inputPath: selectedItem.inputPath,
          fileName: selectedItem.fileName,
          fileSizeBytes: selectedItem.fileSizeBytes,
          outputPath: finalOut,
          outputPathManual: false,
          inspect: selectedItem.inspect,
          inspectLoading: false,
          inspectError: null,
          status: "queued",
          telemetry: null,
          summary: null,
          errorMessage: null,
          overrides: selectedItem.overrides ? { ...selectedItem.overrides } : undefined,
        };
        setQueueItems((prev) => [...prev, cloned]);
        setSelectedItemId(cloned.id);
      } else {
        const taken = new Set(
          queueItems.filter((i) => i.id !== selectedItem.id).map((i) => i.outputPath.toLowerCase())
        );
        const baseOut = selectedItem.outputPathManual
          ? selectedItem.outputPath
          : buildSuggestedPath(
              selectedItem.inputPath,
              selCfg.targetFps,
              selCfg.containerFormat,
              selCfg.outputImageSequence,
              {
                namingTemplate,
                defaultOutputDir,
                sourceFpsNominal: sourceNominalFps(selectedItem),
                codecChoice: selCfg.codecChoice,
              }
            );
        const preDeduped = dedupePathAgainstSet(
          baseOut,
          taken,
          selCfg.outputImageSequence
        );
        const diskUnique = await getUniqueOutputPath(preDeduped, selCfg.outputImageSequence);
        const finalOut = dedupePathAgainstSet(diskUnique, taken, selCfg.outputImageSequence);
        setQueueItems((prev) =>
          prev.map((item) =>
            item.id === selectedItem.id
              ? {
                  ...item,
                  outputPath: finalOut,
                  status: "queued",
                  telemetry: null,
                  summary: null,
                  errorMessage: null,
                }
              : item
          )
        );
      }
    } else if (!hasQueued) {
      setValidationError("All videos in the queue have already finished.");
      return;
    }

    setLogJobFilter("all");
    setLogPanelOpen(true);
    setBatchRunning(true);
  };

  const handleStopRender = () => {
    setBatchRunning(false);
    void cancelRender();
  };

  const selectedMedia = selectedItem?.inspect?.media ?? null;

  return (
    <AppShell
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      theme={theme}
      onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
      railCollapsed={railCollapsed}
      onToggleRail={() => setRailCollapsed((c) => !c)}
      mobileNavOpen={mobileNavOpen}
      onSetMobileNavOpen={setMobileNavOpen}
      hardware={hardware}
      appVersion={appVersion}
      updateInfo={updateInfo}
      updateBannerDismissed={Boolean(
        updateInfo?.latestVersion && dismissedUpdateVersion === updateInfo.latestVersion
      )}
      onDismissUpdateBanner={handleDismissUpdateBanner}
      onOpenExternalUrl={handleOpenExternalUrl}
      isTauri={isTauri}
    >
      {activeTab === "studio" && (
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto lg:flex-row lg:overflow-hidden">
          <VideoQueueStage
            items={queueItems}
            selectedId={selectedItem?.id ?? null}
            onSelectItem={setSelectedItemId}
            onAddNativeVideos={handleAddNativeVideos}
            onAddBrowserFiles={handleAddBrowserFiles}
            onRemoveItem={(id) => {
              const target = queueItems.find((i) => i.id === id);
              if (target?.checkpoint?.jobKey && isTauri) {
                void deleteJobCheckpoint(target.checkpoint.jobKey).catch(() => {});
              }
              setQueueItems((prev) => prev.filter((i) => i.id !== id));
              if (selectedItemId === id) setSelectedItemId(null);
            }}
            onRetryItem={(id) => {
              const target = queueItems.find((i) => i.id === id);
              if (!target) return;
              const cfg = resolveItemSettings(sharedSettings, target);
              const taken = new Set(
                queueItems.filter((i) => i.id !== id).map((i) => i.outputPath.toLowerCase())
              );
              const baseOut = target.outputPathManual
                ? target.outputPath
                : buildSuggestedPath(
                    target.inputPath,
                    cfg.targetFps,
                    cfg.containerFormat,
                    cfg.outputImageSequence,
                    {
                      namingTemplate,
                      defaultOutputDir,
                      sourceFpsNominal: sourceNominalFps(target),
                      codecChoice: cfg.codecChoice,
                    }
                  );
              const preDeduped = dedupePathAgainstSet(
                baseOut,
                taken,
                cfg.outputImageSequence
              );
              void (async () => {
                const diskUnique = isTauri
                  ? await getUniqueOutputPath(preDeduped, cfg.outputImageSequence)
                  : preDeduped;
                const finalOut = dedupePathAgainstSet(diskUnique, taken, cfg.outputImageSequence);
                setQueueItems((prev) =>
                  prev.map((i) =>
                    i.id === id
                      ? {
                          ...i,
                          outputPath: finalOut,
                          status: "queued",
                          telemetry: null,
                          summary: null,
                          errorMessage: null,
                        }
                      : i
                  )
                );
              })();
            }}
            onRevealOutput={(path) => {
              revealInExplorer(path).catch((err) => {
                appendLog("error", err instanceof Error ? err.message : String(err));
              });
            }}
            onOpenJobLog={(jobId) => {
              setLogJobFilter(jobId);
              setLogPanelOpen(true);
            }}
            onClearFinished={() => {
              setQueueItems((prev) =>
                prev.filter((i) => i.status === "queued" || i.status === "running")
              );
            }}
            onClearAll={() => {
              if (isRendering) return;
              setQueueItems([]);
              setSelectedItemId(null);
            }}
            renderLogs={renderLogs}
            logPanelOpen={logPanelOpen}
            onToggleLogPanel={() => setLogPanelOpen((o) => !o)}
            logJobFilter={logJobFilter}
            onChangeLogJobFilter={setLogJobFilter}
            onClearRenderLogs={() => {
              setRenderLogs([]);
              setLogJobFilter("all");
            }}
            targetFps={targetFps}
            isRendering={isRendering}
            isTauri={isTauri}
          />

          <InspectorPanel
            mode={inspectorMode}
            onModeChange={setInspectorMode}
            perVideoMode={effectivePerVideo}
            onChangePerVideoMode={(next) => {
              if (next && selectedItem === null) return;
              setPerVideoMode(next);
            }}
            canTogglePerVideo={selectedItem !== null}
            selectedItemName={selectedItem?.fileName ?? null}
            selectedHasOverrides={selectedHasOverrides}
            onResetItemOverrides={() => {
              if (!selectedItem) return;
              setQueueItems((prev) =>
                prev.map((item) =>
                  item.id === selectedItem.id ? { ...item, overrides: undefined } : item
                )
              );
              appendLog("info", `Cleared custom overrides for ${selectedItem.fileName}.`);
            }}
            qualityBalance={activeSettings.qualityBalance}
            onChangeQualityBalance={handleQualityBalance}
            models={models}
            modelId={activeSettings.modelId}
            onChangeModelId={(v) => patchActiveSettings({ modelId: v })}
            srModelId={activeSettings.srModelId}
            onChangeSrModelId={(v) => patchActiveSettings({ srModelId: v })}
            gpuAdapters={hardware?.gpuAdapters ?? []}
            sourceFpsNominal={
              selectedMedia
                ? selectedMedia.r_frame_rate.den === 1001
                  ? selectedMedia.r_frame_rate.num / 1000
                  : selectedMedia.r_frame_rate.num / selectedMedia.r_frame_rate.den
                : null
            }
            sourceFpsDisplay={selectedItem?.inspect ? selectedItem.inspect.sourceFpsLabel : null}
            safeTargetFpsDisplay={selectedItem?.inspect ? selectedItem.inspect.safeTargetFps : null}
            targetFps={activeSettings.targetFps}
            onChangeTargetFps={(v) => patchActiveSettings({ targetFps: v })}
            safeFps={activeSettings.safeFps}
            onChangeSafeFps={(v) => patchActiveSettings({ safeFps: v })}
            slowMotionFactor={activeSettings.slowMotionFactor}
            onChangeSlowMotionFactor={(v) => patchActiveSettings({ slowMotionFactor: v })}
            flowScale={activeSettings.flowScale}
            onChangeFlowScale={(v) => patchActiveSettings({ flowScale: v })}
            fp16={activeSettings.fp16}
            onChangeFp16={(v) => patchActiveSettings({ fp16: v })}
            ttaEnsemble={activeSettings.ttaEnsemble}
            onChangeTtaEnsemble={(v) => patchActiveSettings({ ttaEnsemble: v })}
            provider={activeSettings.provider}
            onChangeProvider={(v) => patchActiveSettings({ provider: v })}
            inferenceThreads={activeSettings.inferenceThreads}
            onChangeInferenceThreads={(v) => patchActiveSettings({ inferenceThreads: v })}
            gpuCpuOverlap={activeSettings.gpuCpuOverlap}
            onChangeGpuCpuOverlap={(v) => patchActiveSettings({ gpuCpuOverlap: v })}
            containerFormat={activeSettings.containerFormat}
            onChangeContainerFormat={(v) => patchActiveSettings({ containerFormat: v })}
            outputImageSequence={activeSettings.outputImageSequence}
            onChangeOutputImageSequence={(v) => patchActiveSettings({ outputImageSequence: v })}
            imageFormat={activeSettings.imageFormat}
            onChangeImageFormat={(v) => patchActiveSettings({ imageFormat: v })}
            encoderBackend={activeSettings.encoderBackend}
            onChangeEncoderBackend={(v) => patchActiveSettings({ encoderBackend: v })}
            codecChoice={activeSettings.codecChoice}
            onChangeCodecChoice={(v) => patchActiveSettings({ codecChoice: v })}
            rateControl={activeSettings.rateControl}
            onChangeRateControl={(v) => patchActiveSettings({ rateControl: v })}
            crf={activeSettings.crf}
            onChangeCrf={(v) => patchActiveSettings({ crf: v })}
            targetBitrateMbps={activeSettings.targetBitrateMbps}
            onChangeTargetBitrateMbps={(v) => patchActiveSettings({ targetBitrateMbps: v })}
            encodePreset={activeSettings.encodePreset}
            onChangeEncodePreset={(v) => patchActiveSettings({ encodePreset: v })}
            colorOverride={activeSettings.colorOverride}
            onChangeColorOverride={(v) => patchActiveSettings({ colorOverride: v })}
            audioMode={activeSettings.audioMode}
            onChangeAudioMode={(v) => patchActiveSettings({ audioMode: v })}
            keepSubtitles={activeSettings.keepSubtitles}
            onChangeKeepSubtitles={(v) => patchActiveSettings({ keepSubtitles: v })}
            keepAlpha={activeSettings.keepAlpha}
            onChangeKeepAlpha={(v) => patchActiveSettings({ keepAlpha: v })}
            geometry={activeSettings.geometry}
            onChangeGeometry={(v) => patchActiveSettings({ geometry: v })}
            ramBudgetMb={activeSettings.ramBudgetMb}
            recommendedRamPoolMb={hardware?.recommendedRamPoolMb ?? 1024}
            totalRamGb={hardware?.totalRamGb ?? null}
            onChangeRamBudgetMb={(val) => {
              patchActiveSettings({ ramBudgetMb: val });
            }}
            dedup={activeSettings.dedup}
            onChangeDedup={(v) => patchActiveSettings({ dedup: v })}
            sceneDetect={activeSettings.sceneDetect}
            onChangeSceneDetect={(v) => patchActiveSettings({ sceneDetect: v })}
            roiMask={activeSettings.roiMask}
            onChangeRoiMask={(v) => patchActiveSettings({ roiMask: v })}
            onResetMotion={handleResetMotion}
            onResetCuts={handleResetCuts}
            onResetSize={handleResetSize}
            onResetEncode={handleResetEncode}
            outputPath={selectedItem?.outputPath ?? ""}
            onChangeOutputPath={(val) => {
              if (!selectedItem) return;
              setQueueItems((prev) =>
                prev.map((item) =>
                  item.id === selectedItem.id
                    ? { ...item, outputPath: val, outputPathManual: true }
                    : item
                )
              );
            }}
            onBrowseOutput={handleBrowseOutput}
            onStartRender={() => {
              void handleStartRender();
            }}
            onStopRender={handleStopRender}
            queuedCount={queuedCount}
            isRendering={isRendering}
            validationError={validationError}
            isTauri={isTauri}
          />
        </div>
      )}

      <div
        className={
          activeTab === "cutter" ? "flex min-h-0 flex-1 overflow-hidden" : "hidden"
        }
      >
        <ClipCutterView
          isActive={activeTab === "cutter"}
          droppedFile={cutterDropRequest}
          onSendClipsToQueue={(paths) => {
            setActiveTab("studio");
            void enqueueNativePaths(paths);
          }}
          onSendToDetectFrame={(clips) => {
            setDetectIncomingRequest((prev) => ({
              clips,
              seq: (prev?.seq ?? 0) + 1,
            }));
            setActiveTab("detect");
          }}
          onLog={appendLog}
          isTauri={isTauri}
        />
      </div>

      <div
        className={
          activeTab === "scenes" ? "flex min-h-0 flex-1 overflow-hidden" : "hidden"
        }
      >
        <SceneSplitView
          isActive={activeTab === "scenes"}
          droppedFile={sceneDropRequest}
          onSendToDetectFrame={(clips) => {
            setDetectIncomingRequest((prev) => ({
              clips,
              seq: (prev?.seq ?? 0) + 1,
            }));
            setActiveTab("detect");
          }}
          onSendToRenderQueue={(paths) => {
            setActiveTab("studio");
            void enqueueNativePaths(paths);
          }}
          onLog={appendLog}
          isTauri={isTauri}
        />
      </div>

      <div
        className={
          activeTab === "detect" ? "flex min-h-0 flex-1 overflow-hidden" : "hidden"
        }
      >
        <DetectFrameView
          isActive={activeTab === "detect"}
          incomingClips={detectIncomingRequest}
          onSendToRenderQueue={(paths) => {
            setActiveTab("studio");
            void enqueueNativePaths(paths);
          }}
          onLog={appendLog}
          isTauri={isTauri}
        />
      </div>

      {activeTab === "models" && (
        <ModelsHardwareView
          hardware={hardware}
          hardwareLoading={hardwareLoading}
          hardwareError={hardwareError}
          onRefreshHardware={loadHardware}
          models={models}
          modelsLoading={modelsLoading}
          modelsError={modelsError}
          onRefreshModels={loadModels}
          isTauri={isTauri}
        />
      )}

      {activeTab === "toolbox" && (
        <ToolboxView
          onLoadClipInStudio={(path) => {
            setActiveTab("studio");
            void enqueueNativePaths([path]);
          }}
          onLog={appendLog}
          isTauri={isTauri}
        />
      )}

      {activeTab === "config" && (
        <ViewErrorBoundary resetKey={activeTab}>
          <ConfigView
            autoSave={autoSave}
            onChangeAutoSave={setAutoSave}
            namingTemplate={namingTemplate}
            onChangeNamingTemplate={setNamingTemplate}
            defaultOutputDir={defaultOutputDir}
            onChangeDefaultOutputDir={setDefaultOutputDir}
            postRenderAction={postRenderAction}
            onChangePostRenderAction={setPostRenderAction}
            resumeEnabled={resumeEnabled}
            onChangeResumeEnabled={setResumeEnabled}
            chunkFrames={chunkFrames}
            onChangeChunkFrames={setChunkFrames}
            containerFormat={containerFormat}
            appVersion={appVersion}
            autoCheckUpdates={autoCheckUpdates}
            onChangeAutoCheckUpdates={handleChangeAutoCheckUpdates}
            updateInfo={updateInfo}
            updateChecking={updateChecking}
            updateError={updateError}
            onCheckUpdatesNow={() => {
              void runUpdateCheck(false);
            }}
            onOpenExternalUrl={handleOpenExternalUrl}
            onExportConfig={handleExportConfig}
            onImportConfig={handleImportConfig}
            onResetAllSettings={handleResetAllSettings}
            logs={logs}
            onClearLogs={() => setLogs([])}
            isTauri={isTauri}
          />
        </ViewErrorBoundary>
      )}
    </AppShell>
  );
}
