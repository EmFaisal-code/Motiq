import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  ArrowCounterClockwise,
  ArrowRight,
  CaretLeft,
  CaretRight,
  CheckCircle,
  Crop,
  DownloadSimple,
  Export,
  Eye,
  EyeSlash,
  FolderOpen,
  Pause,
  Play,
  Plus,
  Scan,
  SpinnerGap,
  Swap,
  Trash,
  WarningCircle,
  X,
} from "@phosphor-icons/react";
import { Switch } from "@/components/ui/Switch";
import { useI18n } from "@/lib/i18n";
import {
  cancelDetectExport,
  cancelDetectScan,
  ensureDetectPreviewFrame,
  exportDetectCleanedVideo,
  pickDirectory,
  pickVideoFiles,
  reanalyzeDetectRoi,
  revealInExplorer,
  scanDetectFrames,
  subscribeDetectExportProgress,
  subscribeDetectProgress,
} from "@/lib/backend";
import type {
  ActivityLogEntry,
  AudioMode,
  ContentProfile,
  DetectClipHandoff,
  DetectExportProgress,
  DetectExportResult,
  DetectFrameEntry,
  DetectRoi,
  DetectScanProgress,
  DetectScanResult,
  FrameMotionClass,
} from "@/types/motiq";

interface DetectFrameViewProps {
  isActive: boolean;
  incomingClips: { clips: DetectClipHandoff[]; seq: number } | null;
  onSendToRenderQueue: (paths: string[]) => void;
  onLog: (level: ActivityLogEntry["level"], message: string) => void;
  isTauri: boolean;
}

type SensitivityPreset = "strict" | "balanced" | "sensitive";
type FrameListFilter = "flagged" | "light_only" | "camera_only" | "scene_cut" | "manual";

const DETECT_PROFILE_STORAGE_KEY = "motiq.detectFrame.contentProfile";

function loadInitialDetectProfile(): ContentProfile {
  try {
    const saved = window.localStorage.getItem(DETECT_PROFILE_STORAGE_KEY);
    if (saved === "anime_2d" || saved === "standard_3d") return saved;
  } catch {
    // ignore storage errors
  }
  return "standard_3d";
}

interface Anime2DProfile {
  minBlocks: number;
  minPxPct: number;
  microMaxBlocks: number;
  microMaxMad: number;
  microMinGc: number;
  camShiftPx: number;
  lightMadPct: number;
  lightBlockDelta: number;
  lightMaxPx: number;
  cloudMaxPx: number;
  valleyPxRatio: number;
  valleyEcRatio: number;
  valleyMaxPx: number;
}

const ANIME_2D_PROFILES: Record<SensitivityPreset, Anime2DProfile> = {
  strict: {
    minBlocks: 3,
    minPxPct: 0.35,
    microMaxBlocks: 3,
    microMaxMad: 0.16,
    microMinGc: 0.985,
    camShiftPx: 0.24,
    lightMadPct: 0.85,
    lightBlockDelta: 10.0,
    lightMaxPx: 0.95,
    cloudMaxPx: 0.55,
    valleyPxRatio: 0.16,
    valleyEcRatio: 0.15,
    valleyMaxPx: 4.5,
  },
  balanced: {
    minBlocks: 4,
    minPxPct: 0.45,
    microMaxBlocks: 4,
    microMaxMad: 0.25,
    microMinGc: 0.980,
    camShiftPx: 0.24,
    lightMadPct: 0.70,
    lightBlockDelta: 10.0,
    lightMaxPx: 1.35,
    cloudMaxPx: 0.85,
    valleyPxRatio: 0.22,
    valleyEcRatio: 0.20,
    valleyMaxPx: 7.0,
  },
  sensitive: {
    minBlocks: 6,
    minPxPct: 0.75,
    microMaxBlocks: 6,
    microMaxMad: 0.35,
    microMinGc: 0.970,
    camShiftPx: 0.24,
    lightMadPct: 0.60,
    lightBlockDelta: 8.0,
    lightMaxPx: 1.80,
    cloudMaxPx: 1.20,
    valleyPxRatio: 0.28,
    valleyEcRatio: 0.26,
    valleyMaxPx: 8.5,
  },
};

interface ThresholdProfile {
  motionResidual: number;
  peakMicroMotion: number;
  anchorResidual: number;
  cameraShiftPx: number;
  lightMadPct: number;
  lightBlockDeltaPct: number;
  sceneCutScore: number;
}

interface DetectBatchItem {
  id: string;
  label: string;
  sourcePath: string;
  startSec: number | null;
  endSec: number | null;
  exactFrames: number | null;
  status: "queued" | "scanning" | "ready" | "exporting" | "done" | "error";
  scanResult: DetectScanResult | null;
  manualOverrides: Record<number, boolean>;
  exportResult: DetectExportResult | null;
  errorMessage: string | null;
}

interface EvaluatedFrame {
  raw: DetectFrameEntry;
  autoClass: FrameMotionClass;
  autoMarkedDead: boolean;
  isMarkedDead: boolean;
  hasOverride: boolean;
}

const THRESHOLD_PROFILES: Record<SensitivityPreset, ThresholdProfile> = {
  strict: {
    motionResidual: 0.10,
    peakMicroMotion: 0.28,
    anchorResidual: 0.18,
    cameraShiftPx: 0.12,
    lightMadPct: 1.2,
    lightBlockDeltaPct: 5.5,
    sceneCutScore: 26.0,
  },
  balanced: {
    motionResidual: 0.24,
    peakMicroMotion: 0.58,
    anchorResidual: 0.38,
    cameraShiftPx: 0.18,
    lightMadPct: 1.2,
    lightBlockDeltaPct: 5.5,
    sceneCutScore: 26.0,
  },
  sensitive: {
    motionResidual: 0.55,
    peakMicroMotion: 1.25,
    anchorResidual: 0.85,
    cameraShiftPx: 0.28,
    lightMadPct: 1.4,
    lightBlockDeltaPct: 6.5,
    sceneCutScore: 26.0,
  },
};

function formatTimecode(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.000";
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  const whole = Math.floor(rem);
  const ms = Math.round((rem - whole) * 1000) % 1000;
  return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 B";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function extractName(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

/**
 * Mirrors `motiq_vision::deadframe::classify_frame_metrics` exactly so sensitivity changes
 * re-classify all scanned frames in <1ms without re-decoding the video.
 */
function classifyFromTelemetry(
  f: DetectFrameEntry,
  recentCutAvg: number,
  t: ThresholdProfile
): FrameMotionClass {
  if (f.frameIndex === 0) return "active";

  const structurePreserved = f.globalZncc >= 0.65 || f.gradCorr >= 0.52;
  const isSceneCut =
    !structurePreserved &&
    !f.isFlatFrame &&
    (f.cutScore >= t.sceneCutScore ||
      (f.cutScore >= 16.0 &&
        f.cutScore >= recentCutAvg * 2.5 + 8.0 &&
        f.globalZncc < 0.42));
  if (isSceneCut) return "scene_cut";

  if (f.isFlatFrame) {
    return f.lumaMadPct >= t.lightMadPct ? "light_only" : "deadframe";
  }

  const lightJumped =
    f.lumaMadPct >= t.lightMadPct || f.maxBlockLumaDeltaPct >= t.lightBlockDeltaPct;
  const flashStructureIntact =
    lightJumped &&
    f.cameraShiftPx < t.cameraShiftPx &&
    f.gradCorr >= 0.92 &&
    f.minBlockZncc >= 0.80;
  const rigidCameraPan = f.cameraShiftPx >= t.cameraShiftPx && f.minBlockZncc >= 0.82;

  const effMotion = flashStructureIntact
    ? Math.max(t.motionResidual * 18.0, 4.5)
    : rigidCameraPan
      ? Math.max(t.motionResidual * 15.0, 3.6)
      : t.motionResidual;
  const effPeak = flashStructureIntact
    ? Math.max(t.peakMicroMotion * 14.0, 7.5)
    : rigidCameraPan
      ? Math.max(t.peakMicroMotion * 12.0, 6.5)
      : t.peakMicroMotion;
  const effAnchor =
    flashStructureIntact || rigidCameraPan
      ? Math.max(t.anchorResidual * 14.0, 5.0)
      : t.anchorResidual;

  const hasSubjectMotion =
    f.residualMotion >= effMotion ||
    f.peakBlockResidual >= effPeak ||
    f.anchorResidual >= effAnchor;
  if (hasSubjectMotion) return "active";

  if (f.cameraShiftPx >= t.cameraShiftPx) return "camera_only";

  if (lightJumped) {
    return "light_only";
  }

  return "deadframe";
}

/**
 * Exact 1:1 mirror of Rust `motiq_vision::deadframe::classify_sequence_anime_2d`.
 * Strictly isolated from `Standard3D` so 3D game footage rules are never altered.
 */
function classifySequenceAnime2D(
  frames: DetectFrameEntry[],
  sensitivity: SensitivityPreset,
  ignoreMicro: boolean,
  ignoreSubtitles: boolean,
  hasRoi = false
): FrameMotionClass[] {
  const n = frames.length;
  if (n === 0) return [];
  const p = ANIME_2D_PROFILES[sensitivity];
  const classes: FrameMotionClass[] = new Array<FrameMotionClass>(n).fill("active");
  const recentCuts: number[] = [];

  for (let i = 1; i < n; i += 1) {
    const f = frames[i];
    const avgCut =
      recentCuts.length === 0
        ? f.cutScore
        : recentCuts.reduce((acc, v) => acc + v, 0) / recentCuts.length;

    const structPreserved = f.globalZncc >= 0.65 || f.gradCorr >= 0.52;
    const isCut =
      !structPreserved &&
      !f.isFlatFrame &&
      (f.cutScore >= 30.0 ||
        (f.cutScore >= 18.0 && f.cutScore >= avgCut * 2.5 + 10.0 && f.globalZncc < 0.38));
    if (isCut) {
      classes[i] = "scene_cut";
      recentCuts.length = 0;
      continue;
    }

    if (recentCuts.length >= 10) recentCuts.shift();
    recentCuts.push(f.cutScore);

    if (f.isFlatFrame) {
      classes[i] = f.lumaMadPct >= p.lightMadPct ? "light_only" : "deadframe";
      continue;
    }

    const b1 = f.activeBlocksSoft ?? 0;
    const b3 = f.activeBlocksStrong ?? 0;
    const cl1 = f.largestClusterBlocks ?? 0;
    const sw = f.clusterSpanW ?? 0;
    const sh = f.clusterSpanH ?? 0;
    const px = f.motionPixelPct ?? 0;
    const mad = f.lumaMadPct;
    const bld = f.maxBlockLumaDeltaPct;
    const zn = f.globalZncc;
    const mz = f.minBlockZncc;
    const gc = f.gradCorr;
    const cam = f.cameraShiftPx;
    const res = f.residualMotion;
    const sub = f.subtitleBandRatio ?? 0;

    if (b1 === 0 || (px < 0.08 && b3 <= 1 && cam < p.camShiftPx && mad < p.lightMadPct)) {
      classes[i] =
        cam >= p.camShiftPx
          ? "camera_only"
          : mad >= p.lightMadPct
            ? "light_only"
            : "deadframe";
      continue;
    }

    if (cam >= p.camShiftPx) {
      const rigidPanFrozenBody =
        (mz >= 0.92 && px < 0.45) ||
        (mz >= 0.84 && res < 4.0 && px < 0.65) ||
        (f.cameraInlierRatio >= 0.65 && mz >= 0.88 && px < 0.45);
      if (rigidPanFrozenBody) {
        classes[i] = "camera_only";
        continue;
      }
    }

    if (ignoreMicro) {
      const isLipOrMicro =
        b1 <= p.microMaxBlocks &&
        cl1 <= p.microMaxBlocks &&
        sw <= 3 &&
        sh <= 2 &&
        mad < p.microMaxMad &&
        gc >= p.microMinGc &&
        zn >= 0.994 &&
        cam < p.camShiftPx;
      if (isLipOrMicro) {
        classes[i] = "deadframe";
        continue;
      }
    }

    const lightJumped =
      mad >= p.lightMadPct ||
      (bld >= p.lightBlockDelta && mad >= 0.45 && gc >= 0.96 && mz >= 0.80);
    if (lightJumped) {
      const glowOrShimmer =
        (zn >= 0.975 && gc >= 0.91 && px < p.lightMaxPx) ||
        (gc >= 0.95 && mz >= 0.72 && px < p.lightMaxPx * 1.15);
      if (glowOrShimmer) {
        classes[i] = "light_only";
        continue;
      }
    }

    if (mz >= 0.96 && px < 0.15 && mad < 0.60) {
      classes[i] = mad >= 0.18 ? "light_only" : "deadframe";
      continue;
    }

    if (
      ignoreSubtitles &&
      sub >= 0.88 &&
      b1 <= 14 &&
      px < 1.5 &&
      gc >= 0.94 &&
      cam < p.camShiftPx
    ) {
      classes[i] = "deadframe";
      continue;
    }

    if (ignoreMicro && b1 < p.minBlocks && px < p.minPxPct && gc >= 0.975) {
      classes[i] = "deadframe";
      continue;
    }

    classes[i] = "active";
  }

  // Pass 2A: Dominant-body on-2s/3s cadence check
  const pass1 = [...classes];
  for (let i = 1; i < n; i += 1) {
    if (pass1[i] !== "active") continue;
    const f = frames[i];
    const lo = Math.max(1, i - 3);
    const hi = Math.min(n, i + 4);
    let nearBigBody = false;
    let neighborMaxPx = 0;
    for (let j = lo; j < hi; j += 1) {
      if (j === i) continue;
      const jPx = frames[j].motionPixelPct ?? 0;
      if (jPx > neighborMaxPx) neighborMaxPx = jPx;
      if (
        (pass1[j] === "active" || pass1[j] === "scene_cut") &&
        (frames[j].activeBlocksSoft ?? 0) >= 24 &&
        jPx >= 3.0
      ) {
        nearBigBody = true;
      }
    }
    if (nearBigBody) {
      const fPx = f.motionPixelPct ?? 0;
      const fB1 = f.activeBlocksSoft ?? 0;
      if (
        ignoreMicro &&
        f.gradCorr >= 0.988 &&
        f.globalZncc >= 0.996 &&
        fPx < p.cloudMaxPx &&
        f.lumaMadPct < 0.22 &&
        fB1 <= 12
      ) {
        classes[i] = "deadframe";
      } else if (
        f.lumaMadPct >= p.lightMadPct &&
        f.globalZncc >= 0.95 &&
        ((f.gradCorr >= 0.90 && fPx < 1.0) || fPx < 0.25) &&
        fPx < 0.15 * neighborMaxPx
      ) {
        classes[i] = "light_only";
      }
    }
  }

  // Pass 2B: Anime On-2s / On-3s / On-4s Composite-Layer Valley Filter
  // Catches frozen-character frames sitting between major body-cel peaks while an on-1s
  // composited halo, cloud drift, background zoom, or glow runs continuously underneath.
  const peakMinPx = hasRoi ? 6.0 : 10.0;
  const peakMinB1 = hasRoi ? 35 : 40;
  const peakMinEc = hasRoi ? 0.14 : 0.22;
  const isMajorCelPeak = (j: number): boolean => {
    if (j <= 0 || j >= n) return false;
    if (pass1[j] !== "active" && pass1[j] !== "scene_cut") return false;
    const fj = frames[j];
    return (
      (fj.motionPixelPct ?? 0) >= peakMinPx &&
      (fj.activeBlocksSoft ?? 0) >= peakMinB1 &&
      1.0 - fj.gradCorr >= peakMinEc
    );
  };

  for (let i = 1; i < n; i += 1) {
    if (classes[i] !== "active") continue;
    const f = frames[i];
    if (f.globalZncc < 0.975) continue;
    const ecI = 1.0 - f.gradCorr;
    const pxI = f.motionPixelPct ?? 0;
    const b1I = f.activeBlocksSoft ?? 0;

    let prevPeak = -1;
    for (let j = i - 1; j >= Math.max(1, i - 3); j -= 1) {
      if (isMajorCelPeak(j)) {
        prevPeak = j;
        break;
      }
    }
    let nextPeak = -1;
    for (let j = i + 1; j < Math.min(n, i + 4); j += 1) {
      if (isMajorCelPeak(j)) {
        nextPeak = j;
        break;
      }
    }

    const bracketed = prevPeak >= 0 && nextPeak >= 0;
    let leadingEdge = false;
    if (!bracketed && i <= 2 && nextPeak >= 0) {
      for (let k = nextPeak + 1; k < Math.min(n, nextPeak + 5); k += 1) {
        if (isMajorCelPeak(k)) {
          leadingEdge = true;
          break;
        }
      }
    }
    let trailingEdge = false;
    if (!bracketed && i + 2 >= n && prevPeak >= 0) {
      for (let k = Math.max(1, prevPeak - 4); k < prevPeak; k += 1) {
        if (isMajorCelPeak(k)) {
          trailingEdge = true;
          break;
        }
      }
    }

    if (!bracketed && !leadingEdge && !trailingEdge) continue;

    let refPx = 0;
    let refEc = 0;
    let refB1 = 0;
    if (bracketed) {
      const fp = frames[prevPeak];
      const fn = frames[nextPeak];
      refPx = Math.min(fp.motionPixelPct ?? 0, fn.motionPixelPct ?? 0);
      refEc = Math.min(1.0 - fp.gradCorr, 1.0 - fn.gradCorr);
      refB1 = Math.min(fp.activeBlocksSoft ?? 0, fn.activeBlocksSoft ?? 0);
    } else if (leadingEdge) {
      const fr = frames[nextPeak];
      refPx = fr.motionPixelPct ?? 0;
      refEc = 1.0 - fr.gradCorr;
      refB1 = fr.activeBlocksSoft ?? 0;
    } else {
      const fr = frames[prevPeak];
      refPx = fr.motionPixelPct ?? 0;
      refEc = 1.0 - fr.gradCorr;
      refB1 = fr.activeBlocksSoft ?? 0;
    }

    const b1Ratio = hasRoi ? 0.45 : 0.40;
    const staticOrHaloValley =
      pxI <= refPx * p.valleyPxRatio &&
      ecI <= refEc * p.valleyEcRatio &&
      pxI <= p.valleyMaxPx &&
      f.gradCorr >= 0.955 &&
      b1I <= refB1 * b1Ratio;
    const camZoomValley =
      f.cameraShiftPx >= p.camShiftPx &&
      pxI <= p.valleyMaxPx &&
      ((pxI <= refPx * p.valleyPxRatio &&
        ecI <= refEc * p.valleyEcRatio &&
        f.gradCorr >= 0.70) ||
        (f.cameraShiftPx >= 1.0 && f.minBlockZncc >= 0.82 && pxI <= refPx * 0.10));
    const glowValley =
      f.lumaMadPct >= p.lightMadPct &&
      pxI <= 1.25 &&
      pxI <= refPx * 0.10 &&
      ecI <= refEc * p.valleyEcRatio;

    if (staticOrHaloValley || camZoomValley || glowValley) {
      if (f.cameraShiftPx >= p.camShiftPx && f.gradCorr < 0.97) {
        classes[i] = "camera_only";
      } else if (f.lumaMadPct >= p.lightMadPct && f.cameraShiftPx < p.camShiftPx) {
        classes[i] = "light_only";
      } else {
        classes[i] = "deadframe";
      }
    }
  }

  return classes;
}

function evaluateScanFrames(
  scanResult: DetectScanResult | null,
  contentProfile: ContentProfile,
  sensitivity: SensitivityPreset,
  flagLightOnly: boolean,
  flagCameraOnly: boolean,
  ignoreMicro2D: boolean,
  ignoreSubtitles2D: boolean,
  manualOverrides: Record<number, boolean>
): EvaluatedFrame[] {
  if (!scanResult) return [];
  const frames = scanResult.frames;

  let refined: FrameMotionClass[];
  if (contentProfile === "anime_2d") {
    refined = classifySequenceAnime2D(
      frames,
      sensitivity,
      ignoreMicro2D,
      ignoreSubtitles2D,
      Boolean(scanResult.roi)
    );
  } else {
    const profile = THRESHOLD_PROFILES[sensitivity];
    const recent: number[] = [];

    const firstPass: FrameMotionClass[] = frames.map((f) => {
      const avg =
        recent.length === 0
          ? f.cutScore
          : recent.reduce((acc, v) => acc + v, 0) / recent.length;
      const autoClass = classifyFromTelemetry(f, avg, profile);
      if (autoClass === "scene_cut") {
        recent.length = 0;
      } else {
        if (recent.length >= 10) recent.shift();
        recent.push(f.cutScore);
      }
      return autoClass;
    });

    // Bidirectional pass: inspect prev <-> curr <-> next to protect smooth gentle motion
    // while catching sharp zero-dip true deadframes.
    refined = [...firstPass];
    for (let i = 1; i + 1 < frames.length; i += 1) {
      const f = frames[i];
      const p = frames[i - 1];
      const n = frames[i + 1];
      const cls = firstPass[i];

      if (cls === "deadframe") {
        const prevCamAligned =
          f.cameraShiftPx >= 0.05 &&
          p.cameraShiftPx >= 0.05 &&
          f.cameraDx * p.cameraDx + f.cameraDy * p.cameraDy > 0.0015;
        const nextCamAligned =
          f.cameraShiftPx >= 0.05 &&
          n.cameraShiftPx >= 0.05 &&
          f.cameraDx * n.cameraDx + f.cameraDy * n.cameraDy > 0.0015;

        if (prevCamAligned || nextCamAligned) {
          refined[i] =
            f.residualMotion >= profile.motionResidual * 0.55 ||
            f.peakBlockResidual >= profile.peakMicroMotion * 0.55
              ? "active"
              : "camera_only";
          continue;
        }

        const neighborMin = Math.min(p.residualMotion, n.residualMotion);
        const neighborMax = Math.max(p.residualMotion, n.residualMotion);
        const gentleContinuous =
          f.residualMotion >= Math.max(profile.motionResidual * 0.45, 0.08) &&
          f.peakBlockResidual >= Math.max(profile.peakMicroMotion * 0.45, 0.20) &&
          f.lumaMadPct >= 0.08 &&
          (neighborMin >= 0.08 || (neighborMax > 0 && f.residualMotion >= neighborMax * 0.25));
        if (gentleContinuous) {
          refined[i] = "active";
          continue;
        }
      } else if (cls === "active") {
        const neighborStrong =
          p.residualMotion >= 1.5 &&
          n.residualMotion >= 1.5 &&
          p.lumaMadPct >= 0.4 &&
          n.lumaMadPct >= 0.4;
        const sharpDip =
          f.residualMotion <= profile.motionResidual * 1.4 &&
          f.residualMotion < Math.min(p.residualMotion, n.residualMotion) * 0.08 &&
          f.cameraShiftPx < 0.03 &&
          f.lumaMadPct < 0.06;
        if (neighborStrong && sharpDip) {
          refined[i] = "deadframe";
        }
      }
    }
  }

  return frames.map((f, idx) => {
    const autoClass = refined[idx];
    const autoMarkedDead =
      autoClass === "deadframe" ||
      (flagLightOnly && autoClass === "light_only") ||
      (flagCameraOnly && autoClass === "camera_only");

    const hasOverride = Object.prototype.hasOwnProperty.call(manualOverrides, f.frameIndex);
    const isMarkedDead = hasOverride ? manualOverrides[f.frameIndex] : autoMarkedDead;

    return {
      raw: f,
      autoClass,
      autoMarkedDead,
      isMarkedDead,
      hasOverride,
    };
  });
}

function classDisplayLabel(cls: FrameMotionClass): string {
  switch (cls) {
    case "deadframe":
      return "Deadframe";
    case "light_only":
      return "Light Only";
    case "camera_only":
      return "Camera Only";
    case "scene_cut":
      return "Scene Cut";
    default:
      return "Active";
  }
}

function classColorVar(cls: FrameMotionClass): string {
  switch (cls) {
    case "deadframe":
      return "var(--status-error)";
    case "light_only":
      return "var(--status-warning)";
    case "camera_only":
      return "var(--accent-highlight)";
    case "scene_cut":
      return "var(--status-cut)";
    default:
      return "var(--status-ready)";
  }
}

export function DetectFrameView({
  isActive,
  incomingClips,
  onSendToRenderQueue,
  onLog,
  isTauri,
}: DetectFrameViewProps) {
  const { tx } = useI18n();
  const [batchItems, setBatchItems] = useState<DetectBatchItem[]>([]);
  const [activeClipId, setActiveClipId] = useState<string | null>(null);

  const [scanning, setScanning] = useState(false);
  const [batchScanLabel, setBatchScanLabel] = useState<string | null>(null);
  const [scanProgress, setScanProgress] = useState<DetectScanProgress | null>(null);

  const [currentFrame, setCurrentFrame] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [compareMode, setCompareMode] = useState<"none" | "prev" | "next">("none");
  const [showOverlay, setShowOverlay] = useState(true);
  const [drawingRoi, setDrawingRoi] = useState(false);
  const [draftRoi, setDraftRoi] = useState<DetectRoi | null>(null);
  const [roiAnalyzing, setRoiAnalyzing] = useState(false);
  const [previewRefreshNonce, setPreviewRefreshNonce] = useState(0);
  const [loadingLazyFrame, setLoadingLazyFrame] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);

  // Instant 0ms detection tuning (applies live across every scanned video in the batch!)
  const [contentProfile, setContentProfile] = useState<ContentProfile>(loadInitialDetectProfile);
  const [sensitivity, setSensitivity] = useState<SensitivityPreset>("balanced");
  // Per-profile flags: 3D keeps Camera-Only & Light-Only ON by default; 2D / Anime flags both
  // as Deadframe by default so on-2s/on-3s character poses are isolated cleanly.
  const [flagLightOnlyByProfile, setFlagLightOnlyByProfile] = useState<
    Record<ContentProfile, boolean>
  >({ standard_3d: false, anime_2d: true });
  const [flagCameraOnlyByProfile, setFlagCameraOnlyByProfile] = useState<
    Record<ContentProfile, boolean>
  >({ standard_3d: false, anime_2d: true });
  const [ignoreMicro2D, setIgnoreMicro2D] = useState(true);
  const [ignoreSubtitles2D, setIgnoreSubtitles2D] = useState(true);
  const [listFilter, setListFilter] = useState<FrameListFilter>("flagged");

  const flagLightOnly = flagLightOnlyByProfile[contentProfile];
  const flagCameraOnly = flagCameraOnlyByProfile[contentProfile];
  const setFlagLightOnly = useCallback(
    (flag: boolean) =>
      setFlagLightOnlyByProfile((prev) => ({ ...prev, [contentProfile]: flag })),
    [contentProfile]
  );
  const setFlagCameraOnly = useCallback(
    (flag: boolean) =>
      setFlagCameraOnlyByProfile((prev) => ({ ...prev, [contentProfile]: flag })),
    [contentProfile]
  );
  const selectContentProfile = useCallback((next: ContentProfile) => {
    setContentProfile(next);
    try {
      window.localStorage.setItem(DETECT_PROFILE_STORAGE_KEY, next);
    } catch {
      // ignore storage errors
    }
  }, []);

  // Export state
  const [repairMode, setRepairMode] = useState<"interpolate" | "drop">("interpolate");
  const [exportCodec, setExportCodec] = useState<"h264" | "hevc" | "prores">("h264");
  const [exportTargetHeight, setExportTargetHeight] = useState<number>(0);
  const [exportTargetFps, setExportTargetFps] = useState<number>(0);
  const [exportAudio, setExportAudio] = useState<AudioMode>("copy");
  const [exportCrf, setExportCrf] = useState(16);
  const [outputDir, setOutputDir] = useState("");
  const [exporting, setExporting] = useState(false);
  const [batchExportLabel, setBatchExportLabel] = useState<string | null>(null);
  const [exportProgress, setExportProgress] = useState<DetectExportProgress | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const lastIncomingSeqRef = useRef(0);
  const toastTimerRef = useRef<number | null>(null);
  const stripCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const stripContainerRef = useRef<HTMLDivElement | null>(null);
  const previewBoxRef = useRef<HTMLDivElement | null>(null);
  const roiDragStartRef = useRef<{ x: number; y: number } | null>(null);
  const isScrubbingRef = useRef(false);
  const preloadedSetRef = useRef<Set<string>>(new Set());
  const lazyRequestedRef = useRef<Set<string>>(new Set());
  const batchCancelRef = useRef(false);

  const batchItemsRef = useRef(batchItems);
  batchItemsRef.current = batchItems;
  const activeClipIdRef = useRef(activeClipId);
  activeClipIdRef.current = activeClipId;
  const contentProfileRef = useRef(contentProfile);
  contentProfileRef.current = contentProfile;
  const sensitivityRef = useRef(sensitivity);
  sensitivityRef.current = sensitivity;
  const flagLightOnlyRef = useRef(flagLightOnly);
  flagLightOnlyRef.current = flagLightOnly;
  const flagCameraOnlyRef = useRef(flagCameraOnly);
  flagCameraOnlyRef.current = flagCameraOnly;
  const ignoreMicro2DRef = useRef(ignoreMicro2D);
  ignoreMicro2DRef.current = ignoreMicro2D;
  const ignoreSubtitles2DRef = useRef(ignoreSubtitles2D);
  ignoreSubtitles2DRef.current = ignoreSubtitles2D;

  const activeItem = useMemo(
    () => batchItems.find((item) => item.id === activeClipId) ?? batchItems[0] ?? null,
    [activeClipId, batchItems]
  );
  const scanResult = activeItem?.scanResult ?? null;
  const scanResultRef = useRef(scanResult);
  scanResultRef.current = scanResult;

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToast(null), 2400);
  }, []);

  // Subscribe to backend scan & export progress events
  useEffect(() => {
    if (!isTauri) return;
    let disposed = false;
    let unScan: (() => void) | undefined;
    let unExp: (() => void) | undefined;

    subscribeDetectProgress((ev) => {
      if (!disposed) setScanProgress(ev);
    })
      .then((fn) => {
        if (disposed) fn();
        else unScan = fn;
      })
      .catch(() => {});

    subscribeDetectExportProgress((ev) => {
      if (!disposed) setExportProgress(ev);
    })
      .then((fn) => {
        if (disposed) fn();
        else unExp = fn;
      })
      .catch(() => {});

    return () => {
      disposed = true;
      unScan?.();
      unExp?.();
      if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    };
  }, [isTauri]);

  // Pause preview playback if user switches to another tab
  useEffect(() => {
    if (!isActive && isPlaying) {
      setIsPlaying(false);
    }
  }, [isActive, isPlaying]);

  const patchBatchItem = useCallback(
    (id: string, patch: Partial<DetectBatchItem>) => {
      setBatchItems((prev) =>
        prev.map((item) => (item.id === id ? { ...item, ...patch } : item))
      );
    },
    []
  );

  // Scans one specific item in the batch queue and stores its scanResult on that item.
  const scanSingleItem = useCallback(
    async (item: DetectBatchItem, isPartOfBatch = false): Promise<DetectScanResult | null> => {
      if (!isTauri) {
        patchBatchItem(item.id, {
          status: "error",
          errorMessage: "Detect Frame requires the Motiq desktop app.",
        });
        return null;
      }

      patchBatchItem(item.id, { status: "scanning", errorMessage: null });
      setScanProgress(null);

      try {
        const res = await scanDetectFrames({
          sourcePath: item.sourcePath,
          startSec: item.startSec,
          endSec: item.endSec,
          exactFrames: item.exactFrames,
        });
        patchBatchItem(item.id, {
          status: "ready",
          scanResult: res,
          manualOverrides: {},
          exportResult: null,
          errorMessage: null,
        });
        const evals = evaluateScanFrames(
          res,
          contentProfileRef.current,
          sensitivityRef.current,
          flagLightOnlyRef.current,
          flagCameraOnlyRef.current,
          ignoreMicro2DRef.current,
          ignoreSubtitles2DRef.current,
          {}
        );
        const deadInit = evals.filter((e) => e.isMarkedDead).length;
        if (!isPartOfBatch) {
          showToast(
            `Scanned ${res.totalFrames} frames in ${(res.elapsedMs / 1000).toFixed(1)}s (${deadInit} dead)`
          );
        }
        onLog(
          "info",
          `Detect Frame scanned ${item.label}: ${res.totalFrames} frames, ${deadInit} deadframes`
        );
        return res;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (msg.toLowerCase().includes("cancelled")) {
          patchBatchItem(item.id, {
            status: item.scanResult ? "ready" : "queued",
            errorMessage: null,
          });
          if (!isPartOfBatch) showToast("Scan cancelled");
        } else {
          patchBatchItem(item.id, { status: "error", errorMessage: msg });
          onLog("error", `Detect Frame scan failed (${item.label}): ${msg}`);
        }
        return null;
      }
    },
    [isTauri, onLog, patchBatchItem, showToast]
  );

  // Sequentially scans a list of batch items (used by "Scan All", multi-drop, and Clip Cutter batch handoff).
  const runBatchScan = useCallback(
    async (itemsToScan: DetectBatchItem[]) => {
      if (itemsToScan.length === 0 || scanning || exporting) return;
      batchCancelRef.current = false;
      setIsPlaying(false);
      setScanning(true);

      let completed = 0;
      try {
        for (let i = 0; i < itemsToScan.length; i += 1) {
          if (batchCancelRef.current) break;
          const target = itemsToScan[i];
          setActiveClipId(target.id);
          setCurrentFrame(0);
          setBatchScanLabel(
            itemsToScan.length > 1
              ? `Scanning ${i + 1}/${itemsToScan.length}: ${target.label}`
              : `Scanning: ${target.label}`
          );
          const res = await scanSingleItem(target, itemsToScan.length > 1);
          if (res) completed += 1;
          if (batchCancelRef.current) break;
        }
        if (itemsToScan.length > 1) {
          showToast(
            batchCancelRef.current
              ? `Batch scan stopped (${completed}/${itemsToScan.length} scanned)`
              : `Batch scan complete (${completed}/${itemsToScan.length} videos ready)`
          );
        }
      } finally {
        setScanning(false);
        setBatchScanLabel(null);
        setScanProgress(null);
      }
    },
    [exporting, scanSingleItem, scanning, showToast]
  );

  const enqueueClips = useCallback(
    (clips: DetectClipHandoff[], autoScan: boolean) => {
      if (clips.length === 0) return;
      const newItems: DetectBatchItem[] = clips.map((c) => ({
        id: c.id,
        label: c.label,
        sourcePath: c.sourcePath,
        startSec: c.startSec,
        endSec: c.endSec,
        exactFrames: c.exactFrames ?? null,
        status: "queued",
        scanResult: null,
        manualOverrides: {},
        exportResult: null,
        errorMessage: null,
      }));

      setBatchItems((prev) => [...prev, ...newItems]);
      if (!activeClipIdRef.current) {
        setActiveClipId(newItems[0].id);
        setCurrentFrame(0);
      }

      if (autoScan && !scanning && !exporting) {
        // Select first newly added clip and scan all newly added clips right away
        setActiveClipId(newItems[0].id);
        setCurrentFrame(0);
        void runBatchScan(newItems);
      } else {
        showToast(`Added ${newItems.length} ${newItems.length === 1 ? "video" : "videos"} to queue`);
      }
    },
    [exporting, runBatchScan, scanning, showToast]
  );

  // Accept zero-export handoff clips from Scene Split, Clip Cutter, or multi-file native drag-and-drop
  useEffect(() => {
    if (!incomingClips || incomingClips.seq === lastIncomingSeqRef.current) return;
    lastIncomingSeqRef.current = incomingClips.seq;
    if (incomingClips.clips.length === 0) return;

    const incomingProfile = incomingClips.clips.find((c) => c.contentProfile)?.contentProfile;
    if (incomingProfile && incomingProfile !== contentProfileRef.current) {
      selectContentProfile(incomingProfile);
      contentProfileRef.current = incomingProfile;
      flagLightOnlyRef.current = flagLightOnlyByProfile[incomingProfile];
      flagCameraOnlyRef.current = flagCameraOnlyByProfile[incomingProfile];
    }

    const defaults = incomingClips.clips.find((c) => c.exportDefaults)?.exportDefaults;
    if (defaults) {
      if (defaults.codec) setExportCodec(defaults.codec);
      if (typeof defaults.crf === "number" && Number.isFinite(defaults.crf)) {
        setExportCrf(Math.max(10, Math.min(30, Math.round(defaults.crf))));
      }
      if (typeof defaults.targetHeight === "number" && Number.isFinite(defaults.targetHeight)) {
        setExportTargetHeight(Math.max(0, Math.round(defaults.targetHeight)));
      }
      if (typeof defaults.targetFps === "number" && Number.isFinite(defaults.targetFps)) {
        setExportTargetFps(Math.max(0, defaults.targetFps));
      }
      if (defaults.audioMode) setExportAudio(defaults.audioMode);
      if (typeof defaults.outputDir === "string") setOutputDir(defaults.outputDir);

      const parts: string[] = [];
      if (defaults.targetHeight && defaults.targetHeight > 0) parts.push(`${defaults.targetHeight}p`);
      if (defaults.targetFps && defaults.targetFps > 0) parts.push(`${defaults.targetFps}fps`);
      if (defaults.codec && defaults.codec !== "h264") parts.push(defaults.codec.toUpperCase());
      if (defaults.outputDir) parts.push("custom folder");
      if (parts.length > 0) {
        const summary = `Synced export settings: ${parts.join(" · ")}`;
        showToast(summary);
        onLog("info", `Detect Frame ${summary.toLowerCase()}`);
      }
    }

    enqueueClips(incomingClips.clips, true);
  }, [
    enqueueClips,
    flagCameraOnlyByProfile,
    flagLightOnlyByProfile,
    incomingClips,
    onLog,
    selectContentProfile,
    showToast,
  ]);

  const handleOpenPicker = async () => {
    if (!isTauri) return;
    const picked = await pickVideoFiles();
    if (picked.length === 0) return;
    const now = Date.now();
    const clips: DetectClipHandoff[] = picked.map((p, i) => ({
      id: `file-${now}-${i}`,
      label: extractName(p),
      sourcePath: p,
      startSec: null,
      endSec: null,
    }));
    enqueueClips(clips, true);
  };

  // Evaluate frames for the currently selected clip (<1ms instant update)
  const evaluatedFrames = useMemo(
    () =>
      evaluateScanFrames(
        scanResult,
        contentProfile,
        sensitivity,
        flagLightOnly,
        flagCameraOnly,
        ignoreMicro2D,
        ignoreSubtitles2D,
        activeItem?.manualOverrides ?? {}
      ),
    [
      activeItem?.manualOverrides,
      contentProfile,
      flagCameraOnly,
      flagLightOnly,
      ignoreMicro2D,
      ignoreSubtitles2D,
      scanResult,
      sensitivity,
    ]
  );

  // Per-batch-item flagged deadframe counts (updates live when rules change!)
  const batchDeadCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const item of batchItems) {
      if (!item.scanResult) continue;
      const evals = evaluateScanFrames(
        item.scanResult,
        contentProfile,
        sensitivity,
        flagLightOnly,
        flagCameraOnly,
        ignoreMicro2D,
        ignoreSubtitles2D,
        item.manualOverrides
      );
      counts[item.id] = evals.filter((e) => e.isMarkedDead).length;
    }
    return counts;
  }, [
    batchItems,
    contentProfile,
    flagCameraOnly,
    flagLightOnly,
    ignoreMicro2D,
    ignoreSubtitles2D,
    sensitivity,
  ]);

  const stats = useMemo(() => {
    let flagged = 0;
    let dead = 0;
    let light = 0;
    let camera = 0;
    let cut = 0;
    let manual = 0;
    for (const item of evaluatedFrames) {
      if (item.isMarkedDead) flagged += 1;
      if (item.autoClass === "deadframe") dead += 1;
      else if (item.autoClass === "light_only") light += 1;
      else if (item.autoClass === "camera_only") camera += 1;
      else if (item.autoClass === "scene_cut") cut += 1;
      if (item.hasOverride) manual += 1;
    }
    return { flagged, dead, light, camera, cut, manual };
  }, [evaluatedFrames]);

  const flaggedIndices = useMemo(
    () => evaluatedFrames.filter((e) => e.isMarkedDead).map((e) => e.raw.frameIndex),
    [evaluatedFrames]
  );

  const filteredList = useMemo(() => {
    return evaluatedFrames.filter((e) => {
      if (listFilter === "flagged") return e.isMarkedDead;
      if (listFilter === "manual") return e.hasOverride;
      return e.autoClass === listFilter;
    });
  }, [evaluatedFrames, listFilter]);

  const safeFrame =
    scanResult && scanResult.totalFrames > 0
      ? Math.max(0, Math.min(scanResult.totalFrames - 1, currentFrame))
      : 0;
  const activeEval = evaluatedFrames[safeFrame] ?? null;
  const prevEval = safeFrame > 0 ? (evaluatedFrames[safeFrame - 1] ?? null) : null;
  const nextEval =
    scanResult && safeFrame + 1 < scanResult.totalFrames
      ? (evaluatedFrames[safeFrame + 1] ?? null)
      : null;
  const displayFrameIdx =
    compareMode === "prev" && safeFrame > 0
      ? safeFrame - 1
      : compareMode === "next" && scanResult && safeFrame + 1 < scanResult.totalFrames
        ? safeFrame + 1
        : safeFrame;

  // Lazy-extract preview JPEG on demand for frames beyond eager previewCount (long videos)
  useEffect(() => {
    if (!scanResult || !isTauri) return;
    if (displayFrameIdx < scanResult.previewCount) return;
    const key = `${scanResult.sessionId}:${displayFrameIdx}`;
    if (lazyRequestedRef.current.has(key)) return;

    lazyRequestedRef.current.add(key);
    setLoadingLazyFrame(true);
    void ensureDetectPreviewFrame(scanResult.sessionId, displayFrameIdx)
      .then(() => setPreviewRefreshNonce((n) => n + 1))
      .catch(() => {})
      .finally(() => setLoadingLazyFrame(false));
  }, [displayFrameIdx, isTauri, scanResult]);

  // Preload neighboring preview frames into browser memory for instant 0ms A/D stepping & playback
  useEffect(() => {
    if (!scanResult) return;
    const base = scanResult.previewBaseUrl;
    const lo = Math.max(0, safeFrame - 3);
    const hi = Math.min(scanResult.previewCount - 1, safeFrame + 8);
    for (let i = lo; i <= hi; i += 1) {
      const url = `${base}/${i}`;
      if (!preloadedSetRef.current.has(url)) {
        preloadedSetRef.current.add(url);
        const img = new Image();
        img.src = url;
      }
    }
  }, [safeFrame, scanResult]);

  // Playback loop at source FPS
  useEffect(() => {
    if (!isPlaying || !scanResult || scanResult.totalFrames <= 1) return;
    const intervalMs = Math.max(12, Math.round(1000 / Math.max(1, scanResult.sourceFps)));
    const id = window.setInterval(() => {
      setCurrentFrame((prev) => {
        if (prev + 1 >= scanResult.totalFrames) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [isPlaying, scanResult]);

  // Draw color-coded frame strip onto canvas in <1ms
  useEffect(() => {
    const canvas = stripCanvasRef.current;
    if (!canvas || !scanResult || evaluatedFrames.length === 0) return;

    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const height = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, width, height);
    const total = evaluatedFrames.length;
    const barW = Math.max(1.5 * dpr, width / total);

    for (let i = 0; i < total; i += 1) {
      const item = evaluatedFrames[i];
      const x = (i / total) * width;

      if (item.isMarkedDead) {
        ctx.fillStyle = "#d16e76";
        ctx.fillRect(x, 4 * dpr, barW, height - 8 * dpr);
      } else if (item.autoClass === "light_only") {
        ctx.fillStyle = "rgba(191, 160, 90, 0.72)";
        ctx.fillRect(x, height * 0.42, barW, height * 0.45);
      } else if (item.autoClass === "camera_only") {
        ctx.fillStyle = "rgba(107, 166, 200, 0.72)";
        ctx.fillRect(x, height * 0.42, barW, height * 0.45);
      } else if (item.autoClass === "scene_cut") {
        ctx.fillStyle = "#8cb0c7";
        ctx.fillRect(x, 0, Math.max(2 * dpr, barW), height);
      }

      if (item.hasOverride) {
        ctx.fillStyle = item.isMarkedDead ? "#f4f8fb" : "#56a881";
        ctx.fillRect(x, 0, Math.max(2.5 * dpr, barW), 3 * dpr);
      }
    }

    // Playhead line
    const phX = ((safeFrame + 0.5) / total) * width;
    ctx.fillStyle = "#f4f8fb";
    ctx.fillRect(phX - 1 * dpr, 0, 2 * dpr, height);
  }, [evaluatedFrames, safeFrame, scanResult]);

  const toggleManualFrame = useCallback(
    (frameIndex: number) => {
      if (!activeItem) return;
      if (frameIndex === 0) {
        showToast("Frame 0 is the reference anchor and stays active");
        return;
      }
      const target = evaluatedFrames[frameIndex];
      if (!target) return;
      const nextDead = !target.isMarkedDead;
      setBatchItems((prev) =>
        prev.map((item) => {
          if (item.id !== activeItem.id) return item;
          const copy = { ...item.manualOverrides };
          if (nextDead === target.autoMarkedDead) {
            delete copy[frameIndex];
          } else {
            copy[frameIndex] = nextDead;
          }
          return { ...item, manualOverrides: copy };
        })
      );
      showToast(
        nextDead
          ? `Frame #${frameIndex} marked as Deadframe (manual)`
          : `Frame #${frameIndex} restored to Active (manual)`
      );
    },
    [activeItem, evaluatedFrames, showToast]
  );

  const jumpFlagged = useCallback(
    (dir: -1 | 1) => {
      if (flaggedIndices.length === 0) {
        showToast("No flagged deadframes to jump to");
        return;
      }
      setIsPlaying(false);
      if (dir > 0) {
        const next = flaggedIndices.find((idx) => idx > safeFrame) ?? flaggedIndices[0];
        setCurrentFrame(next);
      } else {
        let prev = flaggedIndices[flaggedIndices.length - 1];
        for (let i = flaggedIndices.length - 1; i >= 0; i -= 1) {
          if (flaggedIndices[i] < safeFrame) {
            prev = flaggedIndices[i];
            break;
          }
        }
        setCurrentFrame(prev);
      }
    },
    [flaggedIndices, safeFrame, showToast]
  );

  const applyRoiToActiveClip = useCallback(
    async (nextRoi: DetectRoi | null) => {
      if (!activeItem || !scanResult || !isTauri || scanning || exporting || roiAnalyzing) return;
      setIsPlaying(false);
      setDrawingRoi(false);
      setDraftRoi(null);
      setRoiAnalyzing(true);
      const targetId = activeItem.id;
      const targetScan = scanResult;
      try {
        const res = await reanalyzeDetectRoi({
          sourcePath: targetScan.sourcePath,
          startSec: targetScan.startSec > 0.0001 ? targetScan.startSec : null,
          totalFrames: targetScan.totalFrames,
          sourceFps: targetScan.sourceFps,
          width: targetScan.width,
          height: targetScan.height,
          roi: nextRoi,
        });
        const updatedScan: DetectScanResult = {
          ...targetScan,
          roi: res.roi,
          frames: res.frames,
        };
        patchBatchItem(targetId, {
          scanResult: updatedScan,
          manualOverrides: {},
        });
        const evals = evaluateScanFrames(
          updatedScan,
          contentProfileRef.current,
          sensitivityRef.current,
          flagLightOnlyRef.current,
          flagCameraOnlyRef.current,
          ignoreMicro2DRef.current,
          ignoreSubtitles2DRef.current,
          {}
        );
        const deadCount = evals.filter((e) => e.isMarkedDead).length;
        showToast(
          res.roi
            ? tx(
                `Subject Focus applied in ${(res.elapsedMs / 1000).toFixed(2)}s (${deadCount} dead)`,
                `Kotak Fokus diterapkan dalam ${(res.elapsedMs / 1000).toFixed(2)}d (${deadCount} dead)`
              )
            : tx(
                `Restored full-frame analysis (${deadCount} dead)`,
                `Analisis frame penuh dipulihkan (${deadCount} dead)`
              )
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        showToast(tx("Focus Box analysis failed", "Analisis Kotak Fokus gagal"));
        onLog("error", `Detect Frame ROI failed (${activeItem.label}): ${msg}`);
      } finally {
        setRoiAnalyzing(false);
      }
    },
    [activeItem, exporting, isTauri, onLog, patchBatchItem, roiAnalyzing, scanResult, scanning, showToast, tx]
  );

  const handleRoiPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!drawingRoi || !previewBoxRef.current || roiAnalyzing) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    const rect = previewBoxRef.current.getBoundingClientRect();
    if (rect.width <= 4 || rect.height <= 4) return;
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    roiDragStartRef.current = { x, y };
    setDraftRoi({ x, y, width: 0, height: 0 });
  };

  const handleRoiPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!drawingRoi || !roiDragStartRef.current || !previewBoxRef.current) return;
    const rect = previewBoxRef.current.getBoundingClientRect();
    if (rect.width <= 4 || rect.height <= 4) return;
    const curX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const curY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const start = roiDragStartRef.current;
    setDraftRoi({
      x: Math.min(start.x, curX),
      y: Math.min(start.y, curY),
      width: Math.abs(curX - start.x),
      height: Math.abs(curY - start.y),
    });
  };

  const handleRoiPointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!roiDragStartRef.current) return;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // ignore if not captured
    }
    const start = roiDragStartRef.current;
    roiDragStartRef.current = null;
    if (!previewBoxRef.current) {
      setDraftRoi(null);
      return;
    }
    const rect = previewBoxRef.current.getBoundingClientRect();
    const curX = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const curY = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
    const nextBox: DetectRoi = {
      x: Math.min(start.x, curX),
      y: Math.min(start.y, curY),
      width: Math.abs(curX - start.x),
      height: Math.abs(curY - start.y),
    };
    if (nextBox.width < 0.05 || nextBox.height < 0.05) {
      setDraftRoi(null);
      showToast(tx("Drag a larger box over the character", "Seret kotak lebih besar pada area karakter"));
      return;
    }
    void applyRoiToActiveClip(nextBox);
  };

  // Keyboard shortcuts active ONLY when Detect Frame tab is visible
  useEffect(() => {
    if (!isActive) return;

    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName ?? "";
      if (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        target?.isContentEditable
      ) {
        return;
      }
      if (!scanResultRef.current) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;

      const key = event.key.toLowerCase();
      const total = scanResultRef.current.totalFrames;

      if (event.key === "Escape") {
        setDrawingRoi(false);
        setDraftRoi(null);
        roiDragStartRef.current = null;
      } else if (key === "r") {
        event.preventDefault();
        setIsPlaying(false);
        setDrawingRoi((v) => !v);
        setDraftRoi(null);
      } else if (key === "a" || event.key === "ArrowLeft") {
        event.preventDefault();
        setIsPlaying(false);
        if (event.shiftKey) {
          jumpFlagged(-1);
        } else {
          setCurrentFrame((c) => Math.max(0, c - 1));
        }
      } else if (key === "d" || event.key === "ArrowRight") {
        event.preventDefault();
        setIsPlaying(false);
        if (event.shiftKey) {
          jumpFlagged(1);
        } else {
          setCurrentFrame((c) => Math.min(total - 1, c + 1));
        }
      } else if (key === "j") {
        event.preventDefault();
        jumpFlagged(-1);
      } else if (key === "k") {
        event.preventDefault();
        jumpFlagged(1);
      } else if (key === "w") {
        event.preventDefault();
        setIsPlaying((p) => !p);
      } else if (key === "x" || event.code === "Space") {
        event.preventDefault();
        toggleManualFrame(safeFrame);
      } else if (key === "o") {
        event.preventDefault();
        setShowOverlay((v) => !v);
      } else if (key === "v" && !event.repeat) {
        event.preventDefault();
        setCompareMode("prev");
      } else if (key === "b" && !event.repeat) {
        event.preventDefault();
        setCompareMode("next");
      }
    };

    const onKeyUp = (event: KeyboardEvent) => {
      const k = event.key.toLowerCase();
      if (k === "v" || k === "b") {
        setCompareMode("none");
      }
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [isActive, jumpFlagged, safeFrame, toggleManualFrame]);

  const scrubStrip = (clientX: number) => {
    const el = stripContainerRef.current;
    if (!el || !scanResult || scanResult.totalFrames <= 1) return;
    const rect = el.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const idx = Math.min(scanResult.totalFrames - 1, Math.floor(frac * scanResult.totalFrames));
    setIsPlaying(false);
    setCurrentFrame(idx);
  };

  const handleStripPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    isScrubbingRef.current = true;
    scrubStrip(e.clientX);
  };
  const handleStripPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!isScrubbingRef.current) return;
    scrubStrip(e.clientX);
  };
  const handleStripPointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (isScrubbingRef.current) {
      e.currentTarget.releasePointerCapture(e.pointerId);
      isScrubbingRef.current = false;
    }
  };

  const handleExportCsv = () => {
    if (!scanResult || evaluatedFrames.length === 0) return;
    const header =
      "frame_index,timestamp_sec,auto_class,marked_dead,manual_override,residual_motion,peak_block_residual,camera_shift_px,camera_dx,camera_dy,luma_mad_pct,global_zncc";
    const rows = evaluatedFrames.map((e) =>
      [
        e.raw.frameIndex,
        e.raw.timestampSec.toFixed(4),
        e.autoClass,
        e.isMarkedDead ? "true" : "false",
        e.hasOverride ? "true" : "false",
        e.raw.residualMotion.toFixed(3),
        e.raw.peakBlockResidual.toFixed(3),
        e.raw.cameraShiftPx.toFixed(3),
        e.raw.cameraDx.toFixed(3),
        e.raw.cameraDy.toFixed(3),
        e.raw.lumaMadPct.toFixed(3),
        e.raw.globalZncc.toFixed(4),
      ].join(",")
    );
    const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${extractName(scanResult.sourcePath).replace(/\.[^.]+$/, "")}_detect_frames.csv`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("Exported frame analysis CSV");
  };

  // Exports either a single selected clip OR the entire batch queue (auto-scanning any unscanned items first!).
  const runExport = async (mode: "single" | "all") => {
    if (!isTauri || exporting || scanning) return;
    const targets =
      mode === "single"
        ? activeItem
          ? [activeItem]
          : []
        : batchItemsRef.current.filter((item) => item.status !== "done");
    const finalTargets =
      mode === "all" && targets.length === 0 ? batchItemsRef.current : targets;
    if (finalTargets.length === 0) return;

    batchCancelRef.current = false;
    setIsPlaying(false);
    setExporting(true);
    setExportProgress(null);

    let doneCount = 0;
    try {
      for (let i = 0; i < finalTargets.length; i += 1) {
        if (batchCancelRef.current) break;

        // Read freshest item state (in case manualOverrides or scanResult updated)
        const latest =
          batchItemsRef.current.find((b) => b.id === finalTargets[i].id) ?? finalTargets[i];
        setActiveClipId(latest.id);
        setCurrentFrame(0);

        let itemScan = latest.scanResult;
        if (!itemScan) {
          setBatchExportLabel(
            `Scanning ${i + 1}/${finalTargets.length}: ${latest.label}`
          );
          itemScan = await scanSingleItem(latest, true);
          if (!itemScan || batchCancelRef.current) continue;
        }

        const latestAfterScan =
          batchItemsRef.current.find((b) => b.id === latest.id) ?? latest;
        const evals = evaluateScanFrames(
          itemScan,
          contentProfileRef.current,
          sensitivityRef.current,
          flagLightOnlyRef.current,
          flagCameraOnlyRef.current,
          ignoreMicro2DRef.current,
          ignoreSubtitles2DRef.current,
          latestAfterScan.manualOverrides
        );
        const deadIndices = evals
          .filter((e) => e.isMarkedDead)
          .map((e) => e.raw.frameIndex);

        patchBatchItem(latest.id, { status: "exporting", errorMessage: null });
        setBatchExportLabel(
          finalTargets.length > 1
            ? `Exporting ${i + 1}/${finalTargets.length}: ${latest.label}`
            : `Exporting: ${latest.label}`
        );
        setExportProgress(null);

        try {
          const res = await exportDetectCleanedVideo({
            sourcePath: itemScan.sourcePath,
            startSec:
              latest.startSec ?? (itemScan.startSec > 0.0001 ? itemScan.startSec : null),
            endSec: latest.endSec ?? null,
            totalFrames: itemScan.totalFrames,
            deadFrameIndices: deadIndices,
            repairMode,
            outputDir,
            codec: exportCodec,
            audioMode: exportAudio,
            crf: exportCrf,
            targetHeight: exportTargetHeight,
            targetFps: exportTargetFps,
          });
          patchBatchItem(latest.id, {
            status: "done",
            exportResult: res,
            errorMessage: null,
          });
          doneCount += 1;
          onLog(
            "success",
            `Detect Frame exported ${extractName(res.outputPath)} (${res.repairedFrames} frames ${res.repairMode === "drop" ? "dropped" : "repaired"} via ${res.engineUsed})`
          );
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          if (msg.toLowerCase().includes("cancelled")) {
            patchBatchItem(latest.id, { status: "ready", errorMessage: null });
            batchCancelRef.current = true;
            break;
          }
          patchBatchItem(latest.id, { status: "error", errorMessage: msg });
          onLog("error", `Detect Frame export failed (${latest.label}): ${msg}`);
        }
      }

      if (batchCancelRef.current) {
        showToast(
          finalTargets.length > 1
            ? `Batch export cancelled (${doneCount}/${finalTargets.length} done)`
            : "Export cancelled"
        );
      } else if (finalTargets.length > 1) {
        showToast(`Batch export complete (${doneCount}/${finalTargets.length} videos)`);
      } else if (doneCount === 1) {
        showToast("Export complete");
      }
    } finally {
      setExporting(false);
      setBatchExportLabel(null);
      setExportProgress(null);
    }
  };

  const unscannedItems = useMemo(
    () => batchItems.filter((item) => !item.scanResult && item.status !== "scanning"),
    [batchItems]
  );
  const exportedPaths = useMemo(
    () =>
      batchItems
        .map((item) => item.exportResult?.outputPath ?? null)
        .filter((p): p is string => Boolean(p)),
    [batchItems]
  );

  const previewImgUrl = scanResult
    ? `${scanResult.previewBaseUrl}/${displayFrameIdx}${previewRefreshNonce ? `?r=${previewRefreshNonce}` : ""}`
    : "";

  const busy = scanning || exporting || roiAnalyzing;
  const activeRoi: DetectRoi | null = draftRoi ?? scanResult?.roi ?? null;

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto lg:flex-row lg:overflow-hidden">
      {/* Center Preview & Frame Strip Stage */}
      <section
        aria-label="Detect Frame visual verifier"
        className="flex min-w-0 shrink-0 flex-col overflow-hidden lg:min-h-0 lg:flex-1"
      >
        {/* Top Bar: 1 consistent non-wrapping row matching Clip Cutter */}
        <div
          className="frame-tick-ruler flex h-12 shrink-0 flex-nowrap items-center justify-between gap-2.5 border-b px-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex min-w-0 flex-1 items-center gap-2.5">
            <h1 className="font-display shrink-0 text-[16px] font-semibold tracking-[-0.015em]">
              Detect Frame
            </h1>
            {batchItems.length > 0 && (
              <span
                className="font-mono-tabular shrink-0 rounded-[4px] border px-2 py-0.5 text-[11px]"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-secondary)",
                }}
              >
                {batchItems.length} {batchItems.length === 1 ? "video" : tx("videos", "video")}
              </span>
            )}
            {scanResult && (
              <span
                className="font-mono-tabular min-w-0 truncate rounded-[4px] border px-2 py-0.5 text-[11px]"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-secondary)",
                }}
                title={scanResult.sourcePath}
              >
                {scanResult.width}x{scanResult.height} · {Number(scanResult.sourceFps.toFixed(3))}{" "}
                fps · {scanResult.totalFrames}f
                {activeItem && activeItem.startSec !== null && activeItem.endSec !== null
                  ? ` · Cut ${formatTimecode(activeItem.startSec)}-${formatTimecode(activeItem.endSec)}`
                  : ""}
              </span>
            )}
          </div>

          <div className="flex shrink-0 flex-nowrap items-center gap-2">
            {scanResult && (
              <>
                <button
                  type="button"
                  aria-pressed={showOverlay}
                  title={tx("Show camera pan vector and localized motion blocks (O)", "Tampilkan vektor kamera dan blok gerak lokal (O)")}
                  onClick={() => setShowOverlay((v) => !v)}
                  className="btn-quiet flex h-8 items-center gap-1.5 rounded-[7px] px-2.5 text-[11px] font-medium"
                  style={
                    showOverlay
                      ? { backgroundColor: "var(--bg-active)", color: "var(--accent-highlight)" }
                      : undefined
                  }
                >
                  {showOverlay ? <Eye size={13} /> : <EyeSlash size={13} />}
                  <span>Overlay</span>
                </button>

                {isTauri && (
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      disabled={busy}
                      aria-pressed={drawingRoi || Boolean(scanResult.roi)}
                      title={tx(
                        "Draw a Subject Focus box (ROI) over the character to ignore moving backgrounds like grass or rain (R)",
                        "Gambar Kotak Fokus Subjek (ROI) di area karakter agar background bergerak seperti rumput atau hujan diabaikan (R)"
                      )}
                      onClick={() => {
                        setIsPlaying(false);
                        setDrawingRoi((v) => !v);
                        setDraftRoi(null);
                      }}
                      className="btn-quiet flex h-8 items-center gap-1.5 rounded-[7px] px-2.5 text-[11px] font-medium"
                      style={
                        drawingRoi || scanResult.roi
                          ? {
                              backgroundColor: "var(--bg-active)",
                              borderColor: "var(--accent-highlight)",
                              color: "var(--accent-highlight)",
                            }
                          : undefined
                      }
                    >
                      <Crop size={13} aria-hidden="true" />
                      <span>
                        {drawingRoi
                          ? tx("Draw Box...", "Gambar Kotak...")
                          : tx("Focus Box [R]", "Kotak Fokus [R]")}
                      </span>
                    </button>

                    {scanResult.roi && (
                      <button
                        type="button"
                        disabled={busy}
                        title={tx("Clear Subject Focus box and restore full-frame detection", "Hapus Kotak Fokus dan kembalikan deteksi frame penuh")}
                        aria-label={tx("Reset Subject Focus box", "Reset Kotak Fokus")}
                        onClick={() => void applyRoiToActiveClip(null)}
                        className="btn-quiet flex h-8 w-8 items-center justify-center rounded-[7px]"
                      >
                        <X size={13} aria-hidden="true" />
                      </button>
                    )}
                  </div>
                )}

                <button
                  type="button"
                  disabled={safeFrame === 0}
                  onMouseDown={() => setCompareMode("prev")}
                  onMouseUp={() => setCompareMode("none")}
                  onMouseLeave={() => setCompareMode("none")}
                  title="Hold (or hold V key) to compare with previous frame (N-1)"
                  className="btn-quiet flex h-8 items-center gap-1 rounded-[7px] px-2 text-[11px] font-medium"
                  style={
                    compareMode === "prev"
                      ? { backgroundColor: "var(--bg-active)", color: "var(--text-primary)" }
                      : undefined
                  }
                >
                  <Swap size={13} />
                  <span>{tx("Prev [V]", "Sblm [V]")}</span>
                </button>

                <button
                  type="button"
                  disabled={!scanResult || safeFrame + 1 >= scanResult.totalFrames}
                  onMouseDown={() => setCompareMode("next")}
                  onMouseUp={() => setCompareMode("none")}
                  onMouseLeave={() => setCompareMode("none")}
                  title={tx("Hold (or hold B key) to compare with next frame (N+1)", "Tahan (atau tahan tombol B) untuk membandingkan dengan frame berikutnya (N+1)")}
                  className="btn-quiet flex h-8 items-center gap-1 rounded-[7px] px-2 text-[11px] font-medium"
                  style={
                    compareMode === "next"
                      ? { backgroundColor: "var(--bg-active)", color: "var(--text-primary)" }
                      : undefined
                  }
                >
                  <Swap size={13} />
                  <span>{tx("Next [B]", "Lanjut [B]")}</span>
                </button>
              </>
            )}

            <button
              type="button"
              disabled={busy || !isTauri}
              onClick={() => void handleOpenPicker()}
              className="btn-secondary flex h-8 shrink-0 items-center gap-1.5 rounded-[7px] px-2.5 text-[12px] font-medium"
            >
              {batchItems.length > 0 ? (
                <Plus size={14} aria-hidden="true" />
              ) : (
                <FolderOpen size={14} aria-hidden="true" />
              )}
              <span>
                {batchItems.length > 0
                  ? tx("Add Videos", "Tambah Video")
                  : tx("Open Videos", "Buka Video")}
              </span>
            </button>
          </div>
        </div>

        {/* Exact-Frame Video Preview Viewport */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            if (!isDragOver) setIsDragOver(true);
          }}
          onDragLeave={() => setIsDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragOver(false);
          }}
          className="relative flex min-h-[260px] flex-1 items-center justify-center overflow-hidden p-3"
          style={{
            backgroundColor: "var(--bg-viewport)",
            outline: isDragOver ? "2px dashed var(--accent-highlight)" : "none",
            outlineOffset: "-8px",
          }}
        >
          {scanning || activeItem?.status === "scanning" ? (
            <div className="flex w-full max-w-sm flex-col items-center gap-3 px-4 text-center">
              <SpinnerGap
                size={26}
                className="animate-spin"
                style={{ color: "var(--accent-highlight)" }}
              />
              <p className="text-[13px] font-medium" style={{ color: "var(--text-primary)" }}>
                {batchScanLabel ??
                  scanProgress?.message ??
                  tx(
                    "Analyzing camera motion, lighting & residual structure...",
                    "Menganalisis gerak kamera, cahaya & struktur frame..."
                  )}
              </p>
              <div
                className="h-1.5 w-full overflow-hidden rounded-full"
                style={{ backgroundColor: "var(--bg-surface)" }}
              >
                <div
                  className="h-full rounded-full transition-[width] duration-150"
                  style={{
                    width: `${Math.max(4, Math.min(100, scanProgress?.percent ?? 4))}%`,
                    backgroundColor: "var(--accent-highlight)",
                  }}
                />
              </div>
              <p className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
                {(scanProgress?.percent ?? 0).toFixed(1)}%
                {scanProgress && scanProgress.scanFps > 0
                  ? ` / ${scanProgress.scanFps.toFixed(0)} fps`
                  : ""}
                {scanProgress
                  ? ` · ${scanProgress.deadCount} dead · ${scanProgress.lightCount} light · ${scanProgress.cameraCount} cam`
                  : ""}
              </p>
              <button
                type="button"
                onClick={() => {
                  batchCancelRef.current = true;
                  void cancelDetectScan();
                }}
                className="btn-secondary mt-1 h-8 rounded-[6px] px-3 text-[12px] font-medium"
              >
                {tx("Cancel Scan", "Batalkan Pemindaian")}
              </button>
            </div>
          ) : activeItem?.errorMessage ? (
            <div
              role="alert"
              className="flex max-w-md flex-col items-center gap-2 rounded-[8px] border px-4 py-3 text-center text-[12px]"
              style={{
                backgroundColor: "var(--status-error-bg)",
                borderColor: "var(--status-error)",
                color: "var(--status-error)",
              }}
            >
              <span>{activeItem.errorMessage}</span>
              <button
                type="button"
                disabled={busy}
                onClick={() => void runBatchScan([activeItem])}
                className="btn-secondary h-7 rounded-[5px] px-2.5 text-[11px] font-medium"
              >
                {tx("Retry Scan", "Pindai Ulang")}
              </button>
            </div>
          ) : !scanResult ? (
            <div className="flex flex-col items-center px-6 py-10 text-center">
              <Scan size={36} style={{ color: "var(--text-muted)" }} aria-hidden="true" />
              <h2
                className="font-display mt-3 text-[16px] font-semibold"
                style={{ color: "#e4e8ee" }}
              >
                {activeItem
                  ? tx(`Ready to scan ${activeItem.label}`, `Siap memindai ${activeItem.label}`)
                  : tx(
                      "Detect deadframes accurately across one or multiple videos",
                      "Deteksi deadframe secara akurat untuk satu atau banyak video"
                    )}
              </h2>
              <p className="mt-1.5 max-w-md text-[12px]" style={{ color: "var(--text-muted)" }}>
                {activeItem
                  ? tx(
                      "Click Scan Now to inspect every frame of this clip with bidirectional prev/next verification.",
                      "Klik Pindai Sekarang untuk memeriksa tiap frame klip ini dengan verifikasi dua arah."
                    )
                  : tx(
                      "Drop or open multiple videos here, or send marked cuts directly from Clip Cutter with zero export. Every frame is separated into Deadframe, Light Only, Camera Only, and Active motion.",
                      "Seret atau buka beberapa video di sini, atau kirim potongan langsung dari Clip Cutter tanpa ekspor. Setiap frame dipisahkan menjadi Deadframe, Cahaya Saja, Kamera Saja, dan Gerak Aktif."
                    )}
              </p>
              {activeItem ? (
                <button
                  type="button"
                  disabled={!isTauri || busy}
                  onClick={() => void runBatchScan([activeItem])}
                  className="btn-primary mt-5 flex h-10 items-center gap-2 rounded-[7px] px-4 text-[13px] font-semibold"
                >
                  <Scan size={16} aria-hidden="true" />
                  <span>{tx("Scan Clip Now", "Pindai Klip Sekarang")}</span>
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!isTauri}
                  onClick={() => void handleOpenPicker()}
                  className="btn-primary mt-5 flex h-10 items-center gap-2 rounded-[7px] px-4 text-[13px] font-semibold"
                >
                  <FolderOpen size={16} aria-hidden="true" />
                  <span>{tx("Open Videos to Scan", "Buka Video untuk Dipindai")}</span>
                </button>
              )}
            </div>
          ) : (
            <div
              ref={previewBoxRef}
              onPointerDown={handleRoiPointerDown}
              onPointerMove={handleRoiPointerMove}
              onPointerUp={handleRoiPointerUp}
              onPointerCancel={handleRoiPointerUp}
              className={`relative flex max-h-full max-w-full items-center justify-center ${
                drawingRoi ? "cursor-crosshair touch-none" : ""
              }`}
            >
              <img
                src={previewImgUrl}
                alt={`Frame ${displayFrameIdx}`}
                draggable={false}
                onError={() => {
                  if (!scanResult || !isTauri) return;
                  const key = `err:${scanResult.sessionId}:${displayFrameIdx}`;
                  if (lazyRequestedRef.current.has(key)) return;
                  lazyRequestedRef.current.add(key);
                  setLoadingLazyFrame(true);
                  void ensureDetectPreviewFrame(scanResult.sessionId, displayFrameIdx)
                    .then(() => setPreviewRefreshNonce((n) => n + 1))
                    .catch(() => {})
                    .finally(() => setLoadingLazyFrame(false));
                }}
                className="max-h-[calc(100vh-270px)] max-w-full rounded-[4px] bg-black object-contain select-none"
              />

              {/* Subject Focus (ROI) Mask + Motion Residual & Camera Motion Vector SVG Overlay */}
              {compareMode === "none" && activeEval && (showOverlay || activeRoi) && (
                <svg
                  viewBox="0 0 1600 900"
                  preserveAspectRatio="none"
                  className="pointer-events-none absolute inset-0 h-full w-full"
                  aria-hidden="true"
                >
                  {activeRoi && activeRoi.width > 0.01 && activeRoi.height > 0.01 && (
                    <>
                      <defs>
                        <mask id="detect-roi-cutout">
                          <rect x={0} y={0} width={1600} height={900} fill="white" />
                          <rect
                            x={activeRoi.x * 1600}
                            y={activeRoi.y * 900}
                            width={activeRoi.width * 1600}
                            height={activeRoi.height * 900}
                            fill="black"
                          />
                        </mask>
                      </defs>
                      <rect
                        x={0}
                        y={0}
                        width={1600}
                        height={900}
                        fill="rgba(10, 13, 17, 0.56)"
                        mask="url(#detect-roi-cutout)"
                      />
                    </>
                  )}

                  {showOverlay && !draftRoi &&
                    activeEval.raw.hotBlocks.map((b) => {
                      const high = b.residual >= THRESHOLD_PROFILES[sensitivity].motionResidual;
                      const box = scanResult?.roi ?? null;
                      const rx = box ? box.x * 1600 : 0;
                      const ry = box ? box.y * 900 : 0;
                      const cw = (box ? box.width * 1600 : 1600) / 16;
                      const ch = (box ? box.height * 900 : 900) / 9;
                      const pad = Math.min(3, cw * 0.06, ch * 0.06);
                      return (
                        <rect
                          key={`${b.col}-${b.row}`}
                          x={rx + b.col * cw + pad}
                          y={ry + b.row * ch + pad}
                          width={Math.max(2, cw - pad * 2)}
                          height={Math.max(2, ch - pad * 2)}
                          rx={Math.min(6, pad * 2)}
                          fill={high ? "rgba(86, 168, 129, 0.16)" : "rgba(191, 160, 90, 0.12)"}
                          stroke={high ? "#56a881" : "#bfa05a"}
                          strokeWidth={box ? 2.2 : 3}
                        />
                      );
                    })}

                  {activeRoi && activeRoi.width > 0.01 && activeRoi.height > 0.01 && (
                    <rect
                      x={activeRoi.x * 1600}
                      y={activeRoi.y * 900}
                      width={activeRoi.width * 1600}
                      height={activeRoi.height * 900}
                      fill="none"
                      stroke="#6ba6c8"
                      strokeWidth={3}
                      strokeDasharray={draftRoi ? "10 6" : undefined}
                    />
                  )}

                  {showOverlay &&
                    !scanResult?.roi &&
                    activeEval.raw.cameraShiftPx >= THRESHOLD_PROFILES[sensitivity].cameraShiftPx && (
                      <g>
                        <line
                          x1={800}
                          y1={450}
                          x2={800 + Math.max(-240, Math.min(240, activeEval.raw.cameraDx * 26))}
                          y2={450 + Math.max(-180, Math.min(180, activeEval.raw.cameraDy * 26))}
                          stroke="#6ba6c8"
                          strokeWidth={5}
                          strokeLinecap="round"
                        />
                        <circle cx={800} cy={450} r={7} fill="#6ba6c8" />
                      </g>
                    )}
                </svg>
              )}

              {drawingRoi && (
                <div
                  className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 rounded-[6px] border px-3 py-1 text-[11px] font-medium"
                  style={{
                    backgroundColor: "rgba(17, 20, 24, 0.92)",
                    borderColor: "var(--accent-highlight)",
                    color: "var(--text-primary)",
                  }}
                >
                  {tx(
                    "Drag over the character to draw Subject Focus box · Esc to cancel",
                    "Seret pada area karakter untuk menggambar Kotak Fokus · Esc untuk batal"
                  )}
                </div>
              )}

              {roiAnalyzing && (
                <div
                  className="font-mono-tabular pointer-events-none absolute top-3 right-3 flex items-center gap-1.5 rounded-[6px] border px-2.5 py-1 text-[11px]"
                  style={{
                    backgroundColor: "rgba(17, 20, 24, 0.9)",
                    borderColor: "var(--accent-highlight)",
                    color: "var(--accent-highlight)",
                  }}
                >
                  <SpinnerGap size={12} className="animate-spin" />
                  <span>{tx("Focusing on subject...", "Memfokuskan pada subjek...")}</span>
                </div>
              )}

              {/* Live Frame Verdict Badge inside Viewport */}
              {activeEval && (
                <div
                  className="font-mono-tabular pointer-events-none absolute top-3 left-3 flex flex-wrap items-center gap-1.5 rounded-[6px] border px-2.5 py-1 text-[11px] font-medium"
                  style={{
                    backgroundColor: "rgba(17, 20, 24, 0.88)",
                    borderColor:
                      compareMode !== "none"
                        ? "var(--text-primary)"
                        : activeEval.isMarkedDead
                          ? "var(--status-error)"
                          : classColorVar(activeEval.autoClass),
                    color: "var(--text-primary)",
                  }}
                >
                  {compareMode === "prev" ? (
                    <span>PREVIOUS FRAME #{displayFrameIdx}</span>
                  ) : compareMode === "next" ? (
                    <span>NEXT FRAME #{displayFrameIdx}</span>
                  ) : (
                    <>
                      <span>Frame #{activeEval.raw.frameIndex}</span>
                      <span
                        className="rounded-[3px] px-1.5 py-0.5 text-[10px] font-semibold"
                        style={{
                          backgroundColor: activeEval.isMarkedDead
                            ? "var(--status-error-bg)"
                            : "var(--bg-active)",
                          color: activeEval.isMarkedDead
                            ? "var(--status-error)"
                            : classColorVar(activeEval.autoClass),
                        }}
                      >
                        {activeEval.isMarkedDead
                          ? "MARKED DEAD"
                          : classDisplayLabel(activeEval.autoClass).toUpperCase()}
                      </span>
                      {activeEval.hasOverride && (
                        <span
                          className="rounded-[3px] border px-1 py-0.5 text-[9px] uppercase"
                          style={{
                            borderColor: "var(--accent-highlight)",
                            color: "var(--accent-highlight)",
                          }}
                        >
                          Manual
                        </span>
                      )}
                    </>
                  )}
                </div>
              )}

              {loadingLazyFrame && (
                <div
                  className="font-mono-tabular pointer-events-none absolute right-3 bottom-3 flex items-center gap-1.5 rounded-[5px] border px-2 py-1 text-[11px]"
                  style={{
                    backgroundColor: "rgba(17, 20, 24, 0.88)",
                    borderColor: "var(--border-strong)",
                    color: "var(--text-secondary)",
                  }}
                >
                  <SpinnerGap size={12} className="animate-spin" />
                  <span>{tx("Loading frame...", "Memuat frame...")}</span>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Color-Coded Frame Strip & Manual Repair Controls */}
        <div
          className="flex shrink-0 flex-col gap-3 border-t px-4 py-3"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex flex-col gap-1.5">
            <div className="font-mono-tabular flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="flex items-center gap-2" style={{ color: "var(--text-primary)" }}>
                <span>
                  {activeEval ? formatTimecode(activeEval.raw.timestampSec) : "00:00.000"}
                </span>
                <span style={{ color: "var(--text-muted)" }}>
                  Frame {safeFrame} / {scanResult ? scanResult.totalFrames - 1 : 0}
                </span>
                {activeEval &&
                  activeEval.raw.cameraShiftPx >= THRESHOLD_PROFILES[sensitivity].cameraShiftPx && (
                    <span style={{ color: "var(--accent-highlight)" }}>
                      Cam ({activeEval.raw.cameraDx >= 0 ? "+" : ""}
                      {activeEval.raw.cameraDx.toFixed(1)}, {activeEval.raw.cameraDy >= 0 ? "+" : ""}
                      {activeEval.raw.cameraDy.toFixed(1)} px)
                    </span>
                  )}
              </span>

              <span className="flex items-center gap-2.5" style={{ color: "var(--text-muted)" }}>
                {toast && (
                  <span
                    role="status"
                    aria-live="polite"
                    className="rounded-[4px] border px-1.5 py-0.5 text-[10px] font-medium"
                    style={{
                      backgroundColor: "var(--bg-canvas)",
                      borderColor: "var(--accent-highlight)",
                      color: "var(--accent-highlight)",
                    }}
                  >
                    {toast}
                  </span>
                )}
                <span>
                  {stats.flagged} {tx("flagged", "ditandai")} / {scanResult?.totalFrames ?? 0} {tx("frames", "frame")}
                </span>
              </span>
            </div>

            <div
              ref={stripContainerRef}
              role="slider"
              aria-label="Frame timeline scrubber"
              aria-valuemin={0}
              aria-valuemax={Math.max(0, (scanResult?.totalFrames ?? 1) - 1)}
              aria-valuenow={safeFrame}
              tabIndex={0}
              onPointerDown={handleStripPointerDown}
              onPointerMove={handleStripPointerMove}
              onPointerUp={handleStripPointerUp}
              onPointerCancel={handleStripPointerUp}
              className="relative h-9 w-full cursor-ew-resize touch-none overflow-hidden rounded-[5px] border select-none"
              style={{
                backgroundColor: "var(--bg-canvas)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <canvas ref={stripCanvasRef} className="block h-full w-full" />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                disabled={!scanResult}
                onClick={() => setIsPlaying((p) => !p)}
                className="btn-secondary flex h-8 items-center gap-1.5 rounded-[6px] px-2.5 text-[12px] font-medium"
              >
                {isPlaying ? <Pause size={13} weight="fill" /> : <Play size={13} weight="fill" />}
                <span>{isPlaying ? tx("Pause", "Jeda") : tx("Play", "Putar")}</span>
                <kbd className="font-mono-tabular rounded-[3px] border px-1 text-[10px] opacity-75">
                  W
                </kbd>
              </button>

              <button
                type="button"
                disabled={!scanResult || flaggedIndices.length === 0}
                onClick={() => jumpFlagged(-1)}
                title={tx("Jump to previous flagged deadframe (J)", "Lompat ke deadframe sebelumnya (J)")}
                className="btn-quiet flex h-8 items-center gap-1 rounded-[6px] px-2 text-[12px] font-medium"
              >
                <CaretLeft size={13} />
                <span>{tx("Prev", "Sblm")}</span>
                <kbd className="font-mono-tabular rounded-[3px] border px-1 text-[10px] opacity-75">
                  J
                </kbd>
              </button>

              <button
                type="button"
                disabled={!scanResult || flaggedIndices.length === 0}
                onClick={() => jumpFlagged(1)}
                title={tx("Jump to next flagged deadframe (K)", "Lompat ke deadframe berikutnya (K)")}
                className="btn-quiet flex h-8 items-center gap-1 rounded-[6px] px-2 text-[12px] font-medium"
              >
                <span>{tx("Next", "Lanjut")}</span>
                <kbd className="font-mono-tabular rounded-[3px] border px-1 text-[10px] opacity-75">
                  K
                </kbd>
                <CaretRight size={13} />
              </button>

              <button
                type="button"
                disabled={!scanResult || safeFrame === 0}
                onClick={() => toggleManualFrame(safeFrame)}
                className="flex h-8 items-center gap-1.5 rounded-[6px] border px-3 text-[12px] font-semibold transition-colors"
                style={
                  activeEval?.isMarkedDead
                    ? {
                        backgroundColor: "var(--status-ready-bg)",
                        borderColor: "var(--status-ready)",
                        color: "var(--status-ready)",
                      }
                    : {
                        backgroundColor: "var(--status-error-bg)",
                        borderColor: "var(--status-error)",
                        color: "var(--status-error)",
                      }
                }
              >
                <span>
                  {activeEval?.isMarkedDead
                    ? tx("Restore to Active", "Pulihkan ke Aktif")
                    : tx("Mark as Deadframe", "Tandai Deadframe")}
                </span>
                <kbd className="font-mono-tabular rounded-[3px] border border-current/35 px-1 text-[10px]">
                  X
                </kbd>
              </button>
            </div>

            <p className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
              {tx(
                "A/D ±1f · J/K prev/next dead · X/Space toggle dead · V/B compare · R focus box · O overlay · W play",
                "A/D ±1f · J/K sblm/lanjut dead · X/Spasi tandai dead · V/B bandingkan · R kotak fokus · O overlay · W putar"
              )}
            </p>
          </div>
        </div>
      </section>

      {/* Right Inspector Panel: Batch Queue, Instant Tuning, Detected List, Repair Export */}
      <aside
        aria-label="Detect Frame batch queue, tuning and frame list"
        className="flex w-full shrink-0 flex-col border-t lg:min-h-0 lg:w-[368px] lg:border-t-0 lg:border-l"
        style={{
          backgroundColor: "var(--bg-surface)",
          borderColor: "var(--border-subtle)",
        }}
      >
        <div className="flex flex-1 flex-col gap-3.5 overflow-y-auto px-4 py-3.5 lg:min-h-0">
          {/* Batch Video / Cut Queue */}
          {batchItems.length > 0 && (
            <div className="flex shrink-0 flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <h2
                  className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("Batch Queue", "Antrean Batch")} ({batchItems.length})
                </h2>
                <div className="flex items-center gap-2">
                  {unscannedItems.length > 0 && (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void runBatchScan(unscannedItems)}
                      className="text-[11px] font-medium underline underline-offset-2"
                      style={{ color: "var(--accent-highlight)" }}
                    >
                      {tx("Scan All", "Pindai Semua")} ({unscannedItems.length})
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      setBatchItems([]);
                      setActiveClipId(null);
                      setCurrentFrame(0);
                    }}
                    className="text-[11px] underline underline-offset-2"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {tx("Clear", "Bersihkan")}
                  </button>
                </div>
              </div>

              <div
                className="max-h-36 divide-y overflow-y-auto rounded-[6px] border"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                {batchItems.map((item, idx) => {
                  const selected = item.id === activeItem?.id;
                  const deadCnt = batchDeadCounts[item.id];
                  return (
                    <div
                      key={item.id}
                      className="flex items-center justify-between gap-2 px-2.5 py-1.5"
                      style={{
                        backgroundColor: selected ? "var(--bg-active)" : "transparent",
                      }}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setIsPlaying(false);
                          setActiveClipId(item.id);
                          setCurrentFrame(0);
                        }}
                        className="min-w-0 flex-1 text-left"
                      >
                        <div className="flex items-center gap-1.5">
                          <span
                            className="font-mono-tabular shrink-0 text-[10px]"
                            style={{ color: "var(--text-muted)" }}
                          >
                            {String(idx + 1).padStart(2, "0")}
                          </span>
                          <span className="truncate text-[11px] font-medium">{item.label}</span>
                        </div>
                        <div
                          className="font-mono-tabular flex items-center gap-1.5 text-[10px]"
                          style={{ color: "var(--text-muted)" }}
                        >
                          {item.status === "scanning" && (
                            <span style={{ color: "var(--accent-highlight)" }}>
                              {tx("Scanning...", "Memindai...")}
                            </span>
                          )}
                          {item.status === "exporting" && (
                            <span style={{ color: "var(--accent-highlight)" }}>
                              {tx("Exporting...", "Mengekspor...")}
                            </span>
                          )}
                          {item.status === "queued" && <span>{tx("Queued", "Antri")}</span>}
                          {item.status === "error" && (
                            <span style={{ color: "var(--status-error)" }}>Error</span>
                          )}
                          {(item.status === "ready" || item.status === "done") && item.scanResult && (
                            <>
                              <span>{item.scanResult.totalFrames}f</span>
                              <span
                                style={{
                                  color:
                                    (deadCnt ?? 0) > 0
                                      ? "var(--status-error)"
                                      : "var(--status-ready)",
                                }}
                              >
                                {deadCnt ?? 0} dead
                              </span>
                              {item.scanResult.roi && (
                                <span style={{ color: "var(--accent-highlight)" }}>· ROI</span>
                              )}
                              {item.status === "done" && item.exportResult && (
                                <span style={{ color: "var(--status-ready)" }}>
                                  · {formatBytes(item.exportResult.sizeBytes)}
                                </span>
                              )}
                            </>
                          )}
                        </div>
                      </button>

                      <div className="flex shrink-0 items-center gap-1">
                        {item.status === "done" && item.exportResult && (
                          <>
                            <button
                              type="button"
                              title="Show exported video in Explorer"
                              onClick={() =>
                                void revealInExplorer(item.exportResult!.outputPath).catch(() => {})
                              }
                              className="btn-quiet flex h-6 w-6 items-center justify-center rounded-[4px]"
                            >
                              <FolderOpen size={11} />
                            </button>
                            <button
                              type="button"
                              title="Send to Render Studio"
                              onClick={() =>
                                onSendToRenderQueue([item.exportResult!.outputPath])
                              }
                              className="btn-quiet flex h-6 w-6 items-center justify-center rounded-[4px]"
                            >
                              <ArrowRight size={11} />
                            </button>
                          </>
                        )}
                        {!busy && (
                          <button
                            type="button"
                            aria-label={`Remove ${item.label} from batch`}
                            onClick={() => {
                              setBatchItems((prev) => {
                                const next = prev.filter((b) => b.id !== item.id);
                                if (activeItem?.id === item.id) {
                                  setActiveClipId(next[0]?.id ?? null);
                                  setCurrentFrame(0);
                                }
                                return next;
                              });
                            }}
                            className="btn-quiet flex h-6 w-6 items-center justify-center rounded-[4px]"
                          >
                            <Trash size={11} />
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Detection Tuning (instant 0ms re-classify across all batch clips) */}
          <div
            className="flex shrink-0 flex-col gap-2.5 border-t pt-3 first:border-t-0 first:pt-0"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="flex items-center justify-between">
              <h2
                className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Detection Rules", "Aturan Deteksi")}
              </h2>
              <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
                {tx("Instant update", "Update instan")}
              </span>
            </div>

            <div className="flex flex-col gap-1.5">
              <div
                role="group"
                aria-label="Content type profile"
                className="motiq-segmented grid grid-cols-2 gap-1"
              >
                {(
                  [
                    { id: "standard_3d", label: "3D / CGI" },
                    { id: "anime_2d", label: "2D / Anime" },
                  ] as Array<{ id: ContentProfile; label: string }>
                ).map((opt) => {
                  const active = contentProfile === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => selectContentProfile(opt.id)}
                      className="motiq-seg-btn h-7 text-[11px]"
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
              <p className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                {contentProfile === "anime_2d"
                  ? tx(
                      "Focuses on body, head, and cloth motion; filters lip-flap, held cel pans, and glow flicker.",
                      "Fokus pada gerak tubuh, kepala & rambut/baju; menyaring gerak mulut, pan kamera, dan flicker cahaya."
                    )
                  : tx(
                      "Frozen 3D / CGI rules for games, trailers, and live-action footage.",
                      "Aturan 3D / CGI untuk game, trailer, dan video live-action."
                    )}
              </p>
            </div>

            <div
              role="group"
              aria-label="Detection sensitivity preset"
              className="motiq-segmented grid grid-cols-3 gap-1"
            >
              {(
                [
                  { id: "strict", label: tx("Strict", "Ketat") },
                  { id: "balanced", label: tx("Balanced", "Seimbang") },
                  { id: "sensitive", label: tx("Aggressive", "Agresif") },
                ] as Array<{ id: SensitivityPreset; label: string }>
              ).map((opt) => {
                const active = sensitivity === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setSensitivity(opt.id)}
                    className="motiq-seg-btn h-7 text-[11px]"
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            {contentProfile === "anime_2d" && (
              <>
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <label htmlFor="det-ignore-micro" className="block text-[12px] font-medium">
                      {tx("Ignore Lip-Flap & Micro-Motion", "Abaikan Gerak Mulut & Gerak Mikro")}
                    </label>
                    <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                      {tx(
                        "Flags mouth-only and tiny blinks; keeps body, close-up face, and idle hair/cloth.",
                        "Tandai gerak mulut/kedip kecil sebagai deadframe; tetap jaga gerak tubuh, close-up wajah & rambut/baju."
                      )}
                    </p>
                  </div>
                  <Switch
                    id="det-ignore-micro"
                    checked={ignoreMicro2D}
                    onCheckedChange={setIgnoreMicro2D}
                  />
                </div>

                <div className="flex items-center justify-between gap-3">
                  <div>
                    <label htmlFor="det-ignore-sub" className="block text-[12px] font-medium">
                      {tx("Ignore Subtitle Text Band", "Abaikan Area Teks Subtitle")}
                    </label>
                    <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                      {tx(
                        "Ignores bottom hardsub changes when character pose is still.",
                        "Abaikan teks hardsub di bawah saat pose karakter sedang diam."
                      )}
                    </p>
                  </div>
                  <Switch
                    id="det-ignore-sub"
                    checked={ignoreSubtitles2D}
                    onCheckedChange={setIgnoreSubtitles2D}
                  />
                </div>
              </>
            )}

            <div className="flex items-center justify-between gap-3">
              <div>
                <label htmlFor="det-ignore-cam" className="block text-[12px] font-medium">
                  {tx("Keep Camera-Only Motion", "Pertahankan Gerak Kamera Saja")}
                </label>
                <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                  {tx(
                    `Camera pans/zooms while character is still (${stats.camera} frames).`,
                    `Kamera bergeser/zoom saat karakter diam (${stats.camera} frame).`
                  )}
                </p>
              </div>
              <Switch
                id="det-ignore-cam"
                checked={!flagCameraOnly}
                onCheckedChange={(keep) => setFlagCameraOnly(!keep)}
              />
            </div>

            <div className="flex items-center justify-between gap-3">
              <div>
                <label htmlFor="det-ignore-light" className="block text-[12px] font-medium">
                  {tx("Keep Sudden Light / Flash", "Pertahankan Cahaya / Flash Mendadak")}
                </label>
                <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                  {tx(
                    `Lighting or flash changed while pose stayed still (${stats.light} frames).`,
                    `Cahaya atau flash berubah saat pose tetap diam (${stats.light} frame).`
                  )}
                </p>
              </div>
              <Switch
                id="det-ignore-light"
                checked={!flagLightOnly}
                onCheckedChange={(keep) => setFlagLightOnly(!keep)}
              />
            </div>

            {isTauri && scanResult && (
              <div
                className="flex items-center justify-between gap-2.5 rounded-[6px] border px-2.5 py-2"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor:
                    drawingRoi || scanResult.roi
                      ? "var(--accent-highlight)"
                      : "var(--border-subtle)",
                }}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 text-[12px] font-medium">
                    <span>{tx("Subject Focus (ROI)", "Fokus Subjek (ROI)")}</span>
                    {scanResult.roi && (
                      <span
                        className="font-mono-tabular rounded-[3px] border px-1 py-0.5 text-[9px] font-semibold uppercase"
                        style={{
                          borderColor: "var(--accent-highlight)",
                          color: "var(--accent-highlight)",
                        }}
                      >
                        {Math.round(scanResult.roi.width * 100)}%x
                        {Math.round(scanResult.roi.height * 100)}%
                      </span>
                    )}
                  </div>
                  <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                    {scanResult.roi
                      ? tx(
                          "Only motion inside the box is measured; export stays full-frame.",
                          "Hanya gerak di dalam kotak yang diukur; export tetap frame penuh."
                        )
                      : tx(
                          "Optional box over the character to ignore moving grass, rain, or clouds.",
                          "Kotak opsional di area karakter untuk mengabaikan rumput, hujan, atau awan."
                        )}
                  </p>
                </div>
                <div className="flex shrink-0 items-center gap-1">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      setIsPlaying(false);
                      setDrawingRoi((v) => !v);
                      setDraftRoi(null);
                    }}
                    className="btn-quiet flex h-7 items-center gap-1 rounded-[6px] px-2 text-[11px] font-medium"
                    style={
                      drawingRoi || scanResult.roi
                        ? {
                            backgroundColor: "var(--bg-active)",
                            borderColor: "var(--accent-highlight)",
                            color: "var(--accent-highlight)",
                          }
                        : undefined
                    }
                  >
                    <Crop size={12} aria-hidden="true" />
                    <span>
                      {drawingRoi
                        ? tx("Cancel", "Batal")
                        : scanResult.roi
                          ? tx("Redraw", "Ubah")
                          : tx("Select", "Pilih")}
                    </span>
                  </button>
                  {scanResult.roi && (
                    <button
                      type="button"
                      disabled={busy}
                      title={tx(
                        "Reset ROI back to full-frame",
                        "Reset ROI kembali ke frame penuh"
                      )}
                      aria-label={tx("Reset ROI", "Reset ROI")}
                      onClick={() => void applyRoiToActiveClip(null)}
                      className="btn-quiet flex h-7 w-7 items-center justify-center rounded-[6px]"
                    >
                      <X size={12} aria-hidden="true" />
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Current Frame Telemetry Readout */}
          {activeEval && (
            <div
              className="grid shrink-0 grid-cols-2 gap-2 rounded-[6px] border p-2.5"
              style={{
                backgroundColor: "var(--bg-canvas)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <div>
                <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                  Subject Residual
                </div>
                <div className="font-mono-tabular text-[12px] font-semibold">
                  {activeEval.raw.residualMotion.toFixed(2)}{" "}
                  <span className="text-[10px] font-normal" style={{ color: "var(--text-muted)" }}>
                    (pk {activeEval.raw.peakBlockResidual.toFixed(1)})
                  </span>
                </div>
              </div>
              <div>
                <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                  Camera Shift
                </div>
                <div className="font-mono-tabular text-[12px] font-semibold">
                  {activeEval.raw.cameraShiftPx.toFixed(2)} px
                </div>
              </div>
              <div>
                <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                  Light Delta
                </div>
                <div className="font-mono-tabular text-[12px] font-semibold">
                  {activeEval.raw.lumaMadPct.toFixed(1)}%{" "}
                  <span className="text-[10px] font-normal" style={{ color: "var(--text-muted)" }}>
                    (blk {activeEval.raw.maxBlockLumaDeltaPct.toFixed(0)}%)
                  </span>
                </div>
              </div>
              <div>
                <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                  Structure ZNCC
                </div>
                <div className="font-mono-tabular text-[12px] font-semibold">
                  {activeEval.raw.globalZncc.toFixed(3)}
                </div>
              </div>
              <div
                className="col-span-2 flex items-center justify-between border-t pt-1.5 text-[10px]"
                style={{ borderColor: "var(--border-subtle)", color: "var(--text-muted)" }}
              >
                <span>
                  {contentProfile === "anime_2d"
                    ? "2D Motion Footprint"
                    : "Temporal Dip (Prev / Curr / Next)"}
                </span>
                {contentProfile === "anime_2d" ? (
                  <span className="font-mono-tabular" style={{ color: "var(--text-primary)" }}>
                    <strong>{activeEval.raw.activeBlocksSoft ?? 0}</strong> blk (cl{" "}
                    {activeEval.raw.largestClusterBlocks ?? 0} ·{" "}
                    {activeEval.raw.clusterSpanW ?? 0}x{activeEval.raw.clusterSpanH ?? 0}) ·{" "}
                    <strong>{(activeEval.raw.motionPixelPct ?? 0).toFixed(2)}%</strong> px
                  </span>
                ) : (
                  <span className="font-mono-tabular" style={{ color: "var(--text-primary)" }}>
                    {prevEval ? prevEval.raw.residualMotion.toFixed(2) : "--"} -&gt;{" "}
                    <strong>{activeEval.raw.residualMotion.toFixed(2)}</strong> -&gt;{" "}
                    {nextEval ? nextEval.raw.residualMotion.toFixed(2) : "--"}
                  </span>
                )}
              </div>
            </div>
          )}

          {/* Filterable Frame Review List */}
          <div
            className="flex min-h-0 flex-1 flex-col gap-2 border-t pt-3"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="flex items-center justify-between gap-2">
              <h2
                className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Frame Inspector", "Inspektor Frame")} ({filteredList.length})
              </h2>
              {stats.manual > 0 && activeItem && (
                <button
                  type="button"
                  onClick={() => {
                    patchBatchItem(activeItem.id, { manualOverrides: {} });
                    showToast("Cleared manual overrides for this clip");
                  }}
                  className="flex items-center gap-1 text-[11px] underline underline-offset-2"
                  style={{ color: "var(--accent-highlight)" }}
                >
                  <ArrowCounterClockwise size={11} />
                  <span>Reset {stats.manual}</span>
                </button>
              )}
            </div>

            <div className="flex flex-wrap gap-1">
              {(
                [
                  { id: "flagged", label: `Dead (${stats.flagged})`, color: "var(--status-error)" },
                  { id: "camera_only", label: `Cam (${stats.camera})`, color: "var(--accent-highlight)" },
                  { id: "light_only", label: `Light (${stats.light})`, color: "var(--status-warning)" },
                  { id: "scene_cut", label: `Cut (${stats.cut})`, color: "var(--status-cut)" },
                  { id: "manual", label: `Edited (${stats.manual})`, color: "var(--status-ready)" },
                ] as Array<{ id: FrameListFilter; label: string; color: string }>
              ).map((tab) => {
                const active = listFilter === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setListFilter(tab.id)}
                    className="font-mono-tabular rounded-[5px] border px-2 py-0.5 text-[10px] font-medium transition-colors"
                    style={{
                      backgroundColor: active ? "var(--bg-active)" : "var(--bg-canvas)",
                      borderColor: active ? tab.color : "var(--border-subtle)",
                      color: active ? tab.color : "var(--text-secondary)",
                    }}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>

            <div
              className="min-h-[110px] flex-1 divide-y overflow-y-auto rounded-[6px] border"
              style={{
                backgroundColor: "var(--bg-canvas)",
                borderColor: "var(--border-subtle)",
              }}
            >
              {!scanResult ? (
                <p className="px-3 py-6 text-center text-[11px]" style={{ color: "var(--text-muted)" }}>
                  {tx("Scan a clip to inspect detected frames.", "Pindai klip untuk memeriksa frame yang terdeteksi.")}
                </p>
              ) : filteredList.length === 0 ? (
                <p className="px-3 py-6 text-center text-[11px]" style={{ color: "var(--text-muted)" }}>
                  {tx("No frames in this category.", "Tidak ada frame pada kategori ini.")}
                </p>
              ) : (
                filteredList.slice(0, 400).map((item) => {
                  const selected = item.raw.frameIndex === safeFrame;
                  return (
                    <div
                      key={item.raw.frameIndex}
                      className="flex items-center justify-between gap-2 px-2.5 py-1.5"
                      style={{
                        backgroundColor: selected ? "var(--bg-active)" : "transparent",
                      }}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setIsPlaying(false);
                          setCurrentFrame(item.raw.frameIndex);
                        }}
                        className="min-w-0 flex-1 text-left"
                      >
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono-tabular text-[11px] font-semibold">
                            #{item.raw.frameIndex}
                          </span>
                          <span
                            className="font-mono-tabular text-[10px]"
                            style={{ color: "var(--text-muted)" }}
                          >
                            {formatTimecode(item.raw.timestampSec)}
                          </span>
                          <span
                            className="text-[10px] font-medium"
                            style={{ color: classColorVar(item.autoClass) }}
                          >
                            {classDisplayLabel(item.autoClass)}
                          </span>
                          {item.hasOverride && (
                            <span
                              className="text-[9px] uppercase"
                              style={{ color: "var(--accent-highlight)" }}
                            >
                              · Manual
                            </span>
                          )}
                        </div>
                        <div
                          className="font-mono-tabular truncate text-[10px]"
                          style={{ color: "var(--text-muted)" }}
                        >
                          res {item.raw.residualMotion.toFixed(1)} · cam{" "}
                          {item.raw.cameraShiftPx.toFixed(1)}px · light{" "}
                          {item.raw.lumaMadPct.toFixed(1)}%
                        </div>
                      </button>

                      {item.raw.frameIndex > 0 && (
                        <button
                          type="button"
                          onClick={() => toggleManualFrame(item.raw.frameIndex)}
                          className="btn-quiet shrink-0 rounded-[4px] px-2 py-0.5 text-[10px] font-medium"
                          style={{
                            color: item.isMarkedDead
                              ? "var(--status-ready)"
                              : "var(--status-error)",
                          }}
                        >
                          {item.isMarkedDead ? tx("Keep", "Jaga") : tx("Mark", "Tandai")}
                        </button>
                      )}
                    </div>
                  );
                })
              )}
              {filteredList.length > 400 && (
                <p className="px-3 py-2 text-center text-[10px]" style={{ color: "var(--text-muted)" }}>
                  Showing first 400 of {filteredList.length} frames (use J/K or timeline to inspect all).
                </p>
              )}
            </div>
          </div>
        </div>

        {/* Sticky Repair & Batch Export Footer */}
        <div
          className="flex shrink-0 flex-col gap-2 border-t px-4 py-3"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <div
            role="group"
            aria-label="Deadframe repair mode"
            className="motiq-segmented grid grid-cols-2 gap-1"
          >
            <button
              type="button"
              aria-pressed={repairMode === "interpolate"}
              onClick={() => setRepairMode("interpolate")}
              className="motiq-seg-btn h-7 text-[11px]"
              title={tx(
                "Replaces deadframes with AI-interpolated frames (keeps exact duration & audio sync)",
                "Mengganti deadframe dengan frame interpolasi AI (durasi & sinkronisasi audio tetap sama)"
              )}
            >
              {tx("Smooth Replace (AI)", "Ganti Halus (AI)")}
            </button>
            <button
              type="button"
              aria-pressed={repairMode === "drop"}
              onClick={() => setRepairMode("drop")}
              className="motiq-seg-btn h-7 text-[11px]"
              title={tx(
                "Drops deadframes completely to output unique frames only (audio muted)",
                "Menghapus deadframe sepenuhnya agar tersisa frame unik saja (audio dibisukan)"
              )}
            >
              {tx("Drop Deadframes", "Hapus Deadframe")}
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <select
              aria-label="Export video codec"
              value={exportCodec}
              onChange={(e) => setExportCodec(e.target.value as "h264" | "hevc" | "prores")}
              className="motiq-select h-8 min-w-0 rounded-[6px] px-2 text-[11px]"
            >
              <option value="h264">H.264 (MP4)</option>
              <option value="hevc">HEVC (MP4)</option>
              <option value="prores">ProRes 422 (MOV)</option>
            </select>
            <select
              aria-label="Export output resolution"
              value={String(exportTargetHeight)}
              onChange={(e) => setExportTargetHeight(Number(e.target.value) || 0)}
              className="motiq-select h-8 min-w-0 rounded-[6px] px-2 text-[11px]"
            >
              <option value="0">
                {scanResult
                  ? `${tx("Res: Orig", "Res: Asli")} (${scanResult.height}p)`
                  : tx("Res: Original", "Res: Asli")}
              </option>
              <option value="2160">2160p (4K)</option>
              <option value="1440">1440p (2K)</option>
              <option value="1080">1080p (Full HD)</option>
              <option value="720">720p (HD)</option>
              <option value="540">540p</option>
              {![0, 2160, 1440, 1080, 720, 540].includes(exportTargetHeight) && (
                <option value={String(exportTargetHeight)}>{exportTargetHeight}p</option>
              )}
            </select>
          </div>

          <div className="flex items-center gap-1.5">
            <select
              aria-label="Export quality CRF"
              disabled={exportCodec === "prores"}
              value={String(exportCrf)}
              onChange={(e) => setExportCrf(Number(e.target.value) || 16)}
              className="motiq-select h-8 w-[88px] shrink-0 rounded-[6px] px-2 text-[11px]"
            >
              <option value="14">CRF 14</option>
              <option value="16">CRF 16</option>
              <option value="18">CRF 18</option>
              <option value="22">CRF 22</option>
              {![14, 16, 18, 22].includes(exportCrf) && (
                <option value={String(exportCrf)}>CRF {exportCrf}</option>
              )}
            </select>
            <select
              aria-label="Export output FPS"
              value={String(exportTargetFps)}
              onChange={(e) => setExportTargetFps(Number(e.target.value) || 0)}
              className="motiq-select h-8 w-[96px] shrink-0 rounded-[6px] px-2 text-[11px]"
            >
              <option value="0">{tx("FPS: Orig", "FPS: Asli")}</option>
              <option value="23.976">23.976 fps</option>
              <option value="24">24 fps</option>
              <option value="30">30 fps</option>
              <option value="60">60 fps</option>
              {![0, 23.976, 24, 30, 60].includes(exportTargetFps) && (
                <option value={String(exportTargetFps)}>{exportTargetFps} fps</option>
              )}
            </select>
            <select
              aria-label="Export audio mode"
              disabled={repairMode === "drop"}
              value={repairMode === "drop" ? "mute" : exportAudio}
              onChange={(e) => setExportAudio(e.target.value as AudioMode)}
              className="motiq-select h-8 min-w-0 flex-1 rounded-[6px] px-2 text-[11px]"
            >
              <option value="copy">{tx("Copy", "Salin")}</option>
              <option value="encode_aac">AAC 192k</option>
              <option value="mute">{tx("Mute", "Bisu")}</option>
            </select>
            {isTauri && (
              <button
                type="button"
                aria-label="Choose export folder"
                title={outputDir || "Output folder (blank = next to source)"}
                onClick={async () => {
                  const dir = await pickDirectory();
                  if (dir) setOutputDir(dir);
                }}
                className="btn-secondary flex h-8 w-8 shrink-0 items-center justify-center rounded-[6px]"
                style={
                  outputDir
                    ? { borderColor: "var(--accent-highlight)", color: "var(--accent-highlight)" }
                    : undefined
                }
              >
                <FolderOpen size={13} aria-hidden="true" />
              </button>
            )}
          </div>

          {outputDir && (
            <div className="flex items-center justify-between gap-2 px-0.5 text-[10px]">
              <span
                className="font-mono-tabular truncate"
                style={{ color: "var(--text-muted)" }}
                title={outputDir}
              >
                Out: {outputDir}
              </span>
              <button
                type="button"
                onClick={() => setOutputDir("")}
                className="shrink-0 underline underline-offset-2"
                style={{ color: "var(--text-muted)" }}
              >
                Reset
              </button>
            </div>
          )}

          {exporting && (
            <div className="flex flex-col gap-1">
              <div
                className="h-1.5 w-full overflow-hidden rounded-full"
                style={{ backgroundColor: "var(--bg-canvas)" }}
              >
                <div
                  className="h-full rounded-full transition-[width] duration-150"
                  style={{
                    width: `${Math.max(4, Math.min(100, exportProgress?.percent ?? 4))}%`,
                    backgroundColor: "var(--accent-highlight)",
                  }}
                />
              </div>
              <p
                className="font-mono-tabular truncate text-[10px]"
                style={{ color: "var(--text-muted)" }}
              >
                {batchExportLabel ? `${batchExportLabel} · ` : ""}
                {exportProgress?.message ?? tx("Preparing export...", "Menyiapkan ekspor...")}
              </p>
            </div>
          )}

          <div className="flex gap-1.5">
            {exporting ? (
              <button
                type="button"
                onClick={() => {
                  batchCancelRef.current = true;
                  void cancelDetectExport();
                  void cancelDetectScan();
                }}
                className="btn-secondary flex h-9 flex-1 items-center justify-center gap-1.5 rounded-[6px] px-3 text-[12px] font-semibold"
                style={{ borderColor: "var(--status-error)", color: "var(--status-error)" }}
              >
                <SpinnerGap size={14} className="animate-spin" />
                <span>{tx("Cancel Export", "Batalkan Ekspor")}</span>
              </button>
            ) : batchItems.length > 1 ? (
              <>
                <button
                  type="button"
                  disabled={scanning || !isTauri}
                  onClick={() => void runExport("all")}
                  className="btn-primary flex h-9 flex-1 items-center justify-center gap-1.5 rounded-[6px] px-2.5 text-[12px] font-semibold"
                >
                  <Export size={14} aria-hidden="true" />
                  <span>
                    {repairMode === "interpolate"
                      ? tx(`Repair All (${batchItems.length})`, `Perbaiki Semua (${batchItems.length})`)
                      : tx(`Drop All (${batchItems.length})`, `Hapus Semua (${batchItems.length})`)}
                  </span>
                </button>
                <button
                  type="button"
                  disabled={!scanResult || scanning || !isTauri}
                  onClick={() => void runExport("single")}
                  title={tx("Export only the currently selected video", "Ekspor video yang sedang dipilih saja")}
                  className="btn-secondary flex h-9 items-center justify-center rounded-[6px] px-2.5 text-[11px] font-medium"
                >
                  {tx("This Clip", "Klip Ini")}
                </button>
              </>
            ) : (
              <button
                type="button"
                disabled={!scanResult || scanning || !isTauri}
                onClick={() => void runExport("single")}
                className="btn-primary flex h-9 flex-1 items-center justify-center gap-1.5 rounded-[6px] px-3 text-[12px] font-semibold"
              >
                <Export size={14} aria-hidden="true" />
                <span>
                  {repairMode === "interpolate"
                    ? tx(`Repair ${stats.flagged} Deadframes`, `Perbaiki ${stats.flagged} Deadframe`)
                    : tx(`Drop ${stats.flagged} Deadframes`, `Hapus ${stats.flagged} Deadframe`)}
                </span>
              </button>
            )}

            <button
              type="button"
              disabled={!scanResult}
              onClick={handleExportCsv}
              title="Export frame-by-frame analysis report for current clip as CSV"
              className="btn-secondary flex h-9 items-center justify-center gap-1 rounded-[6px] px-2.5 text-[11px] font-medium"
            >
              <DownloadSimple size={14} aria-hidden="true" />
              <span>CSV</span>
            </button>
          </div>

          {exportedPaths.length > 0 && (
            <button
              type="button"
              onClick={() => onSendToRenderQueue(exportedPaths)}
              className="btn-secondary flex h-8 w-full items-center justify-center gap-1.5 rounded-[6px] px-3 text-[11px] font-medium"
              style={{
                backgroundColor: "var(--status-ready-bg)",
                borderColor: "var(--status-ready)",
                color: "var(--status-ready)",
              }}
            >
              <CheckCircle size={13} weight="fill" aria-hidden="true" />
              <span>
                {tx(
                  `Send ${exportedPaths.length} ${exportedPaths.length === 1 ? "Repaired Video" : "Repaired Videos"} to Render Studio`,
                  `Kirim ${exportedPaths.length} Video Hasil Perbaikan ke Render Studio`
                )}
              </span>
              <ArrowRight size={12} aria-hidden="true" />
            </button>
          )}

          {!isTauri && (
            <p className="flex items-center gap-1 text-[10px]" style={{ color: "var(--text-muted)" }}>
              <WarningCircle size={12} />
              <span>Desktop runtime required for video scanning and export.</span>
            </p>
          )}
        </div>
      </aside>
    </div>
  );
}
