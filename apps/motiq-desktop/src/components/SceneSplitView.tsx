import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  ArrowCounterClockwise,
  ArrowRight,
  CaretLeft,
  CaretRight,
  Check,
  CheckCircle,
  Export,
  FilmSlate,
  FolderOpen,
  GitMerge,
  Pause,
  Play,
  Scan,
  Scissors,
  SpeakerHigh,
  SpeakerSlash,
  SpinnerGap,
  StopCircle,
  WarningCircle,
  X,
} from "@phosphor-icons/react";
import { Switch } from "@/components/ui/Switch";
import { useI18n } from "@/lib/i18n";
import {
  cancelSceneExport,
  cancelSceneScan,
  ensureSceneFrames,
  exportSelectedScenes,
  pickDirectory,
  pickVideoFile,
  prepareScenePreviewClip,
  refineSceneGops,
  resolveSceneTimeRange,
  revealInExplorer,
  scanVideoScenes,
  stopSceneScanKeep,
  subscribeSceneExportProgress,
  subscribeSceneLiveChunk,
  subscribeSceneScanProgress,
} from "@/lib/backend";
import type {
  ActivityLogEntry,
  AudioMode,
  DetectClipHandoff,
  SceneExportProgress,
  SceneExportResult,
  SceneFrameMetric,
  SceneScanMode,
  SceneScanProgress,
  SceneScanResult,
} from "@/types/motiq";

interface SceneSplitViewProps {
  isActive: boolean;
  droppedFile?: { path: string; seq: number } | null;
  onSendToDetectFrame: (clips: DetectClipHandoff[]) => void;
  onSendToRenderQueue: (paths: string[]) => void;
  onLog: (level: ActivityLogEntry["level"], message: string) => void;
  isTauri: boolean;
}

type SceneSensitivity = "strict" | "balanced" | "sensitive";
type SceneContentProfile = "standard_3d" | "anime_2d";

const CONTENT_PROFILE_STORAGE_KEY = "motiq.sceneSplit.contentProfile";

interface SceneProfile {
  cutThreshold: number;
  adaptiveRatio: number;
  aiCutThreshold: number;
}

const SCENE_PROFILES: Record<SceneSensitivity, SceneProfile> = {
  strict: { cutThreshold: 32.0, adaptiveRatio: 2.5, aiCutThreshold: 0.70 },
  balanced: { cutThreshold: 24.0, adaptiveRatio: 2.1, aiCutThreshold: 0.55 },
  sensitive: { cutThreshold: 17.5, adaptiveRatio: 1.8, aiCutThreshold: 0.38 },
};

interface ComputedScene {
  index: number;
  startFrame: number;
  endFrame: number;
  defaultStartFrame: number;
  defaultEndFrame: number;
  midFrame: number;
  thumbFrame: number;
  frameCount: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  confidence: number;
  edited: boolean;
}

function formatTimecode(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.000";
  const totalMs = Math.round(sec * 1000);
  const mins = Math.floor(totalMs / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

function parseTimeInput(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (/^\d+(\.\d+)?$/.test(trimmed)) {
    const v = Number(trimmed);
    return Number.isFinite(v) && v >= 0 ? v : null;
  }
  const parts = trimmed.split(":").map((p) => Number(p.trim()));
  if (parts.some((n) => !Number.isFinite(n) || n < 0)) return null;
  if (parts.length === 2) {
    return parts[0] * 60 + parts[1];
  }
  if (parts.length === 3) {
    return parts[0] * 3600 + parts[1] * 60 + parts[2];
  }
  return null;
}

function extractName(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

/**
 * Mirrors `motiq_vision::scene_split::segment_scenes` 1:1 for BOTH isolated profiles:
 * - `standard_3d`: Frozen 3D / CGI & live-action segmentation rules (zero changes).
 * - `anime_2d`: Dedicated 2D / Anime cel-animation rules (on-2s/on-3s cel pose-loop immunity,
 *   glow/aura flare immunity, exact fade-to-white cut landing, and stylized/OP hard-cut rescue).
 */
function segmentScenesFromMetrics(
  metrics: SceneFrameMetric[],
  profile: SceneProfile,
  contentProfile: SceneContentProfile,
  minSceneFrames: number,
  ignoreFlashes: boolean,
  detectDissolves: boolean,
  mergedCuts?: Set<number>,
  manualSplits?: Set<number>
): Array<{ index: number; startFrame: number; endFrame: number; confidence: number }> {
  const n = metrics.length;
  if (n === 0) return [];
  if (n === 1) {
    const fi = metrics[0].frameIndex;
    return [{ index: 1, startFrame: fi, endFrame: fi, confidence: 0 }];
  }

  const cutStarts: Array<{ pos: number; conf: number }> =
    contentProfile === "anime_2d"
      ? computeAnime2DCutStarts(metrics, profile, minSceneFrames, ignoreFlashes, detectDissolves)
      : computeStandard3DCutStarts(metrics, profile, minSceneFrames, ignoreFlashes, detectDissolves);

  // Apply user-requested manual scene merges (dropping cuts) and manual splits (inserting cuts)
  let effectiveCuts =
    mergedCuts && mergedCuts.size > 0
      ? cutStarts.filter(
          (entry, idx) => idx === 0 || !mergedCuts.has(metrics[entry.pos].frameIndex)
        )
      : [...cutStarts];

  if (manualSplits && manualSplits.size > 0) {
    const existingPos = new Set(effectiveCuts.map((e) => e.pos));
    for (const targetFrame of manualSplits) {
      // Binary search for `targetFrame` inside sorted `metrics[].frameIndex`
      let lo = 0;
      let hi = n - 1;
      let found = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        const mf = metrics[mid].frameIndex;
        if (mf === targetFrame) {
          found = mid;
          break;
        }
        if (mf < targetFrame) lo = mid + 1;
        else hi = mid - 1;
      }
      if (found > 0 && found < n && !existingPos.has(found)) {
        effectiveCuts.push({ pos: found, conf: 100 });
        existingPos.add(found);
      }
    }
    effectiveCuts.sort((a, b) => a.pos - b.pos);
  }

  return effectiveCuts.map((entry, idx) => {
    const startPos = entry.pos;
    const endPos =
      idx + 1 < effectiveCuts.length ? effectiveCuts[idx + 1].pos - 1 : n - 1;
    const startFrame = metrics[startPos].frameIndex;
    const endFrame = metrics[Math.max(startPos, endPos)].frameIndex;
    return {
      index: idx + 1,
      startFrame,
      endFrame: Math.max(startFrame, endFrame),
      confidence: entry.conf,
    };
  });
}

function computeStandard3DCutStarts(
  metrics: SceneFrameMetric[],
  profile: SceneProfile,
  minSceneFrames: number,
  ignoreFlashes: boolean,
  detectDissolves: boolean
): Array<{ pos: number; conf: number }> {
  const n = metrics.length;
  const cutStarts: Array<{ pos: number; conf: number }> = [{ pos: 0, conf: 0 }];
  const allBuf: number[] = [];
  const activeBuf: number[] = [];
  const strongThresh = Math.max(profile.cutThreshold * 2.25, 52.0);
  const dissolveThresh = Math.min(38.0, Math.max(22.0, profile.cutThreshold * 1.15));
  const minF = Math.max(1, minSceneFrames);
  const hasAi = metrics.some((m) => (m.aiCutProb ?? -1) >= 0);
  const aiThresh = Math.min(0.95, Math.max(0.15, profile.aiCutThreshold));

  const flashOrImpactSkipNext = (idx: number): number | null => {
    if (!ignoreFlashes) return null;
    const lo = Math.max(0, idx - 1);
    for (let k = lo; k <= idx; k += 1) {
      const mk = metrics[k];
      const explicitMarker = mk.isFlash || mk.isImpact || mk.isBlack;
      if (k !== idx && !explicitMarker) continue;
      const span = mk.flashSkipSpan ?? 0;
      if (span > 0) {
        const ok = explicitMarker
          ? mk.flashSkipCorr >= 0.56
          : mk.cutScore >= 16.0 && span <= 2
            ? mk.flashSkipCorr >= 0.72
            : mk.cutScore >= 16.0
              ? mk.flashSkipCorr >= 0.78
              : false;
        if (ok) return Math.max(idx + 1, k + span + 1);
      } else if (mk.isFlash && mk.flashSkipCorr >= 0.70) {
        return Math.max(idx + 1, k + 2);
      }
    }
    return null;
  };

  let i = 1;
  while (i < n) {
    const m = metrics[i];
    const lastStartPos = cutStarts[cutStarts.length - 1].pos;

    allBuf.length = 0;
    activeBuf.length = 0;
    const lo = Math.max(lastStartPos + 1, i - 18);
    for (let j = lo; j < i; j += 1) {
      const mj = metrics[j];
      if (!mj.isFlash && !mj.isImpact) {
        allBuf.push(mj.cutScore);
        if (mj.cutScore >= 1.2) {
          activeBuf.push(mj.cutScore);
        }
      }
    }
    const baseBuf =
      activeBuf.length >= 2 && activeBuf.length * 4 >= allBuf.length
        ? activeBuf
        : allBuf;
    let localBaseline = 0;
    if (baseBuf.length > 0) {
      baseBuf.sort((a, b) => a - b);
      localBaseline = baseBuf[Math.floor(baseBuf.length / 2)];
    }

    const adaptiveFloor = Math.max(
      localBaseline * profile.adaptiveRatio + 6.0,
      profile.cutThreshold
    );
    const minorPaletteMotion =
      m.spatialHistDiff < 18.0 &&
      m.chromaDiff < 8.0 &&
      m.lumaCorr >= 0.42 &&
      !m.isBlack &&
      !m.isFlash &&
      !m.isImpact;

    const aiCut = m.aiCutProb ?? -1;
    const aiTrans = m.aiTransProb ?? -1;

    if (hasAi && aiCut >= 0) {
      if (aiCut >= aiThresh) {
        let peakIdx = i;
        let peakProb = aiCut;
        let j = i + 1;
        while (j < n && (metrics[j].aiCutProb ?? -1) >= aiThresh * 0.55) {
          const pj = metrics[j].aiCutProb ?? 0;
          if (pj > peakProb) {
            peakProb = pj;
            peakIdx = j;
          }
          j += 1;
        }

        const pm = metrics[peakIdx];
        const isPureGradual =
          pm.cutScore < 12.0 &&
          ((pm.dissolveScore ?? 0) >= 20.0 || (pm.aiTransProb ?? 0) >= 0.65);
        if (isPureGradual && !detectDissolves) {
          i = j;
          continue;
        }

        const skipTo = flashOrImpactSkipNext(peakIdx);
        if (skipTo !== null) {
          i = Math.max(skipTo, j);
          continue;
        }

        if (peakIdx - lastStartPos >= minF && n - peakIdx >= minF) {
          cutStarts.push({ pos: peakIdx, conf: peakProb * 100.0 });
        }
        i = j;
        continue;
      }

      const transPeak = Math.max(aiTrans, metrics[i - 1].aiTransProb ?? -1);
      const aiBorderline = aiCut >= aiThresh * 0.35 && transPeak >= 0.32;
      const visionCalmJump =
        !minorPaletteMotion &&
        m.lumaCorr < 0.62 &&
        metrics[i - 1].cutScore < 22.0 &&
        m.cutScore >= adaptiveFloor;
      if (aiBorderline && visionCalmJump) {
        const skipTo = flashOrImpactSkipNext(i);
        if (skipTo !== null) {
          i = skipTo;
          continue;
        }
        if (i - lastStartPos >= minF && n - i >= minF) {
          cutStarts.push({ pos: i, conf: Math.max(aiCut * 100.0, m.cutScore) });
        }
        i += 1;
        continue;
      }

      const dScore = m.dissolveScore ?? 0;
      const isGradualDissolveCand =
        m.cutScore < 16.0 &&
        (dScore >= dissolveThresh || (aiTrans >= 0.72 && dScore >= 10.0));
      if (detectDissolves && isGradualDissolveCand) {
        const dVal = Math.max(aiTrans * 100.0, dScore);
        const dLo = Math.max(0, i - 16);
        const dHi = Math.min(n - 1, i + 16);
        let isPeak = true;
        let nearHardAi = false;
        for (let j = dLo; j <= dHi; j += 1) {
          if ((metrics[j].aiCutProb ?? -1) >= aiThresh) {
            nearHardAi = true;
            break;
          }
          const other = Math.max(
            (metrics[j].aiTransProb ?? 0) * 100.0,
            metrics[j].dissolveScore ?? 0
          );
          if (j < i && other >= dVal) {
            isPeak = false;
            break;
          }
          if (j > i && other > dVal) {
            isPeak = false;
            break;
          }
        }
        if (!nearHardAi && isPeak && i - lastStartPos >= minF && n - i >= minF) {
          cutStarts.push({ pos: i, conf: dVal });
        }
      }

      i += 1;
      continue;
    }

    const strongHardCut =
      m.cutScore >= 68.0 ||
      (m.cutScore >= strongThresh &&
        ((m.lumaCorr < 0.42 && m.spatialHistDiff >= 42.0) ||
          (m.chromaDiff >= 40.0 && m.spatialHistDiff >= 35.0)));

    const hardTriggered =
      !minorPaletteMotion && (m.cutScore >= adaptiveFloor || strongHardCut);

    if (hardTriggered) {
      const skipTo = flashOrImpactSkipNext(i);
      if (skipTo !== null) {
        i = skipTo;
        continue;
      }

      let peakIdx = i;
      let peakScore = m.cutScore;
      if (
        i + 1 < n &&
        metrics[i + 1].cutScore > peakScore * 1.08 &&
        metrics[i + 1].cutScore >= profile.cutThreshold
      ) {
        peakIdx = i + 1;
        peakScore = metrics[i + 1].cutScore;
      }

      if (peakIdx - lastStartPos >= minF && n - peakIdx >= minF) {
        cutStarts.push({ pos: peakIdx, conf: peakScore });
        i = peakIdx + 1;
      } else {
        i += 1;
      }
      continue;
    }

    const dScore = m.dissolveScore ?? 0;
    if (detectDissolves && dScore >= dissolveThresh) {
      const dLo = Math.max(0, i - 16);
      const dHi = Math.min(n - 1, i + 16);
      let isPeak = true;
      for (let j = dLo; j <= dHi; j += 1) {
        const other = metrics[j].dissolveScore ?? 0;
        if (j < i && other >= dScore) {
          isPeak = false;
          break;
        }
        if (j > i && other > dScore) {
          isPeak = false;
          break;
        }
      }
      if (isPeak && i - lastStartPos >= minF && n - i >= minF) {
        cutStarts.push({ pos: i, conf: dScore });
      }
    }

    i += 1;
  }

  return cutStarts;
}

/**
 * Dedicated 2D / Anime cel-animation cut detector (exact 1:1 mirror of Rust
 * `motiq_vision::scene_split::segment_scenes_anime_2d`, strictly isolated from 3D).
 */
function computeAnime2DCutStarts(
  metrics: SceneFrameMetric[],
  profile: SceneProfile,
  minSceneFrames: number,
  ignoreFlashes: boolean,
  detectDissolves: boolean
): Array<{ pos: number; conf: number }> {
  const n = metrics.length;
  const cutStarts: Array<{ pos: number; conf: number }> = [{ pos: 0, conf: 0 }];
  const allBuf: number[] = [];
  const activeBuf: number[] = [];
  const strongThresh = Math.max(profile.cutThreshold * 2.25, 52.0);
  const dissolveThresh = Math.min(34.0, Math.max(16.0, profile.cutThreshold * 0.90));
  const minF = Math.max(1, minSceneFrames);
  const hasAi = metrics.some((m) => (m.aiCutProb ?? -1) >= 0);
  const aiThresh = Math.min(0.95, Math.max(0.15, profile.aiCutThreshold));

  const flashOrImpactSkipNext = (idx: number, isPrimaryAi: boolean): number | null => {
    if (!ignoreFlashes) return null;
    // A) Forward burst check
    const lo = Math.max(0, idx - 1);
    for (let k = lo; k <= idx; k += 1) {
      const mk = metrics[k];
      const explicitMarker = mk.isFlash || mk.isImpact || mk.isBlack;
      if (k !== idx && !explicitMarker) continue;
      const span = mk.flashSkipSpan ?? 0;
      if (span > 0) {
        const ok =
          mk.isBlack && !mk.isFlash && !mk.isImpact
            ? mk.flashSkipCorr >= 0.64
            : explicitMarker
              ? mk.flashSkipCorr >= 0.56
              : mk.cutScore >= 16.0 && span <= 2
                ? mk.flashSkipCorr >= 0.72
                : mk.cutScore >= 16.0
                  ? mk.flashSkipCorr >= 0.78
                  : false;
        if (ok) return Math.max(idx + 1, k + span + 1);
      } else if (mk.isFlash && mk.flashSkipCorr >= 0.70) {
        return Math.max(idx + 1, k + 2);
      }
    }

    // B) Backward impact/flash recovery landing check
    const backLo = Math.max(0, idx - 8);
    for (let k = backLo; k < idx; k += 1) {
      const mk = metrics[k];
      const span = mk.flashSkipSpan ?? 0;
      if (span === 0 || k + span !== idx || mk.cutScore < 28.0) continue;
      const isOnlyBlack = mk.isBlack && !mk.isFlash && !mk.isImpact;
      let reqCorr: number;
      if (isOnlyBlack) {
        if (k > 0 && metrics[k - 1].isBlack) continue;
        reqCorr = 0.68;
      } else if (mk.isFlash || mk.isImpact) {
        reqCorr = 0.56;
      } else {
        reqCorr = isPrimaryAi ? 0.64 : 0.58;
      }
      if (mk.flashSkipCorr >= reqCorr) {
        return idx + 1;
      }
    }
    return null;
  };

  const isTransientBrightFlash = (idx: number): boolean => {
    if (!ignoreFlashes || idx <= 0 || idx + 1 >= n) return false;
    const m = metrics[idx];
    const pm = metrics[idx - 1];
    if (m.meanLuma >= 0.78 && m.meanLuma - pm.meanLuma >= 0.22) {
      let decays = m.meanLuma - metrics[idx + 1].meanLuma >= 0.10;
      if (!decays && idx + 2 < n) {
        decays = m.meanLuma - metrics[idx + 2].meanLuma >= 0.16;
      }
      if (decays) return true;
    }
    return false;
  };

  const isAnimeFalseSplit = (idx: number, aiProb: number, lastStartPos: number): boolean => {
    const pm = metrics[idx];
    const dScore = pm.dissolveScore ?? 0;
    const prevLu = idx > 0 ? metrics[idx - 1].meanLuma : pm.meanLuma;
    const deltaLu = Math.abs(pm.meanLuma - prevLu);

    const stepLo = Math.max(lastStartPos + 1, idx - 6);
    let prevMaxCs = 0;
    let prevMaxH = 0;
    for (let k = stepLo; k < idx; k += 1) {
      if (metrics[k].cutScore > prevMaxCs) prevMaxCs = metrics[k].cutScore;
      if (metrics[k].spatialHistDiff > prevMaxH) prevMaxH = metrics[k].spatialHistDiff;
    }

    // 1a) Exposure / glow / aura / fire-VFX flare inside ONE cel drawing
    if (aiProb < 0.82 && pm.lumaCorr >= 0.54 && pm.gradCorr >= 0.60 && dScore < 8.0) {
      const ongoingVfx =
        prevMaxCs >= 28.0 &&
        pm.cutScore <= prevMaxCs * 1.15 &&
        pm.spatialHistDiff <= prevMaxH * 1.15;
      if (deltaLu >= 0.16 || ongoingVfx) {
        return true;
      }
    }
    // 1b) Semi-transparent grey fog / veil / lighting darken over IDENTICAL cel drawing
    if (pm.gradCorr >= 0.72 && pm.lumaCorr >= 0.45 && pm.chromaDiff < 12.0 && dScore < 8.0) {
      return true;
    }
    // 2) Smooth non-dissolve VFX, fog pan, or premature mid-fade-to-white
    if (pm.cutScore < 16.0 && pm.lumaCorr >= 0.82 && pm.gradCorr >= 0.55 && dScore < 9.5) {
      return true;
    }
    // 3) 2D cel pose loop / head-snap / tentacle sweep over same painted background
    if (
      aiProb < 0.72 &&
      pm.cutScore >= 16.0 &&
      dScore < 8.0 &&
      !pm.isFlash &&
      !pm.isBlack &&
      !pm.isImpact &&
      pm.chromaDiff < 9.5 &&
      (pm.spatialHistDiff < 32.0 || pm.lumaCorr < 0.05)
    ) {
      return true;
    }
    // 4) Continuation inside an already bright whiteout flash
    if (
      aiProb < 0.65 &&
      idx > 0 &&
      pm.isFlash &&
      metrics[idx - 1].isFlash &&
      pm.chromaDiff < 20.0
    ) {
      return true;
    }
    // 5) Stepped 2D on-2s/on-3s zoom-in continuation inside the same shot
    if (
      aiProb < 0.65 &&
      pm.spatialHistDiff < 32.0 &&
      dScore < 8.0 &&
      !pm.isFlash &&
      !pm.isBlack &&
      !pm.isImpact &&
      prevMaxCs >= 28.0 &&
      pm.cutScore < prevMaxCs * 1.35 &&
      pm.spatialHistDiff <= prevMaxH
    ) {
      return true;
    }
    return false;
  };

  let i = 1;
  while (i < n) {
    const m = metrics[i];
    const lastStartPos = cutStarts[cutStarts.length - 1].pos;

    allBuf.length = 0;
    activeBuf.length = 0;
    const lo = Math.max(lastStartPos + 1, i - 18);
    for (let j = lo; j < i; j += 1) {
      const mj = metrics[j];
      if (!mj.isFlash && !mj.isImpact) {
        allBuf.push(mj.cutScore);
        if (mj.cutScore >= 1.5) {
          activeBuf.push(mj.cutScore);
        }
      }
    }
    const baseBuf = activeBuf.length >= 2 ? activeBuf : allBuf;
    let localBaseline = 0;
    if (baseBuf.length > 0) {
      baseBuf.sort((a, b) => a - b);
      localBaseline = baseBuf[Math.floor(baseBuf.length / 2)];
    }

    const adaptiveFloor = Math.max(
      localBaseline * profile.adaptiveRatio + 6.0,
      profile.cutThreshold
    );
    const prevM = metrics[i - 1];
    const prevCs = prevM.cutScore;
    const nextCs = i + 1 < n ? metrics[i + 1].cutScore : 0;

    const aiCut = m.aiCutProb ?? -1;
    const aiTrans = m.aiTransProb ?? -1;

    if (hasAi && aiCut >= 0) {
      if (aiCut >= aiThresh) {
        let peakIdx = i;
        let peakProb = aiCut;
        let j = i + 1;
        while (j < n && (metrics[j].aiCutProb ?? -1) >= aiThresh * 0.55) {
          const pj = metrics[j].aiCutProb ?? 0;
          if (pj > peakProb) {
            peakProb = pj;
            peakIdx = j;
          }
          j += 1;
        }

        const pm = metrics[peakIdx];
        const isPureGradual =
          pm.cutScore < 12.0 &&
          ((pm.dissolveScore ?? 0) >= 9.5 || (pm.aiTransProb ?? 0) >= 0.65);
        if (isPureGradual && !detectDissolves) {
          i = j;
          continue;
        }

        if (isAnimeFalseSplit(peakIdx, peakProb, lastStartPos)) {
          i = j;
          continue;
        }

        const skipTo = flashOrImpactSkipNext(peakIdx, true);
        if (skipTo !== null) {
          i = Math.max(skipTo, j);
          continue;
        }

        if (peakIdx - lastStartPos >= minF && n - peakIdx >= minF) {
          cutStarts.push({ pos: peakIdx, conf: peakProb * 100.0 });
        }
        i = j;
        continue;
      }

      let nearFutureAi = false;
      const futHi = Math.min(n, i + 4);
      for (let k = i + 1; k < futHi; k += 1) {
        const kAi = metrics[k].aiCutProb ?? -1;
        if (kAi >= aiThresh && !isAnimeFalseSplit(k, kAi, lastStartPos)) {
          nearFutureAi = true;
          break;
        }
      }

      const sharpEdge =
        prevCs < 28.0 ||
        nextCs < 24.0 ||
        prevM.isBlack ||
        prevM.isFlash ||
        m.cutScore >= 62.0;

      const animeHybridRescue =
        !nearFutureAi &&
        !isTransientBrightFlash(i) &&
        aiCut >= aiThresh * 0.36 &&
        m.cutScore >= Math.max(profile.cutThreshold * 1.85, 44.0) &&
        m.spatialHistDiff >= 35.0 &&
        m.chromaDiff >= 18.0 &&
        m.lumaCorr < 0.56 &&
        m.gradCorr < 0.30 &&
        sharpEdge &&
        !isAnimeFalseSplit(i, aiCut, lastStartPos);

      const transPeak = Math.max(aiTrans, prevM.aiTransProb ?? -1);
      const sakugaVeto =
        !prevM.isBlack &&
        !prevM.isFlash &&
        aiCut < 0.09 &&
        localBaseline >= 22.0 &&
        m.cutScore < localBaseline * 1.65 &&
        (prevCs >= 12.0 || nextCs >= 12.0);
      const animeExtremeVision =
        !nearFutureAi &&
        !sakugaVeto &&
        !isTransientBrightFlash(i) &&
        m.cutScore >= Math.max(profile.cutThreshold * 2.15, 52.0) &&
        m.spatialHistDiff >= 38.0 &&
        m.chromaDiff >= 24.0 &&
        ((m.lumaCorr < 0.22 && m.gradCorr < 0.16) ||
          (transPeak >= 0.45 && m.lumaCorr < 0.40 && m.gradCorr < 0.20) ||
          (m.chromaDiff >= 50.0 && m.spatialHistDiff >= 50.0 && m.gradCorr < 0.26)) &&
        (prevCs < 28.0 || nextCs < 22.0 || prevM.isBlack || prevM.isFlash) &&
        !isAnimeFalseSplit(i, aiCut, lastStartPos);

      const aiBorderline = aiCut >= aiThresh * 0.35 && transPeak >= 0.32;
      const visionCalmJump =
        !nearFutureAi &&
        m.spatialHistDiff >= 24.0 &&
        m.chromaDiff >= 14.0 &&
        m.lumaCorr < 0.55 &&
        prevCs < 20.0 &&
        m.cutScore >= adaptiveFloor &&
        !isAnimeFalseSplit(i, aiCut, lastStartPos);

      const animeNearThreshCalm =
        !nearFutureAi &&
        aiCut >= aiThresh * 0.88 &&
        transPeak >= 0.25 &&
        prevCs < 6.0 &&
        nextCs < 6.0 &&
        m.cutScore >= Math.max(profile.cutThreshold * 1.25, 30.0) &&
        m.spatialHistDiff >= 40.0 &&
        m.chromaDiff >= 10.5 &&
        !isAnimeFalseSplit(i, aiCut, lastStartPos);

      if (
        animeHybridRescue ||
        animeExtremeVision ||
        (aiBorderline && visionCalmJump) ||
        animeNearThreshCalm
      ) {
        const skipTo = flashOrImpactSkipNext(i, false);
        if (skipTo !== null) {
          i = skipTo;
          continue;
        }
        if (i - lastStartPos >= minF && n - i >= minF) {
          cutStarts.push({ pos: i, conf: Math.max(aiCut * 100.0, m.cutScore) });
        }
        i += 1;
        continue;
      }

      const dScore = m.dissolveScore ?? 0;
      const isGradualDissolveCand =
        m.cutScore < 14.0 &&
        (dScore >= dissolveThresh || (aiTrans >= 0.72 && dScore >= 9.5));
      if (detectDissolves && isGradualDissolveCand) {
        const dVal = Math.max(aiTrans * 100.0, dScore);
        const dLo = Math.max(0, i - 16);
        const dHi = Math.min(n - 1, i + 16);
        let isPeak = true;
        let nearHardAi = false;
        for (let j = dLo; j <= dHi; j += 1) {
          const jAi = metrics[j].aiCutProb ?? -1;
          if (jAi >= aiThresh && !isAnimeFalseSplit(j, jAi, lastStartPos)) {
            nearHardAi = true;
            break;
          }
          const other = Math.max(
            (metrics[j].aiTransProb ?? 0) * 100.0,
            metrics[j].dissolveScore ?? 0
          );
          if (j < i && other >= dVal) {
            isPeak = false;
            break;
          }
          if (j > i && other > dVal) {
            isPeak = false;
            break;
          }
        }
        if (!nearHardAi && isPeak && i - lastStartPos >= minF && n - i >= minF) {
          cutStarts.push({ pos: i, conf: dVal });
        }
      }

      i += 1;
      continue;
    }

    const deltaLu = Math.abs(m.meanLuma - prevM.meanLuma);
    const minorAnimeMotion =
      (m.spatialHistDiff < 22.0 && m.chromaDiff < 11.0) ||
      (m.lumaCorr >= 0.54 && m.gradCorr >= 0.60 && (deltaLu >= 0.16 || m.chromaDiff < 12.0)) ||
      (m.chromaDiff < 9.5 &&
        m.spatialHistDiff < 32.0 &&
        !m.isBlack &&
        !m.isFlash &&
        !m.isImpact);

    const strongHardCut =
      m.cutScore >= 68.0 ||
      (m.cutScore >= strongThresh &&
        ((m.lumaCorr < 0.40 && m.spatialHistDiff >= 38.0 && m.chromaDiff >= 18.0) ||
          (m.chromaDiff >= 36.0 && m.spatialHistDiff >= 34.0)));

    const hardTriggered =
      !minorAnimeMotion && (m.cutScore >= adaptiveFloor || strongHardCut);

    if (hardTriggered) {
      const skipTo = flashOrImpactSkipNext(i, false);
      if (skipTo !== null) {
        i = skipTo;
        continue;
      }

      let peakIdx = i;
      let peakScore = m.cutScore;
      if (
        i + 1 < n &&
        metrics[i + 1].cutScore > peakScore * 1.08 &&
        metrics[i + 1].cutScore >= profile.cutThreshold
      ) {
        peakIdx = i + 1;
        peakScore = metrics[i + 1].cutScore;
      }

      if (peakIdx - lastStartPos >= minF && n - peakIdx >= minF) {
        cutStarts.push({ pos: peakIdx, conf: peakScore });
        i = peakIdx + 1;
      } else {
        i += 1;
      }
      continue;
    }

    const dScore = m.dissolveScore ?? 0;
    if (detectDissolves && dScore >= dissolveThresh) {
      const dLo = Math.max(0, i - 16);
      const dHi = Math.min(n - 1, i + 16);
      let isPeak = true;
      for (let j = dLo; j <= dHi; j += 1) {
        const other = metrics[j].dissolveScore ?? 0;
        if (j < i && other >= dScore) {
          isPeak = false;
          break;
        }
        if (j > i && other > dScore) {
          isPeak = false;
          break;
        }
      }
      if (isPeak && i - lastStartPos >= minF && n - i >= minF) {
        cutStarts.push({ pos: i, conf: dScore });
      }
    }

    i += 1;
  }

  return cutStarts;
}

function findNearestReadyInRange(
  sortedReady: number[],
  startFrame: number,
  endFrame: number,
  target: number
): number | null {
  if (sortedReady.length === 0) return null;
  let lo = 0;
  let hi = sortedReady.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sortedReady[mid] < startFrame) lo = mid + 1;
    else hi = mid;
  }
  let best: number | null = null;
  let bestDist = Infinity;
  for (let i = lo; i < sortedReady.length && sortedReady[i] <= endFrame; i += 1) {
    const f = sortedReady[i];
    const dist = Math.abs(f - target);
    if (dist < bestDist) {
      bestDist = dist;
      best = f;
    }
  }
  return best;
}

export function SceneSplitView({
  isActive,
  droppedFile,
  onSendToDetectFrame,
  onSendToRenderQueue,
  onLog,
  isTauri,
}: SceneSplitViewProps) {
  const { tx } = useI18n();
  const [scanResult, setScanResult] = useState<SceneScanResult | null>(null);
  const [scanning, setScanning] = useState(false);
  const [scanProgress, setScanProgress] = useState<SceneScanProgress | null>(null);
  const [scanError, setScanError] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  // Default to "full" (Exact Live Streaming: zero missed clips, zero merged scenes, 0ms RAM thumbs!)
  const [scanMode, setScanMode] = useState<SceneScanMode>("full");
  const [rangeStartText, setRangeStartText] = useState<string>("");
  const [rangeEndText, setRangeEndText] = useState<string>("");
  const [sensitivity, setSensitivity] = useState<SceneSensitivity>("balanced");
  const [contentProfile, setContentProfile] = useState<SceneContentProfile>(() => {
    try {
      const saved = window.localStorage.getItem(CONTENT_PROFILE_STORAGE_KEY);
      return saved === "anime_2d" ? "anime_2d" : "standard_3d";
    } catch {
      return "standard_3d";
    }
  });
  const [minDurationSec, setMinDurationSec] = useState<number>(0.25);
  const [ignoreFlashes, setIgnoreFlashes] = useState<boolean>(true);
  const [detectDissolves, setDetectDissolves] = useState<boolean>(true);
  const [mergedCuts, setMergedCuts] = useState<Set<number>>(new Set());
  const [manualSplits, setManualSplits] = useState<Set<number>>(new Set());

  // Selection, active focus, & boundary nudges keyed by immutable `defaultStartFrame`
  // so merging or splitting clips NEVER shifts checkmarks or trims onto neighboring scenes!
  const [selectedStarts, setSelectedStarts] = useState<Set<number>>(new Set());
  const [activeStartFrame, setActiveStartFrame] = useState<number | null>(null);
  const [boundOverrides, setBoundOverrides] = useState<
    Record<number, { startFrame: number; endFrame: number }>
  >({});
  const [readyFrames, setReadyFrames] = useState<Set<number>>(new Set());
  const [readyFramesVersion, setReadyFramesVersion] = useState(0);
  const [refiningScout, setRefiningScout] = useState(false);
  const [peekStartPrev, setPeekStartPrev] = useState(false);
  const [peekEndNext, setPeekEndNext] = useState(false);

  // Instant on-demand Scene Preview player state (always starts muted unless user clicks unmute)
  const [previewOpen, setPreviewOpen] = useState(false);
  const [previewPaused, setPreviewPaused] = useState(false);
  const [previewMuted, setPreviewMuted] = useState(true);
  const [previewRelSec, setPreviewRelSec] = useState(0);
  const [previewFallbackUrl, setPreviewFallbackUrl] = useState<string | null>(null);
  const [previewForceFallback, setPreviewForceFallback] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const previewVideoRef = useRef<HTMLVideoElement | null>(null);

  // Export settings
  const [codec, setCodec] = useState<"h264" | "hevc" | "prores">("h264");
  const [crf, setCrf] = useState<number>(16);
  const [targetFps, setTargetFps] = useState<number>(0);
  const [targetHeight, setTargetHeight] = useState<number>(0);
  const [audioMode, setAudioMode] = useState<AudioMode>("copy");
  const [outputDir, setOutputDir] = useState<string>("");
  const [exporting, setExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState<SceneExportProgress | null>(null);
  const [lastExport, setLastExport] = useState<SceneExportResult | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const lastDropSeqRef = useRef(0);
  const toastTimerRef = useRef<number | null>(null);
  const requestedFramesRef = useRef<Set<string>>(new Set());
  const refinedScoutKeysRef = useRef<Set<string>>(new Set());

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToast(null), 2600);
  }, []);

  const mergeReadyFrames = useCallback((frames: number[]) => {
    if (frames.length === 0) return;
    setReadyFrames((prev) => {
      let changed = false;
      const next = new Set(prev);
      for (const f of frames) {
        if (!next.has(f)) {
          next.add(f);
          changed = true;
        }
      }
      return changed ? next : prev;
    });
    setReadyFramesVersion((v) => v + 1);
  }, []);

  useEffect(() => {
    if (!isTauri) return;
    let disposed = false;
    let unScan: (() => void) | undefined;
    let unLive: (() => void) | undefined;
    let unExp: (() => void) | undefined;

    subscribeSceneScanProgress((ev) => {
      if (!disposed) setScanProgress(ev);
    })
      .then((fn) => {
        if (disposed) fn();
        else unScan = fn;
      })
      .catch(() => {});

    subscribeSceneLiveChunk((chunk) => {
      if (disposed) return;
      if (chunk.cachedThumbs.length > 0) {
        mergeReadyFrames(chunk.cachedThumbs);
      }
      setScanResult((prev) => {
        if (prev && prev.sessionId === chunk.sessionId) {
          return {
            ...prev,
            metrics: [...prev.metrics, ...chunk.metricsChunk],
          };
        }
        return {
          sessionId: chunk.sessionId,
          sourcePath: chunk.sourcePath,
          durationSec: chunk.durationSec,
          sourceFps: chunk.sourceFps,
          width: chunk.width,
          height: chunk.height,
          codecName: chunk.codecName,
          totalFrames: chunk.totalFrames,
          previewBaseUrl: chunk.previewBaseUrl,
          videoStreamUrl: chunk.videoStreamUrl,
          elapsedMs: 0,
          hasExactPts: chunk.hasExactPts,
          scanMode: chunk.scanMode,
          engineLabel: chunk.engineLabel,
          isKeyframeScout: false,
          keyframeIndices: [],
          rangeStartFrame: chunk.rangeStartFrame,
          rangeEndFrame: chunk.rangeEndFrame,
          cachedThumbs: chunk.cachedThumbs,
          stoppedEarly: false,
          metrics: chunk.metricsChunk,
        };
      });
    })
      .then((fn) => {
        if (disposed) fn();
        else unLive = fn;
      })
      .catch(() => {});

    subscribeSceneExportProgress((ev) => {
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
      unLive?.();
      unExp?.();
      if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    };
  }, [isTauri, mergeReadyFrames]);

  const runScan = useCallback(
    async (
      path: string,
      opts?: { mode?: SceneScanMode; startSec?: number | null; endSec?: number | null }
    ) => {
      if (!isTauri) {
        setScanError("Scene Split requires the Motiq desktop app.");
        return;
      }
      const activeMode = opts?.mode ?? scanMode;
      const startSec =
        opts && "startSec" in opts ? opts.startSec : parseTimeInput(rangeStartText);
      const endSec = opts && "endSec" in opts ? opts.endSec : parseTimeInput(rangeEndText);

      setScanning(true);
      setScanError(null);
      setScanProgress(null);
      setScanResult(null);
      setLastExport(null);
      setBoundOverrides({});
      setMergedCuts(new Set());
      setManualSplits(new Set());
      setReadyFrames(new Set());
      setSelectedStarts(new Set());
      setActiveStartFrame(null);
      setPreviewOpen(false);
      setPreviewMuted(true);
      setPreviewFallbackUrl(null);
      setPreviewForceFallback(false);
      setPreviewError(null);
      requestedFramesRef.current.clear();
      refinedScoutKeysRef.current.clear();

      try {
        const res = await scanVideoScenes({
          sourcePath: path,
          scanMode: activeMode,
          rangeStartSec: startSec,
          rangeEndSec: endSec,
        });
        setScanResult(res);
        if (res.cachedThumbs.length > 0) {
          mergeReadyFrames(res.cachedThumbs);
        }
        const minF = Math.max(2, Math.round(minDurationSec * res.sourceFps));
        const finalScenes = segmentScenesFromMetrics(
          res.metrics,
          SCENE_PROFILES[sensitivity],
          contentProfile,
          minF,
          ignoreFlashes,
          detectDissolves
        );
        showToast(
          res.stoppedEarly
            ? `Kept ${finalScenes.length} exact scenes (${(res.elapsedMs / 1000).toFixed(1)}s)`
            : `Found ${finalScenes.length} scenes in ${(res.elapsedMs / 1000).toFixed(1)}s`
        );
        onLog(
          "info",
          `Scene Split (${res.engineLabel}) scanned ${extractName(path)}: ${finalScenes.length} scenes in ${(res.elapsedMs / 1000).toFixed(1)}s`
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (msg.toLowerCase().includes("cancelled")) {
          showToast("Scene scan cancelled");
        } else {
          setScanError(msg);
          onLog("error", `Scene Split failed: ${msg}`);
        }
      } finally {
        setScanning(false);
        setScanProgress(null);
      }
    },
    [
      detectDissolves,
      ignoreFlashes,
      isTauri,
      mergeReadyFrames,
      minDurationSec,
      onLog,
      rangeEndText,
      rangeStartText,
      scanMode,
      contentProfile,
      sensitivity,
      showToast,
    ]
  );

  useEffect(() => {
    if (!droppedFile || droppedFile.seq === lastDropSeqRef.current) return;
    lastDropSeqRef.current = droppedFile.seq;
    void runScan(droppedFile.path);
  }, [droppedFile, runScan]);

  const handleOpenPicker = async () => {
    if (!isTauri) return;
    const picked = await pickVideoFile();
    if (picked) {
      void runScan(picked);
    }
  };

  const sortedReadyFrames = useMemo(
    () => Array.from(readyFrames).sort((a, b) => a - b),
    [readyFrames]
  );

  // Fast absolute frameIndex -> metric lookup (handles partial range scans cleanly!)
  const metricByFrame = useMemo(() => {
    const map = new Map<number, SceneFrameMetric>();
    if (!scanResult) return map;
    for (const m of scanResult.metrics) {
      map.set(m.frameIndex, m);
    }
    return map;
  }, [scanResult]);

  // Compute scenes instantaneously whenever live chunks arrive, GOPs splice in, or rules change
  const computedScenes: ComputedScene[] = useMemo(() => {
    if (!scanResult || scanResult.metrics.length === 0) return [];
    const fps = Math.max(1, scanResult.sourceFps);
    const minFrames = Math.max(2, Math.round(minDurationSec * fps));
    const raw = segmentScenesFromMetrics(
      scanResult.metrics,
      SCENE_PROFILES[sensitivity],
      contentProfile,
      minFrames,
      ignoreFlashes,
      detectDissolves,
      mergedCuts,
      manualSplits
    );
    const total = scanResult.totalFrames;

    return raw.map((s) => {
      const ov = boundOverrides[s.startFrame];
      const startFrame = ov
        ? Math.max(0, Math.min(total - 1, ov.startFrame))
        : s.startFrame;
      const endFrame = ov
        ? Math.max(startFrame, Math.min(total - 1, ov.endFrame))
        : s.endFrame;
      const frameCount = endFrame - startFrame + 1;
      const midFrame = startFrame + Math.floor((endFrame - startFrame) / 2);

      // Prefer an already-cached RAM BMP / GPU JPEG strictly inside `[startFrame ..= endFrame]`
      // closest to `midFrame` -> 0ms instant card thumbnails with zero extra FFmpeg spawns!
      const readyInside = findNearestReadyInRange(
        sortedReadyFrames,
        startFrame,
        endFrame,
        midFrame
      );
      const thumbFrame = readyInside ?? midFrame;

      const startSec = metricByFrame.get(startFrame)?.ptsSec ?? startFrame / fps;
      const endSec = (metricByFrame.get(endFrame)?.ptsSec ?? endFrame / fps) + 1 / fps;
      return {
        index: s.index,
        startFrame,
        endFrame,
        defaultStartFrame: s.startFrame,
        defaultEndFrame: s.endFrame,
        midFrame,
        thumbFrame,
        frameCount,
        startSec,
        endSec,
        durationSec: frameCount / fps,
        confidence: s.confidence,
        edited: Boolean(
          ov && (ov.startFrame !== s.startFrame || ov.endFrame !== s.endFrame)
        ),
      };
    });
  }, [
    boundOverrides,
    detectDissolves,
    ignoreFlashes,
    manualSplits,
    mergedCuts,
    metricByFrame,
    minDurationSec,
    scanResult,
    contentProfile,
    sensitivity,
    sortedReadyFrames,
  ]);

  // Keep selectedStarts pruned strictly to valid scenes (never auto-select all on scan!)
  useEffect(() => {
    if (computedScenes.length === 0) return;
    const validStarts = new Set(computedScenes.map((s) => s.defaultStartFrame));
    setSelectedStarts((prev) => {
      let changed = false;
      const next = new Set<number>();
      for (const sf of prev) {
        if (validStarts.has(sf)) next.add(sf);
        else changed = true;
      }
      return changed ? next : prev;
    });
    if (activeStartFrame === null || !validStarts.has(activeStartFrame)) {
      setActiveStartFrame(computedScenes[0].defaultStartFrame);
    }
  }, [activeStartFrame, computedScenes]);

  const activeScenePos = useMemo(() => {
    if (computedScenes.length === 0) return -1;
    const pos = computedScenes.findIndex((s) => s.defaultStartFrame === activeStartFrame);
    return pos >= 0 ? pos : 0;
  }, [activeStartFrame, computedScenes]);

  const activeScene = activeScenePos >= 0 ? computedScenes[activeScenePos] : null;

  // Splice full exact per-frame GOP metrics into `scanResult.metrics` when in Quick Scout mode!
  // This guarantees ZERO gaps (#117..#118) and splits any hidden inner cuts (#132) cleanly.
  const spliceScoutGops = useCallback(
    async (targets: ComputedScene[]): Promise<SceneFrameMetric[] | null> => {
      if (!scanResult || !scanResult.isKeyframeScout || !isTauri || targets.length === 0) {
        return null;
      }
      const unrefined = targets.filter(
        (t) =>
          !refinedScoutKeysRef.current.has(
            `${scanResult.sessionId}:${t.startFrame}:${t.endFrame}`
          )
      );
      if (unrefined.length === 0) return null;

      setRefiningScout(true);
      try {
        const res = await refineSceneGops(
          scanResult.sessionId,
          unrefined.map((t) => ({
            index: t.index,
            startFrame: t.startFrame,
            endFrame: t.endFrame,
          }))
        );
        for (const t of unrefined) {
          refinedScoutKeysRef.current.add(
            `${scanResult.sessionId}:${t.startFrame}:${t.endFrame}`
          );
        }
        if (res.cachedThumbs.length > 0) {
          mergeReadyFrames(res.cachedThumbs);
        }
        if (res.metrics.length === 0) return null;

        const baseFrame = scanResult.metrics[0]?.frameIndex ?? 0;
        const spliced = [...scanResult.metrics];
        for (const m of res.metrics) {
          const offset = m.frameIndex - baseFrame;
          if (offset >= 0 && offset < spliced.length) {
            spliced[offset] = m;
          }
        }
        setScanResult((prev) =>
          prev && prev.sessionId === scanResult.sessionId
            ? { ...prev, metrics: spliced }
            : prev
        );
        return spliced;
      } catch {
        return null;
      } finally {
        setRefiningScout(false);
      }
    },
    [isTauri, mergeReadyFrames, scanResult]
  );

  // In Quick Scout mode, clicking any scene automatically splices its full exact GOPs into metrics[]
  useEffect(() => {
    if (!scanResult || !scanResult.isKeyframeScout || !activeScene || scanning) return;
    void spliceScoutGops([activeScene]);
  }, [activeScene, scanResult, scanning, spliceScoutGops]);

  // Extract ONLY missing boundary frames (start-1, start, end, end+1) via GPU burst when not already in RAM BMP cache!
  useEffect(() => {
    if (!scanResult || !isTauri || !activeScene) return;
    const candidates = [
      activeScene.startFrame,
      activeScene.endFrame,
      Math.max(0, activeScene.startFrame - 1),
      Math.min(scanResult.totalFrames - 1, activeScene.endFrame + 1),
    ];
    const needed: number[] = [];
    for (const idx of candidates) {
      if (readyFrames.has(idx)) continue;
      const key = `${scanResult.sessionId}:${idx}`;
      if (!requestedFramesRef.current.has(key)) {
        requestedFramesRef.current.add(key);
        needed.push(idx);
      }
    }
    if (needed.length === 0) return;

    void ensureSceneFrames(scanResult.sessionId, needed)
      .then((extracted) => {
        if (extracted.length > 0) mergeReadyFrames(extracted);
      })
      .catch(() => {});
  }, [activeScene, isTauri, mergeReadyFrames, readyFrames, scanResult]);

  // Fallback for any scene card that somehow lacks a cached thumb (rare short scene without cut sample)
  useEffect(() => {
    if (!scanResult || !isTauri || computedScenes.length === 0) return;
    const missing: number[] = [];
    for (const s of computedScenes.slice(0, 120)) {
      if (readyFrames.has(s.thumbFrame)) continue;
      const key = `${scanResult.sessionId}:${s.thumbFrame}`;
      if (!requestedFramesRef.current.has(key)) {
        requestedFramesRef.current.add(key);
        missing.push(s.thumbFrame);
      }
    }
    if (missing.length === 0) return;

    let cancelled = false;
    (async () => {
      for (let i = 0; i < missing.length; i += 16) {
        if (cancelled) break;
        const extracted = await ensureSceneFrames(
          scanResult.sessionId,
          missing.slice(i, i + 16)
        ).catch(() => []);
        if (!cancelled && extracted.length > 0) {
          mergeReadyFrames(extracted);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [computedScenes, isTauri, mergeReadyFrames, readyFrames, scanResult]);

  const stepActiveScene = useCallback(
    (delta: number) => {
      if (computedScenes.length === 0) return;
      const nextPos = Math.max(0, Math.min(computedScenes.length - 1, activeScenePos + delta));
      setActiveStartFrame(computedScenes[nextPos].defaultStartFrame);
    },
    [activeScenePos, computedScenes]
  );

  const toggleSceneSelected = useCallback((defaultStartFrame: number) => {
    setSelectedStarts((prev) => {
      const next = new Set(prev);
      if (next.has(defaultStartFrame)) next.delete(defaultStartFrame);
      else next.add(defaultStartFrame);
      return next;
    });
  }, []);

  const mergeSceneWithNext = useCallback(
    (scene: ComputedScene) => {
      const curPos = computedScenes.findIndex(
        (s) => s.defaultStartFrame === scene.defaultStartFrame
      );
      if (curPos < 0 || curPos + 1 >= computedScenes.length) return;
      const nextScene = computedScenes[curPos + 1];
      const keepKey = scene.defaultStartFrame;
      const dropKey = nextScene.defaultStartFrame;

      // Preserve checkmarks on EVERY other scene; keep the merged clip checked if either half was checked!
      setSelectedStarts((prev) => {
        const wasSelected = prev.has(keepKey) || prev.has(dropKey);
        const next = new Set(prev);
        next.delete(dropKey);
        if (wasSelected) next.add(keepKey);
        return next;
      });
      setBoundOverrides((prev) => {
        if (!(keepKey in prev) && !(dropKey in prev)) return prev;
        const copy = { ...prev };
        delete copy[keepKey];
        delete copy[dropKey];
        return copy;
      });
      setManualSplits((prev) => {
        if (!prev.has(dropKey)) return prev;
        const next = new Set(prev);
        next.delete(dropKey);
        return next;
      });
      setMergedCuts((prev) => {
        const next = new Set(prev);
        next.add(dropKey);
        return next;
      });
      setActiveStartFrame(keepKey);
      showToast(
        `Merged Scene #${String(scene.index).padStart(2, "0")} + #${String(nextScene.index).padStart(2, "0")}`
      );
    },
    [computedScenes, showToast]
  );

  const splitSceneAtFrame = useCallback(
    (scene: ComputedScene, splitFrame: number) => {
      if (splitFrame <= scene.startFrame || splitFrame > scene.endFrame) {
        showToast("Move playhead inside the clip to split");
        return;
      }
      setBoundOverrides((prev) => {
        if (!(scene.defaultStartFrame in prev)) return prev;
        const copy = { ...prev };
        delete copy[scene.defaultStartFrame];
        return copy;
      });
      setMergedCuts((prev) => {
        if (!prev.has(splitFrame)) return prev;
        const next = new Set(prev);
        next.delete(splitFrame);
        return next;
      });
      setManualSplits((prev) => {
        const next = new Set(prev);
        next.add(splitFrame);
        return next;
      });
      setActiveStartFrame(splitFrame);
      setPreviewRelSec(0);
      showToast(`Split Scene #${String(scene.index).padStart(2, "0")} at f${splitFrame}`);
    },
    [showToast]
  );

  const canMergeSelected = useMemo(() => {
    if (selectedStarts.size < 2) return false;
    for (let i = 0; i + 1 < computedScenes.length; i += 1) {
      if (
        selectedStarts.has(computedScenes[i].defaultStartFrame) &&
        selectedStarts.has(computedScenes[i + 1].defaultStartFrame)
      ) {
        return true;
      }
    }
    return false;
  }, [computedScenes, selectedStarts]);

  const mergeContiguousSelected = useCallback(() => {
    const cutsToDrop: number[] = [];
    const leadersToKeep: number[] = [];
    for (let i = 0; i + 1 < computedScenes.length; i += 1) {
      const a = computedScenes[i].defaultStartFrame;
      const b = computedScenes[i + 1].defaultStartFrame;
      if (selectedStarts.has(a) && selectedStarts.has(b)) {
        cutsToDrop.push(b);
        leadersToKeep.push(a);
      }
    }
    if (cutsToDrop.length === 0) return;

    const dropSet = new Set(cutsToDrop);
    setSelectedStarts((prev) => {
      const next = new Set(prev);
      for (const c of cutsToDrop) next.delete(c);
      for (const l of leadersToKeep) {
        if (!dropSet.has(l)) next.add(l);
      }
      return next;
    });
    setBoundOverrides((prev) => {
      const copy = { ...prev };
      for (const c of cutsToDrop) delete copy[c];
      for (const l of leadersToKeep) delete copy[l];
      return copy;
    });
    setManualSplits((prev) => {
      let changed = false;
      const next = new Set(prev);
      for (const c of cutsToDrop) {
        if (next.delete(c)) changed = true;
      }
      return changed ? next : prev;
    });
    setMergedCuts((prev) => {
      const next = new Set(prev);
      for (const c of cutsToDrop) next.add(c);
      return next;
    });
    showToast(
      `Merged ${cutsToDrop.length} adjacent ${cutsToDrop.length === 1 ? "cut" : "cuts"}`
    );
  }, [computedScenes, selectedStarts, showToast]);

  const nudgeSceneBound = useCallback(
    (scene: ComputedScene, which: "start" | "end", delta: number) => {
      if (!scanResult) return;
      const maxF = scanResult.totalFrames - 1;
      const nextStart =
        which === "start"
          ? Math.max(0, Math.min(scene.endFrame, scene.startFrame + delta))
          : scene.startFrame;
      const nextEnd =
        which === "end"
          ? Math.max(scene.startFrame, Math.min(maxF, scene.endFrame + delta))
          : scene.endFrame;
      setBoundOverrides((prev) => ({
        ...prev,
        [scene.defaultStartFrame]: { startFrame: nextStart, endFrame: nextEnd },
      }));
    },
    [scanResult]
  );

  // Scene Preview source resolution: instant direct HTTP byte-range stream when WebView2-compatible,
  // automatic cached on-demand 480x270 H.264 MP4 fallback for ProRes / non-WebView2 codecs.
  const useDirectPreview = Boolean(scanResult?.videoStreamUrl && !previewForceFallback);

  useEffect(() => {
    if (!previewOpen || !scanResult || !activeScene) {
      setPreviewLoading(false);
      return;
    }
    setPreviewError(null);
    setPreviewRelSec(0);
    setPreviewPaused(false);

    if (useDirectPreview) {
      setPreviewFallbackUrl(null);
      setPreviewLoading(false);
      const vid = previewVideoRef.current;
      if (vid) {
        vid.currentTime = activeScene.startSec;
        void vid.play().catch(() => {});
      }
      return;
    }

    if (!isTauri) {
      setPreviewError("Preview clip generation requires the Motiq desktop app.");
      return;
    }

    let cancelled = false;
    setPreviewLoading(true);
    setPreviewFallbackUrl(null);
    void prepareScenePreviewClip(
      scanResult.sessionId,
      activeScene.startFrame,
      activeScene.endFrame
    )
      .then((suffix) => {
        if (cancelled) return;
        setPreviewFallbackUrl(`${scanResult.previewBaseUrl}/${suffix}`);
        setPreviewLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setPreviewLoading(false);
        setPreviewError(err instanceof Error ? err.message : String(err));
      });

    return () => {
      cancelled = true;
    };
  }, [
    activeScene?.endFrame,
    activeScene?.startFrame,
    activeScene?.startSec,
    isTauri,
    previewOpen,
    scanResult,
    useDirectPreview,
  ]);

  // Frame-accurate loop enforcement `[activeScene.startSec .. activeScene.endSec]` during preview
  useEffect(() => {
    if (!previewOpen || !activeScene) return;
    let rafId = 0;
    const tick = () => {
      const vid = previewVideoRef.current;
      if (vid && vid.readyState >= 2) {
        if (useDirectPreview) {
          const span = Math.max(0.02, activeScene.endSec - activeScene.startSec);
          if (!vid.paused && vid.currentTime >= activeScene.endSec - 0.012) {
            vid.currentTime = activeScene.startSec;
          } else if (vid.currentTime < activeScene.startSec - 0.02) {
            vid.currentTime = activeScene.startSec;
          }
          setPreviewRelSec(Math.max(0, Math.min(span, vid.currentTime - activeScene.startSec)));
        } else {
          setPreviewRelSec(Math.max(0, vid.currentTime));
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [activeScene, previewOpen, useDirectPreview]);

  const togglePreviewPlayPause = useCallback(() => {
    const vid = previewVideoRef.current;
    if (!vid) return;
    if (vid.paused) {
      if (useDirectPreview && activeScene && vid.currentTime >= activeScene.endSec - 0.02) {
        vid.currentTime = activeScene.startSec;
      }
      void vid.play().catch(() => {});
      setPreviewPaused(false);
    } else {
      vid.pause();
      setPreviewPaused(true);
    }
  }, [activeScene, useDirectPreview]);

  const stepPreviewFrame = useCallback(
    (deltaFrames: number) => {
      const vid = previewVideoRef.current;
      if (!vid || !scanResult || !activeScene) return;
      vid.pause();
      setPreviewPaused(true);
      const stepSec = 1 / Math.max(1, scanResult.sourceFps);
      if (useDirectPreview) {
        const nextT = Math.max(
          activeScene.startSec,
          Math.min(activeScene.endSec - stepSec * 0.5, vid.currentTime + deltaFrames * stepSec)
        );
        vid.currentTime = nextT;
        setPreviewRelSec(Math.max(0, nextT - activeScene.startSec));
      } else {
        const maxT = Math.max(0, activeScene.durationSec - stepSec * 0.5);
        const nextT = Math.max(0, Math.min(maxT, vid.currentTime + deltaFrames * stepSec));
        vid.currentTime = nextT;
        setPreviewRelSec(nextT);
      }
    },
    [activeScene, scanResult, useDirectPreview]
  );

  const previewCurrentFrame = useMemo(() => {
    if (!scanResult || !activeScene) return 0;
    return Math.max(
      activeScene.startFrame,
      Math.min(
        activeScene.endFrame,
        activeScene.startFrame + Math.round(previewRelSec * Math.max(1, scanResult.sourceFps))
      )
    );
  }, [activeScene, previewRelSec, scanResult]);

  const trimActiveStartToCurrent = useCallback(() => {
    if (!activeScene) return;
    if (previewCurrentFrame <= activeScene.startFrame || previewCurrentFrame > activeScene.endFrame) {
      return;
    }
    setBoundOverrides((prev) => ({
      ...prev,
      [activeScene.defaultStartFrame]: {
        startFrame: previewCurrentFrame,
        endFrame: activeScene.endFrame,
      },
    }));
    setPreviewRelSec(0);
    showToast(`Trimmed start to f${previewCurrentFrame}`);
  }, [activeScene, previewCurrentFrame, showToast]);

  const trimActiveEndToCurrent = useCallback(() => {
    if (!activeScene) return;
    if (previewCurrentFrame < activeScene.startFrame || previewCurrentFrame >= activeScene.endFrame) {
      return;
    }
    setBoundOverrides((prev) => ({
      ...prev,
      [activeScene.defaultStartFrame]: {
        startFrame: activeScene.startFrame,
        endFrame: previewCurrentFrame,
      },
    }));
    showToast(`Trimmed end to f${previewCurrentFrame}`);
  }, [activeScene, previewCurrentFrame, showToast]);

  // Keyboard shortcuts when Scene Split tab is active
  useEffect(() => {
    if (!isActive || computedScenes.length === 0) return;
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
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const key = event.key.toLowerCase();

      if (event.key === "Escape" && previewOpen) {
        event.preventDefault();
        setPreviewOpen(false);
      } else if (key === "w" && activeScene) {
        event.preventDefault();
        if (previewOpen) {
          togglePreviewPlayPause();
        } else {
          setPreviewOpen(true);
        }
      } else if (key === "s" && previewOpen && activeScene) {
        event.preventDefault();
        splitSceneAtFrame(activeScene, previewCurrentFrame);
      } else if (event.key === "[" && previewOpen && activeScene) {
        event.preventDefault();
        trimActiveStartToCurrent();
      } else if (event.key === "]" && previewOpen && activeScene) {
        event.preventDefault();
        trimActiveEndToCurrent();
      } else if (key === "a" || event.key === "ArrowLeft") {
        event.preventDefault();
        stepActiveScene(-1);
      } else if (key === "d" || event.key === "ArrowRight") {
        event.preventDefault();
        stepActiveScene(1);
      } else if (event.code === "Space" && activeScene) {
        event.preventDefault();
        toggleSceneSelected(activeScene.defaultStartFrame);
      } else if (key === "m" && activeScene && activeScenePos < computedScenes.length - 1) {
        event.preventDefault();
        mergeSceneWithNext(activeScene);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    activeScene,
    activeScenePos,
    computedScenes.length,
    isActive,
    mergeSceneWithNext,
    previewCurrentFrame,
    previewOpen,
    splitSceneAtFrame,
    stepActiveScene,
    togglePreviewPlayPause,
    toggleSceneSelected,
    trimActiveEndToCurrent,
    trimActiveStartToCurrent,
  ]);

  const selectedScenes = useMemo(
    () => computedScenes.filter((s) => selectedStarts.has(s.defaultStartFrame)),
    [computedScenes, selectedStarts]
  );

  const selectedTotalSec = useMemo(
    () => selectedScenes.reduce((acc, s) => acc + s.durationSec, 0),
    [selectedScenes]
  );

  /**
   * In Quick Scout mode, if user exports or sends selected scenes to Detect Frame, splice all
   * covering GOPs first and resolve the exact sub-scenes overlapping the user's selected spans
   * so ZERO merged clips and ZERO frame bleed ever leave Scene Split!
   */
  const resolveExactTargetsForAction = useCallback(
    async (targets: ComputedScene[]): Promise<ComputedScene[]> => {
      if (!scanResult || !scanResult.isKeyframeScout) return targets;
      const spliced = await spliceScoutGops(targets);
      if (!spliced) return targets;

      const fps = Math.max(1, scanResult.sourceFps);
      const minFrames = Math.max(2, Math.round(minDurationSec * fps));
      const allExact = segmentScenesFromMetrics(
        spliced,
        SCENE_PROFILES[sensitivity],
        contentProfile,
        minFrames,
        ignoreFlashes,
        detectDissolves,
        mergedCuts,
        manualSplits
      );

      // Keep every exact scene whose midpoint falls inside one of the user's selected spans
      const picked: ComputedScene[] = [];
      for (const s of allExact) {
        const mid = Math.floor((s.startFrame + s.endFrame) / 2);
        const insideSelected = targets.some(
          (t) => mid >= t.startFrame && mid <= t.endFrame
        );
        if (!insideSelected) continue;
        const fc = s.endFrame - s.startFrame + 1;
        const startSec = s.startFrame / fps;
        const endSec = (s.endFrame + 1) / fps;
        picked.push({
          index: s.index,
          startFrame: s.startFrame,
          endFrame: s.endFrame,
          defaultStartFrame: s.startFrame,
          defaultEndFrame: s.endFrame,
          midFrame: mid,
          thumbFrame: mid,
          frameCount: fc,
          startSec,
          endSec,
          durationSec: fc / fps,
          confidence: s.confidence,
          edited: false,
        });
      }
      return picked.length > 0 ? picked : targets;
    },
    [contentProfile, detectDissolves, ignoreFlashes, manualSplits, mergedCuts, minDurationSec, scanResult, sensitivity, spliceScoutGops]
  );

  const handleSendSelectedToDetect = async () => {
    if (!scanResult || selectedScenes.length === 0 || refiningScout) return;
    const exactScenes = await resolveExactTargetsForAction(selectedScenes);
    const now = Date.now();
    const handoffs: DetectClipHandoff[] = [];
    for (const s of exactScenes) {
      const [startSec, endSec] = await resolveSceneTimeRange(
        scanResult.sessionId,
        s.startFrame,
        s.endFrame
      ).catch(() => [s.startSec, s.endSec] as [number, number]);
      handoffs.push({
        id: `scene-${s.index}-${now}`,
        label: `Scene #${String(s.index).padStart(2, "0")} (${s.durationSec.toFixed(2)}s · ${s.frameCount}f)`,
        sourcePath: scanResult.sourcePath,
        startSec,
        endSec,
        exactFrames: s.frameCount,
        contentProfile,
        exportDefaults: {
          codec,
          crf,
          targetHeight,
          targetFps,
          audioMode,
          outputDir,
        },
      });
    }
    onSendToDetectFrame(handoffs);
  };

  const handleExportSelected = async () => {
    if (!scanResult || selectedScenes.length === 0 || exporting || refiningScout) return;
    setExporting(true);
    setExportProgress(null);
    setLastExport(null);
    try {
      const exactScenes = await resolveExactTargetsForAction(selectedScenes);
      const res = await exportSelectedScenes({
        sessionId: scanResult.sessionId,
        sourcePath: scanResult.sourcePath,
        scenes: exactScenes.map((s) => ({
          index: s.index,
          startFrame: s.startFrame,
          endFrame: s.endFrame,
        })),
        outputDir,
        codec,
        crf,
        targetFps,
        targetHeight,
        audioMode,
      });
      setLastExport(res);
      showToast(
        res.cancelled
          ? `Export cancelled (${res.clips.length} clips saved)`
          : `Exported ${res.clips.length} frame-exact clips`
      );
      onLog(
        "success",
        `Scene Split exported ${res.clips.length} frame-exact clips from ${extractName(scanResult.sourcePath)}`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      showToast("Scene export failed");
      onLog("error", `Scene Split export failed: ${msg}`);
    } finally {
      setExporting(false);
      setExportProgress(null);
    }
  };

  const frameUrl = (idx: number) =>
    scanResult
      ? `${scanResult.previewBaseUrl}/${idx}${readyFramesVersion ? `?v=${readyFramesVersion}` : ""}`
      : "";

  const startDisplayIdx = activeScene
    ? peekStartPrev && activeScene.startFrame > 0
      ? activeScene.startFrame - 1
      : activeScene.startFrame
    : 0;
  const endDisplayIdx = activeScene && scanResult
    ? peekEndNext && activeScene.endFrame + 1 < scanResult.totalFrames
      ? activeScene.endFrame + 1
      : activeScene.endFrame
    : 0;

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto lg:flex-row lg:overflow-hidden">
      {/* Center Scene Gallery + Frame-Exact Boundary Verifier */}
      <section
        aria-label="Scene Split gallery and boundary verifier"
        className="flex min-w-0 shrink-0 flex-col overflow-hidden lg:min-h-0 lg:flex-1"
      >
        {/* Top Bar: 1 consistent non-wrapping row */}
        <div
          className="frame-tick-ruler flex h-12 shrink-0 flex-nowrap items-center justify-between gap-2.5 border-b px-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex min-w-0 flex-1 items-center gap-2.5">
            <h1 className="font-display shrink-0 text-[16px] font-semibold tracking-[-0.015em]">
              Scene Split
            </h1>
            {scanResult && (
              <span
                className="font-mono-tabular min-w-0 truncate rounded-[4px] border px-2 py-0.5 text-[11px]"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-secondary)",
                }}
                title={`${scanResult.sourcePath} (${scanResult.engineLabel})`}
              >
                {scanResult.width}x{scanResult.height} · {Number(scanResult.sourceFps.toFixed(3))}{" "}
                fps · {computedScenes.length} scenes · {scanResult.engineLabel}
              </span>
            )}
          </div>

          <div className="flex shrink-0 flex-nowrap items-center gap-1.5">
            {computedScenes.length > 0 && (
              <>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedStarts(new Set(computedScenes.map((s) => s.defaultStartFrame)));
                  }}
                  className="btn-quiet h-8 rounded-[6px] px-2 text-[11px] font-medium"
                >
                  {tx("All", "Semua")}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedStarts(new Set());
                  }}
                  className="btn-quiet h-8 rounded-[6px] px-2 text-[11px] font-medium"
                >
                  {tx("None", "Kosong")}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedStarts((prev) => {
                      const next = new Set<number>();
                      for (const s of computedScenes) {
                        if (!prev.has(s.defaultStartFrame)) next.add(s.defaultStartFrame);
                      }
                      return next;
                    });
                  }}
                  className="btn-quiet h-8 rounded-[6px] px-2 text-[11px] font-medium"
                >
                  {tx("Invert", "Balik")}
                </button>
                {canMergeSelected && (
                  <button
                    type="button"
                    onClick={mergeContiguousSelected}
                    className="btn-secondary flex h-8 items-center gap-1 rounded-[6px] px-2.5 text-[11px] font-medium"
                    title={tx(
                      "Merge adjacent selected scenes into continuous clips",
                      "Gabungkan scene terpilih yang bersebelahan menjadi satu klip"
                    )}
                  >
                    <GitMerge size={13} aria-hidden="true" />
                    <span>{tx("Merge Selected", "Gabung Terpilih")}</span>
                  </button>
                )}
              </>
            )}

            <button
              type="button"
              disabled={scanning || exporting || !isTauri}
              onClick={() => void handleOpenPicker()}
              className="btn-secondary flex h-8 shrink-0 items-center gap-1.5 rounded-[7px] px-2.5 text-[12px] font-medium"
            >
              <FolderOpen size={14} aria-hidden="true" />
              <span>{scanResult ? tx("Switch Video", "Ganti Video") : tx("Open Video", "Buka Video")}</span>
            </button>
          </div>
        </div>

        {/* Non-blocking Live Scan Progress Strip (shows once first live scenes appear!) */}
        {scanning && scanResult && (
          <div
            className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b px-4 py-2"
            style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
          >
            <div className="flex min-w-0 flex-1 items-center gap-2.5">
              <SpinnerGap
                size={14}
                className="shrink-0 animate-spin"
                style={{ color: "var(--accent-highlight)" }}
              />
              <div className="flex min-w-0 flex-1 flex-col gap-1">
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="truncate font-medium" style={{ color: "var(--text-primary)" }}>
                    {scanProgress?.message ?? tx("Streaming exact scenes...", "Memindai scene secara langsung...")}
                  </span>
                  <span
                    className="font-mono-tabular shrink-0"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {(scanProgress?.percent ?? 0).toFixed(1)}%
                    {scanProgress && scanProgress.scanFps > 0
                      ? ` · ${scanProgress.scanFps.toFixed(0)} fps`
                      : ""}
                  </span>
                </div>
                <div
                  className="h-1 w-full overflow-hidden rounded-full"
                  style={{ backgroundColor: "var(--bg-canvas)" }}
                >
                  <div
                    className="h-full rounded-full transition-[width] duration-150"
                    style={{
                      width: `${Math.max(4, Math.min(100, scanProgress?.percent ?? 4))}%`,
                      backgroundColor: "var(--accent-highlight)",
                    }}
                  />
                </div>
              </div>
            </div>

            <div className="flex shrink-0 items-center gap-1.5">
              <button
                type="button"
                onClick={() => void stopSceneScanKeep()}
                className="btn-secondary flex h-7 items-center gap-1 rounded-[5px] px-2.5 text-[11px] font-medium"
                title="Stop scanning now and keep all scenes already detected"
              >
                <StopCircle size={13} aria-hidden="true" />
                <span>{tx("Stop & Keep", "Stop & Simpan")} ({computedScenes.length})</span>
              </button>
              <button
                type="button"
                onClick={() => void cancelSceneScan()}
                className="btn-quiet h-7 rounded-[5px] px-2 text-[11px]"
              >
                {tx("Cancel", "Batal")}
              </button>
            </div>
          </div>
        )}

        {/* Scene Cards Grid + Floating Toast + On-Demand Scene Preview Overlay */}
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
          className="relative flex min-h-[220px] flex-1 flex-col overflow-hidden"
          style={{
            backgroundColor: "var(--bg-canvas)",
            outline: isDragOver ? "2px dashed var(--accent-highlight)" : "none",
            outlineOffset: "-8px",
          }}
        >
          <div className="flex min-h-0 flex-1 flex-col overflow-y-auto p-4">
          {scanning && !scanResult ? (
            <div className="m-auto flex w-full max-w-sm flex-col items-center gap-3 text-center">
              <SpinnerGap
                size={26}
                className="animate-spin"
                style={{ color: "var(--accent-highlight)" }}
              />
              <p className="text-[13px] font-medium" style={{ color: "var(--text-primary)" }}>
                {scanProgress?.message ?? tx("Detecting exact scene boundaries...", "Mendeteksi batas scene secara akurat...")}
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
              </p>
              <button
                type="button"
                onClick={() => void cancelSceneScan()}
                className="btn-secondary mt-1 h-8 rounded-[6px] px-3 text-[12px] font-medium"
              >
                {tx("Cancel Scan", "Batalkan Pemindaian")}
              </button>
            </div>
          ) : scanError ? (
            <div
              role="alert"
              className="m-auto max-w-md rounded-[8px] border px-4 py-3 text-[12px]"
              style={{
                backgroundColor: "var(--status-error-bg)",
                borderColor: "var(--status-error)",
                color: "var(--status-error)",
              }}
            >
              {scanError}
            </div>
          ) : !scanResult ? (
            <div className="m-auto flex flex-col items-center px-6 py-10 text-center">
              <FilmSlate size={36} style={{ color: "var(--text-muted)" }} aria-hidden="true" />
              <h2
                className="font-display mt-3 text-[16px] font-semibold"
                style={{ color: "var(--text-primary)" }}
              >
                {tx(
                  "Auto-detect every scene and pick only the clips you want",
                  "Deteksi otomatis setiap scene dan pilih klip yang kamu butuhkan"
                )}
              </h2>
              <p className="mt-1.5 max-w-md text-[12px]" style={{ color: "var(--text-muted)" }}>
                {tx(
                  "Exact Live streams frame-accurate scenes directly into the gallery as it scans, with instant RAM thumbnails, zero missed clips, and zero extra or missing frames on export. Set an optional Start/End range on the right to scan only a specific segment.",
                  "Mode Exact Live menampilkan scene secara langsung dengan presisi frame akurat, thumbnail RAM instan, tanpa klip terlewat, dan tanpa frame lebih/kurang saat ekspor. Atur rentang Awal/Akhir di sebelah kanan bila hanya ingin memindai bagian tertentu."
                )}
              </p>
              <button
                type="button"
                disabled={!isTauri}
                onClick={() => void handleOpenPicker()}
                className="btn-primary mt-5 flex h-10 items-center gap-2 rounded-[7px] px-4 text-[13px] font-semibold"
              >
                <FolderOpen size={16} aria-hidden="true" />
                <span>{tx("Open Video to Split Scenes", "Buka Video untuk Pisah Scene")}</span>
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-3 xl:grid-cols-3 2xl:grid-cols-4">
              {computedScenes.map((scene) => {
                const isChecked = selectedStarts.has(scene.defaultStartFrame);
                const isFocused = activeScene?.defaultStartFrame === scene.defaultStartFrame;
                const thumbReady = readyFrames.has(scene.thumbFrame);
                return (
                  <div
                    key={scene.defaultStartFrame}
                    onClick={() => setActiveStartFrame(scene.defaultStartFrame)}
                    onDoubleClick={() => {
                      setActiveStartFrame(scene.defaultStartFrame);
                      setPreviewOpen(true);
                    }}
                    className="group relative flex cursor-pointer flex-col overflow-hidden rounded-[7px] border transition-colors"
                    style={{
                      backgroundColor: "var(--bg-surface)",
                      borderColor: isFocused
                        ? "var(--accent-highlight)"
                        : isChecked
                          ? "var(--border-strong)"
                          : "var(--border-subtle)",
                      opacity: selectedStarts.size === 0 || isChecked || isFocused ? 1 : 0.6,
                    }}
                  >
                    <div
                      className="relative aspect-video w-full overflow-hidden"
                      style={{ backgroundColor: "var(--bg-viewport)" }}
                    >
                      {thumbReady ? (
                        <img
                          src={frameUrl(scene.thumbFrame)}
                          alt={`Scene ${scene.index}`}
                          loading="lazy"
                          draggable={false}
                          className="h-full w-full object-cover"
                        />
                      ) : (
                        <div className="flex h-full w-full items-center justify-center">
                          <SpinnerGap
                            size={16}
                            className="animate-spin"
                            style={{ color: "var(--text-muted)" }}
                          />
                        </div>
                      )}

                      {/* Keep / Skip Checkbox */}
                      <button
                        type="button"
                        aria-label={
                          isChecked
                            ? `Deselect scene ${scene.index}`
                            : `Select scene ${scene.index}`
                        }
                        onClick={(e) => {
                          e.stopPropagation();
                          toggleSceneSelected(scene.defaultStartFrame);
                        }}
                        className="absolute top-2 left-2 flex h-6 items-center gap-1 rounded-[5px] border px-1.5 text-[11px] font-semibold transition-colors"
                        style={{
                          backgroundColor: isChecked
                            ? "var(--accent-solid)"
                            : "rgba(17, 20, 24, 0.82)",
                          borderColor: isChecked
                            ? "var(--accent-highlight)"
                            : "var(--border-strong)",
                          color: isChecked ? "var(--accent-fg)" : "var(--text-secondary)",
                        }}
                      >
                        <span className="flex h-3.5 w-3.5 items-center justify-center rounded-[3px] border border-current/50">
                          {isChecked && <Check size={10} weight="bold" />}
                        </span>
                        <span className="font-mono-tabular">
                          #{String(scene.index).padStart(2, "0")}
                        </span>
                      </button>

                      {/* On-demand Scene Video Preview Trigger */}
                      <button
                        type="button"
                        aria-label={`Preview scene ${scene.index}`}
                        title="Play scene preview (W)"
                        onClick={(e) => {
                          e.stopPropagation();
                          setActiveStartFrame(scene.defaultStartFrame);
                          setPreviewOpen(true);
                        }}
                        className="absolute bottom-2 left-2 flex h-6 w-6 items-center justify-center rounded-[5px] border opacity-0 transition-opacity group-hover:opacity-100 focus-visible:opacity-100"
                        style={{
                          backgroundColor: "rgba(17, 20, 24, 0.86)",
                          borderColor: "var(--border-strong)",
                          color: "#e4e8ee",
                        }}
                      >
                        <Play size={11} weight="fill" aria-hidden="true" />
                      </button>

                      {scene.edited && (
                        <span
                          className="font-mono-tabular absolute top-2 right-2 rounded-[4px] border px-1.5 py-0.5 text-[9px] font-semibold uppercase"
                          style={{
                            backgroundColor: "rgba(17, 20, 24, 0.86)",
                            borderColor: "var(--accent-highlight)",
                            color: "var(--accent-highlight)",
                          }}
                        >
                          {tx("Trimmed", "Dipotong")}
                        </span>
                      )}

                      <span
                        className="font-mono-tabular absolute right-2 bottom-2 rounded-[4px] px-1.5 py-0.5 text-[10px] font-medium"
                        style={{
                          backgroundColor: "rgba(17, 20, 24, 0.86)",
                          color: "#e4e8ee",
                        }}
                      >
                        {scene.durationSec.toFixed(2)}s · {scene.frameCount}f
                      </span>
                    </div>

                    <div className="flex items-center justify-between gap-2 px-2.5 py-1.5">
                      <span
                        className="font-mono-tabular truncate text-[10px]"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        {formatTimecode(scene.startSec)} -&gt; {formatTimecode(scene.endSec)}
                      </span>
                      <span
                        className="font-mono-tabular shrink-0 text-[10px]"
                        style={{ color: "var(--text-muted)" }}
                      >
                        f{scene.startFrame}-{scene.endFrame}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
          </div>

          {/* Non-layout-shifting floating toast notification */}
          {toast && (
            <div
              role="status"
              aria-live="polite"
              className="font-mono-tabular pointer-events-none absolute right-4 bottom-3 z-20 rounded-[6px] border px-2.5 py-1 text-[11px] font-medium shadow-md"
              style={{
                backgroundColor: "var(--bg-surface)",
                borderColor: "var(--accent-highlight)",
                color: "var(--accent-highlight)",
              }}
            >
              {toast}
            </div>
          )}

          {/* On-demand Frame-Exact Scene Preview Player Overlay */}
          {previewOpen && scanResult && activeScene && (
            <div
              role="dialog"
              aria-label={`Scene ${activeScene.index} video preview`}
              className="absolute inset-0 z-30 flex flex-col justify-between p-4"
              style={{ backgroundColor: "rgba(14, 17, 21, 0.95)" }}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <span className="font-mono-tabular text-[13px] font-semibold text-[#e4e8ee]">
                    {tx("Scene", "Scene")} #{String(activeScene.index).padStart(2, "0")} {tx("Preview", "Pratinjau")}
                  </span>
                  <span className="font-mono-tabular truncate text-[11px] text-[#9aa4b2]">
                    {formatTimecode(activeScene.startSec)} -&gt; {formatTimecode(activeScene.endSec)}{" "}
                    · {activeScene.frameCount}f ({activeScene.durationSec.toFixed(2)}s)
                  </span>
                </div>
                <button
                  type="button"
                  aria-label="Close scene preview"
                  onClick={() => setPreviewOpen(false)}
                  className="btn-secondary flex h-7 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium"
                >
                  <X size={13} aria-hidden="true" />
                  <span>{tx("Close [Esc]", "Tutup [Esc]")}</span>
                </button>
              </div>

              <div className="my-3 flex min-h-0 flex-1 items-center justify-center">
                <div
                  className="relative flex aspect-video max-h-full w-full max-w-3xl items-center justify-center overflow-hidden rounded-[7px] border"
                  style={{
                    backgroundColor: "#0a0c0f",
                    borderColor: "var(--border-strong)",
                  }}
                >
                  {previewLoading ? (
                    <div className="flex flex-col items-center gap-2 text-center">
                      <SpinnerGap
                        size={22}
                        className="animate-spin"
                        style={{ color: "var(--accent-highlight)" }}
                      />
                      <span className="text-[12px] text-[#c7d0dc]">
                        {tx(
                          "Preparing clip preview (cached for instant replay)...",
                          "Menyiapkan pratinjau klip (tersimpan di cache untuk putar ulang instan)..."
                        )}
                      </span>
                    </div>
                  ) : previewError ? (
                    <div className="max-w-sm px-4 text-center text-[12px]" style={{ color: "var(--status-error)" }}>
                      {previewError}
                    </div>
                  ) : (
                    <video
                      key={
                        useDirectPreview
                          ? `direct:${scanResult.videoStreamUrl}`
                          : `clip:${previewFallbackUrl ?? ""}`
                      }
                      ref={previewVideoRef}
                      src={useDirectPreview ? scanResult.videoStreamUrl ?? "" : previewFallbackUrl ?? ""}
                      muted={previewMuted}
                      loop={!useDirectPreview}
                      playsInline
                      preload="auto"
                      onClick={togglePreviewPlayPause}
                      onLoadedMetadata={(e) => {
                        const v = e.currentTarget;
                        v.muted = previewMuted;
                        if (useDirectPreview) {
                          v.currentTime = activeScene.startSec;
                        } else {
                          v.currentTime = 0;
                        }
                        void v.play().catch(() => {});
                        setPreviewPaused(false);
                      }}
                      onError={() => {
                        if (useDirectPreview) {
                          setPreviewForceFallback(true);
                        } else if (previewFallbackUrl) {
                          setPreviewError("Could not decode scene preview stream.");
                        }
                      }}
                      className="h-full w-full cursor-pointer object-contain"
                    />
                  )}
                  <span
                    className="font-mono-tabular pointer-events-none absolute top-2 left-2 rounded-[4px] px-1.5 py-0.5 text-[10px] font-medium"
                    style={{ backgroundColor: "rgba(14, 17, 21, 0.85)", color: "#e4e8ee" }}
                  >
                    f{previewCurrentFrame} / f{activeScene.startFrame}-{activeScene.endFrame}
                  </span>
                </div>
              </div>

              <div className="mx-auto flex w-full max-w-3xl flex-col gap-2">
                <input
                  type="range"
                  aria-label="Scene preview position"
                  min={0}
                  max={Math.max(0.01, activeScene.durationSec)}
                  step={1 / Math.max(1, scanResult.sourceFps)}
                  value={Math.min(activeScene.durationSec, previewRelSec)}
                  onChange={(e) => {
                    const rel = Number(e.target.value);
                    setPreviewRelSec(rel);
                    const vid = previewVideoRef.current;
                    if (vid) {
                      vid.currentTime = useDirectPreview ? activeScene.startSec + rel : rel;
                    }
                  }}
                  className="h-1.5 w-full cursor-pointer accent-[#6c8fb8]"
                />
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={togglePreviewPlayPause}
                      className="btn-secondary flex h-7 items-center gap-1 rounded-[5px] px-2.5 text-[11px] font-medium"
                    >
                      {previewPaused ? (
                        <Play size={12} weight="fill" aria-hidden="true" />
                      ) : (
                        <Pause size={12} weight="fill" aria-hidden="true" />
                      )}
                      <span>{previewPaused ? tx("Play [W]", "Putar [W]") : tx("Pause [W]", "Jeda [W]")}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => stepPreviewFrame(-1)}
                      className="btn-quiet h-7 rounded-[5px] px-2 text-[11px] font-medium"
                    >
                      -1f
                    </button>
                    <button
                      type="button"
                      onClick={() => stepPreviewFrame(1)}
                      className="btn-quiet h-7 rounded-[5px] px-2 text-[11px] font-medium"
                    >
                      +1f
                    </button>
                    <button
                      type="button"
                      aria-label={previewMuted ? tx("Unmute preview audio", "Nyalakan audio preview") : tx("Mute preview audio", "Bisukan audio preview")}
                      title={previewMuted ? tx("Muted (click to unmute)", "Bisukan aktif (klik untuk nyalakan)") : tx("Audio on (click to mute)", "Audio aktif (klik untuk bisukan)")}
                      onClick={() => setPreviewMuted((m) => !m)}
                      className="btn-quiet flex h-7 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium"
                    >
                      {previewMuted ? (
                        <SpeakerSlash size={13} aria-hidden="true" />
                      ) : (
                        <SpeakerHigh size={13} aria-hidden="true" />
                      )}
                      <span>{previewMuted ? tx("Muted", "Bisu") : "Audio"}</span>
                    </button>
                  </div>

                  {/* Direct Cut / Split / Trim controls right inside Preview */}
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={
                        previewCurrentFrame <= activeScene.startFrame ||
                        previewCurrentFrame > activeScene.endFrame
                      }
                      onClick={trimActiveStartToCurrent}
                      className="btn-quiet h-7 rounded-[5px] px-2 text-[11px] font-medium"
                      title={tx("Trim this scene's start to the current preview frame ([)", "Potong awal scene ke frame ini ([)")}
                    >
                      {tx("Set Start [[]", "Awal [[]")}
                    </button>
                    <button
                      type="button"
                      disabled={
                        previewCurrentFrame <= activeScene.startFrame ||
                        previewCurrentFrame > activeScene.endFrame
                      }
                      onClick={() => splitSceneAtFrame(activeScene, previewCurrentFrame)}
                      className="btn-secondary flex h-7 items-center gap-1 rounded-[5px] px-2.5 text-[11px] font-medium"
                      style={{
                        borderColor: "var(--accent-highlight)",
                        color: "var(--accent-highlight)",
                      }}
                      title={tx("Cut this scene into two separate clips at the current frame (S)", "Potong scene menjadi dua klip terpisah di frame ini (S)")}
                    >
                      <Scissors size={12} aria-hidden="true" />
                      <span>{tx("Split Here [S]", "Potong Di Sini [S]")}</span>
                    </button>
                    <button
                      type="button"
                      disabled={
                        previewCurrentFrame < activeScene.startFrame ||
                        previewCurrentFrame >= activeScene.endFrame
                      }
                      onClick={trimActiveEndToCurrent}
                      className="btn-quiet h-7 rounded-[5px] px-2 text-[11px] font-medium"
                      title={tx("Trim this scene's end to the current preview frame (])", "Potong akhir scene ke frame ini (])")}
                    >
                      {tx("Set End []]", "Akhir []]")}
                    </button>
                    <span className="font-mono-tabular ml-1 text-[11px] text-[#9aa4b2]">
                      {previewRelSec.toFixed(2)}s / {activeScene.durationSec.toFixed(2)}s
                    </span>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Sticky Exact Start / End Frame Boundary Verifier */}
        {scanResult && activeScene && (
          <div
            className="flex shrink-0 flex-col gap-2.5 border-t px-4 py-3"
            style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
          >
            <div className="flex flex-nowrap items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-2">
                <span className="font-mono-tabular shrink-0 text-[12px] font-semibold">
                  Scene #{String(activeScene.index).padStart(2, "0")} {tx("Boundary Check", "Cek Batas Frame")}
                </span>
                {refiningScout ? (
                  <span
                    className="font-mono-tabular flex shrink-0 items-center gap-1 text-[11px]"
                    style={{ color: "var(--accent-highlight)" }}
                  >
                    <SpinnerGap size={11} className="animate-spin" />
                    <span>{tx("Refining...", "Menyempurnakan...")}</span>
                  </span>
                ) : (
                  <span
                    className="font-mono-tabular truncate text-[11px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {activeScene.frameCount}f ({activeScene.durationSec.toFixed(3)}s)
                  </span>
                )}
                {activeScene.edited && (
                  <button
                    type="button"
                    onClick={() =>
                      setBoundOverrides((prev) => {
                        const copy = { ...prev };
                        delete copy[activeScene.defaultStartFrame];
                        return copy;
                      })
                    }
                    className="flex shrink-0 items-center gap-1 text-[11px] underline underline-offset-2"
                    style={{ color: "var(--accent-highlight)" }}
                  >
                    <ArrowCounterClockwise size={11} />
                    <span>Reset</span>
                  </button>
                )}
              </div>

              <div className="flex shrink-0 flex-nowrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setPreviewOpen((v) => !v)}
                  className="btn-secondary flex h-7 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium"
                  title={tx("Play this exact scene clip to verify boundaries (W)", "Putar klip scene ini untuk cek batas frame (W)")}
                >
                  <Play size={11} weight="fill" aria-hidden="true" />
                  <span>{previewOpen ? tx("Close [W]", "Tutup [W]") : tx("Preview [W]", "Pratinjau [W]")}</span>
                </button>
                <button
                  type="button"
                  disabled={activeScenePos <= 0}
                  onClick={() => stepActiveScene(-1)}
                  className="btn-quiet flex h-7 items-center gap-1 rounded-[5px] px-2 text-[11px]"
                >
                  <CaretLeft size={12} />
                  <span>{tx("Prev [A]", "Sblm [A]")}</span>
                </button>
                <button
                  type="button"
                  disabled={activeScenePos >= computedScenes.length - 1}
                  onClick={() => stepActiveScene(1)}
                  className="btn-quiet flex h-7 items-center gap-1 rounded-[5px] px-2 text-[11px]"
                >
                  <span>{tx("Next [D]", "Lanjut [D]")}</span>
                  <CaretRight size={12} />
                </button>
                <button
                  type="button"
                  disabled={activeScenePos >= computedScenes.length - 1}
                  onClick={() => mergeSceneWithNext(activeScene)}
                  className="btn-quiet flex h-7 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium"
                  title={tx("Join this scene with the next scene into one continuous clip (M)", "Gabungkan scene ini dengan scene berikutnya (M)")}
                >
                  <GitMerge size={12} aria-hidden="true" />
                  <span>{tx("Merge Next [M]", "Gabung [M]")}</span>
                </button>
                <button
                  type="button"
                  onClick={() => toggleSceneSelected(activeScene.defaultStartFrame)}
                  className="btn-secondary flex h-7 items-center gap-1.5 rounded-[5px] px-2.5 text-[11px] font-medium"
                  style={
                    selectedStarts.has(activeScene.defaultStartFrame)
                      ? {
                          backgroundColor: "var(--accent-subtle)",
                          borderColor: "var(--accent-highlight)",
                          color: "var(--accent-highlight)",
                        }
                      : undefined
                  }
                >
                  <span>
                    {selectedStarts.has(activeScene.defaultStartFrame)
                      ? tx("Selected [Space]", "Dipilih [Spasi]")
                      : tx("Skipped [Space]", "Dilewati [Spasi]")}
                  </span>
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {/* Exact Start Frame Card */}
              <div
                className="flex items-center gap-3 rounded-[6px] border p-2"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                <div
                  className="relative h-20 w-36 shrink-0 overflow-hidden rounded-[4px] border"
                  style={{
                    backgroundColor: "var(--bg-viewport)",
                    borderColor: peekStartPrev ? "var(--status-warning)" : "var(--border-subtle)",
                  }}
                >
                  {readyFrames.has(startDisplayIdx) ? (
                    <img
                      src={frameUrl(startDisplayIdx)}
                      alt={`Start frame ${startDisplayIdx}`}
                      draggable={false}
                      className="h-full w-full object-contain"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center">
                      <SpinnerGap
                        size={16}
                        className="animate-spin"
                        style={{ color: "var(--text-muted)" }}
                      />
                    </div>
                  )}
                  <span
                    className="font-mono-tabular absolute top-1 left-1 rounded-[3px] px-1 py-0.5 text-[9px] font-semibold"
                    style={{
                      backgroundColor: "rgba(17, 20, 24, 0.88)",
                      color: peekStartPrev ? "var(--status-warning)" : "var(--status-ready)",
                    }}
                  >
                    {peekStartPrev ? `BEFORE #${startDisplayIdx}` : `FIRST #${startDisplayIdx}`}
                  </span>
                </div>

                <div className="flex min-w-0 flex-1 flex-col gap-1.5">
                  <div className="text-[11px] font-medium">
                    {tx("Start Frame (Inclusive)", "Frame Awal (Inklusif)")}
                  </div>
                  <div
                    className="font-mono-tabular text-[11px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {formatTimecode(activeScene.startSec)} · f{activeScene.startFrame}
                  </div>
                  <div className="flex flex-wrap items-center gap-1">
                    <button
                      type="button"
                      disabled={activeScene.startFrame <= 0}
                      onClick={() => nudgeSceneBound(activeScene, "start", -1)}
                      className="btn-quiet h-6 rounded-[4px] px-2 text-[10px] font-medium"
                      title="Include 1 earlier frame at start"
                    >
                      -1f
                    </button>
                    <button
                      type="button"
                      disabled={activeScene.startFrame >= activeScene.endFrame}
                      onClick={() => nudgeSceneBound(activeScene, "start", 1)}
                      className="btn-quiet h-6 rounded-[4px] px-2 text-[10px] font-medium"
                      title="Trim 1 frame from start"
                    >
                      +1f
                    </button>
                    <button
                      type="button"
                      disabled={activeScene.startFrame <= 0}
                      onMouseDown={() => setPeekStartPrev(true)}
                      onMouseUp={() => setPeekStartPrev(false)}
                      onMouseLeave={() => setPeekStartPrev(false)}
                      className="btn-quiet h-6 rounded-[4px] px-2 text-[10px] font-medium"
                      title={tx("Hold to peek at the frame right before this scene (f-1)", "Tahan untuk mengintip 1 frame sebelum scene ini (f-1)")}
                    >
                      {tx("Hold Peek -1f", "Intip -1f")}
                    </button>
                  </div>
                </div>
              </div>

              {/* Exact End Frame Card */}
              <div
                className="flex items-center gap-3 rounded-[6px] border p-2"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                <div
                  className="relative h-20 w-36 shrink-0 overflow-hidden rounded-[4px] border"
                  style={{
                    backgroundColor: "var(--bg-viewport)",
                    borderColor: peekEndNext ? "var(--status-warning)" : "var(--border-subtle)",
                  }}
                >
                  {readyFrames.has(endDisplayIdx) ? (
                    <img
                      src={frameUrl(endDisplayIdx)}
                      alt={`End frame ${endDisplayIdx}`}
                      draggable={false}
                      className="h-full w-full object-contain"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center">
                      <SpinnerGap
                        size={16}
                        className="animate-spin"
                        style={{ color: "var(--text-muted)" }}
                      />
                    </div>
                  )}
                  <span
                    className="font-mono-tabular absolute top-1 left-1 rounded-[3px] px-1 py-0.5 text-[9px] font-semibold"
                    style={{
                      backgroundColor: "rgba(17, 20, 24, 0.88)",
                      color: peekEndNext ? "var(--status-warning)" : "var(--accent-highlight)",
                    }}
                  >
                    {peekEndNext ? `AFTER #${endDisplayIdx}` : `LAST #${endDisplayIdx}`}
                  </span>
                </div>

                <div className="flex min-w-0 flex-1 flex-col gap-1.5">
                  <div className="text-[11px] font-medium">
                    {tx("End Frame (Inclusive)", "Frame Akhir (Inklusif)")}
                  </div>
                  <div
                    className="font-mono-tabular text-[11px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {formatTimecode(activeScene.endSec)} · f{activeScene.endFrame}
                  </div>
                  <div className="flex flex-wrap items-center gap-1">
                    <button
                      type="button"
                      disabled={activeScene.endFrame <= activeScene.startFrame}
                      onClick={() => nudgeSceneBound(activeScene, "end", -1)}
                      className="btn-quiet h-6 rounded-[4px] px-2 text-[10px] font-medium"
                      title="Trim 1 frame from end"
                    >
                      -1f
                    </button>
                    <button
                      type="button"
                      disabled={activeScene.endFrame >= scanResult.totalFrames - 1}
                      onClick={() => nudgeSceneBound(activeScene, "end", 1)}
                      className="btn-quiet h-6 rounded-[4px] px-2 text-[10px] font-medium"
                      title="Include 1 more frame at end"
                    >
                      +1f
                    </button>
                    <button
                      type="button"
                      disabled={activeScene.endFrame >= scanResult.totalFrames - 1}
                      onMouseDown={() => setPeekEndNext(true)}
                      onMouseUp={() => setPeekEndNext(false)}
                      onMouseLeave={() => setPeekEndNext(false)}
                      className="btn-quiet h-6 rounded-[4px] px-2 text-[10px] font-medium"
                      title={tx("Hold to peek at the frame right after this scene (f+1)", "Tahan untuk mengintip 1 frame sesudah scene ini (f+1)")}
                    >
                      {tx("Hold Peek +1f", "Intip +1f")}
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Right Panel: Scan Mode & Range, Detection Rules, and Frame-Exact Batch Export */}
      <aside
        aria-label="Scene detection settings and export"
        className="flex w-full shrink-0 flex-col border-t lg:min-h-0 lg:w-[348px] lg:border-t-0 lg:border-l"
        style={{
          backgroundColor: "var(--bg-surface)",
          borderColor: "var(--border-subtle)",
        }}
      >
        <div className="flex flex-1 flex-col gap-4 overflow-y-auto px-4 py-3.5 lg:min-h-0">
          {/* Scan Mode & Optional Time Range */}
          <div className="flex shrink-0 flex-col gap-2.5">
            <div className="flex items-center justify-between">
              <h2
                className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Scan Mode & Range", "Mode & Rentang Pindai")}
              </h2>
              {scanResult && !scanning && !exporting && (
                <button
                  type="button"
                  onClick={() => void runScan(scanResult.sourcePath)}
                  className="text-[11px] font-medium underline underline-offset-2"
                  style={{ color: "var(--accent-highlight)" }}
                >
                  {tx("Rescan", "Pindai Ulang")}
                </button>
              )}
            </div>

            <div
              role="group"
              aria-label="Scene scan mode"
              className="motiq-segmented grid grid-cols-2 gap-1"
            >
              {(
                [
                  { id: "full", label: "Exact Live" },
                  { id: "fast", label: "Quick Scout" },
                ] as Array<{ id: SceneScanMode; label: string }>
              ).map((opt) => {
                const active = scanMode === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={active}
                    disabled={scanning}
                    onClick={() => setScanMode(opt.id)}
                    className="motiq-seg-btn h-7 text-[11px]"
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
            <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
              {scanMode === "full"
                ? tx(
                    "Checks every frame on GPU + CPU, streaming exact scenes live with 0ms RAM thumbnails.",
                    "Memeriksa tiap frame di GPU + CPU secara langsung dengan thumbnail RAM 0ms."
                  )
                : tx(
                    "8-second keyframe overview; clicking or exporting refines full GOP frames.",
                    "Ringkasan keyframe cepat (~8 detik); klik atau ekspor akan menyempurnakan GOP penuh."
                  )}
            </p>

            {/* Optional Scan Time Range (blank = full video) */}
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label
                  htmlFor="scn-range-from"
                  className="mb-1 block text-[10px] font-medium"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("From (MM:SS)", "Dari (MM:SS)")}
                </label>
                <input
                  id="scn-range-from"
                  type="text"
                  disabled={scanning}
                  value={rangeStartText}
                  onChange={(e) => setRangeStartText(e.target.value)}
                  placeholder={tx("00:00 (Start)", "00:00 (Awal)")}
                  className="motiq-input font-mono-tabular h-7 w-full rounded-[5px] px-2 text-[11px]"
                />
              </div>
              <div>
                <label
                  htmlFor="scn-range-to"
                  className="mb-1 block text-[10px] font-medium"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("To (MM:SS)", "Sampai (MM:SS)")}
                </label>
                <input
                  id="scn-range-to"
                  type="text"
                  disabled={scanning}
                  value={rangeEndText}
                  onChange={(e) => setRangeEndText(e.target.value)}
                  placeholder={tx("End of video", "Akhir video")}
                  className="motiq-input font-mono-tabular h-7 w-full rounded-[5px] px-2 text-[11px]"
                />
              </div>
            </div>
          </div>

          {/* Scene Detection Tuning (0ms instant re-split) */}
          <div
            className="flex shrink-0 flex-col gap-3 border-t pt-3.5"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="flex items-center justify-between">
              <h2
                className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Scene Detection", "Deteksi Scene")}
              </h2>
              <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
                {tx("Instant re-split", "Pisah instan")}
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
                  ] as Array<{ id: SceneContentProfile; label: string }>
                ).map((opt) => {
                  const active = contentProfile === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => {
                        setBoundOverrides({});
                        setMergedCuts(new Set());
                        setManualSplits(new Set());
                        setContentProfile(opt.id);
                        try {
                          window.localStorage.setItem(CONTENT_PROFILE_STORAGE_KEY, opt.id);
                        } catch {
                          // ignore storage errors
                        }
                      }}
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
                      "Isolated 2D cel rules: ignores pose loops & glow flares, sharpens OP/fade cuts.",
                      "Aturan khusus anime 2D: mengabaikan loop pose & flash cahaya, mempertajam potongan OP/fade."
                    )
                  : tx(
                      "Frozen 3D / CGI rules for games, trailers, and live-action footage.",
                      "Aturan 3D / CGI untuk game, trailer, dan video live-action."
                    )}
              </p>
            </div>

            <div
              role="group"
              aria-label="Scene cut sensitivity"
              className="motiq-segmented grid grid-cols-3 gap-1"
            >
              {(
                [
                  { id: "strict", label: tx("Strict", "Ketat") },
                  { id: "balanced", label: tx("Balanced", "Seimbang") },
                  { id: "sensitive", label: tx("Sensitive", "Sensitif") },
                ] as Array<{ id: SceneSensitivity; label: string }>
              ).map((opt) => {
                const active = sensitivity === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => {
                      setBoundOverrides({});
                      setMergedCuts(new Set());
                      setManualSplits(new Set());
                      setSensitivity(opt.id);
                    }}
                    className="motiq-seg-btn h-7 text-[11px]"
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="scn-min-dur"
                className="text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Min Scene Length", "Durasi Scene Min")}
              </label>
              <select
                id="scn-min-dur"
                value={String(minDurationSec)}
                onChange={(e) => {
                  setBoundOverrides({});
                  setMergedCuts(new Set());
                  setManualSplits(new Set());
                  setMinDurationSec(Number(e.target.value) || 0.25);
                }}
                className="motiq-select h-8 w-36 rounded-[6px] px-2 text-[12px]"
              >
                  <option value="0.15">0.15s · {tx("Fast", "Cepat")}</option>
                  <option value="0.25">0.25s · {tx("Default", "Bawaan")}</option>
                <option value="0.5">0.50s</option>
                <option value="1.0">1.00s</option>
                <option value="2.0">2.00s</option>
              </select>
            </div>

            <div className="flex items-center justify-between gap-3">
              <div>
                <label htmlFor="scn-ignore-flash" className="block text-[12px] font-medium">
                  {tx("Ignore Flashes & Impact Strobes", "Abaikan Flash & Strobe Impact")}
                </label>
                <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                  {tx(
                    "Bridges white flashes and multi-frame anime impact strobes inside one shot.",
                    "Menghubungkan kilatan cahaya putih dan impact frame anime dalam satu shot."
                  )}
                </p>
              </div>
              <Switch
                id="scn-ignore-flash"
                checked={ignoreFlashes}
                onCheckedChange={(v) => {
                  setBoundOverrides({});
                  setMergedCuts(new Set());
                  setManualSplits(new Set());
                  setIgnoreFlashes(v);
                }}
              />
            </div>

            <div className="flex items-center justify-between gap-3">
              <div>
                <label htmlFor="scn-detect-dissolve" className="block text-[12px] font-medium">
                  {tx("Detect Opacity Dissolves", "Deteksi Transisi Opacity / Dissolve")}
                </label>
                <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                  {tx(
                    "Splits smooth cross-dissolves at their 50/50 midpoint while ignoring pans.",
                    "Memotong transisi cross-dissolve halus di titik tengah 50/50 tanpa terganggu pan."
                  )}
                </p>
              </div>
              <Switch
                id="scn-detect-dissolve"
                checked={detectDissolves}
                onCheckedChange={(v) => {
                  setBoundOverrides({});
                  setMergedCuts(new Set());
                  setManualSplits(new Set());
                  setDetectDissolves(v);
                }}
              />
            </div>

            {(mergedCuts.size > 0 || manualSplits.size > 0) && (
              <div
                className="flex items-center justify-between gap-2 rounded-[6px] border px-2.5 py-1.5 text-[11px]"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                <span className="font-mono-tabular" style={{ color: "var(--text-secondary)" }}>
                  {[
                    mergedCuts.size > 0
                      ? `${mergedCuts.size} ${mergedCuts.size === 1 ? "merge" : "merges"}`
                      : null,
                    manualSplits.size > 0
                      ? `${manualSplits.size} ${manualSplits.size === 1 ? "split" : "splits"}`
                      : null,
                  ]
                    .filter(Boolean)
                    .join(" · ")}{" "}
                  active
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setMergedCuts(new Set());
                    setManualSplits(new Set());
                    setBoundOverrides({});
                    showToast("Restored auto-detected cuts");
                  }}
                  className="text-[11px] font-medium underline underline-offset-2"
                  style={{ color: "var(--accent-highlight)" }}
                >
                  {tx("Undo Edits", "Batalkan Edit")}
                </button>
              </div>
            )}

            {computedScenes.length > 0 && (
              <div
                className="flex items-center justify-between gap-2 rounded-[6px] border px-2.5 py-2 text-[11px]"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                <span className="font-mono-tabular" style={{ color: "var(--text-primary)" }}>
                  {selectedScenes.length} / {computedScenes.length} {tx("selected", "dipilih")} (
                  {selectedTotalSec.toFixed(1)}s)
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedStarts(
                      new Set(
                        computedScenes
                          .filter((s) => s.durationSec >= 0.5)
                          .map((s) => s.defaultStartFrame)
                      )
                    );
                    showToast(tx("Selected clips 0.5s or longer", "Memilih klip berdurasi >= 0.5 detik"));
                  }}
                  className="text-[11px] font-medium underline underline-offset-2"
                  style={{ color: "var(--accent-highlight)" }}
                >
                  {tx("Skip <0.5s", "Lewati <0.5d")}
                </button>
              </div>
            )}
          </div>

          {/* Frame-Exact Export Settings */}
          <div
            className="flex shrink-0 flex-col gap-2.5 border-t pt-3.5"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="flex items-center justify-between">
              <h2
                className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Frame-Exact Export", "Ekspor Presisi Frame")}
              </h2>
              <span className="font-mono-tabular text-[10px]" style={{ color: "var(--status-ready)" }}>
                {tx("Zero frame bleed", "Tanpa bocor frame")}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label
                  htmlFor="scn-codec"
                  className="mb-1 block text-[11px] font-medium"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Format / Codec
                </label>
                <select
                  id="scn-codec"
                  value={codec}
                  onChange={(e) => setCodec(e.target.value as "h264" | "hevc" | "prores")}
                  className="motiq-select h-8 w-full rounded-[6px] px-2 text-[12px]"
                >
                  <option value="h264">H.264 (MP4)</option>
                  <option value="hevc">H.265 / HEVC (MP4)</option>
                  <option value="prores">ProRes 422 HQ (MOV)</option>
                </select>
              </div>

              <div>
                <label
                  htmlFor="scn-crf"
                  className="mb-1 block text-[11px] font-medium"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("Quality", "Kualitas")}
                </label>
                <select
                  id="scn-crf"
                  disabled={codec === "prores"}
                  value={String(crf)}
                  onChange={(e) => setCrf(Number(e.target.value) || 16)}
                  className="motiq-select h-8 w-full rounded-[6px] px-2 text-[12px]"
                >
                  <option value="14">CRF 14 (Master)</option>
                  <option value="16">CRF 16 ({tx("High", "Tinggi")})</option>
                  <option value="18">CRF 18 ({tx("Balanced", "Seimbang")})</option>
                  <option value="22">CRF 22 ({tx("Light", "Ringan")})</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label
                  htmlFor="scn-res"
                  className="mb-1 block text-[11px] font-medium"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("Output Resolution", "Resolusi Output")}
                </label>
                <select
                  id="scn-res"
                  value={String(targetHeight)}
                  onChange={(e) => setTargetHeight(Number(e.target.value) || 0)}
                  className="motiq-select h-8 w-full rounded-[6px] px-2 text-[12px]"
                >
                  <option value="0">
                    {scanResult
                      ? `${tx("Original", "Asli")} (${scanResult.height}p)`
                      : tx("Original (Exact)", "Asli (Eksak)")}
                  </option>
                  <option value="2160">2160p (4K)</option>
                  <option value="1440">1440p (2K)</option>
                  <option value="1080">1080p (Full HD)</option>
                  <option value="720">720p (HD)</option>
                  <option value="540">540p</option>
                </select>
              </div>

              <div>
                <label
                  htmlFor="scn-fps"
                  className="mb-1 block text-[11px] font-medium"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("Output FPS", "FPS Output")}
                </label>
                <select
                  id="scn-fps"
                  value={String(targetFps)}
                  onChange={(e) => setTargetFps(Number(e.target.value) || 0)}
                  className="motiq-select h-8 w-full rounded-[6px] px-2 text-[12px]"
                >
                  <option value="0">{tx("Original (Exact)", "Asli (Eksak)")}</option>
                  <option value="23.976">23.976 fps</option>
                  <option value="24">24 fps</option>
                  <option value="30">30 fps</option>
                  <option value="60">60 fps</option>
                </select>
              </div>
            </div>

            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="scn-audio"
                className="text-[11px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                Audio
              </label>
              <select
                id="scn-audio"
                value={audioMode}
                onChange={(e) => setAudioMode(e.target.value as AudioMode)}
                className="motiq-select h-8 w-40 rounded-[6px] px-2 text-[12px]"
              >
                <option value="copy">{tx("Copy Original", "Salin Asli")}</option>
                <option value="encode_aac">AAC 192k</option>
                <option value="mute">{tx("Mute", "Bisu")}</option>
              </select>
            </div>

            <div>
              <label
                htmlFor="scn-outdir"
                className="mb-1 block text-[11px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Output Folder (blank = next to source)", "Folder Output (kosong = sebelah sumber)")}
              </label>
              <div className="flex gap-1.5">
                <input
                  id="scn-outdir"
                  type="text"
                  value={outputDir}
                  onChange={(e) => setOutputDir(e.target.value)}
                  placeholder={tx("Same folder as source video", "Folder sama dengan video sumber")}
                  className="motiq-input font-mono-tabular h-8 min-w-0 flex-1 rounded-[6px] px-2 text-[11px]"
                />
                {isTauri && (
                  <button
                    type="button"
                    aria-label="Choose scene export folder"
                    onClick={async () => {
                      const picked = await pickDirectory();
                      if (picked) setOutputDir(picked);
                    }}
                    className="btn-secondary flex h-8 w-8 shrink-0 items-center justify-center rounded-[6px]"
                  >
                    <FolderOpen size={14} aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Sticky Pipeline & Export Footer */}
        <div
          className="flex shrink-0 flex-col gap-2 border-t px-4 py-3"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border-subtle)",
          }}
        >
          {exporting && exportProgress && (
            <div className="flex flex-col gap-1">
              <div
                className="h-1.5 w-full overflow-hidden rounded-full"
                style={{ backgroundColor: "var(--bg-canvas)" }}
              >
                <div
                  className="h-full rounded-full transition-[width] duration-150"
                  style={{
                    width: `${Math.max(4, Math.min(100, exportProgress.percent))}%`,
                    backgroundColor: "var(--accent-highlight)",
                  }}
                />
              </div>
              <p
                className="font-mono-tabular truncate text-[10px]"
                style={{ color: "var(--text-muted)" }}
              >
                {exportProgress.completed}/{exportProgress.total} · {exportProgress.currentLabel}
              </p>
            </div>
          )}

          {refiningScout && (
            <div
              className="font-mono-tabular flex items-center gap-1.5 text-[11px]"
              style={{ color: "var(--accent-highlight)" }}
            >
              <SpinnerGap size={12} className="animate-spin" />
              <span>
                {tx(
                  "Refining selected GOPs to exact frame cuts...",
                  "Menyempurnakan GOP terpilih ke potongan frame akurat..."
                )}
              </span>
            </div>
          )}

          {scanResult && selectedScenes.length > 0 && !exporting && (
            <button
              type="button"
              disabled={refiningScout || !isTauri}
              onClick={() => void handleSendSelectedToDetect()}
              className="btn-secondary flex h-9 w-full items-center justify-center gap-2 rounded-[6px] px-3 text-[12px] font-medium"
              title="Send selected scenes straight into Detect Frame batch queue without exporting first"
            >
              <Scan size={14} aria-hidden="true" />
              <span>
                {tx(
                  `Detect Frame (${selectedScenes.length} Scenes, No Export)`,
                  `Detect Frame (${selectedScenes.length} Scene, Tanpa Ekspor)`
                )}
              </span>
            </button>
          )}

          {exporting ? (
            <button
              type="button"
              onClick={() => void cancelSceneExport()}
              className="btn-secondary flex h-9 w-full items-center justify-center gap-2 rounded-[6px] px-3 text-[12px] font-semibold"
              style={{ borderColor: "var(--status-error)", color: "var(--status-error)" }}
            >
              <SpinnerGap size={14} className="animate-spin" />
              <span>{tx("Cancel Export", "Batalkan Ekspor")}</span>
            </button>
          ) : (
            <button
              type="button"
              disabled={!scanResult || selectedScenes.length === 0 || refiningScout || !isTauri}
              onClick={() => void handleExportSelected()}
              className="btn-primary flex h-9 w-full items-center justify-center gap-2 rounded-[6px] px-3 text-[12px] font-semibold"
            >
              <Export size={14} aria-hidden="true" />
              <span>
                {selectedScenes.length > 0
                  ? tx(
                      `Export ${selectedScenes.length} Selected ${selectedScenes.length === 1 ? "Clip" : "Clips"}`,
                      `Ekspor ${selectedScenes.length} Klip Terpilih`
                    )
                  : tx("Select Scenes to Export", "Pilih Scene untuk Ekspor")}
              </span>
            </button>
          )}

          {lastExport && lastExport.clips.length > 0 && (
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={() =>
                  onSendToRenderQueue(lastExport.clips.map((c) => c.outputPath))
                }
                className="btn-secondary flex h-8 flex-1 items-center justify-center gap-1.5 rounded-[6px] px-2.5 text-[11px] font-medium"
                style={{
                  backgroundColor: "var(--status-ready-bg)",
                  borderColor: "var(--status-ready)",
                  color: "var(--status-ready)",
                }}
              >
                <CheckCircle size={13} weight="fill" aria-hidden="true" />
                <span>
                  {tx(
                    `Send ${lastExport.clips.length} to Render Studio`,
                    `Kirim ${lastExport.clips.length} ke Render Studio`
                  )}
                </span>
                <ArrowRight size={12} aria-hidden="true" />
              </button>
              <button
                type="button"
                title="Show first exported clip in Explorer"
                onClick={() =>
                  void revealInExplorer(lastExport.clips[0].outputPath).catch(() => {})
                }
                className="btn-secondary flex h-8 w-8 shrink-0 items-center justify-center rounded-[6px]"
              >
                <FolderOpen size={13} aria-hidden="true" />
              </button>
            </div>
          )}

          {!isTauri && (
            <p className="flex items-center gap-1 text-[10px]" style={{ color: "var(--text-muted)" }}>
              <WarningCircle size={12} />
              <span>Desktop runtime required for scene scanning and export.</span>
            </p>
          )}
        </div>
      </aside>
    </div>
  );
}
