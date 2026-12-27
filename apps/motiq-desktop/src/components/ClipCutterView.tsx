import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  ArrowRight,
  CheckCircle,
  Export,
  FilmStrip,
  FolderOpen,
  Pause,
  Play,
  Scan,
  Scissors,
  SpeakerHigh,
  SpeakerSlash,
  SpinnerGap,
  Trash,
  WarningCircle,
} from "@phosphor-icons/react";
import { Slider } from "@/components/ui/Slider";
import { Switch } from "@/components/ui/Switch";
import { useI18n } from "@/lib/i18n";
import {
  cancelCutterPrepare,
  exportCutterClip,
  getMpvStatus,
  inspectCutterAeCache,
  mpvCommand,
  mpvLoadFile,
  mpvSetBounds,
  pickDirectory,
  pickVideoFile,
  prepareCutterMedia,
  revealInExplorer,
  setCutterAePriority,
  startCutterAeCache,
  stopCutterAeCache,
  subscribeCutterAeChunks,
  subscribeCutterProgress,
  subscribeMpvState,
} from "@/lib/backend";
import { MseCacheController, mergeCachedChunkSpans } from "@/lib/mseCachePlayer";
import type {
  ActivityLogEntry,
  AeCacheSessionPayload,
  AudioMode,
  ContainerFormat,
  CutterEncodeMode,
  CutterEncodeSettings,
  CutterMediaPayload,
  CutterPreviewQuality,
  CutterProgressEvent,
  CutterSegment,
  DetectClipHandoff,
  EncoderBackendChoice,
  MpvBounds,
} from "@/types/motiq";

interface ClipCutterViewProps {
  isActive: boolean;
  droppedFile?: { path: string; seq: number } | null;
  onSendClipsToQueue: (paths: string[]) => void;
  onSendToDetectFrame: (clips: DetectClipHandoff[]) => void;
  onLog: (level: ActivityLogEntry["level"], message: string) => void;
  isTauri: boolean;
}

const SPEED_STEPS = [0.25, 0.5, 1, 1.5, 2, 4];
const FPS_PRESETS = [0, 23.976, 24, 25, 30, 48, 60];

function formatTimecode(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.000";
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  const whole = Math.floor(rem);
  const ms = Math.round((rem - whole) * 1000) % 1000;
  return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

function formatBytes(bytes: number | null): string {
  if (bytes === null || bytes <= 0) return "0 B";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function extractName(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

export function ClipCutterView({
  isActive,
  droppedFile,
  onSendClipsToQueue,
  onSendToDetectFrame,
  onLog,
  isTauri,
}: ClipCutterViewProps) {
  const { tx } = useI18n();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const timelineRef = useRef<HTMLDivElement | null>(null);
  const playheadElRef = useRef<HTMLDivElement | null>(null);
  const timecodeElRef = useRef<HTMLSpanElement | null>(null);
  const frameElRef = useRef<HTMLSpanElement | null>(null);
  const browserFileRef = useRef<HTMLInputElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const exportChainRef = useRef<Promise<void>>(Promise.resolve());
  const nextSegIndexRef = useRef(1);
  const fallbackAttemptedRef = useRef<Set<string>>(new Set());
  const lastDropSeqRef = useRef(0);
  const pendingSeekRef = useRef<number | null>(null);
  const queuedSeekRef = useRef<{ time: number; fast: boolean } | null>(null);
  const resumeSwapRef = useRef<{ realTime: number; playing: boolean } | null>(null);
  const mseCtrlRef = useRef<MseCacheController | null>(null);
  const lastPriorityChunkRef = useRef<number>(-1);
  const lastMpvFastSeekMsRef = useRef<number>(0);
  const mpvSeekingRef = useRef<boolean>(false);
  const mpvQueuedSeekRef = useRef<{ time: number; fast: boolean } | null>(null);
  const isDraggingTimelineRef = useRef<boolean>(false);
  const mpvTimeRef = useRef<{ pos: number; wallMs: number; speed: number; paused: boolean }>({
    pos: 0,
    wallMs: 0,
    speed: 1,
    paused: true,
  });

  // Native libmpv GPU player state (preferred when runtime/libmpv-2.dll is bundled)
  const [mpvAvailable, setMpvAvailable] = useState(false);
  const [mpvActive, setMpvActive] = useState(false);
  const [mpvHwdec, setMpvHwdec] = useState("");
  const [mpvSeekingUi, setMpvSeekingUi] = useState(false);
  const [preferredPlayerMode, setPreferredPlayerMode] = useState<"gpu" | "cache">(() =>
    window.localStorage.getItem("motiq-cutter-player-mode") === "cache" ? "cache" : "gpu"
  );
  const mpvProbeDoneRef = useRef(false);
  const mpvAvailableRef = useRef(mpvAvailable);
  mpvAvailableRef.current = mpvAvailable;
  const mpvActiveRef = useRef(mpvActive);
  mpvActiveRef.current = mpvActive;
  const preferredPlayerModeRef = useRef(preferredPlayerMode);
  preferredPlayerModeRef.current = preferredPlayerMode;
  const isActiveRef = useRef(isActive);
  isActiveRef.current = isActive;

  const [mediaInfo, setMediaInfo] = useState<CutterMediaPayload | null>(null);
  const [previewSrc, setPreviewSrc] = useState<string>("");
  const [loadingMedia, setLoadingMedia] = useState(false);
  const [bgQualityLoading, setBgQualityLoading] = useState<CutterPreviewQuality | null>(null);
  const [prepProgress, setPrepProgress] = useState<CutterProgressEvent | null>(null);
  const [mediaError, setMediaError] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  // After Effects-style Green Bar persistent disk cache state
  const [aeSession, setAeSession] = useState<AeCacheSessionPayload | null>(null);
  const [aeActive, setAeActive] = useState(false);
  const [aeRunning, setAeRunning] = useState(false);
  const [aeCachedChunks, setAeCachedChunks] = useState<number[]>([]);
  const [aeCacheBytes, setAeCacheBytes] = useState(0);
  const [aeWaitingChunk, setAeWaitingChunk] = useState<number | null>(null);

  const aeSessionRef = useRef(aeSession);
  aeSessionRef.current = aeSession;
  const aeActiveRef = useRef(aeActive);
  aeActiveRef.current = aeActive;

  const [duration, setDuration] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  // All previews default to muted on startup; user explicitly clicks to unmute.
  const [isMuted, setIsMuted] = useState<boolean>(true);

  const [inPoint, setInPoint] = useState<number | null>(null);
  const [outPoint, setOutPoint] = useState<number | null>(null);
  const [segments, setSegments] = useState<CutterSegment[]>([]);
  const [autoExportOnSpace, setAutoExportOnSpace] = useState(false);
  const [outputDir, setOutputDir] = useState("");
  const [toast, setToast] = useState<string | null>(null);
  const [isDraggingTimeline, setIsDraggingTimeline] = useState(false);

  const [encodeSettings, setEncodeSettings] = useState<CutterEncodeSettings>({
    mode: "lossless_copy",
    container: "mp4",
    codec: "auto",
    encoderBackend: "auto",
    crf: 22,
    targetHeight: 0,
    targetFps: 0,
    audioMode: "copy",
    preserveColor: true,
  });
  const [customFpsMode, setCustomFpsMode] = useState(false);
  const [customFpsInput, setCustomFpsInput] = useState("30");

  const mediaInfoRef = useRef(mediaInfo);
  mediaInfoRef.current = mediaInfo;
  const encodeSettingsRef = useRef(encodeSettings);
  encodeSettingsRef.current = encodeSettings;
  const outputDirRef = useRef(outputDir);
  outputDirRef.current = outputDir;
  const segmentsRef = useRef(segments);
  segmentsRef.current = segments;

  const fps = mediaInfo?.sourceFpsFloat && mediaInfo.sourceFpsFloat > 0 ? mediaInfo.sourceFpsFloat : 30;
  const frameStep = 1 / fps;
  const previewOffset = mediaInfo?.previewOffsetSec ?? 0;
  const currentSourceTime = previewOffset + currentTime;
  const currentFrame = Math.max(0, Math.round(currentSourceTime * fps));
  const durationRef = useRef(duration);
  durationRef.current = duration;
  const fpsRef = useRef(fps);
  fpsRef.current = fps;
  const previewOffsetRef = useRef(previewOffset);
  previewOffsetRef.current = previewOffset;

  // Directly updates CTI playhead, timecode, and frame counter at 60Hz+ with zero React re-renders.
  const paintPlayhead = useCallback((localSec: number) => {
    const dur = durationRef.current;
    const clamped = Math.max(0, dur > 0 ? Math.min(dur, localSec) : localSec);
    const realSec = previewOffsetRef.current + clamped;
    if (playheadElRef.current) {
      const pctVal = dur > 0 ? `${Math.max(0, Math.min(100, (clamped / dur) * 100))}%` : "0%";
      playheadElRef.current.style.left = pctVal;
    }
    if (timecodeElRef.current) {
      timecodeElRef.current.textContent = formatTimecode(realSec);
    }
    if (frameElRef.current) {
      frameElRef.current.textContent = `Frame ${Math.max(0, Math.round(realSec * fpsRef.current))}`;
    }
  }, []);

  const computeViewportBounds = useCallback((visible: boolean): MpvBounds => {
    const el = viewportRef.current;
    if (!el || !visible) {
      return { x: 0, y: 0, width: 0, height: 0, visible: false };
    }
    const rect = el.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const pad = 8;
    const x = Math.round((rect.left + pad) * dpr);
    const y = Math.round((rect.top + pad) * dpr);
    const width = Math.max(0, Math.round((rect.width - pad * 2) * dpr));
    const height = Math.max(0, Math.round((rect.height - pad * 2) * dpr));
    return { x, y, width, height, visible: width > 8 && height > 8 };
  }, []);

  const getActiveLocalTime = useCallback((): number => {
    if (pendingSeekRef.current !== null) return pendingSeekRef.current;
    if (mpvActiveRef.current) {
      const mt = mpvTimeRef.current;
      if (mt.paused || mpvSeekingRef.current) return mt.pos;
      const elapsed = Math.max(0, (performance.now() - mt.wallMs) / 1000);
      const est = mt.pos + elapsed * mt.speed;
      return durationRef.current > 0 ? Math.min(durationRef.current, est) : est;
    }
    const v = videoRef.current;
    return v ? v.currentTime : currentTime;
  }, [currentTime]);

  useEffect(() => {
    if (mpvActiveRef.current) {
      void mpvCommand("set_mute", undefined, isMuted);
    } else if (videoRef.current) {
      videoRef.current.muted = isMuted;
    }
  }, [isMuted]);

  // Smooth real-time CTI movement synced to monitor refresh while playing (both mpv & HTML5).
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    const tick = () => {
      if (mpvActiveRef.current) {
        const mt = mpvTimeRef.current;
        if (!mt.paused && !mpvSeekingRef.current && !isDraggingTimelineRef.current) {
          const elapsed = Math.max(0, (performance.now() - mt.wallMs) / 1000);
          paintPlayhead(mt.pos + elapsed * mt.speed);
        }
        rafId = window.requestAnimationFrame(tick);
        return;
      }
      const v = videoRef.current;
      if (v && !v.paused) {
        const t = v.currentTime;
        paintPlayhead(t);
        if (aeActiveRef.current && aeSessionRef.current && mseCtrlRef.current) {
          const ch = Math.max(
            0,
            Math.min(
              aeSessionRef.current.totalChunks - 1,
              Math.floor(t / aeSessionRef.current.chunkSec)
            )
          );
          if (ch !== lastPriorityChunkRef.current) {
            lastPriorityChunkRef.current = ch;
            mseCtrlRef.current.focusTime(t, false);
            void setCutterAePriority(ch);
          }
        }
        rafId = window.requestAnimationFrame(tick);
      }
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [isPlaying, paintPlayhead]);

  // Detect native libmpv availability on mount & subscribe to mpv live playback events.
  useEffect(() => {
    if (!isTauri) return;
    let disposed = false;
    let unMpv: (() => void) | undefined;

    void getMpvStatus()
      .then((info) => {
        if (!disposed) {
          mpvProbeDoneRef.current = true;
          mpvAvailableRef.current = info.available;
          setMpvAvailable(info.available);
        }
      })
      .catch(() => {
        mpvProbeDoneRef.current = true;
      });

    subscribeMpvState((ev) => {
      if (disposed || !mpvActiveRef.current) return;
      mpvSeekingRef.current = ev.seeking;
      setMpvSeekingUi(ev.seeking);
      if (ev.duration > 0) {
        setDuration(ev.duration);
        durationRef.current = ev.duration;
      }
      setIsPlaying(!ev.paused);
      if (ev.hwdec !== undefined) {
        setMpvHwdec(ev.hwdec);
      }
      if (!ev.seeking) {
        mpvTimeRef.current = {
          pos: ev.timePos,
          wallMs: performance.now(),
          speed: ev.speed || 1,
          paused: ev.paused,
        };
        const queued = mpvQueuedSeekRef.current;
        if (queued) {
          mpvQueuedSeekRef.current = null;
          mpvSeekingRef.current = true;
          setMpvSeekingUi(true);
          void mpvCommand(queued.fast ? "seek_fast" : "seek_exact", queued.time);
          return;
        }
        if (!isDraggingTimelineRef.current) {
          pendingSeekRef.current = null;
          paintPlayhead(ev.timePos);
          if (ev.paused) {
            setCurrentTime(ev.timePos);
          }
        }
      } else {
        // Freeze extrapolation while mpv is mid-seek so CTI never drifts forward and snaps back.
        mpvTimeRef.current = {
          ...mpvTimeRef.current,
          paused: true,
          wallMs: performance.now(),
        };
      }
    })
      .then((fn) => {
        if (disposed) fn();
        else unMpv = fn;
      })
      .catch(() => { });

    return () => {
      disposed = true;
      unMpv?.();
    };
  }, [isTauri, paintPlayhead]);

  // Keep native libmpv child HWND locked to the viewport rectangle across tab switches, resizes & sidebar toggles.
  useEffect(() => {
    if (!isTauri) return;
    if (!isActive) {
      if (mpvActiveRef.current) {
        void mpvCommand("pause");
        void mpvSetBounds({ x: 0, y: 0, width: 0, height: 0, visible: false });
      } else if (videoRef.current && !videoRef.current.paused) {
        videoRef.current.pause();
      }
      return;
    }
    const shouldShow = isActive && mpvActive && !loadingMedia && !mediaError;
    const sync = () => {
      void mpvSetBounds(computeViewportBounds(shouldShow));
    };
    sync();
    if (!shouldShow) return;

    const el = viewportRef.current;
    const ro = el ? new ResizeObserver(sync) : null;
    if (el && ro) ro.observe(el);
    window.addEventListener("resize", sync);
    window.addEventListener("scroll", sync, true);
    const raf = window.requestAnimationFrame(sync);
    return () => {
      window.cancelAnimationFrame(raf);
      ro?.disconnect();
      window.removeEventListener("resize", sync);
      window.removeEventListener("scroll", sync, true);
    };
  }, [computeViewportBounds, isActive, isTauri, loadingMedia, mediaError, mpvActive]);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => setToast(null), 1900);
  }, []);

  useEffect(() => {
    if (!isTauri) return;
    let disposed = false;
    let unProg: (() => void) | undefined;
    let unAe: (() => void) | undefined;
    subscribeCutterProgress((ev) => {
      if (!disposed) setPrepProgress(ev);
    })
      .then((fn) => {
        if (disposed) fn();
        else unProg = fn;
      })
      .catch(() => { });
    subscribeCutterAeChunks((ev) => {
      if (disposed) return;
      if (aeSessionRef.current && ev.cacheId !== aeSessionRef.current.cacheId) return;
      setAeRunning(ev.running);
      setAeCacheBytes(ev.totalCacheBytes);
      if (ev.chunkIndex !== 0xffffffff) {
        setAeCachedChunks((prev) =>
          prev.includes(ev.chunkIndex) ? prev : [...prev, ev.chunkIndex]
        );
        mseCtrlRef.current?.notifyChunkCached(ev.chunkIndex);
      }
    })
      .then((fn) => {
        if (disposed) fn();
        else unAe = fn;
      })
      .catch(() => { });
    return () => {
      disposed = true;
      unProg?.();
      unAe?.();
    };
  }, [isTauri]);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
      mseCtrlRef.current?.detach();
      void stopCutterAeCache();
      if (mpvActiveRef.current) {
        void mpvCommand("pause");
        void mpvSetBounds({ x: 0, y: 0, width: 0, height: 0, visible: false });
      }
    };
  }, []);

  const loadNativeVideo = useCallback(
    async (
      path: string,
      quality: CutterPreviewQuality = "full",
      opts?: { forceHtml5?: boolean; preserveSegments?: boolean; seekToSec?: number }
    ) => {
      // Wait for initial libmpv probe if a file was dropped on cold start so GPU mode never races.
      let canUseMpv = mpvAvailableRef.current;
      if (isTauri && !mpvProbeDoneRef.current) {
        try {
          const info = await getMpvStatus();
          mpvProbeDoneRef.current = true;
          mpvAvailableRef.current = info.available;
          setMpvAvailable(info.available);
          canUseMpv = info.available;
        } catch {
          mpvProbeDoneRef.current = true;
          canUseMpv = false;
        }
      }
      const wantCacheMode =
        opts?.forceHtml5 !== undefined
          ? opts.forceHtml5
          : preferredPlayerModeRef.current === "cache";
      const preferMpv = !wantCacheMode && canUseMpv && isTauri;
      if (quality === "full") {
        fallbackAttemptedRef.current.delete(path);
      }
      resumeSwapRef.current = null;
      mseCtrlRef.current?.detach();
      void stopCutterAeCache();
      setAeActive(false);
      setAeRunning(false);
      setAeSession(null);
      setAeCachedChunks([]);
      setAeCacheBytes(0);
      setAeWaitingChunk(null);
      lastPriorityChunkRef.current = -1;
      setBgQualityLoading(null);
      setMediaError(null);

      if (preferMpv) {
        setLoadingMedia(true);
        setPrepProgress(null);
        try {
          const bounds = computeViewportBounds(true);
          const loaded = await mpvLoadFile(path, bounds, isMuted);
          const dur = loaded.media.duration_sec ?? 0;
          setMediaInfo({
            mediaId: "mpv",
            sourcePath: loaded.sourcePath,
            previewUrl: "",
            isProxy: false,
            previewMode: "direct",
            previewQuality: "full",
            previewOffsetSec: 0,
            proxyPath: null,
            proxySizeBytes: 0,
            sourceSizeBytes: loaded.sourceSizeBytes,
            media: loaded.media,
            sourceFpsFloat: loaded.sourceFpsFloat,
            sourceExt: loaded.sourceExt,
          });
          setPreviewSrc("");
          setMpvActive(true);
          mpvActiveRef.current = true;
          mpvSeekingRef.current = false;
          mpvQueuedSeekRef.current = null;
          setMpvSeekingUi(false);
          setDuration(dur);
          durationRef.current = dur;
          const startPos = opts?.seekToSec ? Math.max(0, Math.min(dur, opts.seekToSec)) : 0;
          mpvTimeRef.current = { pos: startPos, wallMs: performance.now(), speed: 1, paused: true };
          setCurrentTime(startPos);
          paintPlayhead(startPos);
          setIsPlaying(false);
          setPlaybackRate(1);
          if (!opts?.preserveSegments) {
            setInPoint(null);
            setOutPoint(null);
            setSegments([]);
            nextSegIndexRef.current = 1;
          }
          if (startPos > 0.01) {
            void mpvCommand("seek_exact", startPos);
          }
          showToast("Loaded with mpv GPU (instant)");
          onLog("info", `Clip Cutter opened ${extractName(path)} via native libmpv GPU`);
          return;
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          onLog("warn", `libmpv load failed (${msg}); falling back to HTML5 player.`);
          setMpvActive(false);
          mpvActiveRef.current = false;
          void mpvSetBounds({ x: 0, y: 0, width: 0, height: 0, visible: false });
        } finally {
          setLoadingMedia(false);
        }
      }

      // HTML5 / WebView2 fallback or user-chosen HTML5 mode
      if (mpvActiveRef.current) {
        void mpvCommand("stop");
        void mpvSetBounds({ x: 0, y: 0, width: 0, height: 0, visible: false });
        setMpvActive(false);
        mpvActiveRef.current = false;
      }

      setLoadingMedia(true);
      setPrepProgress(null);
      try {
        const payload = await prepareCutterMedia(path, quality);
        if (opts?.seekToSec && opts.seekToSec > 0.01) {
          resumeSwapRef.current = { realTime: opts.seekToSec, playing: false };
        }
        setMediaInfo(payload);
        setPreviewSrc(payload.previewUrl);
        setDuration(payload.media.duration_sec ?? 0);
        setCurrentTime(opts?.seekToSec ?? 0);
        setIsPlaying(false);
        setPlaybackRate(1);
        if (!opts?.preserveSegments) {
          setInPoint(null);
          setOutPoint(null);
          setSegments([]);
          nextSegIndexRef.current = 1;
        }
        const modeLabel =
          payload.previewMode === "direct"
            ? "Full (Direct)"
            : payload.previewMode === "remux"
              ? `Full (Remux ${formatBytes(payload.proxySizeBytes)})`
              : `${payload.previewQuality === "half" ? "Half 1/2" : "Quarter 1/4"} Proxy (${formatBytes(payload.proxySizeBytes)})`;
        showToast(`Loaded: ${modeLabel}`);
        onLog("info", `Clip Cutter opened ${extractName(path)} (${modeLabel})`);

        void inspectCutterAeCache(path, "quarter")
          .then((existing) => {
            if (mediaInfoRef.current?.sourcePath !== path) return;
            if (existing.cachedChunks.length > 0) {
              setAeSession(existing);
              setAeCachedChunks(existing.cachedChunks);
              setAeCacheBytes(existing.totalCacheBytes);
              showToast(
                `Restored ${existing.cachedChunks.length}/${existing.totalChunks} cached Green Bar chunks`
              );
            }
          })
          .catch(() => { });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (msg.toLowerCase().includes("cancelled")) {
          showToast("Cancelled loading video");
          setMediaError(null);
        } else {
          setMediaError(msg);
          onLog("error", `Clip Cutter failed: ${msg}`);
        }
      } finally {
        setLoadingMedia(false);
        setPrepProgress(null);
      }
    },
    [computeViewportBounds, isMuted, isTauri, onLog, paintPlayhead, showToast]
  );

  // Starts/resumes After Effects-style persistent Green Bar disk caching and attaches MSE playback.
  const enterAeCacheMode = useCallback(
    async (aeQuality: "quarter" | "half") => {
      const current = mediaInfoRef.current;
      const v = videoRef.current;
      if (!current || !v || !isTauri) return;

      void cancelCutterPrepare();
      setBgQualityLoading(null);

      const sourcePath = current.sourcePath;
      const curLocal = pendingSeekRef.current ?? v.currentTime;
      const realNow = previewOffsetRef.current + curLocal;
      const wasPlaying = !v.paused;
      const prioChunk = Math.max(0, Math.floor(realNow / 10));

      try {
        const session = await startCutterAeCache(sourcePath, aeQuality, prioChunk);
        if (mediaInfoRef.current?.sourcePath !== sourcePath) return;

        mseCtrlRef.current?.detach();
        const ctrl = new MseCacheController({
          onWaitingChunk: (ch) => setAeWaitingChunk(ch),
          onError: (msg) => {
            showToast("MSE cache error; reverting to Full");
            onLog("error", `AE Green Bar cache error: ${msg}`);
            setAeActive(false);
          },
          onSeekApplied: (timeSec) => {
            pendingSeekRef.current = null;
            setCurrentTime(timeSec);
            paintPlayhead(timeSec);
          },
        });
        mseCtrlRef.current = ctrl;

        previewOffsetRef.current = 0;
        lastPriorityChunkRef.current = prioChunk;
        setAeSession(session);
        setAeCachedChunks(session.cachedChunks);
        setAeCacheBytes(session.totalCacheBytes);
        setAeRunning(session.cachedChunks.length < session.totalChunks);
        setDuration(session.durationSec);
        durationRef.current = session.durationSec;
        setAeActive(true);
        setMediaInfo((prev) =>
          prev
            ? {
              ...prev,
              previewOffsetSec: 0,
              previewQuality: aeQuality === "half" ? "ae_half" : "ae_quarter",
            }
            : prev
        );

        const ok = ctrl.attach(v, session, realNow, wasPlaying);
        if (!ok) {
          setAeActive(false);
          void stopCutterAeCache();
          return;
        }
        v.playbackRate = playbackRate;
        v.muted = isMuted;
        paintPlayhead(realNow);

        const qLabel = aeQuality === "half" ? "Half" : "Quarter";
        showToast(
          `AE Cache (${qLabel}): ${session.cachedChunks.length}/${session.totalChunks} green on disk`
        );
        onLog(
          "info",
          `Clip Cutter AE Cache (${qLabel}) active: ${session.cachedChunks.length}/${session.totalChunks} chunks cached`
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        showToast("Failed to start AE Cache");
        onLog("error", `Clip Cutter AE Cache failed: ${msg}`);
      }
    },
    [isMuted, isTauri, onLog, paintPlayhead, playbackRate, showToast]
  );

  // Non-blocking background quality switcher: keeps current playback & segments intact while building Half/Quarter proxy.
  const switchPreviewQuality = useCallback(
    async (quality: CutterPreviewQuality, forceRecenter = false) => {
      const current = mediaInfoRef.current;
      if (!current || !isTauri) return;
      if (quality === "ae_quarter") {
        await enterAeCacheMode("quarter");
        return;
      }
      if (quality === "ae_half") {
        await enterAeCacheMode("half");
        return;
      }
      if (!forceRecenter && current.previewQuality === quality && bgQualityLoading === null && !aeActiveRef.current) {
        return;
      }

      // Leaving AE Cache mode pauses workers while preserving all green chunks on disk.
      if (aeActiveRef.current) {
        void stopCutterAeCache();
        mseCtrlRef.current?.detach();
        setAeActive(false);
        setAeRunning(false);
        setAeWaitingChunk(null);
      }

      const sourcePath = current.sourcePath;
      const vNow = videoRef.current;
      const localNow = pendingSeekRef.current ?? (vNow ? vNow.currentTime : 0);
      const centerRealSec = previewOffsetRef.current + localNow;
      setBgQualityLoading(quality);
      setPrepProgress(null);
      try {
        const payload = await prepareCutterMedia(
          sourcePath,
          quality,
          quality === "quarter_window" ? centerRealSec : null
        );
        if (mediaInfoRef.current?.sourcePath !== sourcePath) {
          return;
        }
        const v = videoRef.current;
        const curLocal = pendingSeekRef.current ?? (v ? v.currentTime : 0);
        const curReal = previewOffsetRef.current + curLocal;
        const wasPlaying = v ? !v.paused : false;
        resumeSwapRef.current = { realTime: curReal, playing: wasPlaying };
        previewOffsetRef.current = payload.previewOffsetSec;
        setMediaInfo(payload);
        setPreviewSrc(payload.previewUrl);
        const label =
          payload.previewQuality === "full"
            ? "Full (Original)"
            : payload.previewQuality === "half"
              ? `Half 1/2 Proxy (${formatBytes(payload.proxySizeBytes)})`
              : payload.previewQuality === "quarter_window"
                ? `Quarter ±1m Window (${formatBytes(payload.proxySizeBytes)})`
                : `Quarter 1/4 Proxy (${formatBytes(payload.proxySizeBytes)})`;
        showToast(`Preview switched to ${label}`);
        onLog("info", `Clip Cutter switched preview to ${label}`);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (msg.toLowerCase().includes("cancelled")) {
          showToast("Cancelled background proxy");
        } else {
          showToast("Preview switch failed");
          onLog("error", `Clip Cutter quality switch failed: ${msg}`);
        }
      } finally {
        setBgQualityLoading(null);
        setPrepProgress(null);
      }
    },
    [bgQualityLoading, enterAeCacheMode, isTauri, onLog, showToast]
  );

  useEffect(() => {
    if (!droppedFile || droppedFile.seq === lastDropSeqRef.current) return;
    lastDropSeqRef.current = droppedFile.seq;
    void loadNativeVideo(droppedFile.path, "full");
  }, [droppedFile, loadNativeVideo]);

  const handleOpenPicker = async () => {
    if (isTauri) {
      const picked = await pickVideoFile();
      if (picked) {
        void loadNativeVideo(picked, "full");
      }
    } else {
      browserFileRef.current?.click();
    }
  };

  const handleBrowserFile = (file: File) => {
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    const url = URL.createObjectURL(file);
    objectUrlRef.current = url;
    setMediaInfo({
      mediaId: "browser",
      sourcePath: file.name,
      previewUrl: url,
      isProxy: false,
      previewMode: "direct",
      previewQuality: "full",
      previewOffsetSec: 0,
      proxyPath: null,
      proxySizeBytes: 0,
      sourceSizeBytes: file.size,
      media: {
        path: file.name,
        format_name: "mp4",
        duration_sec: null,
        width: 1920,
        height: 1080,
        codec_name: "browser",
        r_frame_rate: { num: 30, den: 1 },
        avg_frame_rate: null,
        is_vfr: false,
        estimated_frames: null,
        color: {
          pixel_format: "yuv420p",
          bit_depth: 8,
          color_space: "bt709",
          color_transfer: "bt709",
          color_primaries: "bt709",
          color_range: "limited",
          mastering_display: null,
          content_light_level: null,
        },
        audio_streams: 1,
        subtitle_streams: 0,
        attachment_streams: 0,
      },
      sourceFpsFloat: 30,
      sourceExt: "mp4",
    });
    setPreviewSrc(url);
    setCurrentTime(0);
    setIsPlaying(false);
    setPlaybackRate(1);
    setInPoint(null);
    setOutPoint(null);
    setSegments([]);
    nextSegIndexRef.current = 1;
    setMediaError(null);
  };

  const dispatchVideoSeek = useCallback((v: HTMLVideoElement, target: number, fast: boolean) => {
    if (fast && typeof v.fastSeek === "function") {
      v.fastSeek(target);
    } else {
      v.currentTime = target;
    }
  }, []);

  const seekTo = useCallback(
    (targetSec: number, fast = false) => {
      const v = videoRef.current;
      const maxDur = mpvActiveRef.current
        ? durationRef.current
        : v && Number.isFinite(v.duration) && v.duration > 0
          ? v.duration
          : durationRef.current;
      const clamped = Math.max(0, maxDur > 0 ? Math.min(maxDur, targetSec) : targetSec);
      pendingSeekRef.current = clamped;
      paintPlayhead(clamped);

      if (mpvActiveRef.current) {
        mpvTimeRef.current = {
          ...mpvTimeRef.current,
          pos: clamped,
          wallMs: performance.now(),
        };
        if (mpvSeekingRef.current) {
          // Coalesce while an earlier seek is in flight so rapid CTI drags never pile up.
          mpvQueuedSeekRef.current = { time: clamped, fast };
          return;
        }
        if (fast && isDraggingTimelineRef.current) {
          const now = performance.now();
          if (now - lastMpvFastSeekMsRef.current < 45) {
            mpvQueuedSeekRef.current = { time: clamped, fast: true };
            return;
          }
          lastMpvFastSeekMsRef.current = now;
        }
        mpvQueuedSeekRef.current = null;
        mpvSeekingRef.current = true;
        setMpvSeekingUi(true);
        void mpvCommand(fast ? "seek_fast" : "seek_exact", clamped);
        return;
      }

      if (!v) {
        setCurrentTime(clamped);
        return;
      }
      if (aeActiveRef.current && mseCtrlRef.current && aeSessionRef.current) {
        const ch = Math.max(
          0,
          Math.min(
            aeSessionRef.current.totalChunks - 1,
            Math.floor(clamped / aeSessionRef.current.chunkSec)
          )
        );
        if (ch !== lastPriorityChunkRef.current) {
          lastPriorityChunkRef.current = ch;
          void setCutterAePriority(ch);
        }
        const buffered = mseCtrlRef.current.focusTime(clamped, true);
        if (!buffered) {
          queuedSeekRef.current = null;
          return;
        }
      }
      // Coalesce rapid taps/drags while decoder is mid-seek so 4K long-GOP videos don't queue stale decodes.
      if (v.seeking) {
        queuedSeekRef.current = { time: clamped, fast };
      } else {
        queuedSeekRef.current = null;
        dispatchVideoSeek(v, clamped, fast);
      }
    },
    [dispatchVideoSeek, paintPlayhead]
  );

  const togglePlay = useCallback(() => {
    if (mpvActiveRef.current) {
      pendingSeekRef.current = null;
      void mpvCommand("toggle_pause");
      return;
    }
    const v = videoRef.current;
    if (!v || (!previewSrc && !aeActiveRef.current)) return;
    if (v.paused) {
      pendingSeekRef.current = null;
      queuedSeekRef.current = null;
      void v.play().catch(() => { });
    } else {
      v.pause();
    }
  }, [previewSrc]);

  const toggleMute = useCallback(() => {
    setIsMuted((prev) => {
      const next = !prev;
      showToast(next ? "Preview audio muted" : "Preview audio unmuted");
      return next;
    });
  }, [showToast]);

  const changeSpeed = useCallback(
    (delta: number) => {
      const curIdx = SPEED_STEPS.findIndex((s) => Math.abs(s - playbackRate) < 0.01);
      const base = curIdx >= 0 ? curIdx : 2;
      const next = SPEED_STEPS[Math.max(0, Math.min(SPEED_STEPS.length - 1, base + delta))];
      setPlaybackRate(next);
      if (mpvActiveRef.current) {
        void mpvCommand("set_speed", next);
      } else if (videoRef.current) {
        videoRef.current.playbackRate = next;
      }
      showToast(`Speed ${next}x`);
    },
    [playbackRate, showToast]
  );

  const runSingleExport = useCallback(
    (seg: CutterSegment) => {
      if (!isTauri) {
        setSegments((prev) =>
          prev.map((s) =>
            s.id === seg.id
              ? { ...s, status: "error", errorMessage: "Export runs in the desktop app." }
              : s
          )
        );
        return;
      }
      const sourcePath = mediaInfoRef.current?.sourcePath;
      if (!sourcePath) return;

      setSegments((prev) =>
        prev.map((s) => (s.id === seg.id ? { ...s, status: "exporting", errorMessage: null } : s))
      );

      exportChainRef.current = exportChainRef.current.then(async () => {
        try {
          const res = await exportCutterClip({
            sourcePath,
            outputDir: outputDirRef.current,
            index: seg.index,
            startSec: seg.startSec,
            endSec: seg.endSec,
            settings: encodeSettingsRef.current,
          });
          setSegments((prev) =>
            prev.map((s) =>
              s.id === seg.id
                ? {
                  ...s,
                  status: "saved",
                  outputPath: res.outputPath,
                  sizeBytes: res.sizeBytes,
                  encoderUsed: res.encoderUsed,
                  errorMessage: null,
                }
                : s
            )
          );
          onLog(
            "success",
            `Cut clip #${String(seg.index).padStart(2, "0")} -> ${extractName(res.outputPath)} (${formatBytes(res.sizeBytes)}, ${res.encoderUsed})`
          );
          showToast(
            `Exported #${String(seg.index).padStart(2, "0")} (${formatBytes(res.sizeBytes)})`
          );
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          setSegments((prev) =>
            prev.map((s) =>
              s.id === seg.id ? { ...s, status: "error", errorMessage: msg } : s
            )
          );
          onLog("error", `Clip #${String(seg.index).padStart(2, "0")} export failed: ${msg}`);
          showToast(`Export error on #${String(seg.index).padStart(2, "0")}`);
        }
      });
    },
    [isTauri, onLog, showToast]
  );

  const exportAllPending = useCallback(() => {
    const pending = segmentsRef.current.filter((s) => s.status === "pending" || s.status === "error");
    if (pending.length === 0) {
      showToast("No pending clips to export");
      return;
    }
    showToast(`Exporting ${pending.length} clip(s)...`);
    for (const seg of pending) {
      runSingleExport(seg);
    }
  }, [runSingleExport, showToast]);

  const commitActiveSegment = useCallback(() => {
    if (!mediaInfoRef.current) return;
    const localPlayhead = getActiveLocalTime();
    const playhead = previewOffsetRef.current + localPlayhead;
    const start = inPoint;
    const end = outPoint ?? playhead;

    if (start === null) {
      showToast("Press Q first to mark In point");
      return;
    }
    const lo = Math.min(start, end);
    const hi = Math.max(start, end);
    if (hi - lo < Math.max(0.05, frameStep)) {
      showToast("Segment too short (mark E later)");
      return;
    }

    const idx = nextSegIndexRef.current;
    nextSegIndexRef.current += 1;
    const seg: CutterSegment = {
      id: `cut-${Date.now()}-${idx}`,
      index: idx,
      startSec: lo,
      endSec: hi,
      status: "pending",
      outputPath: null,
      sizeBytes: null,
      encoderUsed: null,
      errorMessage: null,
    };

    setSegments((prev) => [...prev, seg]);
    setInPoint(null);
    setOutPoint(null);

    // Advance playhead right past Out (converted back to local video coordinates).
    const v = videoRef.current;
    const maxDur = mpvActiveRef.current
      ? durationRef.current
      : v && Number.isFinite(v.duration) && v.duration > 0
        ? v.duration
        : duration;
    const hiLocal = hi - previewOffsetRef.current;
    const nextPos = Math.max(
      0,
      Math.min(maxDur > 0 ? maxDur : hiLocal + frameStep, hiLocal + frameStep)
    );
    seekTo(nextPos);

    showToast(`Saved Clip #${String(idx).padStart(2, "0")} (${(hi - lo).toFixed(2)}s)`);
    if (autoExportOnSpace) {
      runSingleExport(seg);
    }
  }, [
    autoExportOnSpace,
    duration,
    frameStep,
    getActiveLocalTime,
    inPoint,
    outPoint,
    runSingleExport,
    seekTo,
    showToast,
  ]);

  const undoLastSegment = useCallback(() => {
    setSegments((prev) => {
      if (prev.length === 0) return prev;
      const last = prev[prev.length - 1];
      if (last.status === "exporting") return prev;
      showToast(`Removed Clip #${String(last.index).padStart(2, "0")}`);
      return prev.slice(0, -1);
    });
  }, [showToast]);

  // Left-hand keyboard shortcuts active only while Clip Cutter tab is active and user isn't typing in a field.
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
      if (!previewSrc && !aeActiveRef.current && !mpvActiveRef.current) return;

      const key = event.key.toLowerCase();

      if ((event.ctrlKey || event.metaKey) && key === "z") {
        event.preventDefault();
        undoLastSegment();
        return;
      }
      if (event.ctrlKey || event.metaKey || event.altKey) return;

      if (event.code === "Space") {
        event.preventDefault();
        commitActiveSegment();
        return;
      }

      const v = videoRef.current;
      const curLocal = getActiveLocalTime();
      const curReal = previewOffsetRef.current + curLocal;

      if (key === "q") {
        event.preventDefault();
        setInPoint(curReal);
        showToast(`In set: ${formatTimecode(curReal)}`);
      } else if (key === "e") {
        event.preventDefault();
        setOutPoint(curReal);
        showToast(`Out set: ${formatTimecode(curReal)}`);
      } else if (key === "w") {
        event.preventDefault();
        togglePlay();
      } else if (key === "s") {
        event.preventDefault();
        if (mpvActiveRef.current) {
          pendingSeekRef.current = null;
          mpvQueuedSeekRef.current = null;
          mpvSeekingRef.current = true;
          setMpvSeekingUi(true);
          void mpvCommand("seek_rel_fast", -1.0);
        } else {
          seekTo(curLocal - 0.5, false);
        }
      } else if (key === "a") {
        event.preventDefault();
        if (mpvActiveRef.current) {
          void mpvCommand("pause");
          if (event.shiftKey) {
            pendingSeekRef.current = null;
            mpvQueuedSeekRef.current = null;
            mpvSeekingRef.current = true;
            setMpvSeekingUi(true);
            void mpvCommand("seek_rel_fast", -2.0);
          } else {
            // Direct coalesced exact seek avoids mpv's frame-back-step overshooting to the
            // prior 5-6s keyframe (~20x faster near keyframes) and merges rapid A taps into 1 seek.
            seekTo(Math.max(0, curLocal - frameStep - 0.0005), false);
          }
        } else {
          if (v && !v.paused) v.pause();
          seekTo(curLocal - (event.shiftKey ? 2.0 : frameStep), false);
        }
      } else if (key === "d") {
        event.preventDefault();
        if (mpvActiveRef.current) {
          if (event.shiftKey) {
            void mpvCommand("pause");
            pendingSeekRef.current = null;
            mpvQueuedSeekRef.current = null;
            mpvSeekingRef.current = true;
            setMpvSeekingUi(true);
            void mpvCommand("seek_rel_fast", 2.0);
          } else if (mpvSeekingRef.current || mpvQueuedSeekRef.current !== null) {
            // If an earlier backward seek (A) is still decoding, adjust the coalesced seek target
            // cleanly instead of sending raw frame-step mid-seek (which gets swallowed).
            void mpvCommand("pause");
            seekTo(curLocal + frameStep, false);
          } else {
            pendingSeekRef.current = null;
            mpvTimeRef.current = { ...mpvTimeRef.current, paused: true };
            setIsPlaying(false);
            void mpvCommand("frame_step");
          }
        } else {
          if (v && !v.paused) v.pause();
          seekTo(curLocal + (event.shiftKey ? 2.0 : frameStep), false);
        }
      } else if (key === "c" || key === "m") {
        event.preventDefault();
        toggleMute();
      } else if (key === "z") {
        event.preventDefault();
        changeSpeed(-1);
      } else if (key === "x") {
        event.preventDefault();
        changeSpeed(1);
      } else if (key === "r") {
        event.preventDefault();
        setInPoint(null);
        setOutPoint(null);
        showToast("Cleared In / Out");
      } else if (key === "f") {
        event.preventDefault();
        exportAllPending();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    changeSpeed,
    commitActiveSegment,
    exportAllPending,
    frameStep,
    getActiveLocalTime,
    isActive,
    previewSrc,
    seekTo,
    showToast,
    toggleMute,
    togglePlay,
    undoLastSegment,
  ]);

  const scrubFromPointer = (clientX: number, fast: boolean) => {
    const el = timelineRef.current;
    if (!el || duration <= 0) return;
    const rect = el.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    seekTo(frac * duration, fast);
  };

  const handleTimelinePointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (duration <= 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    isDraggingTimelineRef.current = true;
    setIsDraggingTimeline(true);
    scrubFromPointer(e.clientX, true);
  };

  const handleTimelinePointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!isDraggingTimeline) return;
    scrubFromPointer(e.clientX, true);
  };

  const handleTimelinePointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (isDraggingTimeline) {
      e.currentTarget.releasePointerCapture(e.pointerId);
      isDraggingTimelineRef.current = false;
      setIsDraggingTimeline(false);
      // In mpv mode, land via fast keyframe seek (~70ms instead of 2s full-GOP decode);
      // users fine-tune exact frame with instant A/D.
      scrubFromPointer(e.clientX, mpvActiveRef.current);
    }
  };

  const applyModePreset = (mode: CutterEncodeMode) => {
    if (mode === "lossless_copy") {
      setEncodeSettings((s) => ({ ...s, mode, audioMode: "copy" }));
    } else if (mode === "lightweight") {
      setEncodeSettings((s) => ({ ...s, mode, container: "mp4", codec: "h264", crf: 22 }));
    } else if (mode === "high_quality") {
      setEncodeSettings((s) => ({
        ...s,
        mode,
        container: s.codec === "prores" ? "mov" : "mp4",
        codec: s.codec === "prores" ? "prores" : "h264",
        crf: 15,
      }));
    } else {
      setEncodeSettings((s) => ({ ...s, mode }));
    }
  };

  const savedPaths = segments
    .filter((s) => s.status === "saved" && s.outputPath)
    .map((s) => s.outputPath as string);
  const pendingCount = segments.filter((s) => s.status === "pending" || s.status === "error").length;

  const activeRangeLo = inPoint !== null && outPoint !== null ? Math.min(inPoint, outPoint) : inPoint;
  const activeRangeHi = inPoint !== null && outPoint !== null ? Math.max(inPoint, outPoint) : null;
  const pct = (localSec: number) =>
    duration > 0 ? `${Math.max(0, Math.min(100, (localSec / duration) * 100))}%` : "0%";
  const pctSource = (srcSec: number) => pct(srcSec - previewOffset);
  const isRangeInWindow = (lo: number, hi: number) =>
    duration > 0 && hi > previewOffset && lo < previewOffset + duration;
  const isPointInWindow = (p: number) =>
    duration > 0 && p >= previewOffset && p <= previewOffset + duration;

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto lg:flex-row lg:overflow-hidden">
      <input
        ref={browserFileRef}
        type="file"
        accept="video/*,.mkv,.mp4,.mov,.webm"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) handleBrowserFile(file);
          e.target.value = "";
        }}
      />

      {/* Center Player & Timeline Stage */}
      <section
        aria-label="Clip cutter preview player"
        className="flex min-w-0 shrink-0 flex-col overflow-hidden lg:min-h-0 lg:flex-1"
      >
        {/* Top Bar: always 1 consistent non-wrapping row in both GPU and Cache modes */}
        <div
          className="frame-tick-ruler flex h-12 shrink-0 flex-nowrap items-center justify-between gap-2.5 border-b px-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex min-w-0 flex-1 items-center gap-2.5">
            <h1 className="font-display shrink-0 text-[16px] font-semibold tracking-[-0.015em]">
              Clip Cutter
            </h1>
            {mediaInfo && (
              <span
                className="font-mono-tabular min-w-0 truncate rounded-[4px] border px-2 py-0.5 text-[11px]"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-secondary)",
                }}
                title={`${mediaInfo.sourcePath} (${
                  mpvActive
                    ? `GPU${mpvHwdec && mpvHwdec !== "no" ? ` ${mpvHwdec}` : ""}`
                    : aeActive && aeSession
                      ? `Cache ${aeSession.quality === "half" ? "1/2" : "1/4"} ${aeCachedChunks.length}/${aeSession.totalChunks}`
                      : mediaInfo.previewMode === "direct"
                        ? "Full Direct"
                        : mediaInfo.previewMode === "remux"
                          ? `Full Remux ${formatBytes(mediaInfo.proxySizeBytes)}`
                          : `${mediaInfo.previewQuality} ${formatBytes(mediaInfo.proxySizeBytes)}`
                })`}
              >
                {mediaInfo.media.width}x{mediaInfo.media.height} ·{" "}
                {Number(fps.toFixed(3))} fps · {mediaInfo.media.codec_name}
                {mpvActive && mpvHwdec && mpvHwdec !== "no" ? ` · ${mpvHwdec}` : ""}
              </span>
            )}
          </div>

          <div className="flex shrink-0 flex-nowrap items-center gap-2">
            {!mpvActive && mediaInfo && isTauri && (
              bgQualityLoading ? (
                <div
                  className="flex h-8 items-center gap-1.5 rounded-[7px] border px-2 text-[11px]"
                  style={{
                    backgroundColor: "var(--bg-canvas)",
                    borderColor: "var(--accent-solid)",
                    color: "var(--text-primary)",
                  }}
                >
                  <SpinnerGap
                    size={12}
                    className="animate-spin"
                    style={{ color: "var(--accent-highlight)" }}
                  />
                  <span className="font-mono-tabular">
                    {(prepProgress?.percent ?? 0).toFixed(0)}%
                  </span>
                  <button
                    type="button"
                    onClick={() => void cancelCutterPrepare()}
                    className="rounded-[4px] px-1 text-[10px] font-medium hover:underline"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    {tx("Cancel", "Batal")}
                  </button>
                </div>
              ) : (
                <div className="flex items-center gap-1.5">
                  <select
                    id="cutter-preview-quality"
                    aria-label="Cache preview quality"
                    disabled={loadingMedia}
                    value={mediaInfo.previewQuality}
                    title="Preview quality in Cache mode (cached files auto-delete after 2 days unused)"
                    onChange={(e) =>
                      void switchPreviewQuality(e.target.value as CutterPreviewQuality)
                    }
                    className="motiq-select h-8 rounded-[7px] px-2 text-[11px] font-medium"
                  >
                    <option value="full">Full</option>
                    <option value="ae_quarter">Cache 1/4</option>
                    <option value="ae_half">Cache 1/2</option>
                    <option value="quarter_window">Window ±1m</option>
                    <option value="quarter">Proxy 1/4</option>
                    <option value="half">Proxy 1/2</option>
                  </select>
                  {mediaInfo.previewQuality === "quarter_window" && (
                    <button
                      type="button"
                      disabled={loadingMedia}
                      title="Build a fresh ±1m Quarter window centered on the current playhead"
                      onClick={() => void switchPreviewQuality("quarter_window", true)}
                      className="btn-quiet h-8 rounded-[7px] px-2 text-[11px] font-medium"
                    >
                      {tx("Re-center", "Pusatkan")}
                    </button>
                  )}
                </div>
              )
            )}

            {isTauri && mpvAvailable && (
              <div
                role="group"
                aria-label={tx("Player playback mode", "Mode pemutaran video")}
                className="motiq-segmented grid grid-cols-2 gap-1"
              >
                <button
                  type="button"
                  disabled={loadingMedia}
                  aria-pressed={mediaInfo ? mpvActive : preferredPlayerMode === "gpu"}
                  title={tx(
                    "Direct GPU playback: opens instantly with hardware decode and zero disk cache",
                    "Pemutaran GPU langsung: terbuka instan dengan decode hardware tanpa cache disk"
                  )}
                  onClick={() => {
                    window.localStorage.setItem("motiq-cutter-player-mode", "gpu");
                    setPreferredPlayerMode("gpu");
                    preferredPlayerModeRef.current = "gpu";
                    if (mediaInfo && !mpvActive) {
                      const realPos = previewOffsetRef.current + getActiveLocalTime();
                      void loadNativeVideo(mediaInfo.sourcePath, "full", {
                        forceHtml5: false,
                        preserveSegments: true,
                        seekToSec: realPos,
                      });
                    }
                  }}
                  className="motiq-seg-btn h-[24px] px-2.5 text-[11px]"
                >
                  GPU
                </button>
                <button
                  type="button"
                  disabled={loadingMedia}
                  aria-pressed={mediaInfo ? !mpvActive : preferredPlayerMode === "cache"}
                  title={tx(
                    "Cached playback: supports proxy quality & Green Bar disk cache (auto-deletes after 2 days unused)",
                    "Pemutaran Cache: mendukung kualitas proxy & Green Bar cache disk (terhapus otomatis setelah 2 hari tidak dipakai)"
                  )}
                  onClick={() => {
                    window.localStorage.setItem("motiq-cutter-player-mode", "cache");
                    setPreferredPlayerMode("cache");
                    preferredPlayerModeRef.current = "cache";
                    if (mediaInfo && mpvActive) {
                      const realPos = previewOffsetRef.current + getActiveLocalTime();
                      void loadNativeVideo(mediaInfo.sourcePath, "full", {
                        forceHtml5: true,
                        preserveSegments: true,
                        seekToSec: realPos,
                      });
                    }
                  }}
                  className="motiq-seg-btn h-[24px] px-2.5 text-[11px]"
                >
                  Cache
                </button>
              </div>
            )}

            <button
              type="button"
              disabled={loadingMedia}
              onClick={() => void handleOpenPicker()}
              className="btn-secondary flex h-8 shrink-0 items-center gap-1.5 rounded-[7px] px-2.5 text-[12px] font-medium"
            >
              <FolderOpen size={14} aria-hidden="true" />
              <span>{mediaInfo ? tx("Switch Video", "Ganti Video") : tx("Open Video", "Buka Video")}</span>
            </button>
          </div>
        </div>
        {bgQualityLoading && (
          <div className="h-[2px] w-full shrink-0" style={{ backgroundColor: "var(--bg-canvas)" }}>
            <div
              className="h-full transition-[width] duration-150"
              style={{
                width: `${Math.max(3, Math.min(100, prepProgress?.percent ?? 3))}%`,
                backgroundColor: "var(--accent-highlight)",
              }}
            />
          </div>
        )}

        {/* Video Viewport */}
        <div
          ref={viewportRef}
          onClick={() => {
            if (mpvActiveRef.current) togglePlay();
          }}
          onDragOver={(e) => {
            e.preventDefault();
            if (!isDragOver) setIsDragOver(true);
          }}
          onDragLeave={() => setIsDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragOver(false);
            if (!isTauri) {
              const file = e.dataTransfer.files?.[0];
              if (file) handleBrowserFile(file);
            }
          }}
          className="relative flex min-h-[260px] flex-1 items-center justify-center overflow-hidden p-3"
          style={{
            backgroundColor: "var(--bg-viewport)",
            outline: isDragOver ? "2px dashed var(--accent-highlight)" : "none",
            outlineOffset: "-8px",
          }}
        >
          {loadingMedia ? (
            <div className="flex w-full max-w-sm flex-col items-center gap-3 px-4 text-center">
              <SpinnerGap
                size={26}
                className="animate-spin"
                style={{ color: "var(--accent-highlight)" }}
              />
              <p className="text-[13px] font-medium" style={{ color: "var(--text-primary)" }}>
                {prepProgress?.message ?? tx("Preparing video preview...", "Menyiapkan pratinjau video...")}
              </p>
              <div
                className="h-1.5 w-full overflow-hidden rounded-full"
                style={{ backgroundColor: "var(--bg-surface)" }}
              >
                <div
                  className="h-full rounded-full transition-[width] duration-150"
                  style={{
                    width: `${Math.max(4, Math.min(100, prepProgress?.percent ?? 4))}%`,
                    backgroundColor: "var(--accent-highlight)",
                  }}
                />
              </div>
              <p className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
                {(prepProgress?.percent ?? 0).toFixed(1)}%
                {prepProgress && prepProgress.fps > 0 ? ` / ${prepProgress.fps.toFixed(0)} fps` : ""}
                {prepProgress?.speed ? ` / ${prepProgress.speed}` : ""}
              </p>
              <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                {tx(
                  "Exports always cut from your original full-quality file.",
                  "Ekspor selalu memotong dari file asli berkualitas penuh."
                )}
              </p>
              {isTauri && (
                <button
                  type="button"
                  onClick={() => void cancelCutterPrepare()}
                  className="btn-secondary mt-1 h-8 rounded-[6px] px-3 text-[12px] font-medium"
                >
                  {tx("Cancel", "Batal")}
                </button>
              )}
            </div>
          ) : mediaError ? (
            <div
              role="alert"
              className="max-w-md rounded-[8px] border px-4 py-3 text-[12px]"
              style={{
                backgroundColor: "var(--status-error-bg)",
                borderColor: "var(--status-error)",
                color: "var(--status-error)",
              }}
            >
              {mediaError}
            </div>
          ) : !previewSrc && !aeActive && !mpvActive ? (
            <div className="flex flex-col items-center px-6 py-10 text-center">
              <FilmStrip size={36} style={{ color: "var(--text-muted)" }} aria-hidden="true" />
              <h2 className="font-display mt-3 text-[16px] font-semibold" style={{ color: "#e4e8ee" }}>
                {tx("Drop or open a video to cut fast clips", "Seret atau buka video untuk potong klip cepat")}
              </h2>
              <p className="mt-1.5 max-w-md text-[12px]" style={{ color: "var(--text-muted)" }}>
                {mpvAvailable
                  ? tx(
                      "Powered by native libmpv GPU: MKV, ProRes 10-bit, HEVC 10-bit, and 4K60 VP9 open in under a second with instant frame-stepping. Use Q (In), E (Out), and Space (Save Cut).",
                      "Ditenagai libmpv GPU: MKV, ProRes 10-bit, HEVC 10-bit, dan 4K60 terbuka dalam <1 detik dengan geser 1 frame instan. Pakai Q (In), E (Out), dan Spasi (Simpan Klip)."
                    )
                  : tx(
                      "MP4/WebM play instantly; MKV/MOV H.264/VP9 stream-copy remux in seconds. ProRes or 10-bit files build a fast proxy. Use Q (In), E (Out), and Space (Save Cut).",
                      "MP4/WebM langsung putar; MKV/MOV diremux cepat. Gunakan Q (In), E (Out), dan Spasi (Simpan Klip)."
                    )}
              </p>
              <button
                type="button"
                onClick={() => void handleOpenPicker()}
                className="btn-primary mt-5 flex h-10 items-center gap-2 rounded-[7px] px-4 text-[13px] font-semibold"
              >
                <FolderOpen size={16} aria-hidden="true" />
                <span>{tx("Open Source Video", "Buka Video Sumber")}</span>
              </button>
            </div>
          ) : mpvActive ? (
            <div className="h-full w-full cursor-pointer" aria-label="Native mpv video surface" />
          ) : (
            <video
              ref={videoRef}
              src={aeActive ? undefined : previewSrc}
              muted={isMuted}
              playsInline
              preload="auto"
              onClick={togglePlay}
              onError={() => {
                if (aeActiveRef.current) return;
                if (
                  isTauri &&
                  mediaInfo &&
                  mediaInfo.previewMode !== "proxy" &&
                  !fallbackAttemptedRef.current.has(mediaInfo.sourcePath)
                ) {
                  fallbackAttemptedRef.current.add(mediaInfo.sourcePath);
                  onLog(
                    "warn",
                    `${extractName(mediaInfo.sourcePath)} could not play directly; building Quarter proxy.`
                  );
                  void loadNativeVideo(mediaInfo.sourcePath, "quarter");
                }
              }}
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                if (Number.isFinite(v.duration) && v.duration > 0) {
                  setDuration(v.duration);
                  durationRef.current = v.duration;
                }
                v.playbackRate = playbackRate;
                v.muted = isMuted;
                pendingSeekRef.current = null;
                queuedSeekRef.current = null;
                const swap = resumeSwapRef.current;
                if (swap) {
                  resumeSwapRef.current = null;
                  const targetLocal = swap.realTime - previewOffsetRef.current;
                  const target =
                    Number.isFinite(v.duration) && v.duration > 0
                      ? Math.min(v.duration, Math.max(0, targetLocal))
                      : Math.max(0, targetLocal);
                  v.currentTime = target;
                  setCurrentTime(target);
                  paintPlayhead(target);
                  if (swap.playing) {
                    void v.play().catch(() => { });
                  }
                } else {
                  paintPlayhead(v.currentTime);
                }
              }}
              onSeeked={(e) => {
                const v = e.currentTarget;
                const queued = queuedSeekRef.current;
                if (queued) {
                  queuedSeekRef.current = null;
                  dispatchVideoSeek(v, queued.time, queued.fast);
                  return;
                }
                pendingSeekRef.current = null;
                setCurrentTime(v.currentTime);
                paintPlayhead(v.currentTime);
              }}
              onTimeUpdate={(e) => {
                if (!isDraggingTimeline && !isPlaying && pendingSeekRef.current === null) {
                  const t = e.currentTarget.currentTime;
                  setCurrentTime(t);
                  paintPlayhead(t);
                }
              }}
              onPlay={() => setIsPlaying(true)}
              onPause={(e) => {
                setIsPlaying(false);
                if (pendingSeekRef.current === null) {
                  const t = e.currentTarget.currentTime;
                  setCurrentTime(t);
                  paintPlayhead(t);
                }
              }}
              onEnded={(e) => {
                setIsPlaying(false);
                const t = e.currentTarget.currentTime;
                setCurrentTime(t);
                paintPlayhead(t);
              }}
              className="max-h-full max-w-full cursor-pointer rounded-[4px] bg-black object-contain"
            />
          )}

          {!mpvActive && aeActive && aeWaitingChunk !== null && aeSession && (
            <div
              role="status"
              aria-live="polite"
              className="font-mono-tabular pointer-events-none absolute top-4 left-4 flex items-center gap-2 rounded-[6px] border px-2.5 py-1 text-[11px] font-medium"
              style={{
                backgroundColor: "rgba(17, 20, 24, 0.9)",
                borderColor: "var(--status-ready)",
                color: "var(--status-ready)",
              }}
            >
              <SpinnerGap size={12} className="animate-spin" />
              <span>
                Caching chunk {formatTimecode(aeWaitingChunk * aeSession.chunkSec)}...
              </span>
            </div>
          )}
        </div>

        {/* Timeline Scrubber & Left-Hand Controls */}
        <div
          className="flex shrink-0 flex-col gap-3 border-t px-4 py-3"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          {/* Interactive Timeline */}
          <div className="flex flex-col gap-1.5">
            <div className="font-mono-tabular flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="flex items-center gap-2" style={{ color: "var(--text-primary)" }}>
                <span ref={timecodeElRef}>{formatTimecode(currentSourceTime)}</span>
                <span ref={frameElRef} style={{ color: "var(--text-muted)" }}>
                  Frame {currentFrame}
                </span>
                {mpvActive && mpvSeekingUi && (
                  <span className="text-[10px]" style={{ color: "var(--accent-highlight)" }}>
                    {tx("Seeking...", "Mencari frame...")}
                  </span>
                )}
                {(inPoint !== null || outPoint !== null) && (
                  <span
                    className="rounded-[4px] border px-1.5 py-0.5 text-[10px]"
                    style={{
                      backgroundColor: "var(--bg-canvas)",
                      borderColor: "var(--border-strong)",
                      color: "var(--text-secondary)",
                    }}
                  >
                    IN {inPoint !== null ? formatTimecode(inPoint) : "--"} / OUT{" "}
                    {outPoint !== null ? formatTimecode(outPoint) : "--"}
                    {inPoint !== null && outPoint !== null
                      ? ` (${Math.abs(outPoint - inPoint).toFixed(2)}s)`
                      : ""}
                  </span>
                )}
              </span>
              <span className="flex items-center gap-2.5" style={{ color: "var(--text-muted)" }}>
                {!mpvActive && aeActive && aeSession && isTauri && (
                  <span
                    className="inline-flex items-center gap-1.5 rounded-[4px] border px-1.5 py-0.5 text-[10px]"
                    style={{
                      backgroundColor: "var(--bg-canvas)",
                      borderColor: "var(--status-ready)",
                      color: "var(--text-primary)",
                    }}
                    title="Disk cache auto-deletes after 48 hours unused"
                  >
                    <span
                      className="inline-block h-1.5 w-1.5 rounded-full"
                      style={{
                        backgroundColor: aeRunning ? "var(--status-ready)" : "var(--text-muted)",
                      }}
                    />
                    <span>
                      {aeCachedChunks.length}/{aeSession.totalChunks} ({formatBytes(aeCacheBytes)})
                    </span>
                    {aeCachedChunks.length < aeSession.totalChunks && (
                      <button
                        type="button"
                        onClick={() => {
                          if (aeRunning) {
                            void stopCutterAeCache();
                            setAeRunning(false);
                            showToast("Cache paused (chunks kept on disk)");
                          } else {
                            void enterAeCacheMode(aeSession.quality);
                          }
                        }}
                        className="font-medium hover:underline"
                        style={{ color: "var(--accent-highlight)" }}
                      >
                        {aeRunning ? tx("Pause", "Jeda") : tx("Resume", "Lanjut")}
                      </button>
                    )}
                  </span>
                )}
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
                  {previewOffset > 0
                    ? `${formatTimecode(previewOffset)} -> ${formatTimecode(previewOffset + duration)}`
                    : formatTimecode(duration)}{" "}
                  / {tx("Speed", "Kecepatan")} {playbackRate}x
                  {isMuted ? ` / ${tx("Muted", "Bisu")}` : ""}
                </span>
              </span>
            </div>

            <div
              ref={timelineRef}
              role="slider"
              aria-label="Video timeline scrubber"
              aria-valuemin={0}
              aria-valuemax={Math.round(duration * 1000)}
              aria-valuenow={Math.round(currentTime * 1000)}
              tabIndex={0}
              onPointerDown={handleTimelinePointerDown}
              onPointerMove={handleTimelinePointerMove}
              onPointerUp={handleTimelinePointerUp}
              onPointerCancel={handleTimelinePointerUp}
              className="relative h-8 w-full cursor-ew-resize touch-none overflow-hidden rounded-[5px] border select-none"
              style={{
                backgroundColor: "var(--bg-canvas)",
                borderColor: "var(--border-subtle)",
              }}
            >
              {/* After Effects-style Green Cache Bar */}
              {aeSession &&
                aeCachedChunks.length > 0 &&
                mergeCachedChunkSpans(aeCachedChunks).map((span) => {
                  const sSec = span.startIdx * aeSession.chunkSec;
                  const eSec = Math.min(
                    aeSession.durationSec,
                    (span.endIdx + 1) * aeSession.chunkSec
                  );
                  if (!isRangeInWindow(sSec, eSec)) return null;
                  return (
                    <div
                      key={`ae-${span.startIdx}-${span.endIdx}`}
                      title={`Cached on disk: ${formatTimecode(sSec)} - ${formatTimecode(eSec)}`}
                      className="pointer-events-none absolute top-0 h-[4px]"
                      style={{
                        left: pctSource(sSec),
                        width: `calc(${pctSource(eSec)} - ${pctSource(sSec)})`,
                        backgroundColor: "var(--status-ready)",
                      }}
                    />
                  );
                })}

              {/* Saved segments */}
              {segments.filter((seg) => isRangeInWindow(seg.startSec, seg.endSec)).map((seg) => (
                <div
                  key={seg.id}
                  title={`Clip #${String(seg.index).padStart(2, "0")}: ${formatTimecode(seg.startSec)} - ${formatTimecode(seg.endSec)}`}
                  className="pointer-events-none absolute top-1 bottom-1 rounded-[3px] border"
                  style={{
                    left: pctSource(seg.startSec),
                    width: `calc(${pctSource(seg.endSec)} - ${pctSource(seg.startSec)})`,
                    backgroundColor:
                      seg.status === "saved"
                        ? "rgba(86, 168, 129, 0.25)"
                        : "rgba(59, 111, 140, 0.35)",
                    borderColor:
                      seg.status === "saved" ? "var(--status-ready)" : "var(--accent-solid)",
                  }}
                />
              ))}

              {/* Active [In -> Out] selection */}
              {activeRangeLo !== null && activeRangeHi !== null && isRangeInWindow(activeRangeLo, activeRangeHi) && (
                <div
                  className="pointer-events-none absolute top-0 bottom-0"
                  style={{
                    left: pctSource(activeRangeLo),
                    width: `calc(${pctSource(activeRangeHi)} - ${pctSource(activeRangeLo)})`,
                    backgroundColor: "rgba(107, 166, 200, 0.28)",
                    borderLeft: "2px solid var(--accent-highlight)",
                    borderRight: "2px solid var(--accent-highlight)",
                  }}
                />
              )}
              {inPoint !== null && outPoint === null && isPointInWindow(inPoint) && (
                <div
                  className="pointer-events-none absolute top-0 bottom-0 w-[2px]"
                  style={{ left: pctSource(inPoint), backgroundColor: "var(--accent-highlight)" }}
                />
              )}
              {outPoint !== null && inPoint === null && isPointInWindow(outPoint) && (
                <div
                  className="pointer-events-none absolute top-0 bottom-0 w-[2px]"
                  style={{ left: pctSource(outPoint), backgroundColor: "var(--status-warning)" }}
                />
              )}

              {/* Playhead */}
              <div
                ref={playheadElRef}
                className="pointer-events-none absolute top-0 bottom-0 w-[2px]"
                style={{ left: pct(currentTime), backgroundColor: "#f4f8fb" }}
              />
            </div>
          </div>

          {/* Action Buttons & Left-Hand Keycap Hints */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                disabled={!previewSrc && !aeActive && !mpvActive}
                onClick={togglePlay}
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
                disabled={!previewSrc && !aeActive && !mpvActive}
                aria-pressed={isMuted}
                title={tx(
                  "Mute or unmute preview audio only (does not change exported clip audio)",
                  "Bisukan atau nyalakan audio preview saja (tidak mengubah audio hasil ekspor)"
                )}
                onClick={toggleMute}
                className="btn-quiet flex h-8 items-center gap-1.5 rounded-[6px] px-2.5 text-[12px] font-medium"
                style={
                  isMuted
                    ? {
                      backgroundColor: "var(--bg-active)",
                      color: "var(--accent-highlight)",
                    }
                    : undefined
                }
              >
                {isMuted ? <SpeakerSlash size={13} /> : <SpeakerHigh size={13} />}
                <span>{isMuted ? tx("Muted", "Bisu") : "Audio"}</span>
                <kbd className="font-mono-tabular rounded-[3px] border px-1 text-[10px] opacity-75">
                  C
                </kbd>
              </button>

              <button
                type="button"
                disabled={!previewSrc && !aeActive && !mpvActive}
                onClick={() => {
                  const realCur = previewOffsetRef.current + getActiveLocalTime();
                  setInPoint(realCur);
                  showToast(`In set: ${formatTimecode(realCur)}`);
                }}
                className="btn-quiet flex h-8 items-center gap-1.5 rounded-[6px] px-2.5 text-[12px] font-medium"
              >
                <span>In</span>
                <kbd className="font-mono-tabular rounded-[3px] border px-1 text-[10px] opacity-75">
                  Q
                </kbd>
              </button>

              <button
                type="button"
                disabled={!previewSrc && !aeActive && !mpvActive}
                onClick={() => {
                  const realCur = previewOffsetRef.current + getActiveLocalTime();
                  setOutPoint(realCur);
                  showToast(`Out set: ${formatTimecode(realCur)}`);
                }}
                className="btn-quiet flex h-8 items-center gap-1.5 rounded-[6px] px-2.5 text-[12px] font-medium"
              >
                <span>Out</span>
                <kbd className="font-mono-tabular rounded-[3px] border px-1 text-[10px] opacity-75">
                  E
                </kbd>
              </button>

              <button
                type="button"
                disabled={(!previewSrc && !aeActive && !mpvActive) || inPoint === null}
                onClick={commitActiveSegment}
                className="btn-primary flex h-8 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-semibold"
              >
                <Scissors size={13} aria-hidden="true" />
                <span>{tx("Save Cut", "Simpan Potongan")}</span>
                <kbd className="font-mono-tabular rounded-[3px] border border-white/30 px-1 text-[10px]">
                  {tx("Space", "Spasi")}
                </kbd>
              </button>
            </div>

            <p className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
              {tx(
                "A/D ±1f · Shift+A/D ±2s · S -0.5s · C/M mute · Z/X speed · R clear · Ctrl+Z undo · F export",
                "A/D ±1f · Shift+A/D ±2d · S -0.5d · C/M bisu · Z/X kecepatan · R reset · Ctrl+Z undo · F ekspor"
              )}
            </p>
          </div>
        </div>
      </section>

      {/* Right Panel: Encode Settings + Saved Clips List */}
      <aside
        aria-label="Clip encode settings and saved clips"
        className="flex w-full shrink-0 flex-col border-t lg:min-h-0 lg:w-[348px] lg:border-t-0 lg:border-l"
        style={{
          backgroundColor: "var(--bg-surface)",
          borderColor: "var(--border-subtle)",
        }}
      >
        {/* Scrollable Encode Settings + Clips */}
        <div className="flex flex-1 flex-col gap-4 overflow-y-auto px-4 py-3.5 lg:min-h-0">
          {/* Encode Settings */}
          <div className="flex shrink-0 flex-col gap-3">
            <div className="flex items-center justify-between">
              <h2
                className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Cut Encode Settings", "Pengaturan Ekspor Potongan")}
              </h2>
              <span
                className="font-mono-tabular text-[10px]"
                style={{ color: "var(--text-muted)" }}
              >
                {encodeSettings.mode === "lossless_copy"
                  ? tx("No re-encode", "Tanpa re-encode")
                  : tx("Frame-accurate", "Akurat per frame")}
              </span>
            </div>

            <div
              role="group"
              aria-label="Cut encode preset"
              className="motiq-segmented grid grid-cols-4 gap-1"
            >
              {(
                [
                  { id: "lossless_copy", label: "Lossless" },
                  { id: "lightweight", label: tx("Light", "Ringan") },
                  { id: "high_quality", label: tx("High", "Tinggi") },
                  { id: "custom", label: tx("Custom", "Kustom") },
                ] as Array<{ id: CutterEncodeMode; label: string }>
              ).map((opt) => {
                const active = encodeSettings.mode === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => applyModePreset(opt.id)}
                    className="motiq-seg-btn h-7 text-[11px]"
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center justify-between gap-3">
              <div>
                <label htmlFor="cut-auto-export" className="block text-[12px] font-medium">
                  {tx("Auto-Export on Space", "Ekspor Otomatis saat Spasi")}
                </label>
                <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                  {tx(
                    "Immediately write each clip while you scrub for the next.",
                    "Langsung menyimpan tiap klip saat kamu lanjut mencari klip berikutnya."
                  )}
                </p>
              </div>
              <Switch
                id="cut-auto-export"
                checked={autoExportOnSpace}
                onCheckedChange={setAutoExportOnSpace}
              />
            </div>

            {encodeSettings.mode !== "lossless_copy" ? (
              <>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label
                      htmlFor="cut-container"
                      className="mb-1 block text-[11px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Container
                    </label>
                    <select
                      id="cut-container"
                      value={encodeSettings.container}
                      onChange={(e) =>
                        setEncodeSettings((s) => ({
                          ...s,
                          mode: "custom",
                          container: e.target.value as ContainerFormat,
                        }))
                      }
                      className="motiq-select h-8 w-full rounded-[6px] px-2 text-[12px] uppercase"
                    >
                      <option value="mp4">MP4</option>
                      <option value="mkv">MKV</option>
                      <option value="mov">MOV</option>
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="cut-codec"
                      className="mb-1 block text-[11px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Codec
                    </label>
                    <select
                      id="cut-codec"
                      value={encodeSettings.codec}
                      onChange={(e) => {
                        const nextCodec = e.target.value as CutterEncodeSettings["codec"];
                        setEncodeSettings((s) => ({
                          ...s,
                          mode:
                            s.mode === "high_quality" && (nextCodec === "prores" || nextCodec === "h264")
                              ? "high_quality"
                              : "custom",
                          container: nextCodec === "prores" ? "mov" : s.container,
                          codec: nextCodec,
                        }));
                      }}
                      className="motiq-select h-8 w-full rounded-[6px] px-2 text-[12px]"
                    >
                      <option value="auto">Auto</option>
                      <option value="h264">H.264</option>
                      <option value="hevc">H.265 / HEVC</option>
                      <option value="prores">ProRes (MOV)</option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label
                      htmlFor="cut-backend"
                      className="mb-1 block text-[11px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Encoder
                    </label>
                    <select
                      id="cut-backend"
                      value={encodeSettings.encoderBackend}
                      onChange={(e) =>
                        setEncodeSettings((s) => ({
                          ...s,
                          encoderBackend: e.target.value as EncoderBackendChoice,
                        }))
                      }
                      className="motiq-select h-8 w-full rounded-[6px] px-2 text-[12px]"
                    >
                      <option value="auto">Auto GPU</option>
                      <option value="amf">AMD AMF</option>
                      <option value="nvenc">NVIDIA NVENC</option>
                      <option value="qsv">Intel QSV</option>
                      <option value="cpu">CPU (x264/x265)</option>
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="cut-scale"
                      className="mb-1 block text-[11px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {tx("Output Resolution", "Resolusi Output")}
                    </label>
                    <select
                      id="cut-scale"
                      value={String(encodeSettings.targetHeight)}
                      onChange={(e) =>
                        setEncodeSettings((s) => ({
                          ...s,
                          targetHeight: Number(e.target.value) || 0,
                        }))
                      }
                      className="motiq-select h-8 w-full rounded-[6px] px-2 text-[12px]"
                    >
                      <option value="0">
                        {mediaInfo
                          ? `${tx("Original", "Asli")} (${mediaInfo.media.height}p)`
                          : tx("Original", "Asli")}
                      </option>
                      <option value="2160">2160p (4K)</option>
                      <option value="1440">1440p (2K)</option>
                      <option value="1080">1080p (Full HD)</option>
                      <option value="720">720p (HD)</option>
                      <option value="540">540p</option>
                    </select>
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="cut-fps"
                    className="mb-1 block text-[11px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    {tx("Output FPS", "FPS Output")}
                  </label>
                  <div className="flex items-center gap-2">
                    <select
                      id="cut-fps"
                      value={
                        customFpsMode ||
                          !FPS_PRESETS.some((p) => Math.abs(p - encodeSettings.targetFps) < 0.005)
                          ? "custom"
                          : String(encodeSettings.targetFps)
                      }
                      onChange={(e) => {
                        const raw = e.target.value;
                        if (raw === "custom") {
                          setCustomFpsMode(true);
                          const seed =
                            encodeSettings.targetFps > 0 ? encodeSettings.targetFps : 30;
                          setCustomFpsInput(String(seed));
                          setEncodeSettings((s) => ({ ...s, targetFps: seed }));
                        } else {
                          setCustomFpsMode(false);
                          const val = Number(raw) || 0;
                          setEncodeSettings((s) => ({ ...s, targetFps: val }));
                        }
                      }}
                      className="motiq-select h-8 flex-1 rounded-[6px] px-2 text-[12px]"
                    >
                      <option value="0">
                        {tx("Original", "Asli")} ({Number(fps.toFixed(3))} fps)
                      </option>
                      <option value="23.976">23.976 fps (NTSC Film)</option>
                      <option value="24">24 fps</option>
                      <option value="25">25 fps</option>
                      <option value="30">30 fps</option>
                      <option value="48">48 fps</option>
                      <option value="60">60 fps</option>
                      <option value="custom">{tx("Custom FPS...", "FPS Kustom...")}</option>
                    </select>
                    {(customFpsMode ||
                      !FPS_PRESETS.some((p) => Math.abs(p - encodeSettings.targetFps) < 0.005)) && (
                        <input
                          type="text"
                          inputMode="decimal"
                          aria-label="Custom output FPS"
                          value={customFpsInput}
                          onChange={(e) => {
                            const next = e.target.value.replace(/[^0-9.]/g, "");
                            setCustomFpsInput(next);
                            const parsed = Number.parseFloat(next);
                            if (Number.isFinite(parsed) && parsed >= 1 && parsed <= 240) {
                              setEncodeSettings((s) => ({ ...s, targetFps: parsed }));
                            }
                          }}
                          onBlur={() => {
                            const parsed = Number.parseFloat(customFpsInput);
                            const clamped = Number.isFinite(parsed)
                              ? Math.max(1, Math.min(240, parsed))
                              : 30;
                            setCustomFpsInput(String(clamped));
                            setEncodeSettings((s) => ({ ...s, targetFps: clamped }));
                          }}
                          placeholder="30"
                          className="motiq-input font-mono-tabular h-8 w-20 rounded-[6px] px-2 text-[12px]"
                        />
                      )}
                  </div>
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-[11px]">
                    <label htmlFor="cut-crf" style={{ color: "var(--text-secondary)" }}>
                      {tx(
                        "Quality (CRF / QP, lower = sharper)",
                        "Kualitas (CRF / QP, lebih kecil = lebih tajam)"
                      )}
                    </label>
                    <span className="font-mono-tabular">{encodeSettings.crf}</span>
                  </div>
                  <Slider
                    id="cut-crf"
                    value={encodeSettings.crf}
                    min={12}
                    max={32}
                    step={1}
                    onValueChange={(v) =>
                      setEncodeSettings((s) => ({ ...s, mode: "custom", crf: v }))
                    }
                    ariaLabel="Cut export CRF quality"
                  />
                </div>
              </>
            ) : (
              <div className="flex flex-col gap-2">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="cut-scale-copy"
                    className="text-[12px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    {tx("Output Resolution", "Resolusi Output")}
                  </label>
                  <select
                    id="cut-scale-copy"
                    value={String(encodeSettings.targetHeight)}
                    onChange={(e) => {
                      const nextH = Number(e.target.value) || 0;
                      if (nextH > 0) {
                        setEncodeSettings((s) => ({
                          ...s,
                          mode: "high_quality",
                          targetHeight: nextH,
                        }));
                        showToast(`Switched to High Quality to export at ${nextH}p`);
                      } else {
                        setEncodeSettings((s) => ({ ...s, targetHeight: 0 }));
                      }
                    }}
                    className="motiq-select h-8 w-36 rounded-[6px] px-2 text-[12px]"
                  >
                    <option value="0">
                      {mediaInfo
                        ? `${tx("Original", "Asli")} (${mediaInfo.media.height}p)`
                        : tx("Original", "Asli")}
                    </option>
                    <option value="2160">2160p (4K)</option>
                    <option value="1440">1440p (2K)</option>
                    <option value="1080">1080p (Full HD)</option>
                    <option value="720">720p (HD)</option>
                    <option value="540">540p</option>
                  </select>
                </div>
                <p
                  className="rounded-[6px] border px-2.5 py-2 text-[11px]"
                  style={{
                    backgroundColor: "var(--bg-canvas)",
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-secondary)",
                  }}
                >
                  {tx(
                    `Stream copy keeps the original codec (${mediaInfo?.sourceExt.toUpperCase() ?? "SRC"}), resolution, and FPS. Picking a resolution switches to High Quality automatically.`,
                    `Stream copy mempertahankan codec asli (${mediaInfo?.sourceExt.toUpperCase() ?? "SRC"}), resolusi, dan FPS. Memilih resolusi baru otomatis berpindah ke mode Kualitas Tinggi.`
                  )}
                </p>
              </div>
            )}

            <div className="grid grid-cols-1 gap-2">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="cut-audio"
                  className="text-[12px] font-medium"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Audio
                </label>
                <select
                  id="cut-audio"
                  value={encodeSettings.audioMode}
                  onChange={(e) =>
                    setEncodeSettings((s) => ({ ...s, audioMode: e.target.value as AudioMode }))
                  }
                  className="motiq-select h-8 w-36 rounded-[6px] px-2 text-[12px]"
                >
                  <option value="copy">{tx("Copy Original", "Salin Asli")}</option>
                  <option value="encode_aac">AAC 192k</option>
                  <option value="mute">{tx("Mute", "Bisu")}</option>
                </select>
              </div>

              <div>
                <label
                  htmlFor="cut-outdir"
                  className="mb-1 block text-[11px] font-medium"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("Output Folder (blank = next to source)", "Folder Output (kosong = sebelah sumber)")}
                </label>
                <div className="flex gap-1.5">
                  <input
                    id="cut-outdir"
                    type="text"
                    value={outputDir}
                    onChange={(e) => setOutputDir(e.target.value)}
                    placeholder={tx("Same folder as source video", "Folder sama dengan video sumber")}
                    className="motiq-input font-mono-tabular h-8 min-w-0 flex-1 rounded-[6px] px-2 text-[11px]"
                  />
                  {isTauri && (
                    <button
                      type="button"
                      aria-label="Choose clip output folder"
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

          {/* Saved Clips List */}
          <div
            className="flex shrink-0 flex-col gap-2 border-t pt-3.5"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="flex items-center justify-between">
              <h2
                className="text-[11px] font-semibold tracking-[0.06em] uppercase"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Saved Clips", "Klip Tersimpan")} ({segments.length})
              </h2>
              {segments.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    if (segments.some((s) => s.status === "exporting")) return;
                    setSegments([]);
                    nextSegIndexRef.current = 1;
                  }}
                  className="text-[11px] underline underline-offset-2"
                  style={{ color: "var(--text-muted)" }}
                >
                  {tx("Clear", "Bersihkan")}
                </button>
              )}
            </div>

            {segments.length === 0 ? (
              <p
                className="rounded-[6px] border border-dashed px-3 py-4 text-center text-[11px]"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-muted)",
                }}
              >
                {tx(
                  "No clips marked yet. Press Q (In), E (Out), then Space to save and keep scrubbing.",
                  "Belum ada klip ditandai. Tekan Q (In), E (Out), lalu Spasi untuk menyimpan sambil lanjut mencari klip."
                )}
              </p>
            ) : (
              <div
                className="shrink-0 divide-y overflow-hidden rounded-[6px] border"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                {segments.map((seg) => (
                  <div
                    key={seg.id}
                    className="flex items-center justify-between gap-2 px-2.5 py-2"
                  >
                    <button
                      type="button"
                      onClick={() => {
                        if (isPointInWindow(seg.startSec)) {
                          seekTo(seg.startSec - previewOffset, false);
                        } else {
                          showToast("Clip is outside ±1m window (switch Preview to Full)");
                        }
                      }}
                      className="min-w-0 flex-1 text-left"
                      title="Jump playhead to clip start"
                    >
                      <div className="flex items-center gap-1.5">
                        <span
                          className="font-mono-tabular text-[11px] font-semibold"
                          style={{ color: "var(--text-primary)" }}
                        >
                          #{String(seg.index).padStart(2, "0")}
                        </span>
                        <span
                          className="font-mono-tabular text-[11px]"
                          style={{ color: "var(--accent-highlight)" }}
                        >
                          {(seg.endSec - seg.startSec).toFixed(2)}s
                        </span>
                        {seg.status === "exporting" && (
                          <SpinnerGap
                            size={12}
                            className="animate-spin"
                            style={{ color: "var(--accent-highlight)" }}
                          />
                        )}
                        {seg.status === "saved" && (
                          <CheckCircle
                            size={12}
                            weight="fill"
                            style={{ color: "var(--status-ready)" }}
                          />
                        )}
                        {seg.status === "error" && (
                          <WarningCircle
                            size={12}
                            weight="fill"
                            style={{ color: "var(--status-error)" }}
                          />
                        )}
                      </div>
                      <div
                        className="font-mono-tabular truncate text-[10px]"
                        style={{ color: "var(--text-muted)" }}
                      >
                        {formatTimecode(seg.startSec)} -&gt; {formatTimecode(seg.endSec)}
                        {seg.sizeBytes ? ` (${formatBytes(seg.sizeBytes)})` : ""}
                      </div>
                      {seg.errorMessage && (
                        <div className="truncate text-[10px]" style={{ color: "var(--status-error)" }}>
                          {seg.errorMessage}
                        </div>
                      )}
                    </button>

                    <div className="flex shrink-0 items-center gap-1">
                      {isTauri && mediaInfo && (
                        <button
                          type="button"
                          aria-label={`Inspect clip #${seg.index} in Detect Frame`}
                          title="Open directly in Detect Frame (no export needed)"
                          onClick={() => {
                            const useSaved = seg.status === "saved" && Boolean(seg.outputPath);
                            const exportDefaults = {
                              codec: (encodeSettings.codec === "hevc" || encodeSettings.codec === "prores"
                                ? encodeSettings.codec
                                : "h264") as "h264" | "hevc" | "prores",
                              crf: encodeSettings.mode === "lossless_copy" ? undefined : encodeSettings.crf,
                              targetHeight: encodeSettings.targetHeight,
                              targetFps: encodeSettings.targetFps,
                              audioMode: encodeSettings.audioMode,
                              outputDir,
                            };
                            onSendToDetectFrame([
                              {
                                id: `${seg.id}-${Date.now()}`,
                                label: `Clip #${String(seg.index).padStart(2, "0")} (${(seg.endSec - seg.startSec).toFixed(2)}s)`,
                                sourcePath: useSaved ? seg.outputPath! : mediaInfo.sourcePath,
                                startSec: useSaved ? null : seg.startSec,
                                endSec: useSaved ? null : seg.endSec,
                                exportDefaults,
                              },
                            ]);
                          }}
                          className="btn-quiet flex h-7 w-7 items-center justify-center rounded-[5px]"
                        >
                          <Scan size={12} aria-hidden="true" />
                        </button>
                      )}
                      {seg.status === "saved" && seg.outputPath && (
                        <>
                          {isTauri && (
                            <button
                              type="button"
                              aria-label={`Show clip #${seg.index} in Explorer`}
                              onClick={() => void revealInExplorer(seg.outputPath!).catch(() => { })}
                              className="btn-quiet flex h-7 w-7 items-center justify-center rounded-[5px]"
                            >
                              <FolderOpen size={12} aria-hidden="true" />
                            </button>
                          )}
                          <button
                            type="button"
                            aria-label={`Send clip #${seg.index} to Render Studio`}
                            title="Send to Render Studio"
                            onClick={() => onSendClipsToQueue([seg.outputPath!])}
                            className="btn-quiet flex h-7 w-7 items-center justify-center rounded-[5px]"
                          >
                            <ArrowRight size={12} aria-hidden="true" />
                          </button>
                        </>
                      )}
                      {seg.status !== "exporting" && (
                        <button
                          type="button"
                          aria-label={`Remove clip #${seg.index}`}
                          onClick={() =>
                            setSegments((prev) => prev.filter((item) => item.id !== seg.id))
                          }
                          className="btn-quiet flex h-7 w-7 items-center justify-center rounded-[5px]"
                        >
                          <Trash size={12} aria-hidden="true" />
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Sticky Export Footer */}
        <div
          className="flex shrink-0 flex-col gap-2 border-t px-4 py-3"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border-subtle)",
          }}
        >
          {isTauri && mediaInfo && (
            <button
              type="button"
              onClick={() => {
                const exportDefaults = {
                  codec: (encodeSettings.codec === "hevc" || encodeSettings.codec === "prores"
                    ? encodeSettings.codec
                    : "h264") as "h264" | "hevc" | "prores",
                  crf: encodeSettings.mode === "lossless_copy" ? undefined : encodeSettings.crf,
                  targetHeight: encodeSettings.targetHeight,
                  targetFps: encodeSettings.targetFps,
                  audioMode: encodeSettings.audioMode,
                  outputDir,
                };
                if (segments.length > 0) {
                  const batch: DetectClipHandoff[] = segments.map((seg) => {
                    const useSaved = seg.status === "saved" && Boolean(seg.outputPath);
                    return {
                      id: `${seg.id}-${Date.now()}`,
                      label: `Clip #${String(seg.index).padStart(2, "0")} (${(seg.endSec - seg.startSec).toFixed(2)}s)`,
                      sourcePath: useSaved ? seg.outputPath! : mediaInfo.sourcePath,
                      startSec: useSaved ? null : seg.startSec,
                      endSec: useSaved ? null : seg.endSec,
                      exportDefaults,
                    };
                  });
                  onSendToDetectFrame(batch);
                } else if (activeRangeLo !== null && activeRangeHi !== null && activeRangeHi - activeRangeLo >= 0.05) {
                  onSendToDetectFrame([
                    {
                      id: `range-${Date.now()}`,
                      label: `In/Out (${(activeRangeHi - activeRangeLo).toFixed(2)}s)`,
                      sourcePath: mediaInfo.sourcePath,
                      startSec: activeRangeLo,
                      endSec: activeRangeHi,
                      exportDefaults,
                    },
                  ]);
                } else {
                  onSendToDetectFrame([
                    {
                      id: `full-${Date.now()}`,
                      label: extractName(mediaInfo.sourcePath),
                      sourcePath: mediaInfo.sourcePath,
                      startSec: null,
                      endSec: null,
                      exportDefaults,
                    },
                  ]);
                }
              }}
              className="btn-secondary flex h-9 w-full items-center justify-center gap-2 rounded-[6px] px-3 text-[12px] font-medium"
              title="Analyze marked cuts directly in Detect Frame without exporting first"
            >
              <Scan size={14} aria-hidden="true" />
              <span>
                {segments.length > 0
                  ? tx(
                      `Detect Frame (${segments.length} ${segments.length === 1 ? "Cut" : "Cuts"}, No Export)`,
                      `Detect Frame (${segments.length} Potongan, Tanpa Ekspor)`
                    )
                  : activeRangeLo !== null && activeRangeHi !== null
                    ? tx("Detect Active In/Out Range", "Deteksi Rentang In/Out Aktif")
                    : tx("Open Video in Detect Frame", "Buka Video di Detect Frame")}
              </span>
            </button>
          )}

          <button
            type="button"
            disabled={pendingCount === 0 || !isTauri}
            onClick={exportAllPending}
            className="btn-primary flex h-9 w-full items-center justify-center gap-2 rounded-[6px] px-3 text-[12px] font-semibold"
          >
            <Export size={14} aria-hidden="true" />
            <span>
              {pendingCount > 0
                ? tx(`Export Pending (${pendingCount}) [F]`, `Ekspor Tertunda (${pendingCount}) [F]`)
                : tx("No Pending Clips", "Tidak Ada Klip Tertunda")}
            </span>
          </button>

          {savedPaths.length > 0 && (
            <button
              type="button"
              onClick={() => onSendClipsToQueue(savedPaths)}
              className="btn-secondary flex h-9 w-full items-center justify-center gap-2 rounded-[6px] px-3 text-[12px] font-medium"
            >
              <ArrowRight size={14} aria-hidden="true" />
              <span>
                {tx(
                  `Send ${savedPaths.length} Saved to Render Queue`,
                  `Kirim ${savedPaths.length} Klip ke Render Studio`
                )}
              </span>
            </button>
          )}
        </div>
      </aside>
    </div>
  );
}
