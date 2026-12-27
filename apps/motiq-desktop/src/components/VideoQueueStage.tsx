import { useRef, useState, type DragEvent } from "react";
import {
  ArrowCounterClockwise,
  CheckCircle,
  Clock,
  FilmStrip,
  FolderOpen,
  Plus,
  Prohibit,
  SpinnerGap,
  TerminalWindow,
  Trash,
  WarningCircle,
} from "@phosphor-icons/react";
import { RenderLogPanel } from "@/components/RenderLogPanel";
import { useI18n } from "@/lib/i18n";
import type { QueueVideoItem, RenderLogEntry, TelemetrySnapshot } from "@/types/motiq";

interface VideoQueueStageProps {
  items: QueueVideoItem[];
  selectedId: string | null;
  onSelectItem: (id: string) => void;
  onAddNativeVideos: () => void;
  onAddBrowserFiles: (files: File[]) => void;
  onRemoveItem: (id: string) => void;
  onRetryItem: (id: string) => void;
  onRevealOutput: (path: string) => void;
  onOpenJobLog: (jobId: string) => void;
  onClearFinished: () => void;
  onClearAll: () => void;
  renderLogs: RenderLogEntry[];
  logPanelOpen: boolean;
  onToggleLogPanel: () => void;
  logJobFilter: string;
  onChangeLogJobFilter: (jobId: string) => void;
  onClearRenderLogs: () => void;
  targetFps: number;
  isRendering: boolean;
  isTauri: boolean;
}

function formatDuration(sec: number | null): string {
  if (sec === null || !Number.isFinite(sec) || sec <= 0) return "0.0s";
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const mins = Math.floor(sec / 60);
  const rem = (sec % 60).toFixed(0).padStart(2, "0");
  return `${mins}m ${rem}s`;
}

function formatBytes(bytes: number | null): string {
  if (bytes === null || bytes <= 0) return "Local file";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function colorSummary(colorSpace: string | null, colorTransfer: string | null): string {
  const trc = (colorTransfer ?? "").toLowerCase();
  if (trc === "smpte2084") return "HDR10 PQ";
  if (trc === "arib-std-b67") return "HLG";
  const cs = (colorSpace ?? "").toLowerCase();
  if (cs.includes("2020")) return "BT.2020";
  if (cs.includes("709")) return "BT.709";
  if (cs.includes("601") || cs.includes("170m")) return "BT.601";
  return "SDR";
}

export function VideoQueueStage({
  items,
  selectedId,
  onSelectItem,
  onAddNativeVideos,
  onAddBrowserFiles,
  onRemoveItem,
  onRetryItem,
  onRevealOutput,
  onOpenJobLog,
  onClearFinished,
  onClearAll,
  renderLogs,
  logPanelOpen,
  onToggleLogPanel,
  logJobFilter,
  onChangeLogJobFilter,
  onClearRenderLogs,
  targetFps,
  isRendering,
  isTauri,
}: VideoQueueStageProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const { tx } = useI18n();

  const queuedCount = items.filter((i) => i.status === "queued").length;
  const completedCount = items.filter((i) => i.status === "completed").length;
  const hasFinished = items.some(
    (i) => i.status === "completed" || i.status === "cancelled" || i.status === "failed"
  );

  const runningItem = items.find((i) => i.status === "running") ?? null;
  const selectedItem = items.find((i) => i.id === selectedId) ?? items[0] ?? null;
  const activeTelemetrySource = runningItem ?? selectedItem;
  const liveTelemetry: TelemetrySnapshot | null = activeTelemetrySource?.telemetry ?? null;

  const handleOpenPicker = () => {
    if (isTauri) {
      onAddNativeVideos();
    } else {
      fileInputRef.current?.click();
    }
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!dragActive) setDragActive(true);
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) return;
    setDragActive(false);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
    if (isTauri) return;
    const dropped = Array.from(event.dataTransfer.files ?? []).filter(
      (f) => f.type.startsWith("video/") || /\.(mkv|mp4|mov|webm|avi|ts|m2ts)$/i.test(f.name)
    );
    if (dropped.length > 0) {
      onAddBrowserFiles(dropped);
    }
  };

  return (
    <section
      aria-label="Incoming video queue"
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className="flex min-w-0 shrink-0 flex-col overflow-hidden lg:min-h-0 lg:flex-1"
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="video/*,.mkv,.mp4,.mov,.webm,.avi,.ts,.m2ts"
        multiple
        className="hidden"
        aria-label="Add video files to queue"
        onChange={(e) => {
          const picked = Array.from(e.target.files ?? []);
          if (picked.length > 0) onAddBrowserFiles(picked);
          e.target.value = "";
        }}
      />

      {/* Top Studio Header Bar */}
      <div
        className="frame-tick-ruler flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2.5"
        style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
      >
        <div className="flex min-w-0 items-center gap-3">
          <h1 className="font-display text-[16px] font-semibold tracking-[-0.015em]">
            Render Studio
          </h1>
          <span
            className="font-mono-tabular rounded-[4px] border px-2 py-0.5 text-[11px]"
            style={{
              backgroundColor: "var(--bg-canvas)",
              borderColor: "var(--border-subtle)",
              color: "var(--text-secondary)",
            }}
          >
            {items.length === 0
              ? tx("0 videos", "0 video")
              : `${items.length} ${items.length === 1 ? "video" : tx("videos", "video")} / ${queuedCount} ${tx("queued", "antri")} / ${completedCount} ${tx("done", "selesai")}`}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleOpenPicker}
            className="btn-secondary flex h-8 items-center gap-1.5 rounded-[7px] px-2.5 text-[12px] font-medium"
          >
            <Plus size={14} weight="bold" aria-hidden="true" />
            <span>{tx("Add Videos", "Tambah Video")}</span>
          </button>

          {hasFinished && (
            <button
              type="button"
              onClick={onClearFinished}
              className="btn-quiet flex h-8 items-center gap-1.5 rounded-[7px] px-2.5 text-[12px] font-medium"
            >
              <span>{tx("Clear Finished", "Hapus Selesai")}</span>
            </button>
          )}

          {items.length > 0 && !isRendering && (
            <button
              type="button"
              onClick={onClearAll}
              className="btn-quiet flex h-8 items-center gap-1.5 rounded-[7px] px-2.5 text-[12px] font-medium"
            >
              <Trash size={14} aria-hidden="true" />
              <span>{tx("Clear All", "Hapus Semua")}</span>
            </button>
          )}
        </div>
      </div>

      {/* Live Engine Telemetry Strip */}
      {(liveTelemetry || activeTelemetrySource?.summary) && (
        <div
          aria-label="Live engine telemetry"
          className="font-mono-tabular flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-b px-4 py-2 text-[12px]"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border-subtle)",
            color: "var(--text-secondary)",
          }}
        >
          {liveTelemetry && runningItem ? (
            <>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                <span>
                  Out:{" "}
                  <strong style={{ color: "var(--text-primary)" }}>
                    {liveTelemetry.output_fps.toFixed(2)} fps
                  </strong>
                </span>
                <span>Infer: {liveTelemetry.infer_ms.toFixed(1)} ms</span>
                <span>Decode: {liveTelemetry.rpt_ms.toFixed(1)} ms</span>
                <span>Encode: {liveTelemetry.wpt_ms.toFixed(1)} ms</span>
                <span>Cuts: {liveTelemetry.scene_cuts_detected}</span>
                <span>Dups: {liveTelemetry.duplicates_skipped}</span>
              </div>
              <div className="flex items-center gap-3">
                <span>
                  Frames: {liveTelemetry.completed_frames}
                  {liveTelemetry.total_frames_est ? ` / ${liveTelemetry.total_frames_est}` : ""}
                </span>
                {liveTelemetry.eta_sec !== null && (
                  <span style={{ color: "var(--text-primary)" }}>
                    ETA: {liveTelemetry.eta_sec.toFixed(1)}s
                  </span>
                )}
              </div>
            </>
          ) : activeTelemetrySource?.summary ? (
            <>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                <span>
                  Avg Speed:{" "}
                  <strong style={{ color: "var(--text-primary)" }}>
                    {activeTelemetrySource.summary.avg_output_fps.toFixed(2)} fps
                  </strong>
                </span>
                <span>Avg Infer: {activeTelemetrySource.summary.avg_infer_ms.toFixed(1)} ms</span>
                <span>Engine: {activeTelemetrySource.summary.provider_used}</span>
                <span>Encoder: {activeTelemetrySource.summary.encoder_used}</span>
              </div>
              <span>
                {activeTelemetrySource.summary.output_frames} frames in{" "}
                {activeTelemetrySource.summary.elapsed_sec.toFixed(2)}s
              </span>
            </>
          ) : null}
        </div>
      )}

      {/* Main Queue Workspace (Zero Thumbnails) */}
      <div className="flex min-h-[220px] flex-1 flex-col overflow-y-auto p-4 lg:min-h-0">
        {items.length === 0 ? (
          <div
            className="flex flex-1 flex-col items-center justify-center rounded-[8px] border border-dashed px-6 py-12 text-center transition-colors duration-150"
            style={{
              backgroundColor: dragActive ? "var(--accent-subtle)" : "var(--bg-surface)",
              borderColor: dragActive ? "var(--accent-highlight)" : "var(--border-strong)",
            }}
          >
            <FilmStrip
              size={34}
              weight="regular"
              aria-hidden="true"
              style={{ color: "var(--text-muted)" }}
            />
            <h2 className="font-display mt-3 text-[16px] font-semibold">
              {tx("No videos queued", "Belum ada video di antrean")}
            </h2>
            <p className="mt-1.5 max-w-sm text-[13px]" style={{ color: "var(--text-secondary)" }}>
              {tx(
                "Drop video files here or pick them below to inspect frame rates and queue batch GPU interpolation.",
                "Seret file video ke sini atau pilih di bawah untuk memeriksa frame rate dan memulai interpolasi GPU."
              )}
            </p>

            <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
              <button
                type="button"
                onClick={handleOpenPicker}
                className="btn-primary flex h-10 items-center gap-2 rounded-[7px] px-4 text-[13px] font-semibold"
              >
                <Plus size={16} weight="bold" aria-hidden="true" />
                <span>{tx("Add Video Files", "Tambah File Video")}</span>
              </button>
            </div>
          </div>
        ) : (
          <div
            role="list"
            aria-label="Queued videos"
            className="shrink-0 divide-y overflow-hidden rounded-[6px] border"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: dragActive ? "var(--accent-highlight)" : "var(--border-subtle)",
            }}
          >
            {items.map((item, idx) => {
              const isSelected = item.id === (selectedItem?.id ?? null);
              const media = item.inspect?.media ?? null;
              const hasCustomOverrides = Boolean(
                item.overrides && Object.keys(item.overrides).length > 0
              );
              const hasSavedCheckpoint = Boolean(
                item.checkpoint && item.checkpoint.completedChunks > 0
              );
              const itemTargetFps = item.overrides?.targetFps ?? targetFps;
              const srcFpsFloat = media
                ? media.r_frame_rate.num / media.r_frame_rate.den
                : null;
              const srcFpsLabel = media
                ? media.r_frame_rate.den === 1
                  ? `${media.r_frame_rate.num} fps`
                  : `${(media.r_frame_rate.num / media.r_frame_rate.den).toFixed(3)} fps`
                : null;
              const dstFpsLabel = item.inspect
                ? `${item.inspect.safeTargetFps} fps`
                : `${itemTargetFps} fps`;
              const multLabel =
                srcFpsFloat && srcFpsFloat > 0
                  ? `${Number(
                      ((item.inspect?.safeTargetFpsFloat ?? itemTargetFps) / srcFpsFloat).toFixed(2)
                    )}x`
                  : null;

              const progressPct =
                item.status === "completed"
                  ? 100
                  : item.telemetry && item.telemetry.total_frames_est
                    ? Math.min(
                        99,
                        Math.round(
                          (item.telemetry.completed_frames / item.telemetry.total_frames_est) * 100
                        )
                      )
                    : 0;

              return (
                <div
                  key={item.id}
                  role="listitem"
                  data-selected={isSelected ? "true" : "false"}
                  className="queue-row relative flex flex-col gap-2 px-3.5 py-3 sm:flex-row sm:items-center sm:justify-between"
                  style={{
                    backgroundColor: isSelected ? "var(--bg-active)" : "transparent",
                  }}
                >
                  {isSelected && (
                    <span
                      aria-hidden="true"
                      className="absolute top-0 bottom-0 left-0 w-[2px]"
                      style={{ backgroundColor: "var(--accent-highlight)" }}
                    />
                  )}

                  <button
                    type="button"
                    onClick={() => onSelectItem(item.id)}
                    aria-pressed={isSelected}
                    className="flex min-w-0 flex-1 flex-col gap-1 text-left"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className="font-mono-tabular text-[11px] font-medium"
                        style={{ color: "var(--text-muted)" }}
                      >
                        {String(idx + 1).padStart(2, "0")}
                      </span>

                      <span
                        className="max-w-full truncate text-[13px] font-semibold"
                        style={{ color: "var(--text-primary)" }}
                        title={item.inputPath}
                      >
                        {item.fileName}
                      </span>

                      {item.status === "queued" && (
                        <span
                          className="inline-flex items-center gap-1 rounded-[4px] border px-1.5 py-0.5 text-[11px] font-medium"
                          style={{
                            backgroundColor: "var(--bg-canvas)",
                            borderColor: "var(--border-subtle)",
                            color: "var(--text-secondary)",
                          }}
                        >
                          <Clock size={12} aria-hidden="true" />
                          <span>{tx("Queued", "Antri")}</span>
                        </span>
                      )}

                      {item.status === "running" && (
                        <span
                          className="font-mono-tabular inline-flex items-center gap-1 rounded-[4px] px-1.5 py-0.5 text-[11px] font-semibold"
                          style={{
                            backgroundColor: "var(--accent-subtle)",
                            color: "var(--accent-highlight)",
                          }}
                        >
                          <SpinnerGap size={12} className="animate-spin" aria-hidden="true" />
                          <span>{tx("Rendering", "Merender")} {progressPct}%</span>
                        </span>
                      )}

                      {item.status === "completed" && (
                        <span
                          className="inline-flex items-center gap-1 rounded-[4px] px-1.5 py-0.5 text-[11px] font-medium"
                          style={{
                            backgroundColor: "var(--status-ready-bg)",
                            color: "var(--status-ready)",
                          }}
                        >
                          <CheckCircle size={12} weight="fill" aria-hidden="true" />
                          <span>{tx("Completed", "Selesai")}</span>
                        </span>
                      )}

                      {item.status === "cancelled" && (
                        <span
                          className="inline-flex items-center gap-1 rounded-[4px] px-1.5 py-0.5 text-[11px] font-medium"
                          style={{
                            backgroundColor: "var(--status-warning-bg)",
                            color: "var(--status-warning)",
                          }}
                        >
                          <Prohibit size={12} aria-hidden="true" />
                          <span>{tx("Cancelled", "Dibatalkan")}</span>
                        </span>
                      )}

                      {item.status === "failed" && (
                        <span
                          className="inline-flex items-center gap-1 rounded-[4px] px-1.5 py-0.5 text-[11px] font-medium"
                          style={{
                            backgroundColor: "var(--status-error-bg)",
                            color: "var(--status-error)",
                          }}
                        >
                          <WarningCircle size={12} weight="fill" aria-hidden="true" />
                          <span>{tx("Failed", "Gagal")}</span>
                        </span>
                      )}

                      {hasCustomOverrides && (
                        <span
                          className="inline-flex items-center rounded-[4px] border px-1.5 py-0.5 text-[10px] font-semibold tracking-[0.02em]"
                          style={{
                            backgroundColor: "var(--accent-subtle)",
                            borderColor: "var(--accent-highlight)",
                            color: "var(--accent-highlight)",
                          }}
                        >
                          {tx("Custom", "Kustom")}
                        </span>
                      )}

                      {hasSavedCheckpoint &&
                        (item.status === "cancelled" || item.status === "failed") && (
                          <span
                            className="font-mono-tabular inline-flex items-center rounded-[4px] px-1.5 py-0.5 text-[10px] font-medium"
                            style={{
                              backgroundColor: "var(--bg-canvas)",
                              border: "1px solid var(--border-subtle)",
                              color: "var(--text-secondary)",
                            }}
                          >
                            Saved {item.checkpoint?.completedChunks}
                            {item.checkpoint?.totalChunksEst
                              ? `/${item.checkpoint.totalChunksEst}`
                              : ""}{" "}
                            chunks (48h)
                          </span>
                        )}
                    </div>

                    <div
                      className="font-mono-tabular flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px]"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {item.inspectLoading ? (
                        <span>{tx("Reading stream metadata...", "Membaca metadata video...")}</span>
                      ) : media ? (
                        <>
                          <span>
                            {media.width}x{media.height}
                          </span>
                          <span aria-hidden="true">/</span>
                          <span style={{ color: "var(--text-primary)" }}>
                            {srcFpsLabel} -&gt; {dstFpsLabel}
                            {multLabel ? ` (${multLabel})` : ""}
                          </span>
                          <span aria-hidden="true">/</span>
                          <span>
                            {media.codec_name} {media.color.bit_depth}-bit
                          </span>
                          <span aria-hidden="true">/</span>
                          <span>
                            {colorSummary(media.color.color_space, media.color.color_transfer)}
                          </span>
                          <span aria-hidden="true">/</span>
                          <span>{formatDuration(media.duration_sec)}</span>
                          {media.audio_streams > 0 && (
                            <>
                              <span aria-hidden="true">/</span>
                              <span>{media.audio_streams} audio</span>
                            </>
                          )}
                          {media.subtitle_streams > 0 && (
                            <>
                              <span aria-hidden="true">/</span>
                              <span>{media.subtitle_streams} sub</span>
                            </>
                          )}
                          {media.is_vfr && (
                            <span
                              className="rounded-[3px] px-1 py-0.2 text-[10px] font-medium"
                              style={{
                                backgroundColor: "var(--status-warning-bg)",
                                color: "var(--status-warning)",
                              }}
                            >
                              VFR-&gt;CFR
                            </span>
                          )}
                        </>
                      ) : item.inspectError ? (
                        <span style={{ color: "var(--status-error)" }}>{item.inspectError}</span>
                      ) : (
                        <>
                          <span>{formatBytes(item.fileSizeBytes)}</span>
                          <span aria-hidden="true">/</span>
                          <span style={{ color: "var(--text-primary)" }}>
                            Target: {itemTargetFps} fps
                          </span>
                        </>
                      )}
                    </div>

                    <div
                      className="font-mono-tabular truncate text-[11px]"
                      style={{
                        color: isSelected ? "var(--text-secondary)" : "var(--text-muted)",
                      }}
                      title={item.outputPath}
                    >
                      Out: {item.outputPath}
                    </div>

                    {item.status === "running" && (
                      <div className="mt-1 flex flex-col gap-1">
                        <div
                          className="h-1.5 w-full overflow-hidden rounded-[2px]"
                          style={{ backgroundColor: "var(--bg-canvas)" }}
                          role="progressbar"
                          aria-valuenow={progressPct}
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-label={`Render progress for ${item.fileName}`}
                        >
                          <div
                            className="h-full transition-[width] duration-150"
                            style={{
                              width: `${progressPct}%`,
                              backgroundColor: "var(--accent-highlight)",
                            }}
                          />
                        </div>
                      </div>
                    )}

                    {item.status === "completed" && item.summary && (
                      <div
                        className="font-mono-tabular text-[11px]"
                        style={{ color: "var(--status-ready)" }}
                      >
                        {item.summary.output_frames} frames rendered in{" "}
                        {item.summary.elapsed_sec.toFixed(1)}s (
                        {item.summary.avg_output_fps.toFixed(2)} fps) / {item.summary.provider_used}{" "}
                        / {item.summary.encoder_used}
                      </div>
                    )}

                    {item.status === "failed" && item.errorMessage && (
                      <div className="text-[12px]" style={{ color: "var(--status-error)" }}>
                        {item.errorMessage}
                      </div>
                    )}
                  </button>

                  <div className="flex shrink-0 items-center gap-1.5 self-end sm:self-center">
                    {item.status !== "queued" && (
                      <button
                        type="button"
                        onClick={() => onOpenJobLog(item.id)}
                        aria-label={`View interpolation log for ${item.fileName}`}
                        title="View interpolation log"
                        className="btn-quiet flex h-8 w-8 items-center justify-center rounded-[6px]"
                      >
                        <TerminalWindow size={14} aria-hidden="true" />
                      </button>
                    )}

                    {item.status === "completed" && isTauri && (
                      <button
                        type="button"
                        onClick={() => onRevealOutput(item.outputPath)}
                        aria-label={`Show ${item.fileName} output in Explorer`}
                        title="Show output in Explorer"
                        className="btn-quiet flex h-8 w-8 items-center justify-center rounded-[6px]"
                      >
                        <FolderOpen size={14} aria-hidden="true" />
                      </button>
                    )}

                    {(item.status === "failed" || item.status === "cancelled") && (
                      <button
                        type="button"
                        onClick={() => onRetryItem(item.id)}
                        disabled={isRendering}
                        aria-label={`${hasSavedCheckpoint ? "Resume" : "Retry"} ${item.fileName}`}
                        className="flex h-8 items-center gap-1 rounded-[6px] border px-2.5 text-[12px] font-medium transition-colors duration-150"
                        style={{
                          backgroundColor: hasSavedCheckpoint
                            ? "var(--accent-subtle)"
                            : "var(--bg-elevated)",
                          borderColor: hasSavedCheckpoint
                            ? "var(--accent-highlight)"
                            : "var(--border-strong)",
                          color: hasSavedCheckpoint
                            ? "var(--accent-highlight)"
                            : "var(--text-primary)",
                        }}
                      >
                        <ArrowCounterClockwise size={13} aria-hidden="true" />
                        <span>{hasSavedCheckpoint ? tx("Resume", "Lanjutkan") : tx("Retry", "Coba Lagi")}</span>
                      </button>
                    )}

                    {item.status !== "running" && (
                      <button
                        type="button"
                        onClick={() => onRemoveItem(item.id)}
                        aria-label={`Remove ${item.fileName} from queue`}
                        title="Remove from queue"
                        className="flex h-8 w-8 items-center justify-center rounded-[6px] border transition-colors duration-150"
                        style={{
                          backgroundColor: "var(--bg-canvas)",
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-secondary)",
                        }}
                      >
                        <Trash size={14} aria-hidden="true" />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Dedicated Docked Interpolation Process Log */}
      <RenderLogPanel
        entries={renderLogs}
        open={logPanelOpen}
        onToggleOpen={onToggleLogPanel}
        jobFilter={logJobFilter}
        onChangeJobFilter={onChangeLogJobFilter}
        onClearLogs={onClearRenderLogs}
        isTauri={isTauri}
      />
    </section>
  );
}
