import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowClockwise,
  CaretDown,
  CaretUp,
  Check,
  Copy,
  DownloadSimple,
  FolderOpen,
  TerminalWindow,
  Trash,
} from "@phosphor-icons/react";
import { listLogFiles, openLogsFolder, readLogFile } from "@/lib/backend";
import { useI18n } from "@/lib/i18n";
import type { LogFileInfo, RenderLogEntry } from "@/types/motiq";

interface RenderLogPanelProps {
  entries: RenderLogEntry[];
  open: boolean;
  onToggleOpen: () => void;
  jobFilter: string;
  onChangeJobFilter: (jobId: string) => void;
  onClearLogs: () => void;
  isTauri: boolean;
}

type LogLevelFilter = "all" | "info" | "warn" | "error";
type LogViewMode = "live" | "history";

function formatEntryLine(entry: RenderLogEntry): string {
  const sec = (entry.elapsedMs / 1000).toFixed(3);
  return `[${entry.time}] [+${sec}s] [${entry.level.toUpperCase()}] [${entry.stage}] ${entry.message}`;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function RenderLogPanel({
  entries,
  open,
  onToggleOpen,
  jobFilter,
  onChangeJobFilter,
  onClearLogs,
  isTauri,
}: RenderLogPanelProps) {
  const { tx } = useI18n();
  const [viewMode, setViewMode] = useState<LogViewMode>("live");
  const [levelFilter, setLevelFilter] = useState<LogLevelFilter>("all");
  const [autoScroll, setAutoScroll] = useState(true);
  const [copied, setCopied] = useState(false);
  const [folderError, setFolderError] = useState<string | null>(null);

  const [savedFiles, setSavedFiles] = useState<LogFileInfo[]>([]);
  const [selectedFilePath, setSelectedFilePath] = useState("");
  const [savedContent, setSavedContent] = useState("");
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);

  const scrollRef = useRef<HTMLDivElement | null>(null);

  const jobOptions = useMemo(() => {
    const seen = new Map<string, string>();
    for (const e of entries) {
      if (!seen.has(e.jobId)) {
        seen.set(e.jobId, e.jobLabel || e.jobId);
      }
    }
    return Array.from(seen.entries());
  }, [entries]);

  const counts = useMemo(() => {
    let warn = 0;
    let error = 0;
    for (const e of entries) {
      if (e.level === "warn") warn += 1;
      if (e.level === "error") error += 1;
    }
    return { total: entries.length, warn, error };
  }, [entries]);

  const filteredEntries = useMemo(() => {
    return entries.filter((e) => {
      if (jobFilter !== "all" && e.jobId !== jobFilter) return false;
      if (levelFilter !== "all" && e.level !== levelFilter) return false;
      return true;
    });
  }, [entries, jobFilter, levelFilter]);

  useEffect(() => {
    if (!open || viewMode !== "live" || !autoScroll) return;
    const el = scrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [open, viewMode, autoScroll, filteredEntries.length]);

  const refreshSavedFiles = async () => {
    if (!isTauri) return;
    setHistoryLoading(true);
    setHistoryError(null);
    try {
      const files = await listLogFiles();
      setSavedFiles(files);
      if (files.length > 0 && (!selectedFilePath || !files.some((f) => f.path === selectedFilePath))) {
        setSelectedFilePath(files[0].path);
      } else if (files.length === 0) {
        setSelectedFilePath("");
        setSavedContent("");
      }
    } catch (err) {
      setHistoryError(err instanceof Error ? err.message : String(err));
    } finally {
      setHistoryLoading(false);
    }
  };

  useEffect(() => {
    if (open && viewMode === "history" && isTauri) {
      void refreshSavedFiles();
    }
  }, [open, viewMode, isTauri]);

  useEffect(() => {
    if (!open || viewMode !== "history" || !selectedFilePath || !isTauri) return;
    let cancelled = false;
    setHistoryLoading(true);
    setHistoryError(null);
    readLogFile(selectedFilePath)
      .then((text) => {
        if (!cancelled) setSavedContent(text);
      })
      .catch((err) => {
        if (!cancelled) setHistoryError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setHistoryLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, viewMode, selectedFilePath, isTauri]);

  const exportText =
    viewMode === "live"
      ? filteredEntries.map(formatEntryLine).join("\n")
      : savedContent;

  const handleCopy = async () => {
    if (!exportText) return;
    try {
      await navigator.clipboard.writeText(exportText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard may be unavailable in restricted contexts.
    }
  };

  const handleExport = () => {
    if (!exportText) return;
    const blob = new Blob([exportText + "\n"], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download =
      viewMode === "history" && selectedFilePath
        ? selectedFilePath.split(/[\\/]/).pop() || "motiq-render.log"
        : `motiq-interpolation-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.log`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const handleOpenFolder = async () => {
    setFolderError(null);
    try {
      await openLogsFolder();
    } catch (err) {
      setFolderError(err instanceof Error ? err.message : String(err));
    }
  };

  const levelColor = (level: RenderLogEntry["level"]) => {
    if (level === "error") return "var(--status-error)";
    if (level === "warn") return "var(--status-warning)";
    return "var(--text-secondary)";
  };

  return (
    <div
      aria-label="Interpolation process log"
      className="flex shrink-0 flex-col border-t"
      style={{
        backgroundColor: "var(--bg-surface)",
        borderColor: "var(--border-subtle)",
      }}
    >
      {/* Header Bar */}
      <div className="flex h-9 items-center justify-between gap-2 px-3">
        <button
          type="button"
          onClick={onToggleOpen}
          aria-expanded={open}
          className="flex min-w-0 items-center gap-2 text-left text-[12px] font-semibold"
          style={{ color: "var(--text-primary)" }}
        >
          <TerminalWindow size={14} aria-hidden="true" style={{ color: "var(--accent-highlight)" }} />
          <span>{tx("Interpolation Log", "Log Interpolasi")}</span>
          <span
            className="font-mono-tabular rounded-[4px] border px-1.5 py-0.5 text-[10px] font-medium"
            style={{
              backgroundColor: "var(--bg-canvas)",
              borderColor: "var(--border-subtle)",
              color: "var(--text-secondary)",
            }}
          >
            {counts.total}
          </span>
          {counts.warn > 0 && (
            <span
              className="font-mono-tabular rounded-[4px] px-1.5 py-0.5 text-[10px] font-semibold"
              style={{
                backgroundColor: "var(--status-warning-bg)",
                color: "var(--status-warning)",
              }}
            >
              {counts.warn} warn
            </span>
          )}
          {counts.error > 0 && (
            <span
              className="font-mono-tabular rounded-[4px] px-1.5 py-0.5 text-[10px] font-semibold"
              style={{
                backgroundColor: "var(--status-error-bg)",
                color: "var(--status-error)",
              }}
            >
              {counts.error} err
            </span>
          )}
        </button>

        <div className="flex items-center gap-1.5">
          {open && isTauri && (
            <button
              type="button"
              onClick={() => void handleOpenFolder()}
              title="Open saved logs folder"
              aria-label="Open saved logs folder"
              className="btn-quiet flex h-6 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium"
            >
              <FolderOpen size={12} aria-hidden="true" />
              <span className="hidden sm:inline">Folder</span>
            </button>
          )}
          <button
            type="button"
            onClick={onToggleOpen}
            aria-label={open ? "Collapse interpolation log" : "Expand interpolation log"}
            className="btn-quiet flex h-6 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium"
          >
            <span className="hidden sm:inline">{open ? tx("Hide", "Sembunyikan") : tx("Show", "Tampilkan")}</span>
            {open ? <CaretDown size={12} aria-hidden="true" /> : <CaretUp size={12} aria-hidden="true" />}
          </button>
        </div>
      </div>

      {/* Expanded Console */}
      {open && (
        <div className="flex flex-col border-t" style={{ borderColor: "var(--border-subtle)" }}>
          {/* Toolbar */}
          <div
            className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-1.5"
            style={{
              backgroundColor: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <div className="flex flex-wrap items-center gap-1.5">
              <div
                role="group"
                aria-label={tx("Log source", "Sumber log")}
                className="motiq-segmented inline-flex gap-1"
              >
                {(["live", "history"] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    aria-pressed={viewMode === m}
                    onClick={() => setViewMode(m)}
                    className="motiq-seg-btn h-[22px] px-2 text-[11px]"
                  >
                    {m === "live" ? tx("Live", "Langsung") : tx("Saved Files", "File Tersimpan")}
                  </button>
                ))}
              </div>

              {viewMode === "live" ? (
                <>
                  <select
                    aria-label="Filter log level"
                    value={levelFilter}
                    onChange={(e) => setLevelFilter(e.target.value as LogLevelFilter)}
                    className="motiq-select h-6 rounded-[5px] px-2 text-[11px]"
                  >
                    <option value="all">{tx("All levels", "Semua level")}</option>
                    <option value="info">Info</option>
                    <option value="warn">{tx("Warnings", "Peringatan")}</option>
                    <option value="error">{tx("Errors", "Error")}</option>
                  </select>

                  {jobOptions.length > 1 && (
                    <select
                      aria-label="Filter log job"
                      value={jobFilter}
                      onChange={(e) => onChangeJobFilter(e.target.value)}
                      className="motiq-select h-6 max-w-[180px] rounded-[5px] px-2 text-[11px]"
                    >
                      <option value="all">{tx("All jobs", "Semua tugas")}</option>
                      {jobOptions.map(([id, label]) => (
                        <option key={id} value={id}>
                          {label}
                        </option>
                      ))}
                    </select>
                  )}

                  <label
                    className="ml-1 inline-flex cursor-pointer items-center gap-1.5 text-[11px]"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    <input
                      type="checkbox"
                      checked={autoScroll}
                      onChange={(e) => setAutoScroll(e.target.checked)}
                      className="h-3 w-3 accent-[#3b6f8c]"
                    />
                    <span>{tx("Auto-scroll", "Gulir otomatis")}</span>
                  </label>
                </>
              ) : isTauri ? (
                <div className="flex items-center gap-1.5">
                  <select
                    aria-label="Select saved log file"
                    value={selectedFilePath}
                    onChange={(e) => setSelectedFilePath(e.target.value)}
                    className="motiq-select h-6 max-w-[260px] rounded-[5px] px-2 text-[11px]"
                    disabled={savedFiles.length === 0}
                  >
                    {savedFiles.length === 0 ? (
                      <option value="">{tx("No saved log files yet", "Belum ada file log tersimpan")}</option>
                    ) : (
                      savedFiles.map((f) => (
                        <option key={f.path} value={f.path}>
                          {f.name} ({formatBytes(f.sizeBytes)})
                        </option>
                      ))
                    )}
                  </select>
                  <button
                    type="button"
                    onClick={() => void refreshSavedFiles()}
                    aria-label="Refresh saved log files"
                    title="Refresh saved log files"
                    className="btn-quiet flex h-6 w-6 items-center justify-center rounded-[5px]"
                  >
                    <ArrowClockwise size={12} aria-hidden="true" />
                  </button>
                </div>
              ) : null}
            </div>

            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => void handleCopy()}
                disabled={!exportText}
                className="btn-quiet flex h-6 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium disabled:opacity-40"
              >
                {copied ? <Check size={12} aria-hidden="true" /> : <Copy size={12} aria-hidden="true" />}
                <span>{copied ? tx("Copied", "Tersalin") : tx("Copy", "Salin")}</span>
              </button>
              <button
                type="button"
                onClick={handleExport}
                disabled={!exportText}
                className="btn-quiet flex h-6 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium disabled:opacity-40"
              >
                <DownloadSimple size={12} aria-hidden="true" />
                <span>{tx("Export", "Ekspor")}</span>
              </button>
              {viewMode === "live" && (
                <button
                  type="button"
                  onClick={onClearLogs}
                  disabled={entries.length === 0}
                  className="btn-quiet flex h-6 items-center gap-1 rounded-[5px] px-2 text-[11px] font-medium disabled:opacity-40"
                >
                  <Trash size={12} aria-hidden="true" />
                  <span>{tx("Clear", "Bersihkan")}</span>
                </button>
              )}
            </div>
          </div>

          {folderError && (
            <div
              className="border-b px-3 py-1 text-[11px]"
              style={{
                backgroundColor: "var(--status-error-bg)",
                borderColor: "var(--status-error)",
                color: "var(--status-error)",
              }}
            >
              {folderError}
            </div>
          )}

          {/* Log Body */}
          <div
            ref={scrollRef}
            role="log"
            aria-live="polite"
            className="font-mono-tabular h-[200px] overflow-auto px-3 py-2 text-[11px] leading-[1.55]"
            style={{ backgroundColor: "var(--bg-canvas)" }}
          >
            {viewMode === "live" ? (
              filteredEntries.length === 0 ? (
                <p style={{ color: "var(--text-muted)" }}>
                  {tx(
                    "No interpolation logs yet. Start a render to stream live backend diagnostics (model load, GPU provider, encoder flags, FPS progress, cuts, remux, and errors). Each run is also saved to a persistent .log file in %LOCALAPPDATA%\\Motiq\\logs.",
                    "Belum ada log interpolasi. Mulai render untuk melihat diagnosa proses langsung (muat model, GPU, encoder, progres FPS, scene cut, remux, dan error). Setiap sesi juga disimpan ke file .log di %LOCALAPPDATA%\\Motiq\\logs."
                  )}
                </p>
              ) : (
                <div className="flex flex-col gap-0.5">
                  {filteredEntries.map((entry) => (
                    <div key={entry.id} className="whitespace-pre-wrap break-words">
                      <span style={{ color: "var(--text-muted)" }}>[{entry.time}] </span>
                      <span className="font-semibold" style={{ color: levelColor(entry.level) }}>
                        [{entry.level.toUpperCase()}]
                      </span>
                      <span style={{ color: "var(--accent-highlight)" }}> [{entry.stage}]</span>
                      <span
                        style={{
                          color:
                            entry.level === "error"
                              ? "var(--status-error)"
                              : entry.level === "warn"
                                ? "var(--status-warning)"
                                : "var(--text-primary)",
                        }}
                      >
                        {" "}
                        {entry.message}
                      </span>
                    </div>
                  ))}
                </div>
              )
            ) : !isTauri ? (
              <p style={{ color: "var(--text-muted)" }}>
                Saved .log files are stored locally when Motiq runs as a desktop application.
              </p>
            ) : historyError ? (
              <p style={{ color: "var(--status-error)" }}>{historyError}</p>
            ) : historyLoading ? (
              <p style={{ color: "var(--text-muted)" }}>Loading saved log files...</p>
            ) : !savedContent ? (
              <p style={{ color: "var(--text-muted)" }}>
                No saved interpolation logs found yet.
              </p>
            ) : (
              <pre
                className="whitespace-pre-wrap break-words"
                style={{ color: "var(--text-primary)" }}
              >
                {savedContent}
              </pre>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
