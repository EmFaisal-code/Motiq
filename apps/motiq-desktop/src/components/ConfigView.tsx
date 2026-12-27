import { useEffect, useRef, useState } from "react";
import {
  ArrowClockwise,
  ArrowCounterClockwise,
  ArrowSquareOut,
  DownloadSimple,
  FolderOpen,
  Trash,
  UploadSimple,
} from "@phosphor-icons/react";
import { Switch } from "@/components/ui/Switch";
import {
  clearProxyCache,
  clearResumeCache,
  getProxyCacheInfo,
  getResumeCacheInfo,
  openCacheFolder,
  pickDirectory,
} from "@/lib/backend";
import type {
  ActivityLogEntry,
  OutputNamingTemplate,
  PostRenderAction,
  ProxyCacheInfo,
  ResumeCacheInfo,
  UpdateCheckResult,
} from "@/types/motiq";

interface ConfigViewProps {
  autoSave: boolean;
  onChangeAutoSave: (val: boolean) => void;
  namingTemplate: OutputNamingTemplate;
  onChangeNamingTemplate: (tpl: OutputNamingTemplate) => void;
  defaultOutputDir: string;
  onChangeDefaultOutputDir: (dir: string) => void;
  postRenderAction: PostRenderAction;
  onChangePostRenderAction: (action: PostRenderAction) => void;
  resumeEnabled: boolean;
  onChangeResumeEnabled: (enabled: boolean) => void;
  chunkFrames: number;
  onChangeChunkFrames: (frames: number) => void;
  containerFormat: string;
  appVersion: string;
  autoCheckUpdates: boolean;
  onChangeAutoCheckUpdates: (enabled: boolean) => void;
  updateInfo: UpdateCheckResult | null;
  updateChecking: boolean;
  updateError: string | null;
  onCheckUpdatesNow: () => void;
  onOpenExternalUrl: (url: string) => void;
  onExportConfig: () => string;
  onImportConfig: (jsonText: string) => { ok: boolean; error?: string };
  onResetAllSettings: () => void;
  logs: ActivityLogEntry[];
  onClearLogs: () => void;
  isTauri: boolean;
}

function formatCacheBytes(bytes: number): string {
  if (bytes <= 0) return "0 B";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function ConfigView({
  autoSave,
  onChangeAutoSave,
  namingTemplate,
  onChangeNamingTemplate,
  defaultOutputDir,
  onChangeDefaultOutputDir,
  postRenderAction,
  onChangePostRenderAction,
  resumeEnabled,
  onChangeResumeEnabled,
  chunkFrames,
  onChangeChunkFrames,
  containerFormat,
  appVersion,
  autoCheckUpdates,
  onChangeAutoCheckUpdates,
  updateInfo,
  updateChecking,
  updateError,
  onCheckUpdatesNow,
  onOpenExternalUrl,
  onExportConfig,
  onImportConfig,
  onResetAllSettings,
  logs,
  onClearLogs,
  isTauri,
}: ConfigViewProps) {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [cacheInfo, setCacheInfo] = useState<ResumeCacheInfo>({
    cacheDir: "",
    totalBytes: 0,
    jobCount: 0,
    maxAgeHours: 48,
  });
  const [proxyCacheInfo, setProxyCacheInfo] = useState<ProxyCacheInfo>({
    cacheDir: "",
    totalBytes: 0,
    fileCount: 0,
    maxAgeHours: 48,
  });
  const [cacheBusy, setCacheBusy] = useState(false);

  const refreshCacheInfo = async () => {
    setCacheBusy(true);
    try {
      const [resume, proxy] = await Promise.all([
        getResumeCacheInfo(),
        getProxyCacheInfo(),
      ]);
      setCacheInfo(resume);
      setProxyCacheInfo(proxy);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setCacheBusy(false);
    }
  };

  useEffect(() => {
    void refreshCacheInfo();
  }, []);

  const previewName = (() => {
    const ext = containerFormat || "mp4";
    if (namingTemplate === "mult_fps") return `clip_4x_120fps.${ext}`;
    if (namingTemplate === "codec_fps") return `clip_h264_120fps.${ext}`;
    return `clip_motiq_120fps.${ext}`;
  })();

  const handleExport = () => {
    setErrorMsg(null);
    const json = onExportConfig();
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "motiq-config.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    setStatusMsg("Exported current settings to motiq-config.json.");
  };

  const handleImportFile = async (file: File) => {
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const text = await file.text();
      const res = onImportConfig(text);
      if (res.ok) {
        setStatusMsg(`Imported settings from ${file.name}.`);
      } else {
        setErrorMsg(res.error ?? "Invalid configuration file.");
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const logColor = (level: ActivityLogEntry["level"]) => {
    if (level === "success") return "var(--status-ready)";
    if (level === "warn") return "var(--status-warning)";
    if (level === "error") return "var(--status-error)";
    return "var(--text-secondary)";
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto px-5 py-5">
      <div className="mx-auto flex w-full max-w-4xl flex-col gap-6">
        <div
          className="flex flex-wrap items-center justify-between gap-3 border-b pb-4"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <div>
            <h1 className="font-display text-[20px] font-semibold tracking-[-0.015em]">Config</h1>
            <p className="mt-0.5 text-[13px]" style={{ color: "var(--text-secondary)" }}>
              Output naming rules, default destination folder, portable JSON presets, and session
              activity log.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={fileRef}
              type="file"
              accept="application/json,.json"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleImportFile(file);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="btn-secondary flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium"
            >
              <UploadSimple size={14} aria-hidden="true" />
              <span>Import JSON</span>
            </button>
            <button
              type="button"
              onClick={handleExport}
              className="btn-secondary flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium"
            >
              <DownloadSimple size={14} aria-hidden="true" />
              <span>Export JSON</span>
            </button>
            <button
              type="button"
              onClick={() => {
                onResetAllSettings();
                setErrorMsg(null);
                setStatusMsg("All settings restored to recommended defaults for this PC.");
              }}
              className="btn-quiet flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium"
            >
              <ArrowCounterClockwise size={14} aria-hidden="true" />
              <span>Reset All</span>
            </button>
          </div>
        </div>

        {statusMsg && (
          <p
            role="status"
            className="rounded-[6px] border px-3 py-2 text-[12px]"
            style={{
              backgroundColor: "var(--status-ready-bg)",
              borderColor: "var(--status-ready)",
              color: "var(--status-ready)",
            }}
          >
            {statusMsg}
          </p>
        )}

        {errorMsg && (
          <p
            role="alert"
            className="rounded-[6px] border px-3 py-2 text-[12px]"
            style={{
              backgroundColor: "var(--status-error-bg)",
              borderColor: "var(--status-error)",
              color: "var(--status-error)",
            }}
          >
            {errorMsg}
          </p>
        )}

        {/* Output & Workflow Preferences */}
        <section
          aria-labelledby="cfg-output-heading"
          className="flex flex-col gap-4 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <h2 id="cfg-output-heading" className="font-display text-[15px] font-semibold">
            Output & Workflow Defaults
          </h2>

          <div className="flex items-center justify-between gap-4">
            <div>
              <label htmlFor="cfg-autosave" className="block text-[13px] font-medium">
                Auto-Save Settings
              </label>
              <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                Persist your FPS, codec, flow scale, and encoder preferences between launches.
              </p>
            </div>
            <Switch id="cfg-autosave" checked={autoSave} onCheckedChange={onChangeAutoSave} />
          </div>

          <div
            className="grid grid-cols-1 gap-4 border-t pt-4 sm:grid-cols-2"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div>
              <label
                htmlFor="cfg-naming"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                Output Naming Template
              </label>
              <select
                id="cfg-naming"
                value={namingTemplate}
                onChange={(e) => onChangeNamingTemplate(e.target.value as OutputNamingTemplate)}
                className="motiq-select h-9 w-full rounded-[6px] px-2.5 text-[12px]"
              >
                <option value="fps">{`{name}_motiq_{fps}fps`}</option>
                <option value="mult_fps">{`{name}_{mult}x_{fps}fps`}</option>
                <option value="codec_fps">{`{name}_{codec}_{fps}fps`}</option>
              </select>
              <p className="font-mono-tabular mt-1 text-[11px]" style={{ color: "var(--text-muted)" }}>
                Preview: {previewName}
              </p>
            </div>

            <div>
              <label
                htmlFor="cfg-post-action"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                After Render Completes
              </label>
              <select
                id="cfg-post-action"
                value={postRenderAction}
                onChange={(e) => onChangePostRenderAction(e.target.value as PostRenderAction)}
                className="motiq-select h-9 w-full rounded-[6px] px-2.5 text-[12px]"
              >
                <option value="none">Stay in Render Studio</option>
                <option value="open_folder">Reveal output in Explorer</option>
              </select>
            </div>
          </div>

          <div className="border-t pt-4" style={{ borderColor: "var(--border-subtle)" }}>
            <label
              htmlFor="cfg-outdir"
              className="mb-1 block text-[12px] font-medium"
              style={{ color: "var(--text-secondary)" }}
            >
              Default Output Folder
            </label>
            <div className="flex gap-1.5">
              <input
                id="cfg-outdir"
                type="text"
                value={defaultOutputDir}
                onChange={(e) => onChangeDefaultOutputDir(e.target.value)}
                placeholder="Blank = save next to source video"
                className="motiq-input font-mono-tabular h-9 min-w-0 flex-1 rounded-[6px] px-2.5 text-[12px]"
              />
              {isTauri && (
                <button
                  type="button"
                  aria-label="Choose default output folder"
                  onClick={async () => {
                    const picked = await pickDirectory();
                    if (picked) onChangeDefaultOutputDir(picked);
                  }}
                  className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px]"
                >
                  <FolderOpen size={15} aria-hidden="true" />
                </button>
              )}
              {defaultOutputDir && (
                <button
                  type="button"
                  onClick={() => onChangeDefaultOutputDir("")}
                  className="btn-quiet h-9 rounded-[6px] px-2.5 text-[12px]"
                >
                  Clear
                </button>
              )}
            </div>
            <p className="mt-1 text-[11px]" style={{ color: "var(--text-muted)" }}>
              Existing files are never overwritten; Motiq automatically appends _2, _3, etc.
            </p>
          </div>
        </section>

        {/* Chunk Resume & 2-Day Auto-Clean Cache */}
        <section
          aria-labelledby="cfg-resume-heading"
          className="flex flex-col gap-4 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 id="cfg-resume-heading" className="font-display text-[15px] font-semibold">
                Chunk Resume & Cache
              </h2>
              <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                Saves progress in chunks for long videos. Cache deletes on finish or automatically
                after 2 days (48 hours).
              </p>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={cacheBusy}
                onClick={() => void refreshCacheInfo()}
                aria-label="Refresh checkpoint cache usage"
                className="btn-quiet flex h-8 items-center gap-1 rounded-[6px] px-2.5 text-[12px] font-medium"
              >
                <ArrowClockwise size={13} aria-hidden="true" />
                <span>Refresh</span>
              </button>
              {isTauri && (
                <button
                  type="button"
                  onClick={() => void openCacheFolder().catch(() => {})}
                  className="btn-quiet flex h-8 items-center gap-1 rounded-[6px] px-2.5 text-[12px] font-medium"
                >
                  <FolderOpen size={13} aria-hidden="true" />
                  <span>Folder</span>
                </button>
              )}
            </div>
          </div>

          <div className="flex items-center justify-between gap-4">
            <div>
              <label htmlFor="cfg-resume-enabled" className="block text-[13px] font-medium">
                Enable Chunk Checkpoint / Resume
              </label>
              <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                Lets cancelled or interrupted long renders resume without restarting from frame 0.
              </p>
            </div>
            <Switch
              id="cfg-resume-enabled"
              checked={resumeEnabled}
              onCheckedChange={onChangeResumeEnabled}
            />
          </div>

          <div
            className="grid grid-cols-1 gap-4 border-t pt-4 sm:grid-cols-2"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div>
              <label
                htmlFor="cfg-chunk-frames"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                Frames per Chunk (Source)
              </label>
              <select
                id="cfg-chunk-frames"
                value={String(chunkFrames)}
                disabled={!resumeEnabled}
                onChange={(e) => onChangeChunkFrames(Number(e.target.value) || 300)}
                className="motiq-select font-mono-tabular h-9 w-full rounded-[6px] px-2.5 text-[12px]"
              >
                <option value="150">150 frames (~5s at 30fps)</option>
                <option value="300">300 frames (~10s at 30fps - Default)</option>
                <option value="600">600 frames (~20s at 30fps)</option>
                <option value="1000">1000 frames (~33s at 30fps)</option>
              </select>
            </div>

            <div className="flex flex-col justify-between gap-2">
              <div>
                <span
                  className="mb-1 block text-[12px] font-medium"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Unfinished Cache Usage
                </span>
                <p
                  className="font-mono-tabular text-[12px]"
                  style={{ color: "var(--text-primary)" }}
                >
                  {formatCacheBytes(cacheInfo.totalBytes)} across {cacheInfo.jobCount}{" "}
                  {cacheInfo.jobCount === 1 ? "job" : "jobs"} (max {cacheInfo.maxAgeHours}h / 2
                  days)
                </p>
              </div>
              <button
                type="button"
                disabled={cacheBusy || cacheInfo.jobCount === 0}
                onClick={async () => {
                  setCacheBusy(true);
                  setErrorMsg(null);
                  try {
                    const res = await clearResumeCache();
                    await refreshCacheInfo();
                    setStatusMsg(
                      `Cleared ${res.removedJobs} cached job(s) (${formatCacheBytes(res.freedBytes)} freed).`
                    );
                  } catch (err) {
                    setErrorMsg(err instanceof Error ? err.message : String(err));
                  } finally {
                    setCacheBusy(false);
                  }
                }}
                className="btn-secondary flex h-9 w-fit items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium disabled:opacity-45"
              >
                <Trash size={13} aria-hidden="true" />
                <span>Clear Render Cache</span>
              </button>
            </div>
          </div>

          <div
            className="flex flex-wrap items-center justify-between gap-3 border-t pt-4"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div>
              <span
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                Clip Cutter Preview Cache
              </span>
              <p
                className="font-mono-tabular text-[12px]"
                style={{ color: "var(--text-primary)" }}
              >
                {formatCacheBytes(proxyCacheInfo.totalBytes)} across {proxyCacheInfo.fileCount}{" "}
                {proxyCacheInfo.fileCount === 1 ? "file" : "files"} (auto-deletes after{" "}
                {proxyCacheInfo.maxAgeHours}h / 2 days unused · 8 GB cap)
              </p>
            </div>
            <button
              type="button"
              disabled={cacheBusy || proxyCacheInfo.totalBytes === 0}
              onClick={async () => {
                setCacheBusy(true);
                setErrorMsg(null);
                try {
                  const freed = await clearProxyCache();
                  await refreshCacheInfo();
                  setStatusMsg(
                    `Cleared Clip Cutter preview cache (${formatCacheBytes(freed)} freed).`
                  );
                } catch (err) {
                  setErrorMsg(err instanceof Error ? err.message : String(err));
                } finally {
                  setCacheBusy(false);
                }
              }}
              className="btn-secondary flex h-9 w-fit items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium disabled:opacity-45"
            >
              <Trash size={13} aria-hidden="true" />
              <span>Clear Cutter Cache</span>
            </button>
          </div>
        </section>

        {/* Software Updates */}
        <section
          aria-labelledby="cfg-updates-heading"
          className="flex flex-col gap-4 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 id="cfg-updates-heading" className="font-display text-[15px] font-semibold">
                Software Updates
              </h2>
              <p className="mt-0.5 text-[12px]" style={{ color: "var(--text-muted)" }}>
                Installed version{" "}
                <span
                  className="font-mono-tabular font-medium"
                  style={{ color: "var(--text-primary)" }}
                >
                  Motiq v{appVersion}
                </span>
                . Checks official GitHub Releases without downloading files in the background.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={updateChecking}
                onClick={onCheckUpdatesNow}
                className="btn-secondary flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium disabled:opacity-50"
              >
                <ArrowClockwise
                  size={14}
                  aria-hidden="true"
                  className={updateChecking ? "animate-spin" : ""}
                />
                <span>{updateChecking ? "Checking..." : "Check for Updates"}</span>
              </button>
              <button
                type="button"
                onClick={() =>
                  onOpenExternalUrl(
                    updateInfo?.releaseUrl || "https://github.com/EmFaisal-code/Motiq/releases"
                  )
                }
                className="btn-quiet flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium"
              >
                <ArrowSquareOut size={14} aria-hidden="true" />
                <span>Releases Page</span>
              </button>
            </div>
          </div>

          {updateError && (
            <p
              role="alert"
              className="rounded-[6px] border px-3 py-2 text-[12px]"
              style={{
                backgroundColor: "var(--status-error-bg)",
                borderColor: "var(--status-error)",
                color: "var(--status-error)",
              }}
            >
              {updateError}
            </p>
          )}

          {!updateError && updateInfo && (
            <div
              className="flex flex-wrap items-center justify-between gap-3 rounded-[6px] border px-3.5 py-2.5 text-[12px]"
              style={{
                backgroundColor: "var(--bg-canvas)",
                borderColor: updateInfo.updateAvailable
                  ? "var(--accent-highlight)"
                  : "var(--border-subtle)",
              }}
            >
              <div className="min-w-0">
                {updateInfo.updateAvailable ? (
                  <>
                    <p className="font-medium" style={{ color: "var(--text-primary)" }}>
                      Update available: Motiq v{updateInfo.latestVersion}
                    </p>
                    <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                      Current version v{updateInfo.currentVersion}. Download the installer or
                      portable package from GitHub Releases.
                    </p>
                  </>
                ) : updateInfo.noReleasesYet ? (
                  <p style={{ color: "var(--text-secondary)" }}>
                    Running Motiq v{updateInfo.currentVersion}. No newer GitHub Release is published
                    yet.
                  </p>
                ) : (
                  <p style={{ color: "var(--status-ready)" }}>
                    Motiq v{updateInfo.currentVersion} is up to date (latest release v
                    {updateInfo.latestVersion}).
                  </p>
                )}
              </div>

              {updateInfo.updateAvailable && (
                <button
                  type="button"
                  onClick={() =>
                    onOpenExternalUrl(
                      updateInfo.installerUrl ??
                        updateInfo.portableUrl ??
                        updateInfo.releaseUrl
                    )
                  }
                  className="btn-primary flex h-8 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-semibold"
                >
                  <DownloadSimple size={14} aria-hidden="true" />
                  <span>
                    {updateInfo.installerUrl
                      ? `Download v${updateInfo.latestVersion}`
                      : "Open Release"}
                  </span>
                </button>
              )}
            </div>
          )}

          <div
            className="flex items-center justify-between gap-4 border-t pt-3"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div>
              <span className="block text-[13px] font-medium">
                Check for updates automatically on launch
              </span>
              <span className="block text-[11px]" style={{ color: "var(--text-muted)" }}>
                Quietly checks GitHub Releases on startup and shows a dismissible banner only when a
                newer version is available.
              </span>
            </div>
            <Switch
              id="cfg-auto-check-updates"
              checked={autoCheckUpdates}
              onCheckedChange={onChangeAutoCheckUpdates}
              aria-label="Check for updates automatically on launch"
            />
          </div>
        </section>

        {/* Session Activity Log */}
        <section
          aria-labelledby="cfg-log-heading"
          className="flex flex-col gap-3 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 id="cfg-log-heading" className="font-display text-[15px] font-semibold">
                Session Activity Log
              </h2>
              <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                Real events recorded during this session (renders, model actions, config changes).
              </p>
            </div>
            {logs.length > 0 && (
              <button
                type="button"
                onClick={onClearLogs}
                className="btn-quiet flex h-8 items-center gap-1.5 rounded-[6px] px-2.5 text-[12px]"
              >
                <Trash size={13} aria-hidden="true" />
                <span>Clear</span>
              </button>
            )}
          </div>

          {logs.length === 0 ? (
            <p
              className="rounded-[6px] border border-dashed px-3 py-5 text-center text-[12px]"
              style={{
                backgroundColor: "var(--bg-canvas)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-muted)",
              }}
            >
              No activity recorded in this session yet.
            </p>
          ) : (
            <div
              className="max-h-64 divide-y overflow-y-auto rounded-[6px] border"
              style={{
                backgroundColor: "var(--bg-canvas)",
                borderColor: "var(--border-subtle)",
              }}
            >
              {logs.map((entry) => (
                <div
                  key={entry.id}
                  className="flex items-start gap-3 px-3 py-2 text-[12px]"
                >
                  <span
                    className="font-mono-tabular shrink-0 text-[11px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {entry.time}
                  </span>
                  <span style={{ color: logColor(entry.level) }}>{entry.message}</span>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
