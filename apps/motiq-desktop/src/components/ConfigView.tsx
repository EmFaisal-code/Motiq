import { useEffect, useRef, useState } from "react";
import {
  ArrowClockwise,
  ArrowCounterClockwise,
  ArrowSquareOut,
  DownloadSimple,
  FolderOpen,
  Globe,
  Heart,
  TiktokLogo,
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
import {
  CREATOR_DONATE_URL,
  CREATOR_NAME,
  CREATOR_TIKTOK_URL,
  MOTIQ_GITHUB_URL,
  MOTIQ_RELEASES_URL,
  useI18n,
} from "@/lib/i18n";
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
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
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
  const { lang, setLang, tx } = useI18n();
  const fileRef = useRef<HTMLInputElement | null>(null);
  const mountedRef = useRef(true);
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
      if (!mountedRef.current) return;
      if (resume) setCacheInfo(resume);
      if (proxy) setProxyCacheInfo(proxy);
    } catch (err) {
      if (mountedRef.current) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (mountedRef.current) {
        setCacheBusy(false);
      }
    }
  };

  useEffect(() => {
    mountedRef.current = true;
    void refreshCacheInfo();
    return () => {
      mountedRef.current = false;
    };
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
    setStatusMsg(
      tx(
        "Exported current settings to motiq-config.json.",
        "Pengaturan saat ini berhasil diekspor ke motiq-config.json."
      )
    );
  };

  const handleImportFile = async (file: File) => {
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const text = await file.text();
      const res = onImportConfig(text);
      if (res.ok) {
        setStatusMsg(
          tx(`Imported settings from ${file.name}.`, `Pengaturan berhasil diimpor dari ${file.name}.`)
        );
      } else {
        setErrorMsg(res.error ?? tx("Invalid configuration file.", "File konfigurasi tidak valid."));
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
            <h1 className="font-display text-[20px] font-semibold tracking-[-0.015em]">
              {tx("Config", "Pengaturan")}
            </h1>
            <p className="mt-0.5 text-[13px]" style={{ color: "var(--text-secondary)" }}>
              {tx(
                "Language, output naming rules, cache management, software updates, and creator info.",
                "Bahasa antarmuka, aturan penamaan output, manajemen cache, cek update, dan info pembuat."
              )}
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
              <span>{tx("Import JSON", "Impor JSON")}</span>
            </button>
            <button
              type="button"
              onClick={handleExport}
              className="btn-secondary flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium"
            >
              <DownloadSimple size={14} aria-hidden="true" />
              <span>{tx("Export JSON", "Ekspor JSON")}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                onResetAllSettings();
                setErrorMsg(null);
                setStatusMsg(
                  tx(
                    "All settings restored to recommended defaults for this PC.",
                    "Semua pengaturan dikembalikan ke default rekomendasi untuk PC ini."
                  )
                );
              }}
              className="btn-quiet flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium"
            >
              <ArrowCounterClockwise size={14} aria-hidden="true" />
              <span>{tx("Reset All", "Reset Semua")}</span>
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

        {/* Language Preference */}
        <section
          aria-labelledby="cfg-lang-heading"
          className="flex flex-wrap items-center justify-between gap-4 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex items-start gap-2.5">
            <Globe
              size={18}
              aria-hidden="true"
              className="mt-0.5 shrink-0"
              style={{ color: "var(--text-secondary)" }}
            />
            <div>
              <h2 id="cfg-lang-heading" className="font-display text-[15px] font-semibold">
                {tx("Interface Language", "Bahasa Aplikasi")}
              </h2>
              <p className="mt-0.5 text-[12px]" style={{ color: "var(--text-muted)" }}>
                {tx(
                  "Switch between English and Bahasa Indonesia immediately without restarting.",
                  "Ganti antara English dan Bahasa Indonesia secara langsung tanpa restart."
                )}
              </p>
            </div>
          </div>

          <div
            role="group"
            aria-label={tx("Select language", "Pilih bahasa")}
            className="grid grid-cols-2 gap-1 rounded-[7px] border p-1"
            style={{ backgroundColor: "var(--bg-canvas)", borderColor: "var(--border-subtle)" }}
          >
            <button
              type="button"
              onClick={() => setLang("en")}
              aria-pressed={lang === "en"}
              className="h-8 rounded-[5px] px-3 text-[12px] font-medium transition-colors duration-150"
              style={{
                backgroundColor: lang === "en" ? "var(--bg-active)" : "transparent",
                color: lang === "en" ? "var(--text-primary)" : "var(--text-secondary)",
              }}
            >
              English
            </button>
            <button
              type="button"
              onClick={() => setLang("id")}
              aria-pressed={lang === "id"}
              className="h-8 rounded-[5px] px-3 text-[12px] font-medium transition-colors duration-150"
              style={{
                backgroundColor: lang === "id" ? "var(--bg-active)" : "transparent",
                color: lang === "id" ? "var(--text-primary)" : "var(--text-secondary)",
              }}
            >
              Bahasa Indonesia
            </button>
          </div>
        </section>

        {/* Output & Workflow Preferences */}
        <section
          aria-labelledby="cfg-output-heading"
          className="flex flex-col gap-4 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <h2 id="cfg-output-heading" className="font-display text-[15px] font-semibold">
            {tx("Output & Workflow Defaults", "Default Output & Alur Kerja")}
          </h2>

          <div className="flex items-center justify-between gap-4">
            <div>
              <label htmlFor="cfg-autosave" className="block text-[13px] font-medium">
                {tx("Auto-Save Settings", "Simpan Pengaturan Otomatis")}
              </label>
              <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                {tx(
                  "Persist your FPS, codec, flow scale, and encoder preferences between launches.",
                  "Simpan preferensi FPS, codec, flow scale, dan encoder setiap kali aplikasi ditutup."
                )}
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
                {tx("Output Naming Template", "Format Penamaan File Output")}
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
                {tx("Preview", "Contoh")}: {previewName}
              </p>
            </div>

            <div>
              <label
                htmlFor="cfg-post-action"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("After Render Completes", "Setelah Render Selesai")}
              </label>
              <select
                id="cfg-post-action"
                value={postRenderAction}
                onChange={(e) => onChangePostRenderAction(e.target.value as PostRenderAction)}
                className="motiq-select h-9 w-full rounded-[6px] px-2.5 text-[12px]"
              >
                <option value="none">
                  {tx("Stay in Render Studio", "Tetap di Render Studio")}
                </option>
                <option value="open_folder">
                  {tx("Reveal output in Explorer", "Buka lokasi output di Explorer")}
                </option>
              </select>
            </div>
          </div>

          <div className="border-t pt-4" style={{ borderColor: "var(--border-subtle)" }}>
            <label
              htmlFor="cfg-outdir"
              className="mb-1 block text-[12px] font-medium"
              style={{ color: "var(--text-secondary)" }}
            >
              {tx("Default Output Folder", "Folder Output Default")}
            </label>
            <div className="flex gap-1.5">
              <input
                id="cfg-outdir"
                type="text"
                value={defaultOutputDir}
                onChange={(e) => onChangeDefaultOutputDir(e.target.value)}
                placeholder={tx(
                  "Blank = save next to source video",
                  "Kosong = simpan di folder yang sama dengan video sumber"
                )}
                className="motiq-input font-mono-tabular h-9 min-w-0 flex-1 rounded-[6px] px-2.5 text-[12px]"
              />
              {isTauri && (
                <button
                  type="button"
                  aria-label={tx("Choose default output folder", "Pilih folder output default")}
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
                  {tx("Clear", "Hapus")}
                </button>
              )}
            </div>
            <p className="mt-1 text-[11px]" style={{ color: "var(--text-muted)" }}>
              {tx(
                "Existing files are never overwritten; Motiq automatically appends _2, _3, etc.",
                "File yang sudah ada tidak pernah ditimpa; Motiq otomatis menambahkan _2, _3, dst."
              )}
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
                {tx("Chunk Resume & Cache", "Resume Chunk & Cache")}
              </h2>
              <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                {tx(
                  "Saves progress in chunks for long videos. Cache deletes on finish or automatically after 2 days (48 hours).",
                  "Menyimpan progres per bagian untuk video panjang. Cache otomatis terhapus saat selesai atau setelah 2 hari (48 jam)."
                )}
              </p>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={cacheBusy}
                onClick={() => void refreshCacheInfo()}
                aria-label={tx("Refresh cache usage", "Muat ulang ukuran cache")}
                className="btn-quiet flex h-8 items-center gap-1 rounded-[6px] px-2.5 text-[12px] font-medium"
              >
                <ArrowClockwise
                  size={13}
                  aria-hidden="true"
                  className={cacheBusy ? "animate-spin" : ""}
                />
                <span>{tx("Refresh", "Muat Ulang")}</span>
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
                {tx("Enable Chunk Checkpoint / Resume", "Aktifkan Checkpoint / Resume Render")}
              </label>
              <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                {tx(
                  "Lets cancelled or interrupted long renders resume without restarting from frame 0.",
                  "Render panjang yang dibatalkan dapat dilanjutkan lagi tanpa mengulang dari frame 0."
                )}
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
                {tx("Frames per Chunk (Source)", "Jumlah Frame per Chunk (Sumber)")}
              </label>
              <select
                id="cfg-chunk-frames"
                value={String(chunkFrames)}
                disabled={!resumeEnabled}
                onChange={(e) => onChangeChunkFrames(Number(e.target.value) || 300)}
                className="motiq-select font-mono-tabular h-9 w-full rounded-[6px] px-2.5 text-[12px]"
              >
                <option value="150">150 frames (~5s @ 30fps)</option>
                <option value="300">
                  300 frames (~10s @ 30fps - {tx("Default", "Bawaan")})
                </option>
                <option value="600">600 frames (~20s @ 30fps)</option>
                <option value="1000">1000 frames (~33s @ 30fps)</option>
              </select>
            </div>

            <div className="flex flex-col justify-between gap-2">
              <div>
                <span
                  className="mb-1 block text-[12px] font-medium"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("Unfinished Cache Usage", "Penggunaan Cache Render")}
                </span>
                <p
                  className="font-mono-tabular text-[12px]"
                  style={{ color: "var(--text-primary)" }}
                >
                  {cacheBusy
                    ? tx("Calculating...", "Menghitung...")
                    : `${formatCacheBytes(cacheInfo.totalBytes)} (${cacheInfo.jobCount} ${
                        cacheInfo.jobCount === 1
                          ? tx("job", "tugas")
                          : tx("jobs", "tugas")
                      } · ${tx("max", "maks")} ${cacheInfo.maxAgeHours}h / 2 ${tx("days", "hari")})`}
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
                      tx(
                        `Cleared ${res.removedJobs} cached job(s) (${formatCacheBytes(res.freedBytes)} freed).`,
                        `Berhasil membersihkan ${res.removedJobs} cache render (${formatCacheBytes(res.freedBytes)} dibebaskan).`
                      )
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
                <span>{tx("Clear Render Cache", "Hapus Cache Render")}</span>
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
                {tx("Preview & Session Cache", "Cache Preview & Sesi")}
              </span>
              <p
                className="font-mono-tabular text-[12px]"
                style={{ color: "var(--text-primary)" }}
              >
                {cacheBusy
                  ? tx("Calculating...", "Menghitung...")
                  : `${formatCacheBytes(proxyCacheInfo.totalBytes)} (${proxyCacheInfo.fileCount} ${
                      proxyCacheInfo.fileCount === 1 ? "file" : tx("files", "file")
                    } · ${tx("auto-deletes after", "hapus otomatis setelah")} ${
                      proxyCacheInfo.maxAgeHours
                    }h / 2 ${tx("days", "hari")} · 8 GB cap)`}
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
                    tx(
                      `Cleared preview cache (${formatCacheBytes(freed)} freed).`,
                      `Cache preview berhasil dibersihkan (${formatCacheBytes(freed)} dibebaskan).`
                    )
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
              <span>{tx("Clear Preview Cache", "Hapus Cache Preview")}</span>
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
                {tx("Software Updates", "Pembaruan Aplikasi")}
              </h2>
              <p className="mt-0.5 text-[12px]" style={{ color: "var(--text-muted)" }}>
                {tx("Installed version", "Versi terpasang")}{" "}
                <span
                  className="font-mono-tabular font-medium"
                  style={{ color: "var(--text-primary)" }}
                >
                  Motiq v{appVersion}
                </span>
                .{" "}
                {tx(
                  "Checks official GitHub Releases without downloading files in the background.",
                  "Memeriksa GitHub Releases resmi tanpa mengunduh file di latar belakang."
                )}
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
                <span>
                  {updateChecking
                    ? tx("Checking...", "Memeriksa...")
                    : tx("Check for Updates", "Cek Update")}
                </span>
              </button>
              <button
                type="button"
                onClick={() => onOpenExternalUrl(updateInfo?.releaseUrl || MOTIQ_RELEASES_URL)}
                className="btn-quiet flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium"
              >
                <ArrowSquareOut size={14} aria-hidden="true" />
                <span>{tx("Releases Page", "Halaman Rilis")}</span>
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
                      {tx(
                        `Update available: Motiq v${updateInfo.latestVersion}`,
                        `Update tersedia: Motiq v${updateInfo.latestVersion}`
                      )}
                    </p>
                    <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                      {tx(
                        `Current version v${updateInfo.currentVersion}. Download the installer or portable package from GitHub Releases.`,
                        `Versi saat ini v${updateInfo.currentVersion}. Unduh installer atau paket portable dari GitHub Releases.`
                      )}
                    </p>
                  </>
                ) : updateInfo.noReleasesYet ? (
                  <p style={{ color: "var(--text-secondary)" }}>
                    {tx(
                      `Running Motiq v${updateInfo.currentVersion}. No newer GitHub Release is published yet.`,
                      `Menjalankan Motiq v${updateInfo.currentVersion}. Belum ada rilis GitHub yang lebih baru.`
                    )}
                  </p>
                ) : (
                  <p style={{ color: "var(--status-ready)" }}>
                    {tx(
                      `Motiq v${updateInfo.currentVersion} is up to date (latest release v${updateInfo.latestVersion}).`,
                      `Motiq v${updateInfo.currentVersion} sudah versi terbaru (rilis terakhir v${updateInfo.latestVersion}).`
                    )}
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
                      ? `${tx("Download", "Unduh")} v${updateInfo.latestVersion}`
                      : tx("Open Release", "Buka Rilis")}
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
              <label htmlFor="cfg-auto-check-updates" className="block text-[13px] font-medium">
                {tx(
                  "Check for updates automatically on launch",
                  "Cek update otomatis saat aplikasi dibuka"
                )}
              </label>
              <span className="block text-[11px]" style={{ color: "var(--text-muted)" }}>
                {tx(
                  "Quietly checks GitHub Releases on startup and shows a dismissible banner only when a newer version is available.",
                  "Memeriksa GitHub Releases secara senyap saat startup dan menampilkan banner hanya jika ada versi baru."
                )}
              </span>
            </div>
            <Switch
              id="cfg-auto-check-updates"
              checked={autoCheckUpdates}
              onCheckedChange={onChangeAutoCheckUpdates}
              ariaLabel={tx(
                "Check for updates automatically on launch",
                "Cek update otomatis saat aplikasi dibuka"
              )}
            />
          </div>
        </section>

        {/* About & Creator */}
        <section
          aria-labelledby="cfg-creator-heading"
          className="flex flex-col gap-4 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <img
                src="/motiq-icon.png"
                alt=""
                width={34}
                height={34}
                className="h-[34px] w-[34px] shrink-0 rounded-[7px] object-contain"
                aria-hidden="true"
              />
              <div>
                <h2 id="cfg-creator-heading" className="font-display text-[15px] font-semibold">
                  Motiq v{appVersion}
                </h2>
                <p className="mt-0.5 text-[12px]" style={{ color: "var(--text-secondary)" }}>
                  {tx("Created by", "Dibuat oleh")}{" "}
                  <strong className="font-semibold" style={{ color: "var(--text-primary)" }}>
                    {CREATOR_NAME}
                  </strong>{" "}
                  ·{" "}
                  {tx(
                    "Rust + Vulkan AI Video Frame Interpolation, Clip Cutter, Scene Split & Detect Frame.",
                    "Aplikasi Rust + Vulkan untuk AI Frame Interpolation, Clip Cutter, Scene Split & Detect Frame."
                  )}
                </p>
              </div>
            </div>
          </div>

          <div
            className="flex flex-wrap items-center gap-2 border-t pt-3.5"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <button
              type="button"
              onClick={() => onOpenExternalUrl(CREATOR_TIKTOK_URL)}
              className="btn-secondary flex h-9 items-center gap-2 rounded-[6px] px-3.5 text-[12px] font-medium"
            >
              <TiktokLogo size={15} aria-hidden="true" />
              <span>TikTok (@em.n.ef)</span>
              <ArrowSquareOut size={13} aria-hidden="true" style={{ color: "var(--text-muted)" }} />
            </button>

            <button
              type="button"
              onClick={() => onOpenExternalUrl(CREATOR_DONATE_URL)}
              className="btn-primary flex h-9 items-center gap-2 rounded-[6px] px-3.5 text-[12px] font-semibold"
            >
              <Heart size={15} weight="fill" aria-hidden="true" />
              <span>{tx("Donate / Support (SociaBuzz)", "Donasi / Dukung (SociaBuzz)")}</span>
              <ArrowSquareOut size={13} aria-hidden="true" />
            </button>

            <button
              type="button"
              onClick={() => onOpenExternalUrl(MOTIQ_GITHUB_URL)}
              className="btn-quiet flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium"
            >
              <ArrowSquareOut size={14} aria-hidden="true" />
              <span>GitHub</span>
            </button>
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
                {tx("Session Activity Log", "Log Aktivitas Sesi")}
              </h2>
              <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                {tx(
                  "Real events recorded during this session (renders, model actions, config changes).",
                  "Catatan aktivitas selama sesi ini (render, aksi model, perubahan pengaturan)."
                )}
              </p>
            </div>
            {logs.length > 0 && (
              <button
                type="button"
                onClick={onClearLogs}
                className="btn-quiet flex h-8 items-center gap-1.5 rounded-[6px] px-2.5 text-[12px]"
              >
                <Trash size={13} aria-hidden="true" />
                <span>{tx("Clear", "Bersihkan")}</span>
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
              {tx(
                "No activity recorded in this session yet.",
                "Belum ada aktivitas yang tercatat pada sesi ini."
              )}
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
