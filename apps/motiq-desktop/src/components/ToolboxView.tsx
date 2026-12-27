import { useState } from "react";
import {
  ArrowRight,
  ArrowsLeftRight,
  FolderOpen,
  Gif,
  Images,
  Info,
  Scissors,
} from "@phosphor-icons/react";
import {
  convertVideoToGif,
  extractImageSequence,
  inspectMedia,
  pickDirectory,
  pickGifOutputFile,
  pickOutputFile,
  pickVideoFile,
  remuxMediaContainer,
  trimVideoClip,
} from "@/lib/backend";
import { useI18n } from "@/lib/i18n";
import type { InspectResponse } from "@/types/motiq";

interface ToolboxViewProps {
  onLoadClipInStudio: (path: string) => void;
  onLog?: (level: "info" | "success" | "warn" | "error", message: string) => void;
  isTauri: boolean;
}

export function ToolboxView({ onLoadClipInStudio, onLog, isTauri }: ToolboxViewProps) {
  const { tx } = useI18n();
  // 1. Media Inspector
  const [inspectPath, setInspectPath] = useState("");
  const [inspectBusy, setInspectBusy] = useState(false);
  const [inspectResult, setInspectResult] = useState<InspectResponse | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);

  // 2. Lossless Clip Trim
  const [trimInput, setTrimInput] = useState("");
  const [trimOutput, setTrimOutput] = useState("");
  const [trimStart, setTrimStart] = useState("0");
  const [trimEnd, setTrimEnd] = useState("5");
  const [trimBusy, setTrimBusy] = useState(false);
  const [trimStatus, setTrimStatus] = useState<string | null>(null);
  const [trimError, setTrimError] = useState<string | null>(null);

  // 3. Container Remuxer
  const [remuxInput, setRemuxInput] = useState("");
  const [remuxOutput, setRemuxOutput] = useState("");
  const [remuxAudio, setRemuxAudio] = useState<"copy" | "encode_aac" | "mute">("copy");
  const [remuxBusy, setRemuxBusy] = useState(false);
  const [remuxStatus, setRemuxStatus] = useState<string | null>(null);
  const [remuxError, setRemuxError] = useState<string | null>(null);

  // 4. Image Sequence Extractor
  const [seqInput, setSeqInput] = useState("");
  const [seqOutDir, setSeqOutDir] = useState("");
  const [seqFormat, setSeqFormat] = useState<"png" | "jpg">("png");
  const [seqBusy, setSeqBusy] = useState(false);
  const [seqStatus, setSeqStatus] = useState<string | null>(null);
  const [seqError, setSeqError] = useState<string | null>(null);

  // 5. Video to GIF
  const [gifInput, setGifInput] = useState("");
  const [gifOutput, setGifOutput] = useState("");
  const [gifFps, setGifFps] = useState(24);
  const [gifWidth, setGifWidth] = useState(640);
  const [gifBusy, setGifBusy] = useState(false);
  const [gifStatus, setGifStatus] = useState<string | null>(null);
  const [gifError, setGifError] = useState<string | null>(null);

  const handleInspect = async () => {
    setInspectError(null);
    setInspectResult(null);
    if (!inspectPath.trim()) {
      setInspectError("Choose a video file to inspect.");
      return;
    }
    setInspectBusy(true);
    try {
      const res = await inspectMedia(inspectPath.trim(), 60, true);
      setInspectResult(res);
      onLog?.("info", `Inspected media: ${res.media.width}x${res.media.height} ${res.media.codec_name}`);
    } catch (err) {
      setInspectError(err instanceof Error ? err.message : String(err));
    } finally {
      setInspectBusy(false);
    }
  };

  const handleTrim = async () => {
    setTrimError(null);
    setTrimStatus(null);
    const s = Number(trimStart);
    const e = Number(trimEnd);
    if (!trimInput.trim() || !trimOutput.trim()) {
      setTrimError("Enter both a source video path and an output file path.");
      return;
    }
    if (!Number.isFinite(s) || !Number.isFinite(e) || e <= s) {
      setTrimError("End time must be greater than start time.");
      return;
    }
    setTrimBusy(true);
    try {
      const out = await trimVideoClip(trimInput.trim(), trimOutput.trim(), s, e);
      setTrimStatus(`Trimmed clip saved to: ${out}`);
      onLog?.("success", `Trimmed clip (${s}s-${e}s): ${out}`);
    } catch (err) {
      setTrimError(err instanceof Error ? err.message : String(err));
    } finally {
      setTrimBusy(false);
    }
  };

  const handleRemux = async () => {
    setRemuxError(null);
    setRemuxStatus(null);
    if (!remuxInput.trim() || !remuxOutput.trim()) {
      setRemuxError("Enter both a source video path and a destination file path.");
      return;
    }
    setRemuxBusy(true);
    try {
      const out = await remuxMediaContainer(remuxInput.trim(), remuxOutput.trim(), remuxAudio);
      setRemuxStatus(`Remuxed file saved to: ${out}`);
      onLog?.("success", `Remuxed container: ${out}`);
    } catch (err) {
      setRemuxError(err instanceof Error ? err.message : String(err));
    } finally {
      setRemuxBusy(false);
    }
  };

  const handleExtractSeq = async () => {
    setSeqError(null);
    setSeqStatus(null);
    if (!seqInput.trim() || !seqOutDir.trim()) {
      setSeqError("Enter both a source video path and an output directory.");
      return;
    }
    setSeqBusy(true);
    try {
      const dir = await extractImageSequence(seqInput.trim(), seqOutDir.trim(), seqFormat);
      setSeqStatus(`Frames extracted to: ${dir}`);
      onLog?.("success", `Extracted ${seqFormat.toUpperCase()} sequence to ${dir}`);
    } catch (err) {
      setSeqError(err instanceof Error ? err.message : String(err));
    } finally {
      setSeqBusy(false);
    }
  };

  const handleConvertGif = async () => {
    setGifError(null);
    setGifStatus(null);
    if (!gifInput.trim() || !gifOutput.trim()) {
      setGifError("Enter both a source video path and a .gif output file path.");
      return;
    }
    setGifBusy(true);
    try {
      const out = await convertVideoToGif(gifInput.trim(), gifOutput.trim(), gifFps, gifWidth);
      setGifStatus(`GIF created at: ${out}`);
      onLog?.("success", `Created GIF: ${out}`);
    } catch (err) {
      setGifError(err instanceof Error ? err.message : String(err));
    } finally {
      setGifBusy(false);
    }
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto px-5 py-5">
      <div className="mx-auto flex w-full max-w-4xl flex-col gap-5">
        <div className="border-b pb-4" style={{ borderColor: "var(--border-subtle)" }}>
          <h1 className="font-display text-[20px] font-semibold tracking-[-0.015em]">Toolbox</h1>
          <p className="mt-0.5 text-[13px]" style={{ color: "var(--text-secondary)" }}>
            {tx(
              "Lossless FFmpeg utilities for inspecting streams, trimming clips, remuxing containers, extracting frames, and converting GIFs.",
              "Utilitas FFmpeg lossless untuk memeriksa stream, memotong klip, remux container, ekstrak frame, dan konversi GIF."
            )}
          </p>
        </div>

        {!isTauri && (
          <div
            role="status"
            className="rounded-[6px] border px-3.5 py-2.5 text-[13px]"
            style={{
              backgroundColor: "var(--status-warning-bg)",
              borderColor: "var(--status-warning)",
              color: "var(--status-warning)",
            }}
          >
            Local FFmpeg utilities run when Motiq is launched as a desktop application.
          </div>
        )}

        {/* 1. Media Inspector */}
        <section
          aria-labelledby="tool-inspect"
          className="flex flex-col gap-3 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex items-start gap-2.5">
            <Info
              size={20}
              aria-hidden="true"
              className="mt-0.5 shrink-0"
              style={{ color: "var(--accent-highlight)" }}
            />
            <div>
              <h2 id="tool-inspect" className="font-display text-[15px] font-semibold">
                {tx("Media Inspector", "Inspektor Media")}
              </h2>
              <p className="mt-0.5 text-[12px]" style={{ color: "var(--text-secondary)" }}>
                {tx(
                  "Check exact codec, bit depth, FPS ratio, VFR status, color tags, and embedded tracks before rendering.",
                  "Periksa codec, bit depth, rasio FPS, status VFR, tag warna, dan track sebelum render."
                )}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5">
            <input
              id="inspect-input"
              type="text"
              value={inspectPath}
              onChange={(e) => setInspectPath(e.target.value)}
              placeholder={tx("Path to video file (.mp4 / .mkv / .mov)", "Lokasi file video (.mp4 / .mkv / .mov)")}
              className="motiq-input font-mono-tabular h-9 min-w-[200px] flex-1 rounded-[6px] px-2.5 text-[12px]"
            />
            {isTauri && (
              <button
                type="button"
                aria-label="Browse video to inspect"
                onClick={async () => {
                  const picked = await pickVideoFile();
                  if (picked) setInspectPath(picked);
                }}
                className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px]"
              >
                <FolderOpen size={15} aria-hidden="true" />
              </button>
            )}
            <button
              type="button"
              onClick={handleInspect}
              disabled={inspectBusy}
              className="btn-secondary h-9 rounded-[6px] px-3.5 text-[12px] font-medium"
            >
              {inspectBusy ? tx("Checking...", "Memeriksa...") : tx("Inspect", "Periksa")}
            </button>
          </div>

          {inspectError && (
            <p role="alert" className="text-[12px]" style={{ color: "var(--status-error)" }}>
              {inspectError}
            </p>
          )}

          {inspectResult && (
            <div
              className="flex flex-col gap-2 rounded-[6px] border p-3 text-[12px]"
              style={{
                backgroundColor: "var(--bg-canvas)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <div className="font-mono-tabular grid grid-cols-1 gap-x-6 gap-y-1 sm:grid-cols-2">
                <div>
                  <span style={{ color: "var(--text-muted)" }}>Resolution: </span>
                  <span>
                    {inspectResult.media.width}x{inspectResult.media.height}
                  </span>
                </div>
                <div>
                  <span style={{ color: "var(--text-muted)" }}>Codec: </span>
                  <span>
                    {inspectResult.media.codec_name} ({inspectResult.media.color.bit_depth}-bit{" "}
                    {inspectResult.media.color.pixel_format})
                  </span>
                </div>
                <div>
                  <span style={{ color: "var(--text-muted)" }}>Frame Rate: </span>
                  <span>
                    {inspectResult.sourceFpsLabel} {inspectResult.media.is_vfr ? "(VFR)" : "(CFR)"}
                  </span>
                </div>
                <div>
                  <span style={{ color: "var(--text-muted)" }}>Color: </span>
                  <span>
                    {inspectResult.media.color.color_space ?? "unknown"} /{" "}
                    {inspectResult.media.color.color_transfer ?? "unknown"} /{" "}
                    {inspectResult.media.color.color_range}
                  </span>
                </div>
                <div>
                  <span style={{ color: "var(--text-muted)" }}>Duration: </span>
                  <span>
                    {inspectResult.media.duration_sec
                      ? `${inspectResult.media.duration_sec.toFixed(2)}s`
                      : "Unknown"}
                  </span>
                </div>
                <div>
                  <span style={{ color: "var(--text-muted)" }}>Tracks: </span>
                  <span>
                    {inspectResult.media.audio_streams} audio /{" "}
                    {inspectResult.media.subtitle_streams} sub /{" "}
                    {inspectResult.media.attachment_streams} font
                  </span>
                </div>
              </div>
              <div className="flex justify-end pt-1">
                <button
                  type="button"
                  onClick={() => onLoadClipInStudio(inspectPath.trim())}
                  className="btn-quiet inline-flex h-8 items-center gap-1.5 rounded-[6px] px-2.5 text-[12px] font-medium"
                >
                  <span>{tx("Send to Queue", "Kirim ke Antrean")}</span>
                  <ArrowRight size={13} aria-hidden="true" />
                </button>
              </div>
            </div>
          )}
        </section>

        {/* 2. Lossless Clip Trim */}
        <section
          aria-labelledby="tool-trim"
          className="flex flex-col gap-3 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex items-start gap-2.5">
            <Scissors
              size={20}
              aria-hidden="true"
              className="mt-0.5 shrink-0"
              style={{ color: "var(--text-secondary)" }}
            />
            <div>
              <h2 id="tool-trim" className="font-display text-[15px] font-semibold">
                {tx("Lossless Clip Trim", "Potong Klip Lossless")}
              </h2>
              <p className="mt-0.5 text-[12px]" style={{ color: "var(--text-secondary)" }}>
                {tx(
                  "Cut a section using stream copy (no re-encoding) before interpolating.",
                  "Potong bagian video menggunakan stream copy (tanpa re-encode) sebelum interpolasi."
                )}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label
                htmlFor="trim-input"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Source Video", "Video Sumber")}
              </label>
              <div className="flex gap-1.5">
                <input
                  id="trim-input"
                  type="text"
                  value={trimInput}
                  onChange={(e) => setTrimInput(e.target.value)}
                  placeholder={tx("Path to source video", "Lokasi video sumber")}
                  className="motiq-input font-mono-tabular h-9 min-w-0 flex-1 rounded-[6px] px-2.5 text-[12px]"
                />
                {isTauri && (
                  <button
                    type="button"
                    aria-label="Browse source video to trim"
                    onClick={async () => {
                      const picked = await pickVideoFile();
                      if (picked) {
                        setTrimInput(picked);
                        if (!trimOutput) {
                          setTrimOutput(picked.replace(/\.([^.\\/]+)$/, "_trim.$1"));
                        }
                      }
                    }}
                    className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px]"
                  >
                    <FolderOpen size={15} aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>

            <div>
              <label
                htmlFor="trim-output"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Output Clip", "Klip Output")}
              </label>
              <div className="flex gap-1.5">
                <input
                  id="trim-output"
                  type="text"
                  value={trimOutput}
                  onChange={(e) => setTrimOutput(e.target.value)}
                  placeholder={tx("Destination file path", "Lokasi file tujuan")}
                  className="motiq-input font-mono-tabular h-9 min-w-0 flex-1 rounded-[6px] px-2.5 text-[12px]"
                />
                {isTauri && (
                  <button
                    type="button"
                    aria-label="Browse trimmed clip destination"
                    onClick={async () => {
                      const picked = await pickOutputFile(trimOutput || undefined);
                      if (picked) setTrimOutput(picked);
                    }}
                    className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px]"
                  >
                    <FolderOpen size={15} aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex items-center gap-1.5">
                <label
                  htmlFor="trim-start"
                  className="text-[12px]"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("Start (s):", "Awal (d):")}
                </label>
                <input
                  id="trim-start"
                  type="number"
                  min={0}
                  step={0.1}
                  value={trimStart}
                  onChange={(e) => setTrimStart(e.target.value)}
                  className="motiq-input font-mono-tabular h-8 w-20 rounded-[6px] px-2 text-[12px]"
                />
              </div>
              <div className="flex items-center gap-1.5">
                <label
                  htmlFor="trim-end"
                  className="text-[12px]"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("End (s):", "Akhir (d):")}
                </label>
                <input
                  id="trim-end"
                  type="number"
                  min={0.1}
                  step={0.1}
                  value={trimEnd}
                  onChange={(e) => setTrimEnd(e.target.value)}
                  className="motiq-input font-mono-tabular h-8 w-20 rounded-[6px] px-2 text-[12px]"
                />
              </div>
            </div>

            <button
              type="button"
              onClick={handleTrim}
              disabled={trimBusy}
              className="btn-secondary h-9 rounded-[6px] px-3.5 text-[12px] font-medium"
            >
              {trimBusy ? tx("Trimming...", "Memotong...") : tx("Trim Clip", "Potong Klip")}
            </button>
          </div>

          {trimError && (
            <p role="alert" className="text-[12px]" style={{ color: "var(--status-error)" }}>
              {trimError}
            </p>
          )}
          {trimStatus && (
            <p role="status" className="text-[12px]" style={{ color: "var(--status-ready)" }}>
              {trimStatus}
            </p>
          )}
        </section>

        {/* 3. Container Remuxer */}
        <section
          aria-labelledby="tool-remux"
          className="flex flex-col gap-3 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex items-start gap-2.5">
            <ArrowsLeftRight
              size={20}
              aria-hidden="true"
              className="mt-0.5 shrink-0"
              style={{ color: "var(--text-secondary)" }}
            />
            <div>
              <h2 id="tool-remux" className="font-display text-[15px] font-semibold">
                {tx("Container Remuxer (MKV / MP4 / MOV)", "Remux Container (MKV / MP4 / MOV)")}
              </h2>
              <p className="mt-0.5 text-[12px]" style={{ color: "var(--text-secondary)" }}>
                {tx(
                  "Re-wrap video streams without re-encoding, adding faststart and hvc1 tags for players and editors.",
                  "Bungkus ulang stream video tanpa re-encode dengan tag faststart dan hvc1 untuk player & editor."
                )}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label
                htmlFor="remux-input"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Source Video", "Video Sumber")}
              </label>
              <div className="flex gap-1.5">
                <input
                  id="remux-input"
                  type="text"
                  value={remuxInput}
                  onChange={(e) => setRemuxInput(e.target.value)}
                  placeholder={tx("Path to input video", "Lokasi video sumber")}
                  className="motiq-input font-mono-tabular h-9 min-w-0 flex-1 rounded-[6px] px-2.5 text-[12px]"
                />
                {isTauri && (
                  <button
                    type="button"
                    aria-label="Browse source video to remux"
                    onClick={async () => {
                      const picked = await pickVideoFile();
                      if (picked) {
                        setRemuxInput(picked);
                        if (!remuxOutput) {
                          setRemuxOutput(picked.replace(/\.[^.\\/]+$/, "_remux.mp4"));
                        }
                      }
                    }}
                    className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px]"
                  >
                    <FolderOpen size={15} aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>

            <div>
              <label
                htmlFor="remux-output"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Destination File", "File Tujuan")}
              </label>
              <div className="flex gap-1.5">
                <input
                  id="remux-output"
                  type="text"
                  value={remuxOutput}
                  onChange={(e) => setRemuxOutput(e.target.value)}
                  placeholder={tx("Destination (.mp4 / .mkv / .mov)", "Tujuan (.mp4 / .mkv / .mov)")}
                  className="motiq-input font-mono-tabular h-9 min-w-0 flex-1 rounded-[6px] px-2.5 text-[12px]"
                />
                {isTauri && (
                  <button
                    type="button"
                    aria-label="Browse remux output file"
                    onClick={async () => {
                      const picked = await pickOutputFile(remuxOutput || undefined);
                      if (picked) setRemuxOutput(picked);
                    }}
                    className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px]"
                  >
                    <FolderOpen size={15} aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <label
                htmlFor="remux-audio"
                className="text-[12px]"
                style={{ color: "var(--text-secondary)" }}
              >
                Audio:
              </label>
              <select
                id="remux-audio"
                value={remuxAudio}
                onChange={(e) => setRemuxAudio(e.target.value as "copy" | "encode_aac" | "mute")}
                className="motiq-select h-8 rounded-[6px] px-2 text-[12px]"
              >
                <option value="copy">{tx("Copy Original", "Salin Asli")}</option>
                <option value="encode_aac">{tx("Convert AAC (192 kbps)", "Konversi AAC (192 kbps)")}</option>
                <option value="mute">{tx("Strip Audio", "Hapus Audio")}</option>
              </select>
            </div>

            <button
              type="button"
              onClick={handleRemux}
              disabled={remuxBusy}
              className="btn-secondary h-9 rounded-[6px] px-3.5 text-[12px] font-medium"
            >
              {remuxBusy ? tx("Remuxing...", "Memproses...") : tx("Remux Video", "Remux Video")}
            </button>
          </div>

          {remuxError && (
            <p role="alert" className="text-[12px]" style={{ color: "var(--status-error)" }}>
              {remuxError}
            </p>
          )}
          {remuxStatus && (
            <p role="status" className="text-[12px]" style={{ color: "var(--status-ready)" }}>
              {remuxStatus}
            </p>
          )}
        </section>

        {/* 4. Extract Image Sequence */}
        <section
          aria-labelledby="tool-seq"
          className="flex flex-col gap-3 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex items-start gap-2.5">
            <Images
              size={20}
              aria-hidden="true"
              className="mt-0.5 shrink-0"
              style={{ color: "var(--text-secondary)" }}
            />
            <div>
              <h2 id="tool-seq" className="font-display text-[15px] font-semibold">
                {tx("Extract Image Sequence", "Ekstrak Urutan Gambar")}
              </h2>
              <p className="mt-0.5 text-[12px]" style={{ color: "var(--text-secondary)" }}>
                {tx(
                  "Unpack a video file into numbered PNG or JPG frames for frame-by-frame inspection.",
                  "Urai file video menjadi frame PNG atau JPG bernomor untuk pemeriksaan per frame."
                )}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label
                htmlFor="seq-input"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Source Video", "Video Sumber")}
              </label>
              <div className="flex gap-1.5">
                <input
                  id="seq-input"
                  type="text"
                  value={seqInput}
                  onChange={(e) => setSeqInput(e.target.value)}
                  placeholder={tx("Path to video file (.mp4 / .mkv)", "Lokasi file video (.mp4 / .mkv)")}
                  className="motiq-input font-mono-tabular h-9 min-w-0 flex-1 rounded-[6px] px-2.5 text-[12px]"
                />
                {isTauri && (
                  <button
                    type="button"
                    aria-label="Browse source video for frame extraction"
                    onClick={async () => {
                      const picked = await pickVideoFile();
                      if (picked) setSeqInput(picked);
                    }}
                    className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px]"
                  >
                    <FolderOpen size={15} aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>

            <div>
              <label
                htmlFor="seq-outdir"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Output Folder", "Folder Output")}
              </label>
              <div className="flex gap-1.5">
                <input
                  id="seq-outdir"
                  type="text"
                  value={seqOutDir}
                  onChange={(e) => setSeqOutDir(e.target.value)}
                  placeholder={tx("Destination directory", "Folder tujuan")}
                  className="motiq-input font-mono-tabular h-9 min-w-0 flex-1 rounded-[6px] px-2.5 text-[12px]"
                />
                {isTauri && (
                  <button
                    type="button"
                    aria-label="Browse output directory for frame extraction"
                    onClick={async () => {
                      const picked = await pickDirectory();
                      if (picked) setSeqOutDir(picked);
                    }}
                    className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px]"
                  >
                    <FolderOpen size={15} aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <label
                htmlFor="seq-format"
                className="text-[12px]"
                style={{ color: "var(--text-secondary)" }}
              >
                Format:
              </label>
              <select
                id="seq-format"
                value={seqFormat}
                onChange={(e) => setSeqFormat(e.target.value as "png" | "jpg")}
                className="motiq-select h-8 rounded-[6px] px-2 text-[12px]"
              >
                <option value="png">PNG (Lossless)</option>
                <option value="jpg">JPG ({tx("Compact", "Ringkas")})</option>
              </select>
            </div>

            <button
              type="button"
              onClick={handleExtractSeq}
              disabled={seqBusy}
              className="btn-secondary h-9 rounded-[6px] px-3.5 text-[12px] font-medium"
            >
              {seqBusy ? tx("Extracting...", "Mengekstrak...") : tx("Extract Frames", "Ekstrak Frame")}
            </button>
          </div>

          {seqError && (
            <p role="alert" className="text-[12px]" style={{ color: "var(--status-error)" }}>
              {seqError}
            </p>
          )}
          {seqStatus && (
            <p role="status" className="text-[12px]" style={{ color: "var(--status-ready)" }}>
              {seqStatus}
            </p>
          )}
        </section>

        {/* 5. Video to GIF */}
        <section
          aria-labelledby="tool-gif"
          className="flex flex-col gap-3 rounded-[8px] border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex items-start gap-2.5">
            <Gif
              size={20}
              aria-hidden="true"
              className="mt-0.5 shrink-0"
              style={{ color: "var(--text-secondary)" }}
            />
            <div>
              <h2 id="tool-gif" className="font-display text-[15px] font-semibold">
                {tx("Video to GIF (Palette-Optimized)", "Video ke GIF (Palet Optimal)")}
              </h2>
              <p className="mt-0.5 text-[12px]" style={{ color: "var(--text-secondary)" }}>
                {tx(
                  "Two-pass FFmpeg palettegen/paletteuse conversion to preserve anime and game colors.",
                  "Konversi FFmpeg dua-pass untuk menjaga ketajaman warna anime dan game."
                )}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label
                htmlFor="gif-input"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                {tx("Source Video", "Video Sumber")}
              </label>
              <div className="flex gap-1.5">
                <input
                  id="gif-input"
                  type="text"
                  value={gifInput}
                  onChange={(e) => setGifInput(e.target.value)}
                  placeholder={tx("Path to source video", "Lokasi video sumber")}
                  className="motiq-input font-mono-tabular h-9 min-w-0 flex-1 rounded-[6px] px-2.5 text-[12px]"
                />
                {isTauri && (
                  <button
                    type="button"
                    aria-label="Browse source video for GIF"
                    onClick={async () => {
                      const picked = await pickVideoFile();
                      if (picked) setGifInput(picked);
                    }}
                    className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px]"
                  >
                    <FolderOpen size={15} aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>

            <div>
              <label
                htmlFor="gif-output"
                className="mb-1 block text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                Output GIF
              </label>
              <div className="flex gap-1.5">
                <input
                  id="gif-output"
                  type="text"
                  value={gifOutput}
                  onChange={(e) => setGifOutput(e.target.value)}
                  placeholder={tx("Path to output .gif", "Lokasi output .gif")}
                  className="motiq-input font-mono-tabular h-9 min-w-0 flex-1 rounded-[6px] px-2.5 text-[12px]"
                />
                {isTauri && (
                  <button
                    type="button"
                    aria-label="Browse output GIF path"
                    onClick={async () => {
                      const picked = await pickGifOutputFile();
                      if (picked) setGifOutput(picked);
                    }}
                    className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px]"
                  >
                    <FolderOpen size={15} aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex items-center gap-1.5">
                <label
                  htmlFor="gif-fps"
                  className="text-[12px]"
                  style={{ color: "var(--text-secondary)" }}
                >
                  FPS:
                </label>
                <input
                  id="gif-fps"
                  type="number"
                  min={5}
                  max={50}
                  value={gifFps}
                  onChange={(e) =>
                    setGifFps(Math.max(5, Math.min(50, Number(e.target.value) || 24)))
                  }
                  className="motiq-input font-mono-tabular h-8 w-16 rounded-[6px] px-2 text-[12px]"
                />
              </div>
              <div className="flex items-center gap-1.5">
                <label
                  htmlFor="gif-width"
                  className="text-[12px]"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {tx("Width (px):", "Lebar (px):")}
                </label>
                <input
                  id="gif-width"
                  type="number"
                  min={160}
                  max={1280}
                  step={16}
                  value={gifWidth}
                  onChange={(e) =>
                    setGifWidth(Math.max(160, Math.min(1280, Number(e.target.value) || 640)))
                  }
                  className="motiq-input font-mono-tabular h-8 w-20 rounded-[6px] px-2 text-[12px]"
                />
              </div>
            </div>

            <button
              type="button"
              onClick={handleConvertGif}
              disabled={gifBusy}
              className="btn-secondary h-9 rounded-[6px] px-3.5 text-[12px] font-medium"
            >
              {gifBusy ? tx("Converting...", "Mengonversi...") : tx("Create GIF", "Buat GIF")}
            </button>
          </div>

          {gifError && (
            <p role="alert" className="text-[12px]" style={{ color: "var(--status-error)" }}>
              {gifError}
            </p>
          )}
          {gifStatus && (
            <p role="status" className="text-[12px]" style={{ color: "var(--status-ready)" }}>
              {gifStatus}
            </p>
          )}
        </section>
      </div>
    </div>
  );
}
