import { useState } from "react";
import {
  ArrowClockwise,
  CheckCircle,
  DownloadSimple,
  FolderOpen,
  Gauge,
  WarningCircle,
} from "@phosphor-icons/react";
import { downloadModel, openModelsFolder, runModelBenchmark } from "@/lib/backend";
import { useI18n } from "@/lib/i18n";
import type { BenchReport, HardwareProbeResponse, ModelItem } from "@/types/motiq";

interface ModelsHardwareViewProps {
  hardware: HardwareProbeResponse | null;
  hardwareLoading: boolean;
  hardwareError: string | null;
  onRefreshHardware: () => void;
  models: ModelItem[];
  modelsLoading: boolean;
  modelsError: string | null;
  onRefreshModels: () => void;
  isTauri: boolean;
}

export function ModelsHardwareView({
  hardware,
  hardwareLoading,
  hardwareError,
  onRefreshHardware,
  models,
  modelsLoading,
  modelsError,
  onRefreshModels,
  isTauri,
}: ModelsHardwareViewProps) {
  const [benchRunningId, setBenchRunningId] = useState<string | null>(null);
  const [benchResult, setBenchResult] = useState<BenchReport | null>(null);
  const [benchError, setBenchError] = useState<string | null>(null);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const { tx } = useI18n();

  const handleDownload = async (modelId: string) => {
    setDownloadingId(modelId);
    setBenchError(null);
    try {
      await downloadModel(modelId);
      onRefreshModels();
    } catch (err) {
      setBenchError(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingId(null);
    }
  };

  const handleBenchmark = async (modelId: string) => {
    setBenchRunningId(modelId);
    setBenchError(null);
    try {
      const report = await runModelBenchmark(modelId, 1280, 720, 5, "auto");
      setBenchResult(report);
    } catch (err) {
      setBenchError(err instanceof Error ? err.message : String(err));
    } finally {
      setBenchRunningId(null);
    }
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto px-5 py-5">
      <div className="mx-auto flex w-full max-w-5xl flex-col gap-7">
        <div
          className="flex flex-wrap items-center justify-between gap-3 border-b pb-4"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <div>
            <h1 className="font-display text-[20px] font-semibold tracking-[-0.015em]">
              {tx("Models & Hardware", "Model & Hardware")}
            </h1>
            <p className="mt-0.5 text-[13px]" style={{ color: "var(--text-secondary)" }}>
              {tx(
                "Detected local GPUs (wgpu DX12/Vulkan), ONNX Runtime Execution Providers, FFmpeg codecs, and registered AI models.",
                "GPU lokal terdeteksi (DX12/Vulkan), Execution Provider ONNX Runtime, codec FFmpeg, dan daftar model AI."
              )}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {isTauri && (
              <button
                type="button"
                onClick={() => {
                  openModelsFolder().catch((err) =>
                    setBenchError(err instanceof Error ? err.message : String(err))
                  );
                }}
                className="btn-quiet flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium"
              >
                <FolderOpen size={15} aria-hidden="true" />
                <span>{tx("Open Folder", "Buka Folder")}</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                onRefreshHardware();
                onRefreshModels();
              }}
              disabled={hardwareLoading || modelsLoading}
              className="btn-secondary flex h-9 items-center gap-2 rounded-[6px] px-3 text-[12px] font-medium"
            >
              <ArrowClockwise size={15} aria-hidden="true" />
              <span>{hardwareLoading ? "Scanning..." : "Rescan Hardware"}</span>
            </button>
          </div>
        </div>

        <section aria-labelledby="hw-heading" className="flex flex-col gap-4">
          <h2 id="hw-heading" className="font-display text-[15px] font-semibold">
            Hardware & Codec Environment
          </h2>

          {hardwareLoading && !hardware && (
            <p className="text-[13px]" style={{ color: "var(--text-secondary)" }}>
              Scanning CPU, wgpu GPU adapters, ONNX Runtime, and FFmpeg encoders...
            </p>
          )}

          {hardwareError && (
            <div
              role="alert"
              className="rounded-[6px] border px-3.5 py-2.5 text-[13px]"
              style={{
                backgroundColor: "var(--status-warning-bg)",
                borderColor: "var(--status-warning)",
                color: "var(--status-warning)",
              }}
            >
              {hardwareError}
            </div>
          )}

          {hardware && (
            <div className="flex flex-col gap-4">
              {/* Auto-Recommended Setup Summary */}
              <div
                className="grid grid-cols-2 gap-3 rounded-[8px] border p-4 sm:grid-cols-4"
                style={{
                  backgroundColor: "var(--bg-surface)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                <div>
                  <div
                    className="text-[11px] font-semibold tracking-[0.04em] uppercase"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Recommended Backend
                  </div>
                  <div className="mt-1 text-[13px] font-semibold" style={{ color: "var(--accent-highlight)" }}>
                    {hardware.ort.providers.find((p) => p.available && p.name !== "CPU")?.name ??
                      "CPU Fallback"}
                  </div>
                </div>
                <div>
                  <div
                    className="text-[11px] font-semibold tracking-[0.04em] uppercase"
                    style={{ color: "var(--text-muted)" }}
                  >
                    HW Decode
                  </div>
                  <div className="font-mono-tabular mt-1 text-[13px] font-semibold">
                    {hardware.ffmpeg?.recommended.hw_decode ?? "software"}
                  </div>
                </div>
                <div>
                  <div
                    className="text-[11px] font-semibold tracking-[0.04em] uppercase"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Recommended Pool RAM
                  </div>
                  <div className="font-mono-tabular mt-1 text-[13px] font-semibold">
                    {hardware.recommendedRamPoolMb} MB
                  </div>
                </div>
                <div>
                  <div
                    className="text-[11px] font-semibold tracking-[0.04em] uppercase"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Detection Mode
                  </div>
                  <div className="mt-1 text-[13px] font-semibold" style={{ color: "var(--status-ready)" }}>
                    Live Auto-Detect
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <div className="flex flex-col gap-4">
                <div
                  className="rounded-[6px] border p-4"
                  style={{
                    backgroundColor: "var(--bg-surface)",
                    borderColor: "var(--border-subtle)",
                  }}
                >
                  <h3
                    className="text-[12px] font-semibold tracking-[0.02em] uppercase"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    CPU & System Memory
                  </h3>
                  <dl className="mt-2.5 flex flex-col gap-1.5 text-[13px]">
                    <div className="flex justify-between gap-3">
                      <dt style={{ color: "var(--text-secondary)" }}>Processor</dt>
                      <dd className="text-right font-medium">{hardware.cpuBrand}</dd>
                    </div>
                    <div className="flex justify-between gap-3">
                      <dt style={{ color: "var(--text-secondary)" }}>Logical Threads</dt>
                      <dd className="font-mono-tabular">{hardware.logicalCores}</dd>
                    </div>
                    <div className="flex justify-between gap-3">
                      <dt style={{ color: "var(--text-secondary)" }}>RAM Total / Free</dt>
                      <dd className="font-mono-tabular">
                        {hardware.totalRamGb.toFixed(2)} GB / {hardware.availableRamGb.toFixed(2)}{" "}
                        GB
                      </dd>
                    </div>
                    <div className="flex justify-between gap-3">
                      <dt style={{ color: "var(--text-secondary)" }}>Recommended Frame Pool</dt>
                      <dd className="font-mono-tabular">{hardware.recommendedRamPoolMb} MB</dd>
                    </div>
                  </dl>
                </div>

                <div
                  className="rounded-[6px] border p-4"
                  style={{
                    backgroundColor: "var(--bg-surface)",
                    borderColor: "var(--border-subtle)",
                  }}
                >
                  <h3
                    className="text-[12px] font-semibold tracking-[0.02em] uppercase"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    GPU Adapters (wgpu DX12 / Vulkan)
                  </h3>
                  <div
                    className="mt-2.5 flex flex-col divide-y"
                    style={{ borderColor: "var(--border-subtle)" }}
                  >
                    {hardware.gpuAdapters.map((gpu, idx) => (
                      <div
                        key={`${gpu.name}-${gpu.backend}-${idx}`}
                        className="py-2 first:pt-0 last:pb-0"
                      >
                        <div className="flex items-center justify-between gap-2 text-[13px]">
                          <span className="font-medium">{gpu.name}</span>
                          <span
                            className="font-mono-tabular text-[11px]"
                            style={{ color: "var(--text-secondary)" }}
                          >
                            {gpu.backend} | {gpu.device_type}
                          </span>
                        </div>
                        <p
                          className="font-mono-tabular mt-0.5 text-[11px]"
                          style={{ color: "var(--text-muted)" }}
                        >
                          Max2D: {gpu.max_texture_dimension_2d}px | MaxBuf:{" "}
                          {gpu.max_buffer_size_mb} MB
                          {gpu.driver_info ? ` | ${gpu.driver_info}` : ""}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div className="flex flex-col gap-4">
                <div
                  className="rounded-[6px] border p-4"
                  style={{
                    backgroundColor: "var(--bg-surface)",
                    borderColor: "var(--border-subtle)",
                  }}
                >
                  <h3
                    className="text-[12px] font-semibold tracking-[0.02em] uppercase"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    ONNX Runtime Execution Providers
                  </h3>
                  <p
                    className="font-mono-tabular mt-1 truncate text-[11px]"
                    style={{ color: "var(--text-muted)" }}
                    title={hardware.ort.dylib_path ?? undefined}
                  >
                    DLL: {hardware.ort.dylib_path ?? "Not found"}
                  </p>
                  <div
                    className="mt-3 flex flex-col divide-y"
                    style={{ borderColor: "var(--border-subtle)" }}
                  >
                    {hardware.ort.providers.map((ep) => (
                      <div
                        key={ep.name}
                        className="flex items-center justify-between gap-3 py-2 text-[13px] first:pt-0 last:pb-0"
                      >
                        <div>
                          <div className="font-medium">{ep.name}</div>
                          <div className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                            {ep.detail}
                          </div>
                        </div>
                        <span
                          className="font-mono-tabular shrink-0 rounded-[4px] px-2 py-0.5 text-[11px] font-medium"
                          style={{
                            backgroundColor: ep.available
                              ? "var(--status-ready-bg)"
                              : "var(--bg-elevated)",
                            color: ep.available ? "var(--status-ready)" : "var(--text-muted)",
                          }}
                        >
                          {ep.available ? "READY" : ep.compiled ? "UNAVAILABLE" : "DISABLED"}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                <div
                  className="rounded-[6px] border p-4"
                  style={{
                    backgroundColor: "var(--bg-surface)",
                    borderColor: "var(--border-subtle)",
                  }}
                >
                  <h3
                    className="text-[12px] font-semibold tracking-[0.02em] uppercase"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    Recommended FFmpeg Codecs
                  </h3>
                  {hardware.ffmpeg ? (
                    <dl className="mt-2.5 flex flex-col gap-1.5 text-[13px]">
                      <div className="flex justify-between gap-3">
                        <dt style={{ color: "var(--text-secondary)" }}>HW Decode</dt>
                        <dd className="font-mono-tabular">
                          {hardware.ffmpeg.recommended.hw_decode ?? "software"}
                        </dd>
                      </div>
                      <div className="flex justify-between gap-3">
                        <dt style={{ color: "var(--text-secondary)" }}>Fast H.264 / HEVC</dt>
                        <dd className="font-mono-tabular">
                          {hardware.ffmpeg.recommended.fast_h264_encode} /{" "}
                          {hardware.ffmpeg.recommended.fast_hevc_encode}
                        </dd>
                      </div>
                      <div className="flex justify-between gap-3">
                        <dt style={{ color: "var(--text-secondary)" }}>Archival 10-bit / HDR</dt>
                        <dd className="font-mono-tabular">
                          {hardware.ffmpeg.recommended.archival_10bit_encode}
                        </dd>
                      </div>
                      <div className="mt-2 flex flex-col gap-1.5 border-t pt-2.5" style={{ borderColor: "var(--border-subtle)" }}>
                        <span className="text-[11px] font-medium" style={{ color: "var(--text-muted)" }}>
                          Available HW & SW Encoders
                        </span>
                        <div className="flex flex-wrap gap-1.5">
                          {[...hardware.ffmpeg.hw_encoders, ...hardware.ffmpeg.sw_encoders].map((enc) => (
                            <span
                              key={enc}
                              className="font-mono-tabular rounded-[4px] border px-1.5 py-0.5 text-[11px]"
                              style={{
                                backgroundColor: "var(--bg-canvas)",
                                borderColor: "var(--border-subtle)",
                                color: "var(--text-secondary)",
                              }}
                            >
                              {enc}
                            </span>
                          ))}
                        </div>
                      </div>
                    </dl>
                  ) : (
                    <p className="mt-2 text-[12px]" style={{ color: "var(--status-error)" }}>
                      {hardware.ffmpegError ?? "FFmpeg was not detected in system PATH."}
                    </p>
                  )}
                </div>
              </div>
              </div>
            </div>
          )}
        </section>

        <section
          aria-labelledby="models-heading"
          className="flex flex-col gap-3 border-t pt-6"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 id="models-heading" className="font-display text-[15px] font-semibold">
              Model Registry (VFI & Super-Resolution)
            </h2>
            <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
              Source: models/models.toml
            </span>
          </div>

          {modelsLoading && models.length === 0 && (
            <p className="text-[13px]" style={{ color: "var(--text-secondary)" }}>
              Loading model manifests from models/models.toml...
            </p>
          )}

          {modelsError && (
            <div
              role="alert"
              className="rounded-[6px] border px-3.5 py-2.5 text-[13px]"
              style={{
                backgroundColor: "var(--status-warning-bg)",
                borderColor: "var(--status-warning)",
                color: "var(--status-warning)",
              }}
            >
              {modelsError}
            </div>
          )}

          {benchError && (
            <div
              role="alert"
              className="rounded-[6px] border px-3.5 py-2.5 text-[13px]"
              style={{
                backgroundColor: "var(--status-error-bg)",
                borderColor: "var(--status-error)",
                color: "var(--status-error)",
              }}
            >
              Benchmark failed: {benchError}
            </div>
          )}

          {benchResult && (
            <div
              className="rounded-[6px] border px-4 py-3 text-[13px]"
              style={{
                backgroundColor: "var(--status-ready-bg)",
                borderColor: "var(--status-ready)",
                color: "var(--text-primary)",
              }}
            >
              <div className="font-medium">
                Live Benchmark Result ({benchResult.provider_used})
              </div>
              <div className="font-mono-tabular mt-1 text-[12px]">
                Padded size: {benchResult.width}x{benchResult.height} | Average:{" "}
                <strong>{benchResult.avg_ms_per_frame.toFixed(1)} ms/frame</strong> (
                {benchResult.throughput_fps.toFixed(2)} FPS) | {benchResult.iterations} runs
              </div>
            </div>
          )}

          {models.length > 0 && (
            <div
              className="overflow-x-auto rounded-[6px] border"
              style={{
                backgroundColor: "var(--bg-surface)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <table className="w-full border-collapse text-left text-[13px]">
                <thead>
                  <tr
                    className="border-b text-[11px] uppercase"
                    style={{
                      borderColor: "var(--border-subtle)",
                      color: "var(--text-muted)",
                    }}
                  >
                    <th className="px-4 py-2.5 font-semibold">Model</th>
                    <th className="px-3 py-2.5 font-semibold">Type</th>
                    <th className="px-3 py-2.5 font-semibold">Best For</th>
                    <th className="px-3 py-2.5 font-semibold">Status</th>
                    <th className="px-4 py-2.5 text-right font-semibold">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                  {models.map((model) => (
                    <tr key={model.id}>
                      <td className="px-4 py-3">
                        <div className="font-medium">{model.name}</div>
                        <div className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                          {model.notes}
                        </div>
                      </td>
                      <td className="font-mono-tabular px-3 py-3 text-[12px] uppercase">
                        {model.kind}
                        {model.scale ? ` ${model.scale}x` : ""} ({model.precision})
                      </td>
                      <td
                        className="px-3 py-3 text-[12px]"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        {model.recommendedFor.join(", ")}
                      </td>
                      <td className="px-3 py-3">
                        <span className="inline-flex items-center gap-1.5 text-[12px]">
                          {model.installed ? (
                            <>
                              <CheckCircle
                                size={15}
                                weight="fill"
                                aria-hidden="true"
                                style={{ color: "var(--status-ready)" }}
                              />
                              <span style={{ color: "var(--status-ready)" }}>Installed</span>
                            </>
                          ) : (
                            <>
                              <WarningCircle
                                size={15}
                                aria-hidden="true"
                                style={{ color: "var(--text-muted)" }}
                              />
                              <span style={{ color: "var(--text-muted)" }}>Missing file</span>
                            </>
                          )}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-right">
                        {model.kind === "vfi" && model.installed && isTauri ? (
                          <button
                            type="button"
                            onClick={() => handleBenchmark(model.id)}
                            disabled={benchRunningId !== null || downloadingId !== null}
                            className="btn-secondary inline-flex h-8 items-center gap-1.5 rounded-[6px] px-2.5 text-[12px] font-medium"
                          >
                            <Gauge size={14} aria-hidden="true" />
                            <span>
                              {benchRunningId === model.id ? "Testing..." : "Benchmark 720p"}
                            </span>
                          </button>
                        ) : !model.installed &&
                          model.downloadUrl.startsWith("https://") &&
                          model.hasOnnx &&
                          isTauri ? (
                          <button
                            type="button"
                            onClick={() => handleDownload(model.id)}
                            disabled={downloadingId !== null || benchRunningId !== null}
                            className="btn-primary inline-flex h-8 items-center gap-1.5 rounded-[6px] px-2.5 text-[12px] font-medium"
                          >
                            <DownloadSimple size={14} aria-hidden="true" />
                            <span>
                              {downloadingId === model.id ? "Downloading..." : "Download"}
                            </span>
                          </button>
                        ) : (
                          <span className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                            {model.installed
                              ? model.kind === "sr"
                                ? "Ready in Size tab"
                                : "Ready in Studio"
                              : "Place in models/cache"}
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
