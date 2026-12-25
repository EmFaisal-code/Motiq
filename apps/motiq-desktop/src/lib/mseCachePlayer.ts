import type { AeCacheSessionPayload } from "@/types/motiq";

interface MseControllerCallbacks {
  onWaitingChunk: (chunkIndex: number | null) => void;
  onError: (message: string) => void;
  onSeekApplied: (timeSec: number) => void;
}

/**
 * Feeds After Effects-style fragmented MP4 disk cache chunks into a single HTML5 <video>
 * via MediaSource Extensions (MSE), keeping browser RAM bounded by evicting distant chunks
 * while all cached chunks remain persistent on disk.
 */
export class MseCacheController {
  private video: HTMLVideoElement | null = null;
  private mediaSource: MediaSource | null = null;
  private sourceBuffer: SourceBuffer | null = null;
  private objectUrl: string | null = null;
  private session: AeCacheSessionPayload | null = null;
  private callbacks: MseControllerCallbacks;

  private cachedSet = new Set<number>();
  private appendedSet = new Set<number>();
  private focusChunk = 0;
  private waitingSeekSec: number | null = null;
  private pendingAutoPlay = false;
  private pumping = false;
  private pumpAgain = false;
  private ready = false;
  private disposed = false;

  constructor(callbacks: MseControllerCallbacks) {
    this.callbacks = callbacks;
  }

  public attach(
    video: HTMLVideoElement,
    session: AeCacheSessionPayload,
    initialTimeSec: number,
    autoPlay: boolean
  ): boolean {
    this.detach();
    this.disposed = false;

    if (typeof MediaSource === "undefined" || !MediaSource.isTypeSupported(session.mimeCodec)) {
      this.callbacks.onError(`Browser MSE does not support ${session.mimeCodec}`);
      return false;
    }

    this.video = video;
    this.session = session;
    this.cachedSet = new Set(session.cachedChunks);
    this.appendedSet.clear();
    this.focusChunk = Math.max(
      0,
      Math.min(session.totalChunks - 1, Math.floor(initialTimeSec / session.chunkSec))
    );
    this.waitingSeekSec = Math.max(0, Math.min(session.durationSec, initialTimeSec));
    this.pendingAutoPlay = autoPlay;
    this.ready = false;

    const ms = new MediaSource();
    this.mediaSource = ms;
    const url = URL.createObjectURL(ms);
    this.objectUrl = url;

    ms.addEventListener(
      "sourceopen",
      () => {
        if (this.disposed || this.mediaSource !== ms) return;
        try {
          ms.duration = session.durationSec;
          const sb = ms.addSourceBuffer(session.mimeCodec);
          sb.mode = "segments";
          this.sourceBuffer = sb;
          this.ready = true;
          if (!this.cachedSet.has(this.focusChunk)) {
            this.callbacks.onWaitingChunk(this.focusChunk);
          }
          void this.pump();
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          this.callbacks.onError(`MSE init failed: ${msg}`);
        }
      },
      { once: true }
    );

    video.src = url;
    return true;
  }

  public notifyChunkCached(chunkIndex: number): void {
    if (this.disposed || !this.session) return;
    if (chunkIndex >= this.session.totalChunks) return;
    this.cachedSet.add(chunkIndex);
    if (Math.abs(chunkIndex - this.focusChunk) <= 4) {
      void this.pump();
    }
  }

  public focusTime(targetSec: number, isExplicitSeek: boolean): boolean {
    if (this.disposed || !this.session) return false;
    const chunk = Math.max(
      0,
      Math.min(this.session.totalChunks - 1, Math.floor(targetSec / this.session.chunkSec))
    );
    this.focusChunk = chunk;

    const isBuffered = this.appendedSet.has(chunk);
    if (isExplicitSeek) {
      if (isBuffered) {
        this.waitingSeekSec = null;
        this.callbacks.onWaitingChunk(null);
      } else {
        this.waitingSeekSec = Math.max(0, Math.min(this.session.durationSec, targetSec));
        this.callbacks.onWaitingChunk(chunk);
      }
    }
    void this.pump();
    return isBuffered;
  }

  public isTimeBuffered(targetSec: number): boolean {
    if (!this.session) return false;
    const chunk = Math.max(
      0,
      Math.min(this.session.totalChunks - 1, Math.floor(targetSec / this.session.chunkSec))
    );
    return this.appendedSet.has(chunk);
  }

  public detach(): void {
    this.disposed = true;
    this.ready = false;
    this.pumping = false;
    this.pumpAgain = false;
    this.waitingSeekSec = null;
    this.pendingAutoPlay = false;
    this.sourceBuffer = null;
    this.mediaSource = null;
    this.session = null;
    this.video = null;
    this.cachedSet.clear();
    this.appendedSet.clear();
    if (this.objectUrl) {
      URL.revokeObjectURL(this.objectUrl);
      this.objectUrl = null;
    }
  }

  private waitForUpdateEnd(sb: SourceBuffer): Promise<void> {
    if (!sb.updating) return Promise.resolve();
    return new Promise((resolve) => {
      const done = () => {
        sb.removeEventListener("updateend", done);
        sb.removeEventListener("error", done);
        resolve();
      };
      sb.addEventListener("updateend", done, { once: true });
      sb.addEventListener("error", done, { once: true });
    });
  }

  private async evictDistantChunks(sb: SourceBuffer, center: number, chunkSec: number): Promise<void> {
    if (this.appendedSet.size <= 12) return;
    const victims = Array.from(this.appendedSet)
      .filter((idx) => Math.abs(idx - center) > 5)
      .sort((a, b) => Math.abs(b - center) - Math.abs(a - center));

    for (const idx of victims) {
      if (this.disposed || this.appendedSet.size <= 10) break;
      await this.waitForUpdateEnd(sb);
      if (this.disposed) break;
      try {
        const start = idx * chunkSec;
        const end = (idx + 1) * chunkSec;
        sb.remove(start, end);
        await this.waitForUpdateEnd(sb);
        this.appendedSet.delete(idx);
      } catch {
        break;
      }
    }
  }

  private async appendSingleChunk(
    sb: SourceBuffer,
    session: AeCacheSessionPayload,
    idx: number
  ): Promise<boolean> {
    const resp = await fetch(`${session.chunkBaseUrl}/${idx}`);
    if (!resp.ok || this.disposed) return false;
    const buf = await resp.arrayBuffer();
    if (this.disposed || this.sourceBuffer !== sb) return false;

    const start = idx * session.chunkSec;
    const end = Math.min(session.durationSec + 0.5, (idx + 1) * session.chunkSec + 0.15);

    for (let attempt = 0; attempt < 2; attempt += 1) {
      await this.waitForUpdateEnd(sb);
      if (this.disposed || this.sourceBuffer !== sb) return false;
      try {
        sb.appendWindowStart = start;
        sb.appendWindowEnd = end;
        sb.timestampOffset = start;
        sb.appendBuffer(buf);
        await this.waitForUpdateEnd(sb);
        this.appendedSet.add(idx);
        return true;
      } catch (err) {
        if (err instanceof DOMException && err.name === "QuotaExceededError" && attempt === 0) {
          await this.evictDistantChunks(sb, this.focusChunk, session.chunkSec);
          continue;
        }
        return false;
      }
    }
    return false;
  }

  private async pump(): Promise<void> {
    if (this.disposed || !this.ready || !this.sourceBuffer || !this.session) return;
    if (this.pumping) {
      this.pumpAgain = true;
      return;
    }
    this.pumping = true;

    try {
      do {
        this.pumpAgain = false;
        const sb: SourceBuffer | null = this.sourceBuffer;
        const session: AeCacheSessionPayload | null = this.session;
        if (!sb || !session || this.disposed) break;

        const center = this.focusChunk;
        await this.evictDistantChunks(sb, center, session.chunkSec);

        const desired = [center, center + 1, center + 2, center - 1, center + 3].filter(
          (idx) =>
            idx >= 0 &&
            idx < session.totalChunks &&
            this.cachedSet.has(idx) &&
            !this.appendedSet.has(idx)
        );

        for (const idx of desired) {
          if (this.disposed || this.sourceBuffer !== sb) break;
          const ok = await this.appendSingleChunk(sb, session, idx);
          if (ok && this.waitingSeekSec !== null && this.video) {
            const targetChunk = Math.max(
              0,
              Math.min(
                session.totalChunks - 1,
                Math.floor(this.waitingSeekSec / session.chunkSec)
              )
            );
            if (targetChunk === idx) {
              const target = this.waitingSeekSec;
              this.waitingSeekSec = null;
              this.callbacks.onWaitingChunk(null);
              this.video.currentTime = target;
              this.callbacks.onSeekApplied(target);
              if (this.pendingAutoPlay) {
                this.pendingAutoPlay = false;
                void this.video.play().catch(() => {});
              }
            }
          }
          // Re-prioritize immediately if user dragged playhead elsewhere while fetching.
          if (this.focusChunk !== center) {
            this.pumpAgain = true;
            break;
          }
        }
      } while (this.pumpAgain && !this.disposed);
    } finally {
      this.pumping = false;
    }
  }
}

/** Merges sorted cached chunk indices into contiguous [startIdx, endIdx] ranges for lightweight timeline rendering. */
export function mergeCachedChunkSpans(
  indices: number[]
): Array<{ startIdx: number; endIdx: number }> {
  if (indices.length === 0) return [];
  const sorted = [...indices].sort((a, b) => a - b);
  const spans: Array<{ startIdx: number; endIdx: number }> = [];
  let start = sorted[0];
  let prev = sorted[0];
  for (let i = 1; i < sorted.length; i += 1) {
    const cur = sorted[i];
    if (cur <= prev + 1) {
      prev = cur;
    } else {
      spans.push({ startIdx: start, endIdx: prev });
      start = cur;
      prev = cur;
    }
  }
  spans.push({ startIdx: start, endIdx: prev });
  return spans;
}
