import { useCallback, useEffect, useRef, useState } from "react";
import { LandmarkExtractor, type ExtractorOptions } from "./landmarks";
import { media, MediaAccessError } from "./media";
import type { LandmarkFrame } from "./types";

let sharedExtractor: Promise<LandmarkExtractor> | null = null;
function getExtractor(opts: ExtractorOptions) {
  // MediaPipe models are loaded once per page load and reused across pages.
  if (!sharedExtractor) sharedExtractor = LandmarkExtractor.create(opts).catch((e) => { sharedExtractor = null; throw e; });
  return sharedExtractor;
}

/**
 * Owns the camera + MediaPipe loop for one page. Calls `onFrame` at most `fps` times per second.
 * Camera is released on stop() and automatically on unmount (page change).
 */
export function useLandmarkStream(owner: string, onFrame: (f: LandmarkFrame) => void, fps = 30,
                                  opts: ExtractorOptions = {}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [running, setRunning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastFrame, setLastFrame] = useState<LandmarkFrame | null>(null);
  const raf = useRef<number>();
  const cb = useRef(onFrame);
  cb.current = onFrame;

  const stop = useCallback(() => {
    if (raf.current) cancelAnimationFrame(raf.current);
    raf.current = undefined;
    media.releaseCamera(owner);
    if (videoRef.current) videoRef.current.srcObject = null;
    setRunning(false);
  }, [owner]);

  const start = useCallback(async () => {
    setError(null);
    setLoading(true);
    try {
      const [extractor, stream] = await Promise.all([getExtractor(opts), media.acquireCamera(owner)]);
      const video = videoRef.current;
      if (!video) throw new Error("video element not mounted");
      video.srcObject = stream;
      await video.play();
      setRunning(true);
      let last = 0;
      let uiTick = 0;
      const loop = (now: number) => {
        raf.current = requestAnimationFrame(loop);
        if (now - last < 1000 / fps) return; // throttle inference
        last = now;
        const f = extractor.extract(video, performance.now());
        if (!f) return;
        cb.current(f);
        if (++uiTick % 3 === 0) setLastFrame(f); // keep React re-renders cheap
      };
      raf.current = requestAnimationFrame(loop);
    } catch (e) {
      stop();
      setError(e instanceof MediaAccessError ? e.message : `Landmark extraction failed to start: ${(e as Error).message}`);
    } finally {
      setLoading(false);
    }
  }, [owner, fps, opts, stop]);

  useEffect(() => stop, [stop]); // release camera on unmount / page change
  useEffect(() => {
    const onHide = () => document.visibilityState === "hidden" && stop();
    document.addEventListener("visibilitychange", onHide);
    return () => document.removeEventListener("visibilitychange", onHide);
  }, [stop]);

  return { videoRef, start, stop, running, loading, error, lastFrame };
}
