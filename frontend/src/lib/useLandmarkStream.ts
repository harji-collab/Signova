import { useCallback, useEffect, useRef, useState } from "react";
import { LandmarkExtractor, type ExtractorOptions } from "./landmarks";
import { media, MediaAccessError } from "./media";
import type { LandmarkFrame } from "./types";

let sharedExtractor: Promise<LandmarkExtractor> | null = null;
function getExtractor(opts: ExtractorOptions) {
  // MediaPipe models are loaded once per page load and reused across pages.
  if (!sharedExtractor) {
    sharedExtractor = LandmarkExtractor.create(opts).catch((e) => {
      sharedExtractor = null;
      throw e;
    });
  }
  return sharedExtractor;
}

export interface LandmarkStreamOptions extends ExtractorOptions {
  deviceId?: string;
}

/**
 * Owns the camera + MediaPipe loop for one page. Calls `onFrame` at most `fps` times per second.
 * Camera is released on stop(), when tab is hidden, and automatically on unmount (page change).
 */
export function useLandmarkStream(
  owner: string,
  onFrame: (f: LandmarkFrame) => void,
  fps = 30,
  opts: LandmarkStreamOptions = {},
) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [running, setRunning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastFrame, setLastFrame] = useState<LandmarkFrame | null>(null);
  const raf = useRef<number>();
  const startingRef = useRef(false);
  const cb = useRef(onFrame);
  cb.current = onFrame;

  const stop = useCallback(() => {
    if (raf.current) cancelAnimationFrame(raf.current);
    raf.current = undefined;
    media.releaseCamera(owner);
    if (videoRef.current) videoRef.current.srcObject = null;
    setRunning(false);
  }, [owner]);

  const start = useCallback(
    async (overrideDeviceId?: string) => {
      if (startingRef.current) return;
      startingRef.current = true;
      setError(null);
      setLoading(true);
      try {
        const deviceId = overrideDeviceId ?? opts.deviceId;
        const constraints: MediaTrackConstraints = deviceId
          ? { deviceId: { exact: deviceId } }
          : {};
        const [extractor, stream] = await Promise.all([
          getExtractor({
            useFace: opts.useFace,
            usePose: opts.usePose,
            delegate: opts.delegate,
          }),
          media.acquireCamera(owner, constraints),
        ]);
        const video = videoRef.current;
        if (!video) throw new Error("video element not mounted");
        video.srcObject = stream;
        await video.play();
        setRunning(true);
        let last = 0;
        let uiTick = 0;
        if (raf.current) cancelAnimationFrame(raf.current);
        const loop = (now: number) => {
          raf.current = requestAnimationFrame(loop);
          if (now - last < 1000 / fps) return; // throttle inference
          last = now;
          const f = extractor.extract(video, performance.now());
          if (!f) return;
          cb.current(f);
          if (++uiTick % 2 === 0) setLastFrame(f);
        };
        raf.current = requestAnimationFrame(loop);
      } catch (e) {
        stop();
        setError(
          e instanceof MediaAccessError
            ? e.message
            : `Landmark extraction failed to start: ${(e as Error).message}`,
        );
      } finally {
        startingRef.current = false;
        setLoading(false);
      }
    },
    [owner, fps, opts.useFace, opts.usePose, opts.delegate, opts.deviceId, stop],
  );

  useEffect(() => stop, [stop]); // release camera on unmount / page change
  useEffect(() => {
    const onHide = () => {
      if (document.visibilityState === "hidden") stop();
    };
    document.addEventListener("visibilitychange", onHide);
    return () => document.removeEventListener("visibilitychange", onHide);
  }, [stop]);

  return { videoRef, start, stop, running, loading, error, lastFrame };
}
