// Single-owner camera / microphone manager.
// Guarantees: at most ONE camera stream exists app-wide; tracks are stopped on release,
// on page hide/unload, and when a new owner takes over. Permission and device errors are
// mapped to stable codes so the UI can show clear guidance.

export type MediaErrorCode =
  | "PERMISSION_DENIED" | "NO_DEVICE" | "DEVICE_BUSY" | "INSECURE_CONTEXT" | "UNSUPPORTED" | "UNKNOWN";

export class MediaAccessError extends Error {
  constructor(public code: MediaErrorCode, message: string) { super(message); }
}

function mapError(e: unknown, kind: "camera" | "microphone"): MediaAccessError {
  const name = (e as DOMException)?.name ?? "";
  if (name === "NotAllowedError" || name === "SecurityError")
    return new MediaAccessError("PERMISSION_DENIED", `${kind} permission was denied. Allow access in the browser's site settings.`);
  if (name === "NotFoundError" || name === "OverconstrainedError")
    return new MediaAccessError("NO_DEVICE", `No ${kind} was found.`);
  if (name === "NotReadableError" || name === "AbortError")
    return new MediaAccessError("DEVICE_BUSY", `The ${kind} is in use by another application.`);
  return new MediaAccessError("UNKNOWN", `Could not start the ${kind}: ${name || String(e)}`);
}

function ensureSupported() {
  if (!window.isSecureContext)
    throw new MediaAccessError("INSECURE_CONTEXT", "Camera/microphone require https or http://localhost.");
  if (!navigator.mediaDevices?.getUserMedia)
    throw new MediaAccessError("UNSUPPORTED", "This browser does not support camera/microphone access.");
}

class MediaManager {
  private camera: MediaStream | null = null;
  private cameraOwner: string | null = null;
  private mic: MediaStream | null = null;
  private listeners = new Set<() => void>();

  constructor() {
    const releaseAll = () => this.releaseAll();
    window.addEventListener("pagehide", releaseAll);
    window.addEventListener("beforeunload", releaseAll);
  }

  /** Acquire the camera for `owner`. A previous owner is released first (single session). */
  async acquireCamera(owner: string, constraints: MediaTrackConstraints = {}): Promise<MediaStream> {
    ensureSupported();
    if (this.camera && this.cameraOwner === owner && this.camera.active) return this.camera;
    this.releaseCamera();
    try {
      this.camera = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 }, facingMode: "user", ...constraints },
        audio: false,
      });
    } catch (e) {
      throw mapError(e, "camera");
    }
    this.cameraOwner = owner;
    this.camera.getVideoTracks()[0]?.addEventListener("ended", () => this.releaseCamera());
    this.emit();
    return this.camera;
  }

  releaseCamera(owner?: string) {
    if (owner && owner !== this.cameraOwner) return;
    this.camera?.getTracks().forEach((t) => t.stop());
    this.camera = null;
    this.cameraOwner = null;
    this.emit();
  }

  async acquireMicrophone(): Promise<MediaStream> {
    ensureSupported();
    if (this.mic?.active) return this.mic;
    try {
      this.mic = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        video: false,
      });
    } catch (e) {
      throw mapError(e, "microphone");
    }
    this.emit();
    return this.mic;
  }

  releaseMicrophone() {
    this.mic?.getTracks().forEach((t) => t.stop());
    this.mic = null;
    this.emit();
  }

  releaseAll() {
    this.releaseCamera();
    this.releaseMicrophone();
  }

  get cameraActive() { return !!this.camera?.active; }
  get micActive() { return !!this.mic?.active; }
  subscribe(fn: () => void) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  private emit() { this.listeners.forEach((fn) => fn()); }
}

export const media = new MediaManager();
