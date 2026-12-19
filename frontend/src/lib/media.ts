// Single-owner camera / microphone manager.
// Guarantees: at most ONE camera stream exists app-wide; tracks are stopped on release,
// on page hide/unload, and when a new owner takes over. Permission and device errors are
// mapped to stable codes so the UI can show clear guidance.

export type MediaErrorCode =
  | "PERMISSION_DENIED"
  | "NO_DEVICE"
  | "DEVICE_BUSY"
  | "INSECURE_CONTEXT"
  | "UNSUPPORTED"
  | "UNKNOWN";

export class MediaAccessError extends Error {
  constructor(
    public code: MediaErrorCode,
    message: string,
  ) {
    super(message);
  }
}

export interface MediaDevicesSnapshot {
  supported: boolean;
  secureContext: boolean;
  cameras: MediaDeviceInfo[];
  microphones: MediaDeviceInfo[];
}

function mapError(e: unknown, kind: "camera" | "microphone"): MediaAccessError {
  const name = (e as DOMException)?.name ?? "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return new MediaAccessError(
      "PERMISSION_DENIED",
      `${kind} permission was denied. Allow access in the browser's site settings.`,
    );
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return new MediaAccessError("NO_DEVICE", `No ${kind} was found.`);
  }
  if (name === "NotReadableError" || name === "AbortError") {
    return new MediaAccessError(
      "DEVICE_BUSY",
      `The ${kind} is in use by another application.`,
    );
  }
  return new MediaAccessError(
    "UNKNOWN",
    `Could not start the ${kind}: ${name || String(e)}`,
  );
}

function ensureSupported() {
  if (!window.isSecureContext) {
    throw new MediaAccessError(
      "INSECURE_CONTEXT",
      "Camera and microphone access require https or http://localhost.",
    );
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new MediaAccessError(
      "UNSUPPORTED",
      "This browser does not support camera/microphone access.",
    );
  }
}

class MediaManager {
  private camera: MediaStream | null = null;
  private cameraOwner: string | null = null;
  private cameraDeviceId: string | undefined;
  private mic: MediaStream | null = null;
  private listeners = new Set<() => void>();

  constructor() {
    const releaseAll = () => this.releaseAll();
    window.addEventListener("pagehide", releaseAll);
    window.addEventListener("beforeunload", releaseAll);
  }

  /** Safely enumerate available camera and microphone devices without opening streams. */
  async enumerateDevices(): Promise<MediaDevicesSnapshot> {
    const supported = Boolean(navigator.mediaDevices?.enumerateDevices);
    const secureContext = Boolean(window.isSecureContext);
    if (!supported) {
      return { supported: false, secureContext, cameras: [], microphones: [] };
    }
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return {
        supported: true,
        secureContext,
        cameras: devices.filter((d) => d.kind === "videoinput"),
        microphones: devices.filter((d) => d.kind === "audioinput"),
      };
    } catch {
      return { supported, secureContext, cameras: [], microphones: [] };
    }
  }

  /** Acquire the camera for `owner`. Any previous owner or mismatched device is released first. */
  async acquireCamera(
    owner: string,
    constraints: MediaTrackConstraints = {},
  ): Promise<MediaStream> {
    ensureSupported();
    const requestedDevice =
      typeof constraints.deviceId === "string"
        ? constraints.deviceId
        : (constraints.deviceId as { exact?: string } | undefined)?.exact;

    if (
      this.camera &&
      this.cameraOwner === owner &&
      this.camera.active &&
      this.cameraDeviceId === requestedDevice
    ) {
      return this.camera;
    }

    this.releaseCamera();
    try {
      const videoConstraints: MediaTrackConstraints = {
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30, max: 30 },
        ...constraints,
      };
      if (!requestedDevice && !videoConstraints.facingMode) {
        videoConstraints.facingMode = "user";
      }
      this.camera = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
    } catch (e) {
      throw mapError(e, "camera");
    }
    this.cameraOwner = owner;
    this.cameraDeviceId = requestedDevice;
    this.camera.getVideoTracks()[0]?.addEventListener("ended", () => this.releaseCamera());
    this.emit();
    return this.camera;
  }

  releaseCamera(owner?: string) {
    if (owner && owner !== this.cameraOwner) return;
    this.camera?.getTracks().forEach((t) => t.stop());
    this.camera = null;
    this.cameraOwner = null;
    this.cameraDeviceId = undefined;
    this.emit();
  }

  async acquireMicrophone(deviceId?: string): Promise<MediaStream> {
    ensureSupported();
    if (this.mic?.active && !deviceId) return this.mic;
    this.releaseMicrophone();
    try {
      const audioConstraints: MediaTrackConstraints = {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
      };
      this.mic = await navigator.mediaDevices.getUserMedia({
        audio: audioConstraints,
        video: false,
      });
    } catch (e) {
      throw mapError(e, "microphone");
    }
    this.mic.getAudioTracks()[0]?.addEventListener("ended", () => this.releaseMicrophone());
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

  get activeOwner() {
    return this.cameraOwner;
  }
  get cameraActive() {
    return !!this.camera?.active;
  }
  get micActive() {
    return !!this.mic?.active;
  }
  subscribe(fn: () => void) {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }
  private emit() {
    this.listeners.forEach((fn) => fn());
  }
}

export const media = new MediaManager();
