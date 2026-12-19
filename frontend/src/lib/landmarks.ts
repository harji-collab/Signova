// In-browser MediaPipe landmark extraction. Camera frames never leave the browser:
// only the resulting landmark coordinates are produced here.
import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
  type NormalizedLandmark,
} from "@mediapipe/tasks-vision";
import type { LandmarkFrame, Point3, Point4 } from "./types";

// Must match ml/preprocessing/landmarks.py FACE_SUBSET.
export const FACE_SUBSET = [1, 152, 10, 33, 133, 362, 263, 61, 291, 13, 14, 70, 105, 300, 334, 234, 454];

const LOCAL_WASM = "/mediapipe/wasm"; // copied by scripts/copy-mediapipe-wasm.mjs (offline)
const CDN_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const MODEL_FILES = {
  hand: "hand_landmarker.task",
  pose: "pose_landmarker_lite.task",
  face: "face_landmarker.task",
};
const MODEL_CDN = {
  hand: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
  pose: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
  face: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
};

export interface ExtractorOptions {
  useFace?: boolean;
  usePose?: boolean;
  delegate?: "GPU" | "CPU";
}

async function exists(url: string): Promise<boolean> {
  try {
    const r = await fetch(url, { method: "HEAD" });
    return r.ok && !(r.headers.get("content-type") ?? "").includes("text/html");
  } catch {
    return false;
  }
}

async function modelUrl(kind: keyof typeof MODEL_FILES): Promise<string> {
  const local = `/mediapipe/models/${MODEL_FILES[kind]}`; // scripts/download_assets.py (offline)
  return (await exists(local)) ? local : MODEL_CDN[kind];
}

const r4 = (v: number) => Math.round(v * 1e4) / 1e4;
const p3 = (l: NormalizedLandmark): Point3 => [r4(l.x), r4(l.y), r4(l.z)];
const p4 = (l: NormalizedLandmark): Point4 => [r4(l.x), r4(l.y), r4(l.z), r4(l.visibility ?? 1)];

export class LandmarkExtractor {
  private hand?: HandLandmarker;
  private pose?: PoseLandmarker;
  private face?: FaceLandmarker;
  private lastTs = -1;
  readonly opts: Required<ExtractorOptions>;

  private constructor(opts: ExtractorOptions) {
    this.opts = { useFace: opts.useFace ?? true, usePose: opts.usePose ?? true, delegate: opts.delegate ?? "GPU" };
  }

  static async create(opts: ExtractorOptions = {}): Promise<LandmarkExtractor> {
    const ex = new LandmarkExtractor(opts);
    const wasmBase = (await exists(`${LOCAL_WASM}/vision_wasm_internal.js`)) ? LOCAL_WASM : CDN_WASM;
    const fileset = await FilesetResolver.forVisionTasks(wasmBase);
    const delegate = ex.opts.delegate;
    const make = async <T>(fn: (d: "GPU" | "CPU") => Promise<T>): Promise<T> => {
      try { return await fn(delegate); } catch { return await fn("CPU"); } // GPU optional
    };
    ex.hand = await make(async (d) => HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: await modelUrl("hand"), delegate: d },
      runningMode: "VIDEO", numHands: 2,
      minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    }));
    if (ex.opts.usePose) ex.pose = await make(async (d) => PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: await modelUrl("pose"), delegate: d }, runningMode: "VIDEO", numPoses: 1,
    }));
    if (ex.opts.useFace) ex.face = await make(async (d) => FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: await modelUrl("face"), delegate: d }, runningMode: "VIDEO", numFaces: 1,
    }));
    return ex;
  }

  /**
   * Extract one frame from an UNMIRRORED video element (mirror only the on-screen display with CSS).
   * Handedness: each detected hand is assigned to the signer's left/right by proximity to the
   * pose wrists (pose landmarks 15 = signer's left wrist, 16 = right wrist). Without pose, MediaPipe's
   * handedness label is used and swapped, because the classifier assumes a mirrored (selfie) image
   * while we feed the raw camera image.
   */
  extract(video: HTMLVideoElement, timestampMs: number): LandmarkFrame | null {
    if (!this.hand || video.readyState < 2) return null;
    const ts = Math.max(Math.round(timestampMs), this.lastTs + 1); // MediaPipe requires increasing timestamps
    this.lastTs = ts;
    const handRes = this.hand.detectForVideo(video, ts);
    const poseRes = this.pose?.detectForVideo(video, ts);
    const faceRes = this.face?.detectForVideo(video, ts);
    const pose = poseRes?.landmarks?.[0];
    const frame: LandmarkFrame = {
      t: ts,
      left_hand: null,
      right_hand: null,
      pose: pose ? pose.map(p4) : null,
      face: faceRes?.faceLandmarks?.[0] ? FACE_SUBSET.map((i) => p3(faceRes.faceLandmarks[0][i])) : null,
    };
    handRes.landmarks.forEach((lm, i) => {
      const side = this.resolveSide(lm, handRes.handedness[i]?.[0]?.categoryName, pose);
      const pts = lm.map(p3);
      if (side === "left" && !frame.left_hand) frame.left_hand = pts;
      else if (side === "right" && !frame.right_hand) frame.right_hand = pts;
      else if (!frame.left_hand) frame.left_hand = pts;
      else if (!frame.right_hand) frame.right_hand = pts;
    });
    return frame;
  }

  private resolveSide(hand: NormalizedLandmark[], label: string | undefined, pose?: NormalizedLandmark[]):
    "left" | "right" {
    if (pose && (pose[15]?.visibility ?? 0) > 0.3 && (pose[16]?.visibility ?? 0) > 0.3) {
      const w = hand[0];
      const d = (p: NormalizedLandmark) => Math.hypot(p.x - w.x, p.y - w.y);
      return d(pose[15]) < d(pose[16]) ? "left" : "right";
    }
    // MediaPipe labels assume a mirrored image; our input is unmirrored -> swap.
    return label === "Left" ? "right" : "left";
  }

  close() {
    this.hand?.close();
    this.pose?.close();
    this.face?.close();
    this.hand = this.pose = this.face = undefined;
  }
}
