// Typed REST client for the SIGNOVA backend. All errors surface as ApiError with the backend's
// {error: {code, message, details}} envelope, so UI code can branch on `code`.
import type * as T from "./types";

const BASE: string = (import.meta.env.VITE_API_BASE as string | undefined) || "";

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string, public details?: unknown) {
    super(message);
  }
}

async function request<R>(path: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<R> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), init.timeoutMs ?? 30_000);
  let res: Response;
  try {
    res = await fetch(BASE + path, { ...init, signal: init.signal ?? ctrl.signal });
  } catch (e) {
    throw new ApiError(0, (e as Error).name === "AbortError" ? "TIMEOUT" : "NETWORK_ERROR",
      "Backend unreachable. Is the SIGNOVA backend running on port 8000?");
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    let body: T.ApiErrorBody | null = null;
    try { body = await res.json(); } catch { /* non-JSON */ }
    throw new ApiError(res.status, body?.error?.code ?? "HTTP_ERROR", body?.error?.message ?? res.statusText,
      body?.error?.details);
  }
  const type = res.headers.get("content-type") ?? "";
  return (type.includes("application/json") ? res.json() : res.blob()) as Promise<R>;
}

const json = (method: string, body?: unknown, timeoutMs?: number): RequestInit & { timeoutMs?: number } => ({
  method, headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body), timeoutMs,
});

export const api = {
  // system
  health: () => request<T.HealthResponse>("/api/health"),
  systemStatus: () => request<T.SystemStatusResponse>("/api/system/status"),

  // vocabulary
  vocabulary: () => request<T.VocabularyResponse>("/api/vocabulary"),
  validateSign: (gloss: string, body: T.ValidateSignRequest) =>
    request<T.VocabularyEntry>(`/api/vocabulary/${encodeURIComponent(gloss)}/validation`, json("POST", body)),

  // recognition & models
  predict: (body: T.PredictRequest) => request<T.Prediction>("/api/recognition/predict", json("POST", body)),
  models: () => request<T.ModelsResponse>("/api/models"),
  deployModel: (id: string, notes = "") =>
    request<T.ModelVersion>(`/api/models/${encodeURIComponent(id)}/deploy`, json("POST", { confirm: true, notes })),
  rollbackModel: (kind: T.ModelKind) => request<T.ModelVersion>(`/api/models/rollback/${kind}`, json("POST")),
  evaluation: (params: { model_id?: string; kind?: T.ModelKind }) =>
    request<T.EvaluationMetrics>(`/api/evaluation/metrics?${new URLSearchParams(params as Record<string, string>)}`),

  // datasets & training
  createSample: (body: T.SampleCreateRequest) => request<T.Sample>("/api/datasets/samples", json("POST", body)),
  listSamples: (q: { label?: string; kind?: T.ModelKind; signer_id?: string; limit?: number } = {}) =>
    request<T.SampleListResponse>(`/api/datasets/samples?${new URLSearchParams(
      Object.entries(q).filter(([, v]) => v !== undefined).map(([k, v]) => [k, String(v)]))}`),
  getSample: (id: string) => request<T.SampleDetailResponse>(`/api/datasets/samples/${id}`),
  deleteSample: (id: string) => request<{ ok: boolean }>(`/api/datasets/samples/${id}`, { method: "DELETE" }),
  datasetStatistics: (minSamplesPerClass = 10) =>
    request<T.DatasetStatistics>(`/api/datasets/statistics?min_samples_per_class=${minSamplesPerClass}`),
  datasetVersions: () => request<T.DatasetVersion[]>("/api/datasets/versions"),
  createDatasetVersion: (note = "") => request<T.DatasetVersion>("/api/datasets/versions", json("POST", { note })),
  startTraining: (body: T.TrainingStartRequest) => request<T.TrainingJob>("/api/training/start", json("POST", body)),
  trainingStatus: () => request<T.TrainingStatusResponse>("/api/training/status"),
  cancelTraining: () => request<T.TrainingJob>("/api/training/cancel", json("POST")),

  // translation & speech
  glossToText: (body: T.GlossToTextRequest) =>
    request<T.GlossToTextResponse>("/api/translation/gloss-to-text", json("POST", body, 60_000)),
  textToGloss: (body: T.TextToGlossRequest) =>
    request<T.TextToGlossResponse>("/api/translation/text-to-gloss", json("POST", body, 60_000)),
  transcribe: (audio: Blob, language: T.LanguageCode | "auto" = "en") => {
    const fd = new FormData();
    fd.append("file", audio, "speech.webm");
    fd.append("language", language);
    // first call may download/load the Whisper model -> generous timeout
    return request<T.TranscriptionResponse>("/api/speech/transcribe", { method: "POST", body: fd, timeoutMs: 300_000 });
  },
  synthesize: (text: string, language: T.LanguageCode = "en") =>
    request<Blob>("/api/speech/synthesize", json("POST", { text, language })),

  // sign assets
  signAssets: (q: { gloss?: string; status?: string } = {}) =>
    request<T.SignAssetListResponse>(`/api/sign-assets?${new URLSearchParams(q as Record<string, string>)}`),

  // personalization & feedback
  user: (id = "local") => request<T.UserProfile>(`/api/users/${id}`),
  updateUser: (body: T.UserProfileUpdate, id = "local") => request<T.UserProfile>(`/api/users/${id}`, json("PUT", body)),
  calibrate: (frames: T.LandmarkFrame[], id = "local") =>
    request<{ user_id: string; calibration: Record<string, unknown> }>(`/api/users/${id}/calibration`, json("POST", { frames })),
  submitFeedback: (body: T.FeedbackCreate) => request<T.FeedbackItem>("/api/feedback", json("POST", body)),
  feedback: (status?: "pending" | "approved" | "rejected") =>
    request<{ items: T.FeedbackItem[]; total: number }>(`/api/feedback${status ? `?status=${status}` : ""}`),
  reviewFeedback: (id: string, decision: "approve" | "reject", note = "") =>
    request<T.FeedbackItem>(`/api/feedback/${id}/review`, json("POST", { decision, note })),

  // adaptation & privacy
  adaptationStatus: () => request<T.AdaptationStatus>("/api/adaptation/status"),
  privacySummary: () => request<T.PrivacySummary>("/api/privacy/summary"),
  deleteData: (scope: T.DeleteScope, user_id?: string) =>
    request<{ deleted: Record<string, number> }>("/api/privacy/delete", json("POST", { scope, user_id, confirm: "DELETE" })),
};

/** Absolute URL for a backend-relative media path such as /media/signs/... */
export const mediaUrl = (path: string) => BASE + path;
