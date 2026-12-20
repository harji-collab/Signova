// Typed REST client for the SIGNOVA backend. All errors surface as ApiError with the backend's
// {error: {code, message, details}} envelope, so UI code can branch on `code`.
import type * as T from "./types";

const BASE: string = (import.meta.env.VITE_API_BASE as string | undefined) || "";

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public details?: unknown,
  ) {
    super(message);
  }
}

async function request<R>(
  path: string,
  init: RequestInit & { timeoutMs?: number } = {},
): Promise<R> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), init.timeoutMs ?? 30_000);
  let res: Response;
  try {
    res = await fetch(BASE + path, {
      ...init,
      signal: init.signal ?? ctrl.signal,
    });
  } catch (e) {
    throw new ApiError(
      0,
      (e as Error).name === "AbortError" ? "TIMEOUT" : "NETWORK_ERROR",
      "Backend unreachable. Start the SIGNOVA backend on port 8000.",
    );
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    let body: T.ApiErrorBody | null = null;
    try {
      body = await res.json();
    } catch {
      /* non-JSON */
    }
    throw new ApiError(
      res.status,
      body?.error?.code ?? "HTTP_ERROR",
      body?.error?.message ?? res.statusText,
      body?.error?.details,
    );
  }
  const type = res.headers.get("content-type") ?? "";
  return (type.includes("application/json") ? res.json() : res.blob()) as Promise<R>;
}

const json = (
  method: string,
  body?: unknown,
  timeoutMs?: number,
): RequestInit & { timeoutMs?: number } => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
  timeoutMs,
});

export const api = {
  // system
  health: () => request<T.HealthResponse>("/api/health"),
  systemStatus: () => request<T.SystemStatusResponse>("/api/system/status"),

  // vocabulary
  vocabulary: () => request<T.VocabularyResponse>("/api/vocabulary"),
  addSign: (body: T.AddSignRequest) =>
    request<T.VocabularyEntry>("/api/vocabulary", json("POST", body)),
  validateSign: (gloss: string, body: T.ValidateSignRequest) =>
    request<T.VocabularyEntry>(
      `/api/vocabulary/${encodeURIComponent(gloss)}/validation`,
      json("POST", body),
    ),

  // recognition & models
  predict: (body: T.PredictRequest) =>
    request<T.Prediction>("/api/recognition/predict", json("POST", body)),
  models: () => request<T.ModelsResponse>("/api/models"),
  getModel: (id: string) =>
    request<T.ModelVersion>(`/api/models/${encodeURIComponent(id)}`),
  deployModel: (id: string, notes = "") =>
    request<T.ModelVersion>(
      `/api/models/${encodeURIComponent(id)}/deploy`,
      json("POST", { confirm: true, notes }),
    ),
  rollbackModel: (kind: T.ModelKind) =>
    request<T.ModelVersion>(`/api/models/rollback/${kind}`, json("POST")),
  evaluation: (params: { model_id?: string; kind?: T.ModelKind }) => {
    const qs = new URLSearchParams(
      Object.entries(params)
        .filter(([, v]) => v !== undefined)
        .map(([k, v]) => [k, String(v)]),
    );
    return request<T.EvaluationMetrics>(`/api/evaluation/metrics?${qs}`);
  },

  // datasets & training
  createSample: (body: T.SampleCreateRequest) =>
    request<T.Sample>("/api/datasets/samples", json("POST", body)),
  listSamples: (
    q: { label?: string; kind?: T.ModelKind; signer_id?: string; limit?: number; offset?: number } = {},
  ) =>
    request<T.SampleListResponse>(
      `/api/datasets/samples?${new URLSearchParams(
        Object.entries(q)
          .filter(([, v]) => v !== undefined)
          .map(([k, v]) => [k, String(v)]),
      )}`,
    ),
  getSample: (id: string) =>
    request<T.SampleDetailResponse>(`/api/datasets/samples/${encodeURIComponent(id)}`),
  deleteSample: (id: string) =>
    request<{ ok: boolean }>(`/api/datasets/samples/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  datasetStatistics: (minSamplesPerClass = 10) =>
    request<T.DatasetStatistics>(
      `/api/datasets/statistics?min_samples_per_class=${minSamplesPerClass}`,
    ),
  datasetVersions: () => request<T.DatasetVersion[]>("/api/datasets/versions"),
  createDatasetVersion: (note = "", labels?: string[]) =>
    request<T.DatasetVersion>(
      "/api/datasets/versions",
      json("POST", { note, ...(labels ? { labels } : {}) }),
    ),
  startTraining: (body: T.TrainingStartRequest) =>
    request<T.TrainingJob>("/api/training/start", json("POST", body)),
  trainingStatus: () => request<T.TrainingStatusResponse>("/api/training/status"),
  cancelTraining: () => request<T.TrainingJob>("/api/training/cancel", json("POST")),

  // imported image datasets (bulk import -> MediaPipe landmarks -> static MLP)
  imageDatasets: (minSamplesPerClass = 10) =>
    request<T.ImageDataset[]>(`/api/datasets/images?min_samples_per_class=${minSamplesPerClass}`),
  imageDataset: (id: string, minSamplesPerClass = 10) =>
    request<T.ImageDataset>(
      `/api/datasets/images/${encodeURIComponent(id)}?min_samples_per_class=${minSamplesPerClass}`,
    ),
  importImageDataset: (body: T.ImageImportRequest) =>
    request<T.ImageDataset>("/api/datasets/images/import", json("POST", body, 60_000)),
  imageDatasetRejected: (id: string, params: { category?: string; limit?: number; offset?: number } = {}) => {
    const qs = new URLSearchParams();
    if (params.category) qs.set("category", params.category);
    qs.set("limit", String(params.limit ?? 100));
    qs.set("offset", String(params.offset ?? 0));
    return request<T.RejectedImagesResponse>(
      `/api/datasets/images/${encodeURIComponent(id)}/rejected?${qs}`,
    );
  },
  cancelImageImport: (id: string) =>
    request<T.ImageDataset>(`/api/datasets/images/${encodeURIComponent(id)}/cancel`, json("POST")),
  deleteImageDataset: (id: string) =>
    request<{ ok: boolean }>(`/api/datasets/images/${encodeURIComponent(id)}`, { method: "DELETE" }),

  // translation & speech
  glossToText: (body: T.GlossToTextRequest) =>
    request<T.GlossToTextResponse>(
      "/api/translation/gloss-to-text",
      json("POST", body, 60_000),
    ),
  textToGloss: (body: T.TextToGlossRequest) =>
    request<T.TextToGlossResponse>(
      "/api/translation/text-to-gloss",
      json("POST", body, 60_000),
    ),
  transcribe: (audio: Blob, language: T.LanguageCode | "auto" = "en") => {
    const fd = new FormData();
    fd.append("file", audio, "speech.webm");
    fd.append("language", language);
    // first call may download/load the Whisper model -> generous timeout
    return request<T.TranscriptionResponse>("/api/speech/transcribe", {
      method: "POST",
      body: fd,
      timeoutMs: 300_000,
    });
  },
  synthesize: (text: string, language: T.LanguageCode = "en") =>
    request<Blob>("/api/speech/synthesize", json("POST", { text, language })),

  // sign assets
  signAssets: (q: { gloss?: string; status?: string } = {}) =>
    request<T.SignAssetListResponse>(
      `/api/sign-assets?${new URLSearchParams(
        Object.entries(q)
          .filter(([, v]) => v !== undefined && v !== "")
          .map(([k, v]) => [k, String(v)]),
      )}`,
    ),
  uploadSignAsset: (formData: FormData) =>
    request<T.SignAsset>("/api/sign-assets", {
      method: "POST",
      body: formData,
      timeoutMs: 120_000,
    }),
  validateSignAsset: (id: string, body: T.AssetValidationRequest) =>
    request<T.SignAsset>(
      `/api/sign-assets/${encodeURIComponent(id)}/validation`,
      json("POST", body),
    ),
  deleteSignAsset: (id: string) =>
    request<{ ok: boolean }>(`/api/sign-assets/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  syncSignAssets: () =>
    request<{ synced: number; skipped: number; errors: string[] }>(
      "/api/sign-assets/sync",
      json("POST"),
    ),

  // personalization & feedback
  user: (id = "local") =>
    request<T.UserProfile>(`/api/users/${encodeURIComponent(id)}`),
  updateUser: (body: T.UserProfileUpdate, id = "local") =>
    request<T.UserProfile>(`/api/users/${encodeURIComponent(id)}`, json("PUT", body)),
  calibrate: (frames: T.LandmarkFrame[], id = "local") =>
    request<{ user_id: string; calibration: T.CalibrationInfo }>(
      `/api/users/${encodeURIComponent(id)}/calibration`,
      json("POST", { frames }),
    ),
  submitFeedback: (body: T.FeedbackCreate) =>
    request<T.FeedbackItem>("/api/feedback", json("POST", body)),
  feedback: (status?: "pending" | "approved" | "rejected") =>
    request<{ items: T.FeedbackItem[]; total: number }>(
      `/api/feedback${status ? `?status=${status}` : ""}`,
    ),
  reviewFeedback: (id: string, body: T.FeedbackReviewRequest) =>
    request<T.FeedbackItem>(
      `/api/feedback/${encodeURIComponent(id)}/review`,
      json("POST", body),
    ),

  // adaptation & privacy
  adaptationStatus: () => request<T.AdaptationStatus>("/api/adaptation/status"),
  listLanguageExamples: (split?: "train" | "heldout") =>
    request<{ examples: T.LanguageExample[]; counts: Record<string, number> }>(
      `/api/adaptation/examples${split ? `?split=${split}` : ""}`,
    ),
  addLanguageExample: (body: T.LanguageExampleCreate) =>
    request<{ id: string; split: string; content_hash: string }>(
      "/api/adaptation/examples",
      json("POST", body),
    ),
  exportAdaptationDataset: () =>
    request<T.AdaptationExportResponse>("/api/adaptation/datasets/export", json("POST")),
  uploadAdaptationDataset: (body: T.AdaptationUploadRequest, userId = "local") =>
    request<T.AdaptationJob>(
      `/api/adaptation/datasets/upload?user_id=${encodeURIComponent(userId)}`,
      json("POST", body, 120_000),
    ),
  refreshAdaptationJob: (id: string) =>
    request<T.AdaptationJob>(
      `/api/adaptation/jobs/${encodeURIComponent(id)}/refresh`,
      json("POST"),
    ),
  evaluateAdaptation: (body: T.LanguageEvalRequest) =>
    request<T.LanguageEvalResponse>(
      "/api/adaptation/evaluate",
      json("POST", body, 180_000),
    ),
  privacySummary: () => request<T.PrivacySummary>("/api/privacy/summary"),
  deleteData: (scope: T.DeleteScope, user_id?: string) =>
    request<{ deleted: Record<string, number> }>(
      "/api/privacy/delete",
      json("POST", { scope, user_id, confirm: "DELETE" }),
    ),
};

/** Absolute URL for a backend-relative media path such as /media/signs/... */
export const mediaUrl = (path: string) => BASE + path;
