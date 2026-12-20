// TypeScript mirrors of the backend Pydantic schemas (backend/app/schemas/*).
// Source of truth: docs/API_CONTRACT.md and the live OpenAPI document at /openapi.json.

export type LanguageCode = "en" | "ta";
export type ComponentState =
  | "ready"
  | "degraded"
  | "unavailable"
  | "disabled"
  | "untrained"
  | "not_configured"
  | "error";

export interface ApiErrorBody {
  error: { code: string; message: string; details: unknown };
}

// ---------- landmarks ----------
export type Point3 = [number, number, number];
export type Point4 = [number, number, number, number];

/** One frame of landmarks. left_hand/right_hand are the SIGNER'S anatomical hands. */
export interface LandmarkFrame {
  t: number; // ms
  left_hand: Point3[] | null; // 21 points
  right_hand: Point3[] | null; // 21 points
  pose: Point4[] | null; // 33 points [x,y,z,visibility]
  face: Point3[] | null; // 17-point FACE_SUBSET (or full 468/478 mesh)
}

// ---------- system ----------
export interface HealthResponse {
  status: "ok";
  app: string;
  version: string;
  time: string;
}

export interface ComponentStatus {
  name: string;
  state: ComponentState;
  detail: string;
  meta: Record<string, unknown>;
  setup_steps: string[];
}

export interface SystemStatusResponse {
  app?: string;
  version: string;
  env: string;
  hardware: {
    platform: string;
    python: string;
    torch_installed: boolean;
    torch_version: string | null;
    cuda_available: boolean;
    cuda_device: string | null;
    onnxruntime_providers: string[];
  };
  components: Record<string, ComponentStatus>;
  limitations: string[];
}

// ---------- vocabulary ----------
export interface ValidationRecord {
  status: "unvalidated" | "validated" | "rejected";
  validated_by: string | null;
  reference: string | null;
  validated_at: string | null;
  notes: string | null;
}

export interface VocabularyEntry {
  gloss: string;
  english: string;
  tamil: string | null;
  english_synonyms: string[];
  tamil_synonyms: string[];
  category: string | null;
  motion: "static" | "dynamic" | null;
  hands: "one" | "two" | null;
  uses_face: boolean | null;
  /** Exact English sentence spoken when this sign is recognised (null = never spoken automatically). */
  speech?: string | null;
  validation: ValidationRecord;
  usable: boolean;
  sample_count: number;
  validated_asset_count: number;
}

export interface VocabularyResponse {
  name: string;
  sign_language: string;
  version: number;
  notice: string;
  strict_mode: boolean;
  summary: {
    total: number;
    validated: number;
    unvalidated: number;
    rejected: number;
    usable: number;
    strict_mode: boolean;
  };
  entries: VocabularyEntry[];
}

export interface AddSignRequest {
  gloss: string;
  english: string;
  tamil?: string | null;
  english_synonyms?: string[];
  tamil_synonyms?: string[];
  category?: string | null;
  speech?: string | null;
}

export interface ValidateSignRequest {
  status: "validated" | "unvalidated" | "rejected";
  validated_by?: string;
  reference?: string;
  notes?: string;
  motion?: "static" | "dynamic";
  hands?: "one" | "two";
  uses_face?: boolean;
}

// ---------- recognition ----------
export type PredictionStatus = "accepted" | "uncertain" | "unknown" | "no_hands" | "model_unavailable";
export type ModelKind = "static" | "dynamic";

export interface Alternative {
  gloss: string;
  probability: number;
}

export interface Prediction {
  status: PredictionStatus;
  gloss: string | null;
  confidence: number | null;
  margin: number | null;
  alternatives: Alternative[];
  model_kind: ModelKind | null;
  model_id: string | null;
  reason: string;
  latency_ms: number | null;
}

export interface PredictRequest {
  frames: LandmarkFrame[];
  kind?: "static" | "dynamic" | "auto";
  user_id?: string;
}

export interface ModelVersion {
  id: string;
  kind: ModelKind;
  version: number;
  status: "candidate" | "deployed" | "archived" | "failed";
  created_at: string;
  dataset_version: string;
  labels: string[];
  feature_fingerprint: string;
  onnx_size_bytes: number | null;
  latency_ms_mean: number | null;
  temperature: number | null;
  metrics: {
    accuracy: number | null;
    macro_f1: number | null;
    macro_precision: number | null;
    macro_recall: number | null;
    signer_independent: boolean | null;
    test_samples: number | null;
  };
  deployed_at: string | null;
  notes: string;
  source?: "samples" | "images" | null;
  image_dataset?: string | null;
}

export interface ModelKindState {
  kind: ModelKind;
  state: "deployed" | "untrained" | "load_error";
  deployed: ModelVersion | null;
  detail: string;
  setup_steps: string[];
}

export interface ModelsResponse {
  static: ModelKindState;
  dynamic: ModelKindState;
  versions: ModelVersion[];
}

// ---------- WebSocket /ws/recognition ----------
export interface BufferToken {
  id: string;
  gloss: string;
  /** "auto": word break added when the hands were lowered after a fingerspelled word. */
  source: "recognized" | "confirmed" | "corrected" | "typed" | "auto";
  confidence: number | null;
  created_at: number;
}

export interface BufferSnapshot {
  tokens: BufferToken[];
  text_preview: string;
  can_undo: boolean;
}

export interface Candidate {
  id: string;
  status: "uncertain";
  gloss: string;
  confidence: number;
  alternatives: Alternative[];
  model_kind: ModelKind;
  created_at: number;
}

export interface TrackingStatus {
  state: "no_hands" | "tracking" | "holding" | "moving" | "resting";
  hands: ("left" | "right")[];
  fps: number;
  frames_received: number;
  frames_dropped: number;
  inference_count: number;
  models: Record<string, { state: string; model_id?: string; labels?: string[]; detail?: string }>;
}

export type ServerMessage =
  | {
      type: "session";
      session_id: string;
      user_id: string;
      models: TrackingStatus["models"];
      buffer: BufferSnapshot;
      candidates: Candidate[];
      auto_speak?: boolean;
    }
  | { type: "status"; status: TrackingStatus }
  | { type: "prediction"; prediction: Prediction; token_id?: string; candidate?: Candidate }
  | { type: "buffer"; buffer: BufferSnapshot }
  | { type: "candidates"; candidates: Candidate[] }
  | { type: "correction_recorded_locally"; predicted: string; corrected: string; token_id: string; hint: string }
  | { type: "notice"; code: string; message: string }
  | { type: "error"; code: string; message: string }
  | { type: "pong"; t: number | null }
  | { type: "closing"; code: number; reason: string }
  | { type: "configured"; camera_aspect: number; auto_speak: boolean }
  /** Automatic speech (sessions opened with ?speak=1): play once per utterance_id. */
  | {
      type: "speak";
      utterance_id: string;
      text: string;
      gloss: string | null;
      token_ids: string[];
      language: LanguageCode;
    };

export type ClientMessage =
  | { type: "frame"; frame: LandmarkFrame }
  | { type: "confirm"; candidate_id: string; gloss?: string }
  | { type: "dismiss"; candidate_id: string }
  | { type: "buffer"; op: "undo" | "clear" | "space" }
  | { type: "buffer"; op: "delete"; token_id: string }
  | { type: "buffer"; op: "replace"; token_id: string; gloss: string }
  | { type: "buffer"; op: "insert"; index: number; gloss: string }
  | { type: "buffer"; op: "append"; gloss: string }
  | { type: "reset" }
  | { type: "configure"; camera_aspect?: number; auto_speak?: boolean }
  | { type: "get_state" }
  | { type: "ping"; t?: number };

// ---------- datasets / training ----------
export interface SampleCreateRequest {
  label: string;
  kind: ModelKind;
  signer_id: string;
  frames: LandmarkFrame[];
  dominant_hand?: "right" | "left";
  session_id?: string;
  notes?: string;
}

export interface Sample {
  id: string;
  label: string;
  kind: ModelKind;
  signer_id: string;
  created_at: string;
  n_frames: number;
  hand_frames: number;
  duration_ms: number;
  source: string;
  dominant_hand: string;
  session_id: string | null;
  notes: string | null;
}

export interface SampleListResponse {
  samples: Sample[];
  total: number;
}

export interface SampleDetailResponse {
  sample: Sample;
  frames: LandmarkFrame[];
}

export interface KindReadiness {
  ready: boolean;
  trainable_labels: string[];
  reasons: string[];
}

export interface DatasetStatistics {
  total_samples: number;
  by_kind: Record<string, number>;
  signers: string[];
  labels: Record<string, { static: number; dynamic: number; total: number; signers: string[] }>;
  imbalance_ratio: number | null;
  versions: string[];
  readiness: Record<ModelKind, KindReadiness>;
  warnings: string[];
  min_samples_per_class: number;
}

export interface DatasetVersion {
  version: string;
  created_at: string;
  note: string;
  n_samples: number;
  label_counts: Record<string, number>;
}

export interface TrainingStartRequest {
  kind: ModelKind;
  /** "images" trains the static MLP on an imported image dataset (see ImageDataset). */
  source?: "samples" | "images";
  image_dataset?: string;
  dataset_version?: string;
  epochs?: number;
  /** early stopping: epochs without validation-loss improvement */
  patience?: number;
  seed?: number;
  learning_rate?: number;
  batch_size?: number;
  augment?: boolean;
  augment_copies?: number;
  min_samples_per_class?: number;
  device?: "cpu" | "cuda" | "auto";
}

export interface EpochRecord {
  epoch: number;
  train_loss: number;
  val_loss: number | null;
  train_accuracy: number | null;
  val_accuracy: number | null;
  val_macro_precision?: number | null;
  val_macro_recall?: number | null;
  val_macro_f1?: number | null;
  /** share of real one-hand detections of two-handed signs rejected as _NONE (validation) */
  val_none_recall?: number | null;
}

export interface TrainingJob {
  id: string;
  kind: ModelKind;
  dataset_version: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  params: Record<string, unknown>;
  created_at: string;
  finished_at: string | null;
  model_id: string | null;
  error: string | null;
  progress: {
    phase: string;
    epoch: number;
    epochs: number;
    message: string;
    history: EpochRecord[];
    best_val_accuracy: number | null;
  };
  log_tail: string[];
}

export interface TrainingStatusResponse {
  active: TrainingJob | null;
  recent: TrainingJob[];
}

export interface EvaluationComparison {
  deployed_model_id: string;
  shared_labels?: string[];
  samples?: number;
  candidate_accuracy?: number;
  deployed_accuracy?: number;
  note?: string;
  error?: string;
}

export interface EvaluationMetrics {
  model_id: string;
  kind: ModelKind;
  dataset_version: string;
  generated_at: string;
  split: Record<string, unknown>;
  metrics: Record<string, number | null>;
  per_class: { label: string; precision: number; recall: number; f1: number; support: number }[];
  confusion_matrix: { labels: string[]; matrix: number[][] };
  model_size_bytes: number;
  latency_ms: { mean: number; p50: number; p95: number; runs: number; provider: string };
  comparison: EvaluationComparison | null;
  warnings: string[];
  training_history?: EpochRecord[];
  training_seconds?: number | null;
  /** accept / uncertain / reject rates of the live decision rule (+ unknown-sign gate) on test data */
  live_decision_rule?: {
    with_ood_gate?: SelectiveReport;
    without_ood_gate?: SelectiveReport;
    rule?: Record<string, number>;
  } | null;
  /** other-source images, external_dev half only (the sealed half is never evaluated during training) */
  external_domain_shift?: ExternalDomainShift | null;
  /** real test images showing only one hand of a two-handed sign: should be rejected */
  incomplete_two_hand_detections?: (Partial<SelectiveReport> & { samples: number }) | null;
  /** accuracy / unknown-sign-gate acceptance on mirrored or re-viewed test landmarks */
  robustness?: Record<string, { accuracy: number | null; gate_accepts: number | null } | string | number> | null;
  /** signer-independent check on recorded Training Studio samples */
  recorded_signers?: {
    sign_samples: number;
    none_samples: number;
    overall?: SelectiveReport & { top1_accuracy?: number | null };
    none_accepted_as_sign_rate?: number | null;
    note?: string;
  } | null;
  unknown_sign_rejection?: Record<string, unknown> | null;
  augmentation?: Record<string, unknown> | null;
  excluded_classes?: string[];
}

export interface ExternalDomainShift {
  images: number;
  subset?: string;
  hands_detected?: number;
  accuracy_on_detected?: number | null;
  end_to_end_accuracy?: number | null;
  live_decision_rule?: SelectiveReport;
  possible_convention_conflicts?: { external_class: string; predicted_as: string; share: number }[];
  sealed_half?: { images: number; evaluated: boolean; how: string };
}

export interface SelectiveReport {
  samples: number;
  accepted_rate: number | null;
  accepted_precision: number | null;
  uncertain_rate: number | null;
  rejected_rate: number | null;
  wrong_and_accepted_rate: number | null;
}

// ---------- imported image datasets (/api/datasets/images) ----------
export interface ImageImportRequest {
  root_path: string;
  name?: string;
  mapping?: Record<string, string>;
  add_missing_signs?: boolean;
  min_detection_confidence?: number;
  upscale_to?: number;
  split_strategy?: "auto" | "signer" | "sequence" | "group";
  seed?: number;
  workers?: number;
}

export interface ImageClass {
  folder: string;
  gloss: string | null;
  english: string | null;
  mapping_source: string | null;
  usable: boolean;
  added_to_dictionary: boolean;
  reason: string;
  images: number;
  signer_dirs: string[];
  accepted_images: number | null;
  hands_detected: number | null;
  no_hand: number | null;
  incomplete: number | null;
  complete: number | null;
  two_hand_rate: number | null;
  hands: "one" | "two" | null;
  signers: string[];
  split: Record<string, number>;
}

export interface ImageDataset {
  id: string;
  name: string;
  root: string;
  status: "running" | "succeeded" | "failed" | "cancelled" | "interrupted";
  created_at: string;
  finished_at: string | null;
  progress: { phase: string; message: string; done: number; total: number; percent: number | null };
  settings: Record<string, unknown>;
  classes: ImageClass[];
  unmapped_folders: string[];
  totals: Record<string, number>;
  split: {
    strategy?: string;
    method?: string;
    signer_independent?: boolean;
    counts?: Record<string, number>;
    leakage_check?: {
      definition?: string;
      test_near_duplicate_of_train_fraction?: number;
      random_split_baseline_fraction?: number;
      note?: string;
    };
    fallback_reasons?: string[];
  } | null;
  warnings: string[];
  readiness: KindReadiness;
  error: string | null;
  log_tail: string[];
}

export interface RejectedImage {
  path: string;
  folder: string;
  gloss: string;
  category: string;
  severity: "rejected" | "flagged";
  reason: string;
}

export interface RejectedImagesResponse {
  items: RejectedImage[];
  total: number;
  by_category: Record<string, number>;
}

// ---------- translation / playback ----------
export interface GlossToTextRequest {
  glosses: string[];
  target_language?: LanguageCode;
  use_llm?: boolean;
}

export interface GlossToTextResponse {
  confirmed_glosses: string[];
  text: string;
  literal_text: string;
  target_language: LanguageCode;
  method: "llm" | "rule_based";
  is_inferred: boolean;
  llm_model: string | null;
  confidence: "high" | "medium" | "low" | null;
  notes: string | null;
  warnings: string[];
  latency_ms: number;
}

export interface PlaybackItem {
  index: number;
  kind: "sign" | "fingerspell_letter" | "text_fallback";
  gloss: string | null;
  label: string;
  source_text: string;
  asset_id: string | null;
  asset_url: string | null;
  asset_type: string | null;
  duration_ms: number;
  attribution: string | null;
  license: string | null;
  notice: string | null;
}

export interface PlaybackPlan {
  items: PlaybackItem[];
  total_duration_ms: number;
  has_fallbacks: boolean;
}

export interface GlossToken {
  source_text: string;
  gloss: string | null;
  kind: "sign" | "fingerspell" | "text_fallback";
  matched_by: "exact" | "synonym" | "lemma" | "phrase" | "llm" | null;
  has_validated_asset: boolean;
}

export interface TextToGlossRequest {
  text: string;
  source_language?: LanguageCode;
  use_llm?: boolean;
}

export interface TextToGlossResponse {
  text: string;
  source_language: LanguageCode;
  method: "rule_based" | "llm";
  gloss_sequence: string[];
  tokens: GlossToken[];
  unsupported_words: string[];
  warnings: string[];
  playback: PlaybackPlan;
  latency_ms: number;
}

// ---------- speech ----------
export interface TranscriptionResponse {
  text: string;
  language: string | null;
  language_probability: number | null;
  duration_s: number;
  segments: { start: number; end: number; text: string }[];
  model: string;
  device: string;
  warnings: string[];
  latency_ms: number;
}

// ---------- sign assets ----------
export interface SignAsset {
  id: string;
  gloss: string;
  sign_language: string;
  asset_type: string;
  url: string;
  source: string;
  license: string;
  attribution: string;
  duration_ms: number | null;
  validation_status: "pending" | "validated" | "rejected";
  validated_by: string | null;
  validated_at: string | null;
  notes: string;
}

export interface SignAssetListResponse {
  assets: SignAsset[];
  total: number;
  fingerspelling_available: boolean;
}

export interface AssetValidationRequest {
  status: "validated" | "rejected" | "pending";
  validated_by: string;
  notes?: string;
}

// ---------- feedback / personalization ----------
export interface FeedbackCreate {
  user_id?: string;
  kind: "gesture_label" | "language";
  predicted?: string | null;
  corrected: string;
  context?: Record<string, unknown>;
  frames?: LandmarkFrame[];
  sample_kind?: ModelKind;
  consent_training?: boolean;
  consent_adaptation?: boolean;
}

export interface FeedbackItem {
  id: string;
  user_id: string;
  kind: string;
  predicted: string | null;
  corrected: string;
  context: Record<string, unknown> | null;
  sample_kind: string | null;
  has_landmarks: boolean;
  consent_training: boolean;
  consent_adaptation: boolean;
  status: "pending" | "approved" | "rejected";
  review_note: string;
  resulting_sample_id: string | null;
  created_at: string;
  reviewed_at: string | null;
  warnings?: string[];
}

export interface FeedbackReviewRequest {
  decision: "approve" | "reject";
  note?: string;
  label_override?: string;
  signer_id?: string;
}

export interface CalibrationInfo {
  rest_zone_y?: number;
  shoulder_width?: number;
  shoulder_y?: number;
  frames?: number;
  warning?: string;
  [key: string]: unknown;
}

export interface UserProfile {
  id: string;
  display_name: string;
  dominant_hand: "right" | "left";
  preferred_language: LanguageCode;
  threshold_offset: number;
  favorite_glosses: string[];
  hidden_glosses: string[];
  calibration: CalibrationInfo | null;
  consent_store_corrections: boolean;
  consent_training_samples: boolean;
  consent_adaptation_examples: boolean;
  consent_external_upload: boolean;
}

export type UserProfileUpdate = Partial<Omit<UserProfile, "id" | "calibration">>;

// ---------- adaptation / privacy ----------
export interface AdaptationJob {
  id: string;
  provider: string;
  operation: string;
  remote_id: string | null;
  status: string;
  request: Record<string, unknown>;
  response: Record<string, unknown> | null;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface AdaptationStatus {
  provider: string;
  state: "disabled" | "not_configured" | "sdk_missing" | "ready" | "error";
  message: string;
  sdk_installed: boolean;
  sdk_version: string | null;
  setup_steps: string[];
  capabilities: { name: string; supported: boolean; sdk_method: string | null; notes: string }[];
  examples: Record<string, number>;
  jobs: AdaptationJob[];
}

export interface LanguageExample {
  id: string;
  gloss_sequence: string[];
  target_language: LanguageCode;
  text: string;
  origin: string;
  split: "train" | "heldout";
  consent: boolean;
  created_at: string;
}

export interface LanguageExampleCreate {
  gloss_sequence: string[];
  target_language: LanguageCode;
  text: string;
  split: "train" | "heldout";
}

export interface AdaptationExportResponse {
  train_file: string;
  heldout_file: string;
  train: number;
  heldout: number;
  rejected: unknown[];
  note: string;
}

export interface AdaptationUploadRequest {
  confirm_external_upload: boolean;
  run_adapt?: boolean;
  estimate_only?: boolean;
  deduplication?: boolean;
  prompt_rephrase?: boolean;
}

export interface LanguageEvalRequest {
  base_model: string;
  adapted_model?: string | null;
  target_language: LanguageCode;
  max_examples?: number;
}

export interface LanguageEvalSideResult {
  model: string;
  semantic_preservation?: number;
  unsupported_token_rate?: number;
  chrf?: number;
  exact_match?: number;
  latency_ms?: number;
  evaluated?: number;
  failures?: number;
  error?: string;
}

export interface LanguageEvalResponse {
  language: LanguageCode;
  heldout_examples: number;
  base?: LanguageEvalSideResult;
  adapted?: LanguageEvalSideResult;
}

export interface PrivacySummary {
  stores_camera_frames: false;
  stores_audio: false;
  data_locations: Record<string, string>;
  counts: Record<string, number>;
  external_services: Record<string, string>;
}

export type DeleteScope =
  | "all"
  | "samples"
  | "feedback"
  | "profiles"
  | "language_examples"
  | "adaptation_jobs"
  | "models";
