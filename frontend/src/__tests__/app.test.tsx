import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { api } from "../lib/api";
import { media } from "../lib/media";
import type {
  AdaptationStatus,
  DatasetStatistics,
  EvaluationMetrics,
  ModelsResponse,
  PrivacySummary,
  SystemStatusResponse,
  TrainingStatusResponse,
  UserProfile,
  VocabularyResponse,
} from "../lib/types";

const MOCK_STATUS: SystemStatusResponse = {
  version: "0.1.0",
  env: "test",
  hardware: {
    platform: "Windows-11",
    python: "3.11.9",
    torch_installed: true,
    torch_version: "2.5.1",
    cuda_available: false,
    cuda_device: null,
    onnxruntime_providers: ["CPUExecutionProvider"],
  },
  components: {
    vocabulary: { name: "Sign vocabulary", state: "untrained", detail: "0 validated / 2 candidate signs", meta: {}, setup_steps: ["Validate signs"] },
    static_model: { name: "Static gesture classifier", state: "untrained", detail: "No static model deployed", meta: {}, setup_steps: ["Train static MLP"] },
    dynamic_model: { name: "Dynamic gesture classifier", state: "untrained", detail: "No dynamic model deployed", meta: {}, setup_steps: [] },
    dataset: { name: "Landmark dataset", state: "untrained", detail: "0 samples", meta: {}, setup_steps: [] },
    llm: { name: "Ollama LLM", state: "unavailable", detail: "Ollama not running", meta: { model: "qwen2.5:3b", url: "http://127.0.0.1:11434" }, setup_steps: ["ollama pull qwen2.5:3b"] },
    speech: { name: "Speech recognition (Faster-Whisper)", state: "ready", detail: "small ready", meta: {}, setup_steps: [] },
    sign_assets: { name: "Sign asset library", state: "untrained", detail: "0 validated asset(s)", meta: {}, setup_steps: [] },
    adaptation: { name: "Adaption Labs integration", state: "not_configured", detail: "API key missing", meta: {}, setup_steps: ["Set SIGNOVA_ADAPTION_API_KEY"] },
  },
  limitations: ["SIGNOVA recognizes ONLY validated signs you have recorded and trained."],
};

const MOCK_MODELS: ModelsResponse = {
  static: { kind: "static", state: "untrained", deployed: null, detail: "No static model", setup_steps: ["Record samples"] },
  dynamic: { kind: "dynamic", state: "untrained", deployed: null, detail: "No dynamic model", setup_steps: [] },
  versions: [],
};

const MOCK_VOCAB: VocabularyResponse = {
  name: "SIGNOVA ISL core",
  sign_language: "ISL",
  version: 1,
  notice: "CANDIDATE vocabulary. Validate before use.",
  strict_mode: true,
  summary: { total: 2, validated: 1, unvalidated: 1, rejected: 0, usable: 1, strict_mode: true },
  entries: [
    {
      gloss: "HELLO",
      english: "hello",
      tamil: "வணக்கம்",
      english_synonyms: ["hi"],
      tamil_synonyms: [],
      category: "greeting",
      motion: "static",
      hands: "one",
      uses_face: false,
      validation: { status: "validated", validated_by: "ISL Reviewer", reference: "ISLRTC", validated_at: "2026-01-01T00:00:00Z", notes: null },
      usable: true,
      sample_count: 0,
      validated_asset_count: 0,
    },
    {
      gloss: "WATER",
      english: "water",
      tamil: "தண்ணீர்",
      english_synonyms: [],
      tamil_synonyms: [],
      category: "need",
      motion: null,
      hands: null,
      uses_face: null,
      validation: { status: "unvalidated", validated_by: null, reference: null, validated_at: null, notes: null },
      usable: false,
      sample_count: 0,
      validated_asset_count: 0,
    },
  ],
};

const MOCK_PROFILE: UserProfile = {
  id: "local",
  display_name: "Local User",
  dominant_hand: "right",
  preferred_language: "en",
  threshold_offset: 0,
  favorite_glosses: [],
  hidden_glosses: [],
  calibration: null,
  consent_store_corrections: false,
  consent_training_samples: false,
  consent_adaptation_examples: false,
  consent_external_upload: false,
};

const MOCK_STATS: DatasetStatistics = {
  total_samples: 0,
  by_kind: { static: 0, dynamic: 0 },
  signers: [],
  labels: {},
  imbalance_ratio: null,
  versions: [],
  readiness: {
    static: { ready: false, trainable_labels: [], reasons: ["need >= 2 validated signs"] },
    dynamic: { ready: false, trainable_labels: [], reasons: ["need >= 2 validated signs"] },
  },
  warnings: [],
  min_samples_per_class: 10,
};

const MOCK_TRAINING: TrainingStatusResponse = { active: null, recent: [] };

const MOCK_ADAPTATION: AdaptationStatus = {
  provider: "adaption_labs",
  state: "not_configured",
  message: "Adaption Labs API key not configured",
  sdk_installed: false,
  sdk_version: null,
  setup_steps: ["Set SIGNOVA_ADAPTION_ENABLED=true", "Provide SIGNOVA_ADAPTION_API_KEY"],
  capabilities: [],
  examples: { total: 0, train: 0, heldout: 0, consented_corrections: 0 },
  jobs: [],
};

const MOCK_PRIVACY: PrivacySummary = {
  stores_camera_frames: false,
  stores_audio: false,
  data_locations: { database: "sqlite:///data/signova.db" },
  counts: { landmark_samples: 0, feedback_items: 0 },
  external_services: { ollama: "local only" },
};

describe("SIGNOVA Frontend Integration & Honest States", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(api, "health").mockResolvedValue({ status: "ok", app: "SIGNOVA", version: "0.1.0", time: "2026-12-20T00:00:00Z" });
    vi.spyOn(api, "systemStatus").mockResolvedValue(MOCK_STATUS);
    vi.spyOn(api, "models").mockResolvedValue(MOCK_MODELS);
    vi.spyOn(api, "vocabulary").mockResolvedValue(MOCK_VOCAB);
    vi.spyOn(api, "user").mockResolvedValue(MOCK_PROFILE);
    vi.spyOn(api, "datasetStatistics").mockResolvedValue(MOCK_STATS);
    vi.spyOn(api, "datasetVersions").mockResolvedValue([]);
    vi.spyOn(api, "trainingStatus").mockResolvedValue(MOCK_TRAINING);
    vi.spyOn(api, "listSamples").mockResolvedValue({ samples: [], total: 0 });
    vi.spyOn(api, "adaptationStatus").mockResolvedValue(MOCK_ADAPTATION);
    vi.spyOn(api, "feedback").mockResolvedValue({ items: [], total: 0 });
    vi.spyOn(api, "signAssets").mockResolvedValue({ assets: [], total: 0, fingerspelling_available: false });
    vi.spyOn(api, "privacySummary").mockResolvedValue(MOCK_PRIVACY);
  });

  it("renders Overview with honest untrained state, no fabricated latency, and all 7 nav sections", async () => {
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText("Bidirectional Indian Sign Language Platform")).toBeInTheDocument();
    });

    // All 7 nav sections present
    for (const label of [
      "Overview",
      "Sign to Voice",
      "Voice to Sign",
      "Training Studio",
      "Model Intelligence",
      "Sign Dictionary",
      "Settings",
    ]) {
      expect(screen.getAllByText(label).length).toBeGreaterThan(0);
    }

    // Honest states: Training Required & Not measured latency ("—")
    expect(screen.getByText("Training Required")).toBeInTheDocument();
    expect(screen.getByText("1/2")).toBeInTheDocument();
    expect(screen.getByText("Run recognition or train a model to measure")).toBeInTheDocument();
  });

  it("navigates across sections and shows explicit empty state in Training Studio", async () => {
    render(<App />);
    await waitFor(() => expect(screen.getByText("Training Studio")).toBeInTheDocument());

    fireEvent.click(screen.getAllByText("Training Studio")[0]);
    await waitFor(() => {
      expect(screen.getByText("No Dataset Recorded Yet")).toBeInTheDocument();
      expect(screen.getByText("Epochs (1–500)")).toBeInTheDocument();
    });
  });

  it("renders Voice to Sign with explicit text fallback notice for unsupported words", async () => {
    vi.spyOn(api, "textToGloss").mockResolvedValue({
      text: "hello xyz",
      source_language: "en",
      method: "rule_based",
      gloss_sequence: ["HELLO"],
      tokens: [
        { source_text: "hello", gloss: "HELLO", kind: "sign", matched_by: "exact", has_validated_asset: false },
        { source_text: "xyz", gloss: null, kind: "text_fallback", matched_by: null, has_validated_asset: false },
      ],
      unsupported_words: ["xyz"],
      warnings: ["No validated asset for HELLO; showing text fallback."],
      playback: {
        items: [
          {
            index: 0,
            kind: "text_fallback",
            gloss: "HELLO",
            label: "HELLO",
            source_text: "hello",
            asset_id: null,
            asset_url: null,
            asset_type: null,
            duration_ms: 1500,
            attribution: null,
            license: null,
            notice: "No validated sign asset for HELLO.",
          },
        ],
        total_duration_ms: 1500,
        has_fallbacks: true,
      },
      latency_ms: 4.2,
    });

    render(<App />);
    await waitFor(() => expect(screen.getAllByText("Voice to Sign")[0]).toBeInTheDocument());
    fireEvent.click(screen.getAllByText("Voice to Sign")[0]);

    const input = await screen.findByLabelText("Transcribed or typed text input");
    fireEvent.change(input, { target: { value: "hello xyz" } });
    fireEvent.click(screen.getByText("Translate to Sign Glosses"));

    await waitFor(() => {
      expect(screen.getByText("Text Fallback · Not a Sign Video")).toBeInTheDocument();
      expect(screen.getByText(/UNSUPPORTED VOCABULARY:/)).toBeInTheDocument();
    });
  });

  it("shows unvalidated signs honestly in Sign Dictionary and never marks them validated", async () => {
    render(<App />);
    await waitFor(() => expect(screen.getAllByText("Sign Dictionary")[0]).toBeInTheDocument());
    fireEvent.click(screen.getAllByText("Sign Dictionary")[0]);

    await waitFor(() => {
      expect(screen.getByText("HELLO")).toBeInTheDocument();
      expect(screen.getByText("WATER")).toBeInTheDocument();
      expect(screen.getByText("BLOCKED UNTIL VALIDATED")).toBeInTheDocument();
    });
  });

  it("shows Adaption Labs not_configured setup steps and evaluation metrics in Model Intelligence", async () => {
    const evalMock: EvaluationMetrics = {
      model_id: "static-v001",
      kind: "static",
      dataset_version: "v0001",
      generated_at: "2026-12-20T00:00:00Z",
      split: {},
      metrics: { accuracy: 0.9, macro_f1: 0.88, macro_precision: 0.89, macro_recall: 0.87, temperature: 1.1, ece_calibrated: 0.04 },
      per_class: [{ label: "HELLO", precision: 0.9, recall: 0.9, f1: 0.9, support: 5 }],
      confusion_matrix: { labels: ["HELLO"], matrix: [[5]] },
      model_size_bytes: 16384,
      latency_ms: { mean: 1.2, p50: 1.1, p95: 1.8, runs: 200, provider: "CPUExecutionProvider" },
      comparison: null,
      warnings: [],
    };
    vi.spyOn(api, "models").mockResolvedValue({
      ...MOCK_MODELS,
      versions: [
        {
          id: "static-v001",
          kind: "static",
          version: 1,
          status: "deployed",
          created_at: "2026-12-20T00:00:00Z",
          dataset_version: "v0001",
          labels: ["HELLO"],
          feature_fingerprint: "abc",
          onnx_size_bytes: 16384,
          latency_ms_mean: 1.2,
          temperature: 1.1,
          metrics: { accuracy: 0.9, macro_f1: 0.88, macro_precision: 0.89, macro_recall: 0.87, signer_independent: false, test_samples: 5 },
          deployed_at: "2026-12-20T00:00:00Z",
          notes: "",
        },
      ],
    });
    vi.spyOn(api, "evaluation").mockResolvedValue(evalMock);

    render(<App />);
    await waitFor(() => expect(screen.getAllByText("Model Intelligence")[0]).toBeInTheDocument());
    fireEvent.click(screen.getAllByText("Model Intelligence")[0]);

    await waitFor(() => {
      expect(screen.getByText("Adaption Labs API key not configured")).toBeInTheDocument();
      expect(screen.getByText("Static MLP")).toBeInTheDocument();
      expect(screen.getByText("same-signer eval (optimistic)")).toBeInTheDocument();
    });
  });

  it("releases camera when navigating away from Sign to Voice and enforces DELETE confirmation in Settings", async () => {
    const releaseSpy = vi.spyOn(media, "releaseCamera");
    const deleteSpy = vi.spyOn(api, "deleteData").mockResolvedValue({ deleted: { landmark_samples: 0 } });

    render(<App />);
    await waitFor(() => expect(screen.getAllByText("Sign to Voice")[0]).toBeInTheDocument());
    fireEvent.click(screen.getAllByText("Sign to Voice")[0]);

    await waitFor(() => expect(screen.getByText("Sign to Voice Workspace")).toBeInTheDocument());
    fireEvent.click(screen.getAllByText("Settings")[0]);

    await waitFor(() => expect(screen.getByText("Local Data Inventory & Deletion")).toBeInTheDocument());
    expect(releaseSpy).toHaveBeenCalled();

    fireEvent.click(screen.getByText("Delete Data…"));
    const confirmBtn = screen.getByText("Permanently Delete");
    expect(confirmBtn).toBeDisabled();

    fireEvent.change(screen.getByPlaceholderText("DELETE"), { target: { value: "DELETE" } });
    expect(confirmBtn).not.toBeDisabled();
    fireEvent.click(confirmBtn);

    await waitFor(() => expect(deleteSpy).toHaveBeenCalledWith("all"));
  });
});
