export type AppView = "studio" | "transitions" | "system";

export type JobMode = "enhance" | "benchmark" | "preview" | "transition";

export interface DeviceInfoPayload {
  backend: string;
  name: string;
  default_fp16: boolean;
  total_memory_gb: number | null;
  free_memory_gb?: number | null;
  error?: string | null;
}

export interface PresetSpec {
  key: string;
  model: string;
  temporal_denoise: number;
  ai_strength: number;
  keep_color?: boolean;
  recover_details?: number;
  dehalo?: number;
  temporal_consistency?: number;
  sharpen: number;
  clarity: number;
  deband: boolean;
  grain: number;
  pipe_bit_depth?: number;
}

export interface ProfileSpec {
  key: string;
  label: string;
  badge: string;
  style: string;
  tagline: string;
  primary: boolean;
}

export interface ExportTargetSpec {
  key: string;
  label: string;
  badge: string;
  max_short_edge: number;
  maxrate_kbps_30fps: number | null;
  maxrate_kbps_60fps: number | null;
  gop_seconds: number;
  audio_sample_rate: number;
  description: string;
}

export interface ModelSpec {
  key: string;
  architecture: string;
  scale: number;
  author: string;
  license: string;
  description: string;
  source_url: string;
  source_kind: string;
  commercial_use: boolean;
}

export interface EngineOptions {
  codecs: string[];
  x264_presets: string[];
  nvenc_presets: string[];
  hwaccels: string[];
  export_targets: string[];
  tile_blendings?: string[];
  pipe_bit_depths?: number[];
}

export interface SystemCheck {
  id: string;
  code: string;
  status: "ok" | "info" | "warning" | "error";
  title: string;
  detail: string;
  action?: "open_url" | "repair" | null;
  action_label?: string | null;
  action_url?: string | null;
}

export interface TransitionModel {
  key: string;
  label: string;
  note: string;
  durations: number[];
  usd_per_sec: number;
}

export interface TransitionCatalogue {
  models: TransitionModel[];
  styles: { key: string; label: string }[];
  formats: string[];
  prices_checked_on: string;
  month_usd: number;
}

export interface TransitionPayload {
  clip_a: string;
  clip_b: string;
  model: string;
  style: string;
  prompt: string;
  duration: number;
  cut_a: number;
  cut_b: number;
  format: string;
  upscale: boolean;
  monthly_limit_usd: number;
}

export interface TransitionJobResult {
  output_path: string;
  transition_path: string;
  model_key: string;
  width: number;
  height: number;
  duration: number;
  upscaled: boolean;
  cost_usd: number;
  month_usd: number;
  elapsed_sec: number;
}

export interface EngineInfo {
  version: string;
  platform: string;
  python: string;
  pytorch: string;
  spandrel: string;
  device: DeviceInfoPayload;
  cuda_available: boolean;
  mps_available: boolean;
  nvidia_gpu_hardware?: string | null;
  nvidia_driver_version?: string | null;
  checks?: SystemCheck[];
  ffmpeg_available: boolean;
  ffprobe_available: boolean;
  ffmpeg_path: string | null;
  ffprobe_path: string | null;
  encoders: string[];
  nvenc_usable?: boolean | null;
  nvenc_error?: string | null;
  presets: PresetSpec[];
  profiles: ProfileSpec[];
  export_targets: ExportTargetSpec[];
  models: ModelSpec[];
  transitions?: TransitionCatalogue;
  options: EngineOptions;
}

export interface VideoProbe {
  path: string;
  filename: string;
  width: number;
  height: number;
  display_width: number;
  display_height: number;
  rotation: number;
  fps_num: number;
  fps_den: number;
  fps: number;
  fps_str: string;
  duration: number;
  frame_count: number;
  has_audio: boolean;
  pix_fmt: string;
  bit_depth?: number;
  is_high_bit_depth?: boolean;
  codec_name: string;
  color_space?: string;
  color_transfer?: string;
  is_hdr?: boolean;
  file_size_bytes: number;
  total_bitrate_kbps: number;
  video_bitrate_kbps: number;
  target_width: number;
  target_height: number;
  poster_path: string | null;
}

export interface VideoAnalysis {
  path: string;
  avg_luma: number;
  avg_saturation: number;
  bits_per_pixel: number;
  noise_score?: number;
  sharpness_score?: number;
  compression_score?: number;
  is_low_light: boolean;
  is_heavily_compressed: boolean;
  is_hdr: boolean;
  is_high_fps: boolean;
  recommended_preset: string;
  recommended_export_target: string;
  recommended_overrides: Record<string, unknown>;
  reasons: string[];
}

export interface PipelineSettings {
  preset: string;
  model: string;
  export_target: string;
  max_short_edge: number;
  temporal_denoise: number;
  ai_strength: number;
  keep_color: boolean;
  recover_details: number;
  dehalo: number;
  temporal_consistency: number;
  scene_change_threshold: number;
  sharpen: number;
  clarity: number;
  deband: boolean;
  grain: number;
  hdr_to_sdr: boolean;
  pipe_bit_depth: number;
  maxrate_kbps: number | null;
  crf: number;
  codec: string;
  x264_preset: string;
  nvenc_preset: string;
  hwaccel: string;
  tile_size: number | null;
  tile_overlap: number;
  tile_batch_size: number;
  tile_blending: string;
  batch_size: number;
  optimize_gpu: boolean;
  compile_model: boolean;
  async_io: boolean;
  start_sec: number | null;
  duration_sec: number | null;
  bitrate_kbps: number;
  reference_path: string | null;
  output_path: string | null;
}

export interface ExportPayload {
  input_path: string;
  output_path?: string | null;
  preset: string;
  start_sec?: number | null;
  duration_sec?: number | null;
  bitrate_kbps?: number;
  reference_path?: string | null;
  /** Compute on the paired PC instead of this one. */
  remote?: boolean;
  /** Free memory and prefer the export while it runs. */
  performance?: boolean;
  config: Record<string, unknown>;
}

export interface PairedPc {
  name: string;
}

export interface SharingInfo {
  name: string;
  code: string;
  tailscale: boolean;
}

export interface AllowedDevice {
  ip: string;
  name: string;
}

export interface TailscalePc extends AllowedDevice {
  online: boolean;
  /** ruby.ai runs there and shares its graphics card. */
  shares: boolean;
}

export interface DiscoveredPcs {
  tailscale: boolean;
  pcs: TailscalePc[];
}

export interface HostAccessEvent {
  type: "host_access";
  allowed: AllowedDevice[];
  requests: AllowedDevice[];
  firewall_blocked: boolean;
}

export interface HostReportEvent {
  type: "host_report";
  client: string;
}

export interface HostJobEvent {
  type: "host_job";
  id: string;
  client: string;
  name: string;
  state: "waiting" | "running" | "completed" | "failed" | "cancelled";
  percent: number | null;
}

export interface QueuedExport {
  id: string;
  filename: string;
  payload: ExportPayload;
}

export interface InterruptedExport {
  id: string;
  filename: string;
  percent: number | null;
  payload: ExportPayload;
}

/** Comparison rebuilt from a finished export and its original. */
export interface OpenedComparison {
  id: string;
  input_path: string;
  preset: string;
  finished_at_ms: number;
  result: EnhanceJobResult;
}

export interface ResourceWarning {
  status: "warning";
  title: string;
  detail: string;
}

/** `null` values mean that the model of this profile has not been downloaded yet. */
export interface ExportEstimate {
  preset: string;
  fps: number | null;
  seconds: number | null;
}

export interface DiagnosticsPayload {
  preset: string;
  config: Record<string, unknown>;
  app: Record<string, unknown>;
  jobs: Record<string, unknown>[];
  job_running: boolean;
  /** Export a test video and measure every component; takes a few minutes. */
  deep?: boolean;
  /** Hand the finished report to the paired PC. */
  send?: boolean;
  performance?: boolean;
  /** Paths and file names that must not appear in the report. */
  private: string[];
}

export interface DiagnosticsFinding {
  status: "error" | "warning" | "info";
  title: string;
  detail: string;
}

export interface DiagnosticsResult {
  path: string;
  text: string;
  findings: DiagnosticsFinding[];
  sent_to?: string;
  send_error?: string;
}

/** A diagnosis that a paired PC sent here. */
export interface ReceivedReport {
  name: string;
  client: string;
  created: string;
}

export interface OpenedReport {
  name: string;
  client: string;
  path: string;
  text: string;
  findings: DiagnosticsFinding[];
  /** `null` until the same test ran on this PC. */
  comparison: {
    summary: string;
    /** `factor`: how many times faster this PC is. */
    rows: { label: string; theirs: number; own: number; factor: number }[];
  } | null;
}

export interface EnhanceJobResult {
  output_path: string;
  frames_processed: number;
  elapsed_sec: number;
  fps: number;
  device_label: string;
  target_width: number;
  target_height: number;
  model_key: string;
  codec_used: string;
  effective_tile_size: number | null;
  effective_tile_batch_size?: number;
  pipe_bit_depth?: number;
  model_scale?: number;
  batch_size: number;
  file_size_bytes: number;
  total_bitrate_kbps: number;
  video_bitrate_kbps: number;
  before_frame_png: string | null;
  after_frame_png: string | null;
  before_video_path?: string | null;
}

export interface BenchmarkArtifactEntry {
  path: string;
  size_bytes: number;
  total_bitrate_kbps: number;
  video_bitrate_kbps: number;
}

export interface BenchmarkJobResult {
  output_dir: string;
  bitrate_kbps: number;
  artifacts: Record<string, BenchmarkArtifactEntry>;
  before_frame_png: string | null;
  after_frame_png: string | null;
  enhance_result: Omit<
    EnhanceJobResult,
    "file_size_bytes" | "total_bitrate_kbps" | "video_bitrate_kbps" | "before_frame_png" | "after_frame_png"
  >;
}

export type JobEvent =
  | {
      type: "started";
      job_id: string;
      mode: JobMode;
      input_path: string;
      output_path?: string;
      output_dir?: string;
      preset: string;
      model: string;
    }
  | {
      type: "status";
      job_id: string;
      stage: string;
      message: string;
      detail?: string | null;
    }
  | {
      type: "progress";
      job_id: string;
      stage: string;
      frames_done: number;
      total_frames: number | null;
      percent: number | null;
      fps: number;
      elapsed_sec: number;
      eta_sec: number | null;
    }
  | {
      type: "completed";
      job_id: string;
      mode: JobMode;
      result: EnhanceJobResult | BenchmarkJobResult | TransitionJobResult;
    }
  | {
      type: "error";
      job_id?: string | null;
      message: string;
    }
  | {
      type: "cancelled";
      job_id: string;
    };

export type JobStatus = "running" | "completed" | "failed" | "cancelled";

export interface JobRecord {
  job_id: string;
  mode: JobMode;
  input_path: string;
  filename: string;
  preset: string;
  model: string;
  remote?: boolean;
  status: JobStatus;
  frames_done: number;
  total_frames: number | null;
  percent: number;
  fps: number;
  elapsed_sec: number;
  eta_sec: number | null;
  started_at_ms: number;
  status_stage?: string;
  status_message?: string;
  status_detail?: string | null;
  error_message?: string;
  enhance_result?: EnhanceJobResult;
  benchmark_result?: BenchmarkJobResult;
  transition_result?: TransitionJobResult;
}

export interface RuntimeStatus {
  mode: "workspace" | "managed";
  ready: boolean;
  needs_setup: boolean;
  needs_sync: boolean;
  accelerator: string;
  runtime_dir: string;
  engine_src_dir: string | null;
  python_bin: string | null;
  uv_installed: boolean;
  ffmpeg_installed: boolean;
  venv_installed: boolean;
  installed_deps_hash: string | null;
  expected_deps_hash: string | null;
  reason: string | null;
}

export interface RuntimeProgressEvent {
  stage: string;
  step: number;
  total_steps: number;
  percent: number;
  message: string;
  detail: string;
}

export type UpdatePhase =
  | "idle"
  | "checking"
  | "up-to-date"
  | "available"
  | "downloading"
  | "installing"
  | "error";

export interface AvailableUpdateInfo {
  version: string;
  currentVersion: string;
  date?: string;
  body?: string;
}

export interface UpdateState {
  phase: UpdatePhase;
  available: AvailableUpdateInfo | null;
  downloadedBytes: number;
  totalBytes: number | null;
  error: string | null;
  lastCheckedAt: number | null;
}
