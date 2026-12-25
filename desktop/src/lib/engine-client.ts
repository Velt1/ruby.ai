import { convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { open, save } from "@tauri-apps/plugin-dialog";
import type {
  DiagnosticsPayload,
  DiagnosticsResult,
  DiscoveredPcs,
  EngineInfo,
  ExportEstimate,
  ExportPayload,
  HostAccessEvent,
  HostJobEvent,
  HostReportEvent,
  InterruptedExport,
  JobEvent,
  JobMode,
  OpenedComparison,
  OpenedReport,
  PairedPc,
  ReceivedReport,
  ResourceWarning,
  RuntimeProgressEvent,
  RuntimeStatus,
  SharingInfo,
  TransitionPayload,
  VideoAnalysis,
  VideoProbe,
} from "./types";

export interface EngineClient {
  getRuntimeStatus(): Promise<RuntimeStatus>;
  ensureRuntimeReady(forceReinstall?: boolean): Promise<RuntimeStatus>;
  subscribeRuntimeEvents(handler: (event: RuntimeProgressEvent) => void): Promise<UnlistenFn>;
  startSharing(newCode: boolean): Promise<SharingInfo>;
  stopSharing(): Promise<void>;
  /** Without arguments, returns the PC that is paired already. */
  pairPc(options?: {
    code?: string;
    device?: string;
    forget?: boolean;
  }): Promise<PairedPc | null>;
  discoverPcs(): Promise<DiscoveredPcs>;
  manageDevice(
    action: "list" | "allow" | "deny" | "remove",
    ip?: string,
    name?: string
  ): Promise<void>;
  cancelRemoteJob(jobId: string): Promise<void>;
  subscribeHostEvents(
    handler: (event: HostJobEvent | HostAccessEvent | HostReportEvent) => void
  ): Promise<UnlistenFn>;
  getEngineInfo(): Promise<EngineInfo>;
  runDiagnostics(payload: DiagnosticsPayload): Promise<DiagnosticsResult>;
  listReports(): Promise<ReceivedReport[]>;
  /** `measure` repeats the test on this PC first, so that both can be compared. */
  openReport(name: string, measure?: boolean): Promise<OpenedReport>;
  deleteReport(name: string): Promise<void>;
  checkResources(performance: boolean): Promise<ResourceWarning[]>;
  estimateExports(payload: ExportPayload): Promise<ExportEstimate[]>;
  listInterrupted(discard?: string): Promise<InterruptedExport[]>;
  /** Resolves to `null` when the original could not be found by its name. */
  openComparison(outputPath: string, inputPath?: string): Promise<OpenedComparison | null>;
  probeVideo(path: string, maxShortEdge?: number, model?: string): Promise<VideoProbe>;
  analyzeVideo(path: string): Promise<VideoAnalysis>;
  startJob(
    mode: JobMode,
    payload: ExportPayload | TransitionPayload
  ): Promise<{ job_id: string }>;
  hasCloudKey(): Promise<boolean>;
  setCloudKey(key: string): Promise<void>;
  deleteCloudKey(): Promise<void>;
  cancelJob(jobId: string): Promise<boolean>;
  subscribeJobEvents(handler: (event: JobEvent) => void): Promise<UnlistenFn>;
  pickVideoFile(title?: string): Promise<string | null>;
  pickVideoFiles(): Promise<string[]>;
  pickOutputFile(defaultPath?: string): Promise<string | null>;
  pickOutputDir(): Promise<string | null>;
  revealInExplorer(path: string): Promise<void>;
  toMediaUrl(path: string | null | undefined): string | null;
}

const VIDEO_FILTERS = [
  { name: "Video", extensions: ["mp4", "mov", "mkv", "webm", "avi", "m4v"] },
];

export class TauriEngineClient implements EngineClient {
  async getRuntimeStatus(): Promise<RuntimeStatus> {
    return invoke<RuntimeStatus>("get_runtime_status");
  }

  async ensureRuntimeReady(forceReinstall = false): Promise<RuntimeStatus> {
    return invoke<RuntimeStatus>("ensure_runtime_ready", { forceReinstall });
  }

  async subscribeRuntimeEvents(
    handler: (event: RuntimeProgressEvent) => void
  ): Promise<UnlistenFn> {
    return listen<RuntimeProgressEvent>("ruby://runtime-event", (ev) => {
      handler(ev.payload);
    });
  }

  async getEngineInfo(): Promise<EngineInfo> {
    return invoke<EngineInfo>("get_engine_info");
  }

  async runDiagnostics(payload: DiagnosticsPayload): Promise<DiagnosticsResult> {
    return invoke<DiagnosticsResult>("run_diagnostics", { payload });
  }

  async listReports(): Promise<ReceivedReport[]> {
    return invoke<ReceivedReport[]>("manage_reports", { payload: {} });
  }

  async openReport(name: string, measure = false): Promise<OpenedReport> {
    return invoke<OpenedReport>("manage_reports", { payload: { open: name, measure } });
  }

  async deleteReport(name: string): Promise<void> {
    await invoke("manage_reports", { payload: { open: name, delete: true } });
  }

  async checkResources(performance: boolean): Promise<ResourceWarning[]> {
    const result = await invoke<{ warnings: ResourceWarning[] }>("check_resources", {
      performance,
    });
    return result.warnings;
  }

  async estimateExports(payload: ExportPayload): Promise<ExportEstimate[]> {
    return invoke<ExportEstimate[]>("estimate_exports", { payload });
  }

  async listInterrupted(discard?: string): Promise<InterruptedExport[]> {
    return invoke<InterruptedExport[]>("list_interrupted", { discard });
  }

  async openComparison(outputPath: string, inputPath?: string): Promise<OpenedComparison | null> {
    return invoke<OpenedComparison | null>("open_comparison", {
      payload: { output_path: outputPath, input_path: inputPath ?? null },
    });
  }

  async startSharing(newCode: boolean): Promise<SharingInfo> {
    return invoke<SharingInfo>("start_sharing", { newCode });
  }

  async stopSharing(): Promise<void> {
    await invoke("stop_sharing");
  }

  async pairPc(
    options: { code?: string; device?: string; forget?: boolean } = {}
  ): Promise<PairedPc | null> {
    return invoke<PairedPc | null>("pair_pc", options);
  }

  async discoverPcs(): Promise<DiscoveredPcs> {
    return invoke<DiscoveredPcs>("discover_pcs");
  }

  async manageDevice(
    action: "list" | "allow" | "deny" | "remove",
    ip?: string,
    name?: string
  ): Promise<void> {
    await invoke("manage_device", { action, ip, name });
  }

  async cancelRemoteJob(jobId: string): Promise<void> {
    await invoke("cancel_remote_job", { jobId });
  }

  async subscribeHostEvents(
    handler: (event: HostJobEvent | HostAccessEvent | HostReportEvent) => void
  ): Promise<UnlistenFn> {
    return listen<HostJobEvent | HostAccessEvent | HostReportEvent>("ruby://host-event", (ev) =>
      handler(ev.payload)
    );
  }

  async probeVideo(
    path: string,
    maxShortEdge = 1080,
    model?: string
  ): Promise<VideoProbe> {
    return invoke<VideoProbe>("probe_video", {
      path,
      maxShortEdge,
      model,
    });
  }

  async analyzeVideo(path: string): Promise<VideoAnalysis> {
    return invoke<VideoAnalysis>("analyze_video", { path });
  }

  async hasCloudKey(): Promise<boolean> {
    return invoke<boolean>("has_cloud_key");
  }

  async setCloudKey(key: string): Promise<void> {
    await invoke("set_cloud_key", { key });
  }

  async deleteCloudKey(): Promise<void> {
    await invoke("delete_cloud_key");
  }

  async startJob(
    mode: JobMode,
    payload: ExportPayload | TransitionPayload
  ): Promise<{ job_id: string }> {
    return invoke<{ job_id: string }>("start_job", {
      mode,
      payload,
    });
  }

  async cancelJob(jobId: string): Promise<boolean> {
    return invoke<boolean>("cancel_job", { jobId });
  }

  async subscribeJobEvents(handler: (event: JobEvent) => void): Promise<UnlistenFn> {
    return listen<JobEvent>("ruby://job-event", (ev) => {
      handler(ev.payload);
    });
  }

  async pickVideoFile(title?: string): Promise<string | null> {
    const selected = await open({ title, multiple: false, directory: false, filters: VIDEO_FILTERS });
    return typeof selected === "string" ? selected : null;
  }

  async pickVideoFiles(): Promise<string[]> {
    return (await open({ multiple: true, directory: false, filters: VIDEO_FILTERS })) ?? [];
  }

  async pickOutputFile(defaultPath?: string): Promise<string | null> {
    const isMov = defaultPath?.toLowerCase().endsWith(".mov");
    const selected = await save({
      defaultPath,
      filters: isMov
        ? [{ name: "ProRes MOV", extensions: ["mov"] }]
        : [{ name: "MP4 Video", extensions: ["mp4"] }],
    });
    return selected ?? null;
  }

  async pickOutputDir(): Promise<string | null> {
    const selected = await open({
      multiple: false,
      directory: true,
    });
    return typeof selected === "string" ? selected : null;
  }

  async revealInExplorer(path: string): Promise<void> {
    await invoke("reveal_in_explorer", { path });
  }

  toMediaUrl(path: string | null | undefined): string | null {
    if (!path) return null;
    return convertFileSrc(path);
  }
}

export const engineClient: EngineClient = new TauriEngineClient();
