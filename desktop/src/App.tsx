import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { AlertCircle } from "lucide-react";
import { ExportQueueCard } from "@/components/ExportQueueCard";
import { HeaderBar } from "@/components/HeaderBar";
import { EngineErrorHint } from "@/components/EngineErrorHint";
import { JobQueueBar } from "@/components/JobQueueBar";
import { ModelsDoctorView } from "@/components/ModelsDoctorView";
import { PreviewStage } from "@/components/PreviewStage";
import { RuntimeSetupOverlay } from "@/components/RuntimeSetupOverlay";
import { SettingsPanel } from "@/components/SettingsPanel";
import { SystemCheckList } from "@/components/SystemCheckList";
import { TransitionView } from "@/components/TransitionView";
import { UpdateNotification } from "@/components/UpdateNotification";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { TooltipProvider } from "@/components/ui/tooltip";
import { engineClient } from "@/lib/engine-client";
import { explainEngineError } from "@/lib/explain-error";
import { jobOutputPath, loadHistory, saveHistory } from "@/lib/job-history";
import { useAppUpdater } from "@/lib/use-updater";
import { useRemotePc } from "@/lib/use-remote-pc";
import { useExportQueue } from "@/lib/use-export-queue";
import type {
  AppView,
  BenchmarkJobResult,
  EngineInfo,
  EnhanceJobResult,
  ExportEstimate,
  ExportPayload,
  InterruptedExport,
  JobEvent,
  JobMode,
  JobRecord,
  PipelineSettings,
  ResourceWarning,
  RuntimeProgressEvent,
  RuntimeStatus,
  TransitionJobResult,
  TransitionPayload,
  VideoAnalysis,
  VideoProbe,
} from "@/lib/types";

const PERFORMANCE_KEY = "ruby-ai.performance-mode";

const DEFAULT_SETTINGS: PipelineSettings = {
  preset: "social-crisp",
  model: "de-h264",
  export_target: "social-1080p",
  max_short_edge: 1080,
  temporal_denoise: 0.03,
  ai_strength: 0.7,
  keep_color: true,
  recover_details: 0.2,
  dehalo: 0.15,
  temporal_consistency: 0.25,
  scene_change_threshold: 0.18,
  sharpen: 0.42,
  clarity: 0.22,
  deband: true,
  grain: 2,
  hdr_to_sdr: true,
  pipe_bit_depth: 16,
  maxrate_kbps: null,
  crf: 16,
  codec: "auto",
  x264_preset: "slow",
  nvenc_preset: "p6",
  hwaccel: "auto",
  tile_size: null,
  tile_overlap: 32,
  tile_batch_size: 4,
  tile_blending: "gaussian",
  batch_size: 1,
  optimize_gpu: true,
  compile_model: false,
  async_io: true,
  start_sec: null,
  duration_sec: null,
  bitrate_kbps: 3000,
  reference_path: null,
  output_path: null,
};

function applyJobEvent(job: JobRecord, ev: JobEvent): JobRecord {
  if (ev.type === "started") {
    return { ...job, status: "running" };
  }
  if (ev.type === "status") {
    return {
      ...job,
      status: job.status === "cancelled" ? "cancelled" : "running",
      status_stage: ev.stage,
      status_message: ev.message,
      status_detail: ev.detail ?? null,
    };
  }
  if (ev.type === "progress") {
    return {
      ...job,
      status: "running",
      frames_done: ev.frames_done,
      total_frames: ev.total_frames,
      percent: ev.percent ?? job.percent,
      fps: ev.fps,
      elapsed_sec: ev.elapsed_sec,
      eta_sec: ev.eta_sec,
      status_message: undefined,
      status_detail: null,
    };
  }
  if (ev.type === "completed") {
    if (ev.mode === "enhance") {
      const res = ev.result as EnhanceJobResult;
      return {
        ...job,
        status: "completed",
        percent: 100,
        frames_done: res.frames_processed,
        total_frames: res.frames_processed,
        fps: res.fps,
        elapsed_sec: res.elapsed_sec,
        eta_sec: 0,
        status_message: undefined,
        status_detail: null,
        enhance_result: res,
      };
    }
    if (ev.mode === "transition") {
      const res = ev.result as TransitionJobResult;
      return {
        ...job,
        status: "completed",
        percent: 100,
        elapsed_sec: res.elapsed_sec,
        eta_sec: 0,
        status_message: undefined,
        status_detail: null,
        transition_result: res,
      };
    }
    const res = ev.result as BenchmarkJobResult;
    return {
      ...job,
      status: "completed",
      percent: 100,
      frames_done: res.enhance_result.frames_processed,
      total_frames: res.enhance_result.frames_processed,
      fps: res.enhance_result.fps,
      elapsed_sec: res.enhance_result.elapsed_sec,
      eta_sec: 0,
      status_message: undefined,
      status_detail: null,
      benchmark_result: res,
    };
  }
  if (ev.type === "cancelled") {
    return { ...job, status: "cancelled" };
  }
  if (ev.type === "error") {
    return {
      ...job,
      status: "failed",
      error_message: ev.message,
    };
  }
  return job;
}

export function App() {
  const {
    appVersion,
    updateState,
    showNotification,
    checkForUpdates,
    installUpdate,
    dismissNotification,
    reopenNotification,
  } = useAppUpdater({ enabled: true });

  const [runtimeStatus, setRuntimeStatus] = useState<RuntimeStatus | null>(null);
  const [runtimeSettingUp, setRuntimeSettingUp] = useState(false);
  const [runtimeProgress, setRuntimeProgress] = useState<RuntimeProgressEvent | null>(null);
  const [runtimeError, setRuntimeError] = useState<string | null>(null);

  const [engineInfo, setEngineInfo] = useState<EngineInfo | null>(null);
  const [loadingInfo, setLoadingInfo] = useState(true);
  const [infoError, setInfoError] = useState<string | null>(null);

  const [activeView, setActiveView] = useState<AppView>("studio");
  const [settings, setSettings] = useState<PipelineSettings>(DEFAULT_SETTINGS);

  const [probe, setProbe] = useState<VideoProbe | null>(null);
  const [probing, setProbing] = useState(false);
  const [analysis, setAnalysis] = useState<VideoAnalysis | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [probeError, setProbeError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [jobs, setJobs] = useState<JobRecord[]>(loadHistory);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const remotePc = useRemotePc(engineInfo !== null && runtimeStatus?.ready !== false);
  const [performanceMode, setPerformanceMode] = useState(
    () => localStorage.getItem(PERFORMANCE_KEY) !== "0"
  );
  const [checking, setChecking] = useState(false);
  const [warnings, setWarnings] = useState<ResourceWarning[]>([]);
  const [estimating, setEstimating] = useState(false);
  const [estimates, setEstimates] = useState<ExportEstimate[] | null>(null);
  const [estimateError, setEstimateError] = useState<string | null>(null);
  const [interrupted, setInterrupted] = useState<InterruptedExport[]>([]);
  const probePathRef = useRef<string | null>(null);
  probePathRef.current = probe?.path ?? null;
  const [opening, setOpening] = useState(false);
  const loadRequestRef = useRef(0);
  const jobsRef = useRef(jobs);
  jobsRef.current = jobs;
  const pendingEventsRef = useRef<Map<string, JobEvent[]>>(new Map());

  useEffect(() => saveHistory(jobs), [jobs]);

  // An estimate and a warning only apply to the video and settings they were made for.
  useEffect(() => {
    setEstimates(null);
    setEstimateError(null);
    setWarnings([]);
  }, [probe?.path, settings.max_short_edge, settings.start_sec, settings.duration_sec]);

  const loadEngineInfo = useCallback(async () => {
    setLoadingInfo(true);
    setInfoError(null);
    try {
      const info = await engineClient.getEngineInfo();
      setEngineInfo(info);
      setSettings((prev) => ({
        ...prev,
        hwaccel: info.cuda_available ? prev.hwaccel : "none",
      }));
    } catch (err) {
      setInfoError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingInfo(false);
    }
  }, []);

  const runRuntimeBootstrap = useCallback(
    async (forceReinstall = false) => {
      setRuntimeSettingUp(true);
      setRuntimeError(null);
      try {
        const next = await engineClient.ensureRuntimeReady(forceReinstall);
        setRuntimeStatus(next);
        if (next.ready) {
          await loadEngineInfo();
        }
      } catch (err) {
        setRuntimeError(err instanceof Error ? err.message : String(err));
      } finally {
        setRuntimeSettingUp(false);
      }
    },
    [loadEngineInfo]
  );

  // Re-check the whole system, e.g. after the user installed a missing driver.
  const recheckSystem = useCallback(async () => {
    try {
      const status = await engineClient.getRuntimeStatus();
      if (!status.ready) {
        setRuntimeStatus(status);
        await runRuntimeBootstrap(false);
        return;
      }
      setRuntimeStatus(status);
    } catch {
      // Fall through: engine info alone still yields a useful diagnosis.
    }
    await loadEngineInfo();
  }, [loadEngineInfo, runRuntimeBootstrap]);

  const repairRuntime = useCallback(() => {
    setRuntimeStatus((prev) => (prev ? { ...prev, ready: false } : prev));
    void runRuntimeBootstrap(true);
  }, [runRuntimeBootstrap]);

  // Initialize runtime check & bootstrap if needed
  useEffect(() => {
    let unlisten: (() => void) | undefined;
    let mounted = true;

    void engineClient
      .subscribeRuntimeEvents((ev) => {
        if (mounted) setRuntimeProgress(ev);
      })
      .then((fn) => {
        if (mounted) {
          unlisten = fn;
        } else {
          fn();
        }
      })
      .catch(() => {});

    void (async () => {
      try {
        const status = await engineClient.getRuntimeStatus();
        if (!mounted) return;
        setRuntimeStatus(status);
        if (status.ready) {
          await loadEngineInfo();
        } else {
          await runRuntimeBootstrap(false);
        }
      } catch {
        // Fallback for non-runtime contexts: try loading engine info directly.
        if (mounted) await loadEngineInfo();
      }
    })();

    return () => {
      mounted = false;
      unlisten?.();
    };
  }, [loadEngineInfo, runRuntimeBootstrap]);

  const handleLoadVideo = useCallback(
    async (filePath: string) => {
      const request = ++loadRequestRef.current;
      setProbing(true);
      setAnalyzing(true);
      setProbeError(null);
      setAnalysis(null);
      try {
        const probeResult = await engineClient.probeVideo(
          filePath,
          settings.max_short_edge,
          settings.model
        );
        if (request !== loadRequestRef.current) return;
        setProbe(probeResult);
        // Show the new video instead of the comparison of an earlier one.
        setActiveJobId((id) =>
          jobsRef.current.some((job) => job.job_id === id && job.status === "running") ? id : null
        );
        setActiveView("studio");
        setProbing(false);

        try {
          const analysisResult = await engineClient.analyzeVideo(filePath);
          if (request === loadRequestRef.current) setAnalysis(analysisResult);
        } catch {
          if (request === loadRequestRef.current) setAnalysis(null);
        } finally {
          if (request === loadRequestRef.current) setAnalyzing(false);
        }
      } catch (err) {
        if (request !== loadRequestRef.current) return;
        setProbeError(err instanceof Error ? err.message : String(err));
        setProbing(false);
        setAnalyzing(false);
      }
    },
    [settings.max_short_edge, settings.model]
  );

  /** Show a job again together with its video, also after the app was restarted. */
  const handleOpenJob = async (job: JobRecord) => {
    setActiveJobId(job.job_id);
    setProbeError(null);
    const output = job.status === "completed" ? jobOutputPath(job) : null;
    if (!output && probe?.path === job.input_path) return;

    const request = ++loadRequestRef.current;
    const read = (path: string) =>
      engineClient.probeVideo(path, settings.max_short_edge, settings.model).catch(() => null);
    setProbing(true);
    setAnalyzing(false);
    setAnalysis(null);
    const [source, result] = await Promise.all([
      read(job.input_path),
      output ? read(output) : Promise.resolve(null),
    ]);
    if (request !== loadRequestRef.current) return;
    setProbing(false);
    setProbe(source ?? result);
    if (output && !result) {
      setProbeError(`Der fertige Export wurde verschoben oder gelöscht: ${output}`);
    } else if (!source) {
      setProbeError(`Das Originalvideo wurde verschoben oder gelöscht: ${job.input_path}`);
    }
  };

  /** Compare an export from disk, e.g. one that was made before the history was kept. */
  const handleOpenComparison = async () => {
    const output = await engineClient.pickVideoFile("Fertigen Export auswählen");
    if (!output) return;
    setProbeError(null);
    const known = jobs.find((job) => jobOutputPath(job)?.toLowerCase() === output.toLowerCase());
    if (known) {
      await handleOpenJob(known);
      return;
    }
    setOpening(true);
    try {
      let opened = await engineClient.openComparison(output);
      if (!opened) {
        const original = await engineClient.pickVideoFile("Original zu diesem Export auswählen");
        if (!original) return;
        opened = await engineClient.openComparison(output, original);
      }
      if (!opened) return;
      const { id, input_path, preset, finished_at_ms, result } = opened;
      const job: JobRecord = {
        job_id: id,
        mode: "enhance",
        input_path,
        filename: input_path.split(/[\\/]/).pop() ?? input_path,
        preset,
        model: "",
        status: "completed",
        frames_done: result.frames_processed,
        total_frames: result.frames_processed,
        percent: 100,
        fps: 0,
        elapsed_sec: 0,
        eta_sec: 0,
        started_at_ms: finished_at_ms,
        enhance_result: result,
      };
      setJobs((prev) => [job, ...prev.filter((other) => other.job_id !== id)]);
      await handleOpenJob(job);
    } catch (err) {
      setProbeError(err instanceof Error ? err.message : String(err));
    } finally {
      setOpening(false);
    }
  };

  const handleRemoveJob = (jobId: string) => {
    setJobs((prev) => prev.filter((job) => job.job_id !== jobId));
    setActiveJobId((id) => (id === jobId ? null : id));
  };

  const activeViewRef = useRef(activeView);
  activeViewRef.current = activeView;

  // Subscribe to native Tauri drag-and-drop
  useEffect(() => {
    let unlisten: (() => void) | undefined;
    let mounted = true;
    void getCurrentWebview()
      .onDragDropEvent((event) => {
        // The transitions view handles its own drops.
        if (!mounted || activeViewRef.current === "transitions") return;
        const payload = event.payload;
        if (payload.type === "enter" || payload.type === "over") {
          setIsDragging(true);
        } else if (payload.type === "leave") {
          setIsDragging(false);
        } else if (payload.type === "drop") {
          setIsDragging(false);
          const first = payload.paths[0];
          if (first) {
            void handleLoadVideo(first);
          }
        }
      })
      .then((fn) => {
        if (mounted) {
          unlisten = fn;
        } else {
          fn();
        }
      })
      .catch(() => {});

    return () => {
      mounted = false;
      unlisten?.();
    };
  }, [handleLoadVideo]);

  // Subscribe to Python NDJSON worker events from Tauri with early-event buffering
  useEffect(() => {
    let unlisten: (() => void) | undefined;
    let mounted = true;

    const handleEvent = (ev: JobEvent) => {
      const jobId = ev.job_id;
      if (!jobId) return;
      setJobs((prev) => {
        const idx = prev.findIndex((j) => j.job_id === jobId);
        if (idx === -1) {
          const buf = pendingEventsRef.current.get(jobId) ?? [];
          buf.push(ev);
          pendingEventsRef.current.set(jobId, buf);
          return prev;
        }
        return prev.map((job) => (job.job_id === jobId ? applyJobEvent(job, ev) : job));
      });
    };

    void engineClient
      .subscribeJobEvents(handleEvent)
      .then((fn) => {
        if (mounted) {
          unlisten = fn;
        } else {
          fn();
        }
      });

    return () => {
      mounted = false;
      unlisten?.();
    };
  }, []);

  const activeJob = useMemo(
    () => jobs.find((j) => j.job_id === activeJobId) ?? null,
    [jobs, activeJobId]
  );

  const runningJob = useMemo(
    () => jobs.find((j) => j.status === "running") ?? null,
    [jobs]
  );

  const handleSelectPreset = (presetKey: string) => {
    const found = engineInfo?.presets.find((p) => p.key === presetKey);
    if (!found) return;
    setSettings((prev) => ({
      ...prev,
      preset: found.key,
      model: found.model,
      temporal_denoise: found.temporal_denoise,
      ai_strength: found.ai_strength,
      keep_color: found.keep_color ?? prev.keep_color,
      recover_details: found.recover_details ?? 0.0,
      dehalo: found.dehalo ?? 0.0,
      temporal_consistency: found.temporal_consistency ?? 0.0,
      sharpen: found.sharpen,
      clarity: found.clarity,
      deband: found.deband,
      grain: found.grain,
      pipe_bit_depth: found.pipe_bit_depth ?? prev.pipe_bit_depth,
      batch_size: found.key === "fast" ? 2 : 1,
    }));
    if (probe) {
      void engineClient
        .probeVideo(probe.path, settings.max_short_edge, found.model)
        .then(setProbe)
        .catch(() => {});
    }
  };

  const handleSelectExportTarget = (targetKey: string) => {
    const target = engineInfo?.export_targets.find((t) => t.key === targetKey);
    if (!target) return;
    setSettings((prev) => ({
      ...prev,
      export_target: target.key,
      max_short_edge: target.max_short_edge,
    }));
    if (probe) {
      void engineClient
        .probeVideo(probe.path, target.max_short_edge, settings.model)
        .then(setProbe)
        .catch(() => {});
    }
  };

  const handleApplyAutoEstimate = () => {
    if (!analysis) return;
    const ov = analysis.recommended_overrides;
    const nextModel = typeof ov.model === "string" ? ov.model : settings.model;
    setSettings((prev) => ({
      ...prev,
      preset: analysis.recommended_preset,
      export_target: analysis.recommended_export_target,
      max_short_edge: 1080,
      model: nextModel,
      ai_strength:
        typeof ov.ai_strength === "number" ? ov.ai_strength : prev.ai_strength,
      temporal_denoise:
        typeof ov.temporal_denoise === "number"
          ? ov.temporal_denoise
          : prev.temporal_denoise,
      keep_color:
        typeof ov.keep_color === "boolean" ? ov.keep_color : prev.keep_color,
      recover_details:
        typeof ov.recover_details === "number"
          ? ov.recover_details
          : prev.recover_details,
      dehalo: typeof ov.dehalo === "number" ? ov.dehalo : prev.dehalo,
      temporal_consistency:
        typeof ov.temporal_consistency === "number"
          ? ov.temporal_consistency
          : prev.temporal_consistency,
      sharpen: typeof ov.sharpen === "number" ? ov.sharpen : prev.sharpen,
      clarity: typeof ov.clarity === "number" ? ov.clarity : prev.clarity,
      deband: typeof ov.deband === "boolean" ? ov.deband : prev.deband,
      grain: typeof ov.grain === "number" ? ov.grain : prev.grain,
      pipe_bit_depth:
        typeof ov.pipe_bit_depth === "number" ? ov.pipe_bit_depth : prev.pipe_bit_depth,
      batch_size: analysis.recommended_preset === "fast" ? 2 : 1,
    }));
    if (probe) {
      void engineClient
        .probeVideo(probe.path, 1080, nextModel)
        .then(setProbe)
        .catch(() => {});
    }
  };

  const handleUpdateSettings = (patch: Partial<PipelineSettings>) => {
    setSettings((prev) => ({ ...prev, ...patch }));
    if (probe && (patch.model !== undefined || patch.max_short_edge !== undefined)) {
      const nextEdge = patch.max_short_edge ?? settings.max_short_edge;
      const nextModel = patch.model ?? settings.model;
      void engineClient
        .probeVideo(probe.path, nextEdge, nextModel)
        .then(setProbe)
        .catch(() => {});
    }
  };

  const handlePickVideo = async () => {
    const selected = await engineClient.pickVideoFile();
    if (selected) {
      await handleLoadVideo(selected);
    }
  };

  const handlePickOutput = async () => {
    const ext = settings.codec === "prores_ks" ? "mov" : "mp4";
    const defaultName = probe
      ? `${probe.filename.replace(/\.[^.]+$/, "")}_ruby_${settings.preset}.${ext}`
      : undefined;
    const file = await engineClient.pickOutputFile(defaultName);
    if (file) handleUpdateSettings({ output_path: file });
  };

  const handlePickReference = async () => {
    const selected = await engineClient.pickVideoFile();
    if (selected) handleUpdateSettings({ reference_path: selected });
  };

  const buildPayload = (inputPath: string): ExportPayload => ({
    input_path: inputPath,
    output_path: settings.output_path,
    preset: settings.preset,
    start_sec: settings.start_sec,
    duration_sec: settings.duration_sec,
    bitrate_kbps: settings.bitrate_kbps,
    reference_path: settings.reference_path,
    remote: remotePc.useRemote,
    performance: performanceMode,
    config: {
      model: settings.model,
      export_target: settings.export_target,
      max_short_edge: settings.max_short_edge,
      temporal_denoise: settings.temporal_denoise,
      ai_strength: settings.ai_strength,
      keep_color: settings.keep_color,
      recover_details: settings.recover_details,
      dehalo: settings.dehalo,
      temporal_consistency: settings.temporal_consistency,
      scene_change_threshold: settings.scene_change_threshold,
      sharpen: settings.sharpen,
      clarity: settings.clarity,
      deband: settings.deband,
      grain: settings.grain,
      hdr_to_sdr: settings.hdr_to_sdr,
      pipe_bit_depth: settings.pipe_bit_depth,
      maxrate_kbps: settings.maxrate_kbps,
      crf: settings.crf,
      codec: settings.codec,
      x264_preset: settings.x264_preset,
      nvenc_preset: settings.nvenc_preset,
      hwaccel: settings.hwaccel,
      tile_size: settings.tile_size,
      tile_overlap: settings.tile_overlap,
      tile_batch_size: settings.tile_batch_size,
      tile_blending: settings.tile_blending,
      batch_size: settings.batch_size,
      optimize_gpu: settings.optimize_gpu,
      compile_model: settings.compile_model,
      async_io: settings.async_io,
    },
  });

  const startVideoJob = async (mode: JobMode, payload: ExportPayload) => {
    const { job_id } = await engineClient.startJob(mode, payload);
    if (mode === "enhance") exportQueue.markStarted(payload);
    let record: JobRecord = {
      job_id,
      mode,
      input_path: payload.input_path,
      filename: payload.input_path.split(/[\\/]/).pop() ?? payload.input_path,
      preset: payload.preset,
      model: String(payload.config.model ?? ""),
      remote: payload.remote,
      status: "running",
      frames_done: 0,
      total_frames: null,
      percent: 0,
      fps: 0,
      elapsed_sec: 0,
      eta_sec: null,
      started_at_ms: Date.now(),
      status_message:
        mode === "preview" ? "Bereite 2s Social-Vorschau vor…" : "Starte KI-Restauration…",
    };
    for (const ev of pendingEventsRef.current.get(job_id) ?? []) {
      record = applyJobEvent(record, ev);
    }
    pendingEventsRef.current.delete(job_id);
    setJobs((prev) => [record, ...prev]);
    setActiveJobId(job_id);
  };

  const exportQueue = useExportQueue(Boolean(runningJob) || estimating, async (item) => {
    try {
      await startVideoJob("enhance", item.payload);
    } catch (err) {
      setProbeError(err instanceof Error ? err.message : String(err));
      throw err;
    }
  });

  const launchPreview = async () => {
    if (!probe || runningJob) return;
    setProbeError(null);
    try {
      await startVideoJob("preview", {
        ...buildPayload(probe.path),
        output_path: undefined,
        duration_sec:
          settings.duration_sec ?? Math.min(2.0, Math.max(0.5, probe.duration || 2.0)),
      });
    } catch (err) {
      setProbeError(err instanceof Error ? err.message : String(err));
    }
  };

  const launchExport = async (skipCheck = false) => {
    if (!probe || runningJob || checking) return;
    setProbeError(null);
    setWarnings([]);
    const payload = buildPayload(probe.path);
    // The check looks at this PC only, which hardly works during a remote export.
    if (!skipCheck && !payload.remote) {
      setChecking(true);
      try {
        const found = await engineClient.checkResources(performanceMode);
        setWarnings(found);
        if (found.length > 0) return;
      } catch {
        // The check only helps; it must never prevent an export.
      } finally {
        setChecking(false);
      }
    }
    try {
      await startVideoJob("enhance", payload);
    } catch (err) {
      setProbeError(err instanceof Error ? err.message : String(err));
    }
  };

  const estimateExports = async () => {
    if (!probe || runningJob) return;
    const path = probe.path;
    setEstimating(true);
    setEstimates(null);
    setEstimateError(null);
    try {
      const result = await engineClient.estimateExports(buildPayload(path));
      if (probePathRef.current === path) setEstimates(result);
    } catch (err) {
      setEstimateError(err instanceof Error ? err.message : String(err));
    } finally {
      setEstimating(false);
    }
  };

  const enqueueCurrent = () => {
    if (!probe) return;
    exportQueue.enqueue([buildPayload(probe.path)]);
    // A chosen output file belongs to this one video only.
    setSettings((prev) => ({ ...prev, output_path: null }));
    if (runningJob) exportQueue.setActive(true);
  };

  const enqueueFiles = async () => {
    const files = await engineClient.pickVideoFiles();
    if (files.length === 0) return;
    exportQueue.enqueue(
      files.map((file) => ({
        ...buildPayload(file),
        output_path: null,
        start_sec: null,
        duration_sec: null,
      }))
    );
    if (runningJob) exportQueue.setActive(true);
  };

  const refreshInterrupted = useCallback(async (discard?: string) => {
    try {
      setInterrupted(await engineClient.listInterrupted(discard));
    } catch {
      setInterrupted([]);
    }
  }, []);

  const engineReady = engineInfo !== null;
  const isRunning = Boolean(runningJob);
  useEffect(() => {
    if (engineReady && !isRunning) void refreshInterrupted();
  }, [engineReady, isRunning, refreshInterrupted]);

  const launchTransition = async (payload: TransitionPayload, label: string) => {
    if (runningJob) return;
    const { job_id } = await engineClient.startJob("transition", payload);
    let record: JobRecord = {
      job_id,
      mode: "transition",
      input_path: payload.clip_a,
      filename: label,
      preset: payload.style,
      model: payload.model,
      status: "running",
      frames_done: 0,
      total_frames: null,
      percent: 0,
      fps: 0,
      elapsed_sec: 0,
      eta_sec: null,
      started_at_ms: Date.now(),
      status_message: "Bereite Übergang vor…",
    };
    for (const ev of pendingEventsRef.current.get(job_id) ?? []) {
      record = applyJobEvent(record, ev);
    }
    pendingEventsRef.current.delete(job_id);
    setJobs((prev) => [record, ...prev]);
  };

  const handleCancelJob = async (jobId: string) => {
    // Whoever stops an export does not expect the next one to start right away.
    exportQueue.setActive(false);
    await engineClient.cancelJob(jobId);
    if (jobs.some((job) => job.job_id === jobId && job.remote)) {
      // If the other PC cannot be reached, it stops by itself after ten minutes.
      await engineClient.cancelRemoteJob(jobId).catch(() => {});
    }
  };

  const runDiagnostics = ({ deep, send }: { deep: boolean; send: boolean }) => {
    const { preset, output_path, reference_path, ...config } = settings;
    const recent = jobs.slice(0, 5);
    return engineClient.runDiagnostics({
      preset,
      config,
      app: { version: appVersion, runtime: runtimeStatus?.mode ?? null },
      jobs: recent.map((job) => ({
        mode: job.mode,
        status: job.status,
        preset: job.preset,
        model: job.model,
        frames_done: job.frames_done,
        total_frames: job.total_frames,
        fps: job.fps,
        elapsed_sec: job.elapsed_sec,
        stage: job.status_stage ?? null,
        device: job.enhance_result?.device_label ?? null,
        codec: job.enhance_result?.codec_used ?? null,
        tile_size: job.enhance_result?.effective_tile_size ?? null,
        error: job.error_message ?? null,
      })),
      // An export on the paired PC does not use this graphics card.
      job_running: Boolean(runningJob && !runningJob.remote),
      deep,
      send,
      performance: performanceMode,
      private: [
        output_path,
        reference_path,
        ...recent.flatMap((job) => [
          job.input_path,
          job.filename,
          job.enhance_result?.output_path,
        ]),
      ].filter((item): item is string => Boolean(item)),
    });
  };

  const handleRevealPath = async (targetPath: string) => {
    await engineClient.revealInExplorer(targetPath);
  };

  const problemChecks = (engineInfo?.checks ?? [])
    .filter((c) => c.status === "error" || c.status === "warning")
    .slice(0, 1);
  // Never touch the runtime while a job is using it.
  const refreshSystem = () => void (runningJob ? loadEngineInfo() : recheckSystem());

  const needsSetupOverlay = runtimeStatus !== null && !runtimeStatus.ready;

  return (
    <TooltipProvider>
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => e.preventDefault()}
        className="flex h-screen w-screen flex-col overflow-hidden bg-background text-foreground"
      >
        <HeaderBar
          appVersion={appVersion}
          engineInfo={engineInfo}
          loadingInfo={loadingInfo}
          updateState={updateState}
          activeView={activeView}
          onActiveViewChange={setActiveView}
          onRefreshInfo={refreshSystem}
          onOpenUpdate={reopenNotification}
        />

        {needsSetupOverlay ? (
          <RuntimeSetupOverlay
            appVersion={appVersion}
            status={runtimeStatus}
            progress={runtimeProgress}
            settingUp={runtimeSettingUp}
            error={runtimeError}
            onRetry={() => void runRuntimeBootstrap(false)}
          />
        ) : (
          <>
            {infoError && (
              <div className="px-4 pt-3">
                <Alert variant="destructive">
                  <AlertCircle className="h-4 w-4" />
                  <AlertTitle>
                    {explainEngineError(infoError)?.title ?? "Python-Engine nicht erreichbar"}
                  </AlertTitle>
                  <AlertDescription>
                    <EngineErrorHint error={infoError} />
                  </AlertDescription>
                </Alert>
              </div>
            )}

            {activeView === "studio" && problemChecks.length > 0 && (
              <div className="px-4 pt-3">
                <SystemCheckList
                  checks={problemChecks}
                  onRepair={runtimeStatus?.mode === "managed" ? repairRuntime : undefined}
                  disabled={Boolean(runningJob)}
                />
              </div>
            )}

            {/* Stays mounted so clips and results survive switching tabs. */}
            <TransitionView
              active={activeView === "transitions"}
              catalogue={engineInfo?.transitions ?? null}
              jobs={jobs.filter((j) => j.mode === "transition")}
              busy={Boolean(runningJob)}
              onStart={launchTransition}
              onCancelJob={(id) => void handleCancelJob(id)}
              onRevealPath={(p) => void handleRevealPath(p)}
              onOpenInStudio={(p) => void handleLoadVideo(p)}
            />

            {activeView === "transitions" ? null : activeView === "system" ? (
              <ModelsDoctorView
                appVersion={appVersion}
                engineInfo={engineInfo}
                loadingInfo={loadingInfo}
                runtimeStatus={runtimeStatus}
                updateState={updateState}
                isJobRunning={Boolean(runningJob) || remotePc.hostJobs.length > 0}
                remotePc={remotePc}
                onRefreshInfo={refreshSystem}
                onCheckUpdates={() => void checkForUpdates(false)}
                onInstallUpdate={() => {
                  if (!runningJob && remotePc.hostJobs.length === 0) void installUpdate();
                }}
                onRepairRuntime={repairRuntime}
                isLocalExportRunning={Boolean(runningJob && !runningJob.remote)}
                onRunDiagnostics={runDiagnostics}
                onRevealPath={(p) => void handleRevealPath(p)}
              />
            ) : (
              <div className="flex min-h-0 flex-1 overflow-hidden">
                <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
                  <main className="flex-1 min-h-0 overflow-hidden p-4">
                    <PreviewStage
                      probe={probe}
                      probing={probing}
                      analysis={analysis}
                      analyzing={analyzing}
                      currentPreset={settings.preset}
                      probeError={probeError}
                      activeJob={activeJob}
                      isDragging={isDragging}
                      onPickVideo={() => void handlePickVideo()}
                      onApplyAutoEstimate={handleApplyAutoEstimate}
                      onCancelJob={(id) => void handleCancelJob(id)}
                      onRevealPath={(p) => void handleRevealPath(p)}
                    />
                  </main>
                  <ExportQueueCard
                    queue={exportQueue.queue}
                    active={exportQueue.active}
                    interrupted={runningJob || estimating ? [] : interrupted}
                    onSetActive={exportQueue.setActive}
                    onRemove={exportQueue.remove}
                    onResume={(item) => {
                      setInterrupted((prev) => prev.filter((other) => other.id !== item.id));
                      void startVideoJob("enhance", item.payload).catch((err) =>
                        setProbeError(err instanceof Error ? err.message : String(err))
                      );
                    }}
                    onDiscard={(id) => void refreshInterrupted(id)}
                  />
                  <JobQueueBar
                    jobs={jobs.filter((j) => j.mode !== "transition")}
                    activeJobId={activeJobId}
                    onSelectJob={(id) => {
                      const job = jobs.find((j) => j.job_id === id);
                      if (job) void handleOpenJob(job);
                    }}
                    onRemoveJob={handleRemoveJob}
                    onOpenComparison={() => void handleOpenComparison()}
                    opening={opening}
                    onRevealPath={(p) => void handleRevealPath(p)}
                  />
                </div>

                <SettingsPanel
                  engineInfo={engineInfo}
                  probe={probe}
                  analysis={analysis}
                  settings={settings}
                  isRunning={Boolean(runningJob)}
                  onSelectPreset={handleSelectPreset}
                  onSelectExportTarget={handleSelectExportTarget}
                  onApplyAutoEstimate={handleApplyAutoEstimate}
                  onUpdateSettings={handleUpdateSettings}
                  onPickOutput={() => void handlePickOutput()}
                  onPickReference={() => void handlePickReference()}
                  remotePcName={remotePc.peer?.name ?? null}
                  useRemote={remotePc.useRemote}
                  onUseRemoteChange={remotePc.setUseRemote}
                  performanceMode={performanceMode}
                  onPerformanceModeChange={(on) => {
                    localStorage.setItem(PERFORMANCE_KEY, on ? "1" : "0");
                    setPerformanceMode(on);
                  }}
                  checking={checking}
                  warnings={warnings}
                  estimates={estimates}
                  estimating={estimating}
                  estimateError={estimateError}
                  onStartPreview={() => void launchPreview()}
                  onStartExport={() => void launchExport()}
                  onConfirmExport={() => void launchExport(true)}
                  onDismissWarnings={() => setWarnings([])}
                  onEstimate={() => void estimateExports()}
                  onEnqueue={enqueueCurrent}
                  onEnqueueFiles={() => void enqueueFiles()}
                  onCancel={() => {
                    if (runningJob) void handleCancelJob(runningJob.job_id);
                  }}
                />
              </div>
            )}
          </>
        )}

        {!needsSetupOverlay && showNotification && (
          <UpdateNotification
            updateState={updateState}
            isJobRunning={Boolean(runningJob) || remotePc.hostJobs.length > 0}
            onInstall={() => {
              if (!runningJob && remotePc.hostJobs.length === 0) void installUpdate();
            }}
            onRetryCheck={() => void checkForUpdates(false)}
            onDismiss={dismissNotification}
          />
        )}
      </div>
    </TooltipProvider>
  );
}

export default App;
