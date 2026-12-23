import { useCallback, useEffect, useRef, useState } from "react";
import type { ExportPayload, QueuedExport } from "@/lib/types";

const STORAGE_KEY = "ruby-ai.export-queue";

function loadQueue(): QueuedExport[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(saved) ? (saved as QueuedExport[]) : [];
  } catch {
    return [];
  }
}

/** Where the engine writes to when no explicit output path is set. */
function outputKey(payload: ExportPayload): string {
  const target =
    payload.output_path ??
    `${payload.input_path.replace(/\.[^.\\/]+$/, "")}_ruby_${payload.preset}`;
  return target.replace(/\.[^.\\/]+$/, "").toLowerCase();
}

/** Keep two queued exports from overwriting each other's file. */
function withFreeOutput(payload: ExportPayload, taken: Set<string>): ExportPayload {
  if (!taken.has(outputKey(payload))) return payload;
  const ext = payload.config.codec === "prores_ks" ? "mov" : "mp4";
  const base = payload.input_path.replace(/\.([^.\\/]+)$/, "_$1");
  for (let n = 1; ; n += 1) {
    const candidate = {
      ...payload,
      output_path: `${base}_ruby_${payload.preset}${n > 1 ? `_${n}` : ""}.${ext}`,
    };
    if (!taken.has(outputKey(candidate))) return candidate;
  }
}

/**
 * Exports that run one after another. The list survives an app restart, but then waits for the
 * user instead of suddenly occupying the graphics card.
 */
export function useExportQueue(busy: boolean, start: (item: QueuedExport) => Promise<void>) {
  const [queue, setQueue] = useState<QueuedExport[]>(loadQueue);
  const [active, setActive] = useState(false);
  const startingRef = useRef(false);
  const startRef = useRef(start);
  const startedOutputsRef = useRef(new Set<string>());
  startRef.current = start;

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(queue));
  }, [queue]);

  useEffect(() => {
    if (!active || busy || startingRef.current) return;
    const next = queue[0];
    if (!next) {
      setActive(false);
      return;
    }
    startingRef.current = true;
    void startRef
      .current(next)
      .then(() => setQueue((prev) => prev.filter((item) => item.id !== next.id)))
      // The engine itself did not start, so every following export would fail as well.
      .catch(() => setActive(false))
      .finally(() => {
        startingRef.current = false;
      });
  }, [active, busy, queue]);

  const enqueue = useCallback((payloads: ExportPayload[]) => {
    setQueue((prev) => {
      const taken = new Set([
        ...startedOutputsRef.current,
        ...prev.map((item) => outputKey(item.payload)),
      ]);
      const added = payloads.map((payload) => {
        const unique = withFreeOutput(payload, taken);
        taken.add(outputKey(unique));
        return {
          id: crypto.randomUUID(),
          filename: payload.input_path.split(/[\\/]/).pop() ?? payload.input_path,
          payload: unique,
        };
      });
      return [...prev, ...added];
    });
  }, []);

  /** Remember files written in this session so that queued exports do not replace them. */
  const markStarted = useCallback((payload: ExportPayload) => {
    startedOutputsRef.current.add(outputKey(payload));
  }, []);

  const remove = useCallback((id: string) => {
    setQueue((prev) => prev.filter((item) => item.id !== id));
  }, []);

  return { queue, active, setActive, enqueue, remove, markStarted };
}
