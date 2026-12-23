import type { JobRecord } from "@/lib/types";

const STORAGE_KEY = "ruby-ai.history";
const MAX_ENTRIES = 50;

export function jobOutputPath(job: JobRecord): string | null {
  return job.enhance_result?.output_path ?? job.benchmark_result?.artifacts.enhanced?.path ?? null;
}

export function loadHistory(): JobRecord[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(saved) ? (saved as JobRecord[]) : [];
  } catch {
    return [];
  }
}

/** Keep finished exports and previews so that their comparison can be opened after a restart. */
export function saveHistory(jobs: JobRecord[]): void {
  const seen = new Set<string>();
  const finished = jobs.filter((job) => {
    const output = job.status === "completed" ? jobOutputPath(job)?.toLowerCase() : undefined;
    // A repeated export replaced the older file, so the older entry shows nothing of its own.
    if (!output || seen.has(output)) return false;
    seen.add(output);
    return true;
  });
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(finished.slice(0, MAX_ENTRIES)));
  } catch {
    // A full storage must not disturb a running export.
  }
}
