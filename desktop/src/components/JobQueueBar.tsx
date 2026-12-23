import { CheckCircle2, FolderOpen, Loader2, SplitSquareHorizontal, X, XCircle } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ScrollArea, ScrollBar } from "@/components/ui/scroll-area";
import type { JobRecord } from "@/lib/types";
import { cn } from "@/lib/utils";

interface JobQueueBarProps {
  jobs: JobRecord[];
  activeJobId: string | null;
  onSelectJob: (jobId: string) => void;
  onRevealPath: (path: string) => void;
  onRemoveJob: (jobId: string) => void;
  onOpenComparison: () => void;
  opening: boolean;
}

export function JobQueueBar({
  jobs,
  activeJobId,
  onSelectJob,
  onRevealPath,
  onRemoveJob,
  onOpenComparison,
  opening,
}: JobQueueBarProps) {
  return (
    <div className="shrink-0 border-t bg-card/60 px-4 py-2">
      <ScrollArea className="w-full whitespace-nowrap">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground mr-1">
            Verlauf
          </span>
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-7 gap-1.5 text-xs"
            disabled={opening}
            title="Einen früheren Export von der Festplatte wieder neben dem Original ansehen"
            onClick={onOpenComparison}
          >
            {opening ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <SplitSquareHorizontal className="h-3.5 w-3.5" />
            )}
            {opening ? "Vergleich wird erstellt…" : "Fertigen Export öffnen…"}
          </Button>
          {jobs.map((job) => {
            const isSelected = job.job_id === activeJobId;
            const outTarget =
              job.enhance_result?.output_path ?? job.benchmark_result?.output_dir;
            const modeTag =
              job.mode === "preview" ? "Vorschau" : job.mode === "benchmark" ? "A/B" : "Export";
            return (
              <div
                key={job.job_id}
                title={`${job.input_path}\n${new Date(job.started_at_ms).toLocaleString("de-DE")}`}
                onClick={() => onSelectJob(job.job_id)}
                className={cn(
                  "flex cursor-pointer items-center gap-2 rounded-md border px-2.5 py-1 text-xs transition-colors",
                  isSelected
                    ? "border-primary bg-primary/15"
                    : "border-border bg-background/60 hover:bg-accent/60"
                )}
              >
                {job.status === "running" && (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-primary" />
                )}
                {job.status === "completed" && (
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                )}
                {(job.status === "failed" || job.status === "cancelled") && (
                  <XCircle className="h-3.5 w-3.5 text-destructive" />
                )}

                <span className="max-w-[140px] truncate font-medium">{job.filename}</span>
                <Badge variant="outline" className="text-[10px] px-1 py-0">
                  {modeTag}
                  {job.preset && ` · ${job.preset}`}
                </Badge>
                <span className="tabular-nums text-[11px] text-muted-foreground">
                  {job.status === "running"
                    ? `${Math.round(job.percent)}%`
                    : job.status === "completed"
                      ? new Date(job.started_at_ms).toLocaleDateString("de-DE")
                      : job.status}
                </span>
                {outTarget && (
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    className="h-5 w-5"
                    title="Ausgabe im Explorer öffnen"
                    onClick={(e) => {
                      e.stopPropagation();
                      onRevealPath(outTarget);
                    }}
                  >
                    <FolderOpen className="h-3 w-3" />
                  </Button>
                )}
                {job.status !== "running" && (
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    className="h-5 w-5"
                    title="Aus dem Verlauf entfernen (die Videodatei bleibt erhalten)"
                    onClick={(e) => {
                      e.stopPropagation();
                      onRemoveJob(job.job_id);
                    }}
                  >
                    <X className="h-3 w-3" />
                  </Button>
                )}
              </div>
            );
          })}
        </div>
        <ScrollBar orientation="horizontal" />
      </ScrollArea>
    </div>
  );
}
