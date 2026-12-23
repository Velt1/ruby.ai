import { ListVideo, Pause, Play, RotateCcw, Trash2, X } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { InterruptedExport, QueuedExport } from "@/lib/types";

interface ExportQueueCardProps {
  queue: QueuedExport[];
  active: boolean;
  interrupted: InterruptedExport[];
  onSetActive: (active: boolean) => void;
  onRemove: (id: string) => void;
  onResume: (item: InterruptedExport) => void;
  onDiscard: (id: string) => void;
}

export function ExportQueueCard({
  queue,
  active,
  interrupted,
  onSetActive,
  onRemove,
  onResume,
  onDiscard,
}: ExportQueueCardProps) {
  if (queue.length === 0 && interrupted.length === 0) return null;

  return (
    <div className="max-h-44 shrink-0 space-y-2 overflow-y-auto border-t bg-card/60 px-4 py-2 text-xs">
      {interrupted.map((item) => (
        <div key={item.id} className="flex items-center gap-2">
          <RotateCcw className="h-3.5 w-3.5 shrink-0 text-amber-400" />
          <span className="min-w-0 flex-1 truncate">
            <span className="font-medium">{item.filename}</span>
            <span className="text-muted-foreground">
              {" "}
              · unterbrochen
              {item.percent != null ? ` bei ${Math.floor(item.percent)} %` : ""} ·{" "}
              {item.payload.preset}
            </span>
          </span>
          <Button
            type="button"
            size="sm"
            className="h-7 text-xs"
            onClick={() => onResume(item)}
          >
            Fortsetzen
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="h-7 w-7"
            title="Angefangenen Export löschen"
            onClick={() => onDiscard(item.id)}
          >
            <Trash2 className="h-3.5 w-3.5" />
          </Button>
        </div>
      ))}

      {queue.length > 0 && (
        <>
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-2 font-medium">
              <ListVideo className="h-3.5 w-3.5 text-primary" />
              Warteschlange ({queue.length})
              {!active && <Badge variant="outline">angehalten</Badge>}
            </span>
            <Button
              type="button"
              variant={active ? "outline" : "default"}
              size="sm"
              className="h-7 gap-1.5 text-xs"
              title={active ? "Der laufende Export wird noch fertig" : undefined}
              onClick={() => onSetActive(!active)}
            >
              {active ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {active ? "Anhalten" : "Starten"}
            </Button>
          </div>
          {queue.map((item, index) => (
            <div key={item.id} className="flex items-center gap-2 text-muted-foreground">
              <span className="w-4 shrink-0 text-right tabular-nums">{index + 1}.</span>
              <span className="min-w-0 flex-1 truncate" title={item.payload.input_path}>
                {item.filename} · {item.payload.preset}
              </span>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="h-6 w-6"
                title="Aus der Warteschlange entfernen"
                onClick={() => onRemove(item.id)}
              >
                <X className="h-3.5 w-3.5" />
              </Button>
            </div>
          ))}
        </>
      )}
    </div>
  );
}
