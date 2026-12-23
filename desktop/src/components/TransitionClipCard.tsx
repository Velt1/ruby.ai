import { useEffect, useRef, useState } from "react";
import { FolderOpen, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { engineClient } from "@/lib/engine-client";
import type { VideoProbe } from "@/lib/types";

interface TransitionClipCardProps {
  title: string;
  hint: string;
  probe: VideoProbe | null;
  loading: boolean;
  cut: number;
  disabled: boolean;
  onPick: () => void;
  onCutChange: (cut: number) => void;
}

export function TransitionClipCard({
  title,
  hint,
  probe,
  loading,
  cut,
  disabled,
  onPick,
  onCutChange,
}: TransitionClipCardProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [unplayable, setUnplayable] = useState(false);

  useEffect(() => setUnplayable(false), [probe?.path]);

  // Show the exact picture the AI will receive.
  const seek = () => {
    const video = videoRef.current;
    if (video && video.readyState > 0) {
      video.currentTime = Math.min(cut, Math.max(0, video.duration - 0.05));
    }
  };
  useEffect(seek, [cut]);

  return (
    <section className="flex min-w-0 flex-1 flex-col gap-2 rounded-lg border bg-card/60 p-3">
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0">
          <p className="text-xs font-semibold">{title}</p>
          <p className="truncate text-[11px] text-muted-foreground">
            {probe ? `${probe.filename} · ${probe.display_width}×${probe.display_height}` : hint}
          </p>
        </div>
        {probe && (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-7 shrink-0 text-xs"
            disabled={disabled}
            onClick={onPick}
          >
            Ändern
          </Button>
        )}
      </div>

      <div className="flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-md bg-black/60">
        {loading ? (
          <Loader2 className="h-5 w-5 animate-spin text-primary" />
        ) : !probe ? (
          <Button
            type="button"
            variant="secondary"
            size="sm"
            className="gap-1.5 text-xs"
            disabled={disabled}
            onClick={onPick}
          >
            <FolderOpen className="h-3.5 w-3.5" />
            Video auswählen
          </Button>
        ) : unplayable ? (
          <img
            src={engineClient.toMediaUrl(probe.poster_path) ?? undefined}
            alt=""
            className="h-full w-full object-contain"
          />
        ) : (
          <video
            ref={videoRef}
            src={engineClient.toMediaUrl(probe.path) ?? undefined}
            muted
            playsInline
            preload="auto"
            className="h-full w-full object-contain"
            onLoadedData={seek}
            onError={() => setUnplayable(true)}
          />
        )}
      </div>

      {probe && (
        <div className="space-y-1.5">
          <div className="flex justify-between text-[11px] text-muted-foreground">
            <span>Schnittpunkt</span>
            <span className="tabular-nums">
              {cut.toFixed(1)} s von {probe.duration.toFixed(1)} s
            </span>
          </div>
          <Slider
            aria-label={`Schnittpunkt ${title}`}
            min={0}
            max={probe.duration}
            step={0.04}
            value={[cut]}
            disabled={disabled}
            onValueChange={([value]) => onCutChange(value)}
          />
        </div>
      )}
    </section>
  );
}
