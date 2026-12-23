import { useCallback, useEffect, useRef, useState } from "react";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { AlertCircle, Film, FolderOpen, Loader2, Sparkles, Wand2, X } from "lucide-react";
import { CloudKeyCard } from "@/components/CloudKeyCard";
import { TransitionClipCard } from "@/components/TransitionClipCard";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Switch } from "@/components/ui/switch";
import { engineClient } from "@/lib/engine-client";
import type {
  JobRecord,
  TransitionCatalogue,
  TransitionPayload,
  VideoProbe,
} from "@/lib/types";
import { cn } from "@/lib/utils";

const LIMIT_STORAGE_KEY = "ruby-ai:transition-limit-usd";
const DEFAULT_LIMIT = 10;
const FORMAT_LABELS: Record<string, string> = {
  auto: "Wie Clip A",
  "9:16": "Hochkant 9:16",
  "16:9": "Quer 16:9",
  "1:1": "Quadrat",
};

const usd = (value: number) =>
  `${value.toLocaleString("de-DE", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} $`;

interface Clip {
  probe: VideoProbe | null;
  loading: boolean;
  cut: number;
}
const EMPTY_CLIP: Clip = { probe: null, loading: false, cut: 0 };

interface TransitionViewProps {
  active: boolean;
  catalogue: TransitionCatalogue | null;
  jobs: JobRecord[];
  busy: boolean;
  onStart: (payload: TransitionPayload, label: string) => Promise<void>;
  onCancelJob: (jobId: string) => void;
  onRevealPath: (path: string) => void;
  onOpenInStudio: (path: string) => void;
}

function Chip({
  selected,
  disabled,
  onClick,
  children,
}: {
  selected: boolean;
  disabled: boolean;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      disabled={disabled}
      onClick={onClick}
      className={cn(
        "rounded-md border px-2.5 py-1.5 text-xs transition-colors disabled:opacity-50",
        selected ? "border-primary bg-primary/15" : "bg-background/60 hover:bg-accent/60"
      )}
    >
      {children}
    </button>
  );
}

export function TransitionView({
  active,
  catalogue,
  jobs,
  busy,
  onStart,
  onCancelJob,
  onRevealPath,
  onOpenInStudio,
}: TransitionViewProps) {
  const [clipA, setClipA] = useState<Clip>(EMPTY_CLIP);
  const [clipB, setClipB] = useState<Clip>(EMPTY_CLIP);
  const [modelKey, setModelKey] = useState<string | null>(null);
  const [style, setStyle] = useState("morph");
  const [prompt, setPrompt] = useState("");
  const [wantedDuration, setWantedDuration] = useState(5);
  const [format, setFormat] = useState("auto");
  const [upscale, setUpscale] = useState(true);
  const [limit, setLimit] = useState(() => {
    const stored = Number.parseFloat(localStorage.getItem(LIMIT_STORAGE_KEY) ?? "");
    return Number.isFinite(stored) && stored >= 0 ? stored : DEFAULT_LIMIT;
  });
  const [hasKey, setHasKey] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [shownJobId, setShownJobId] = useState<string | null>(null);

  useEffect(() => {
    engineClient.hasCloudKey().then(setHasKey, (err) => setError(String(err)));
  }, []);

  const loadClip = useCallback(async (slot: "a" | "b", path: string) => {
    const setClip = slot === "a" ? setClipA : setClipB;
    setError(null);
    setClip({ ...EMPTY_CLIP, loading: true });
    try {
      const probe = await engineClient.probeVideo(path);
      setClip({ probe, loading: false, cut: slot === "a" ? probe.duration : 0 });
    } catch (err) {
      setClip(EMPTY_CLIP);
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const pickClip = async (slot: "a" | "b") => {
    const path = await engineClient.pickVideoFile();
    if (path) await loadClip(slot, path);
  };

  const hasClipA = clipA.probe !== null;
  const runningJob = jobs.find((j) => j.status === "running") ?? null;
  const locked = busy || starting;

  // Dropped files fill clip A first, then clip B.
  const dropRef = useRef<(paths: string[]) => void>(() => {});
  dropRef.current = (paths) => {
    if (!active || locked) return;
    const slots: ("a" | "b")[] = hasClipA && paths.length === 1 ? ["b"] : ["a", "b"];
    paths.slice(0, slots.length).forEach((path, i) => void loadClip(slots[i], path));
  };
  useEffect(() => {
    const unlisten = getCurrentWebview().onDragDropEvent((event) => {
      if (event.payload.type === "drop") dropRef.current(event.payload.paths);
    });
    return () => void unlisten.then((fn) => fn()).catch(() => {});
  }, []);

  if (!active) return null;
  if (!catalogue) {
    return (
      <div className="flex flex-1 items-center justify-center gap-2 text-xs text-muted-foreground">
        <Loader2 className="h-4 w-4 animate-spin text-primary" />
        Modelle werden geladen. Dauert es länger, schau bitte unter „Modelle & System“ nach.
      </div>
    );
  }

  const model = catalogue.models.find((m) => m.key === modelKey) ?? catalogue.models[0];
  const duration = model.durations.reduce((best, d) =>
    Math.abs(d - wantedDuration) < Math.abs(best - wantedDuration) ? d : best
  );
  const cost = model.usd_per_sec * duration;
  // The newest finished job knows more than the catalogue loaded at startup.
  const monthUsd = Math.max(
    catalogue.month_usd,
    ...jobs.map((j) => j.transition_result?.month_usd ?? 0)
  );
  const overLimit = monthUsd + cost > limit + 1e-9;
  const labelOf = (key: string) => catalogue.models.find((m) => m.key === key)?.label ?? key;

  const finished = jobs.filter((j) => j.transition_result);
  const shown = finished.find((j) => j.job_id === shownJobId) ?? null;
  const latest = jobs[0];

  const blocker = !clipA.probe || !clipB.probe
    ? "Bitte zwei Clips auswählen"
    : !hasKey
      ? "Bitte zuerst mit fal.ai verbinden"
      : style === "custom" && !prompt.trim()
        ? "Bitte den Übergang beschreiben"
        : overLimit
          ? "Monatslimit erreicht"
          : null;

  const start = async () => {
    if (blocker || locked || !clipA.probe || !clipB.probe) return;
    setStarting(true);
    setError(null);
    setShownJobId(null);
    try {
      await onStart(
        {
          clip_a: clipA.probe.path,
          clip_b: clipB.probe.path,
          model: model.key,
          style,
          prompt,
          duration,
          cut_a: clipA.cut,
          cut_b: clipB.cut,
          format,
          upscale,
          monthly_limit_usd: limit,
        },
        `${model.label} · ${catalogue.styles.find((s) => s.key === style)?.label ?? style}`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  };

  const updateLimit = (raw: string) => {
    const value = Math.max(0, Number.parseFloat(raw) || 0);
    setLimit(value);
    localStorage.setItem(LIMIT_STORAGE_KEY, String(value));
  };

  return (
    <div className="flex min-h-0 flex-1 overflow-hidden">
      <main className="flex min-w-0 flex-1 flex-col gap-3 p-4">
        {error && (
          <Alert variant="destructive">
            <AlertCircle className="h-4 w-4" />
            <AlertTitle>Das hat nicht geklappt</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
        {latest?.status === "failed" && (
          <Alert variant="destructive">
            <AlertCircle className="h-4 w-4" />
            <AlertTitle>Übergang fehlgeschlagen ({latest.filename})</AlertTitle>
            <AlertDescription className="break-words">{latest.error_message}</AlertDescription>
          </Alert>
        )}

        {shown?.transition_result ? (
          <section className="flex min-h-0 flex-1 flex-col gap-2 rounded-lg border bg-card/60 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-semibold">
                {shown.filename}
                <span className="ml-2 font-normal text-muted-foreground">
                  {shown.transition_result.width}×{shown.transition_result.height} ·{" "}
                  {shown.transition_result.upscaled ? "nachgeschärft" : "nicht nachgeschärft"} · ca.{" "}
                  {usd(shown.transition_result.cost_usd)}
                </span>
              </p>
              <div className="flex gap-1.5">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  className="h-7 gap-1.5 text-xs"
                  onClick={() => onRevealPath(shown.transition_result!.output_path)}
                >
                  <FolderOpen className="h-3.5 w-3.5" />
                  Im Ordner zeigen
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  className="h-7 gap-1.5 text-xs"
                  disabled={locked}
                  onClick={() => onOpenInStudio(shown.transition_result!.output_path)}
                >
                  <Film className="h-3.5 w-3.5" />
                  Im Studio öffnen
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className="h-7 gap-1.5 text-xs"
                  onClick={() => setShownJobId(null)}
                >
                  <X className="h-3.5 w-3.5" />
                  Schließen
                </Button>
              </div>
            </div>
            <video
              key={shown.job_id}
              src={engineClient.toMediaUrl(shown.transition_result.output_path) ?? undefined}
              controls
              autoPlay
              loop
              className="min-h-0 w-full flex-1 rounded-md bg-black/60 object-contain"
            />
          </section>
        ) : (
          <div className="flex min-h-0 flex-1 gap-3">
            <TransitionClipCard
              title="Clip A"
              hint="Damit fängt das Video an"
              {...clipA}
              disabled={locked}
              onPick={() => void pickClip("a")}
              onCutChange={(cut) => setClipA((c) => ({ ...c, cut }))}
            />
            <TransitionClipCard
              title="Clip B"
              hint="Dahin geht der Übergang"
              {...clipB}
              disabled={locked}
              onPick={() => void pickClip("b")}
              onCutChange={(cut) => setClipB((c) => ({ ...c, cut }))}
            />
          </div>
        )}

        {runningJob && (
          <div className="flex items-center gap-3 rounded-lg border bg-card/60 px-3 py-2.5 text-xs">
            <Loader2 className="h-4 w-4 shrink-0 animate-spin text-primary" />
            <div className="min-w-0 flex-1">
              <p className="font-medium">{runningJob.status_message}</p>
              <p className="text-muted-foreground">
                {runningJob.filename}
                {runningJob.status_detail ? ` · ${runningJob.status_detail}` : ""}
              </p>
            </div>
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="h-7 text-xs"
              onClick={() => onCancelJob(runningJob.job_id)}
            >
              Abbrechen
            </Button>
          </div>
        )}

        {finished.length > 0 && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] text-muted-foreground">Ergebnisse vergleichen</span>
            {finished.map((job) => (
              <Chip
                key={job.job_id}
                selected={job.job_id === shownJobId}
                disabled={false}
                onClick={() => setShownJobId(job.job_id)}
              >
                {job.filename} · {usd(job.transition_result!.cost_usd)}
              </Chip>
            ))}
          </div>
        )}
      </main>

      <aside className="flex w-[390px] shrink-0 flex-col border-l bg-card/40">
        <ScrollArea className="min-h-0 flex-1">
          <div className="space-y-5 p-4">
            <CloudKeyCard hasKey={hasKey} disabled={locked} onChange={setHasKey} />

            <section className="space-y-2">
              <h2 className="text-xs font-semibold">Übergang</h2>
              <div className="flex flex-wrap gap-1.5">
                {catalogue.styles.map((s) => (
                  <Chip
                    key={s.key}
                    selected={s.key === style}
                    disabled={locked}
                    onClick={() => setStyle(s.key)}
                  >
                    {s.label}
                  </Chip>
                ))}
              </div>
              <textarea
                aria-label="Beschreibung des Übergangs"
                value={prompt}
                maxLength={800}
                rows={2}
                disabled={locked}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder={
                  style === "custom"
                    ? "Beschreibe den Übergang, am besten auf Englisch"
                    : "Zusätzliche Wünsche (optional, am besten auf Englisch)"
                }
                className="w-full resize-none rounded-md border border-input bg-background px-2.5 py-1.5 text-xs placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              />
            </section>

            <section className="space-y-2">
              <h2 className="text-xs font-semibold">KI-Modell</h2>
              <div className="space-y-1.5">
                {catalogue.models.map((m) => (
                  <button
                    key={m.key}
                    type="button"
                    aria-pressed={m.key === model.key}
                    disabled={locked}
                    onClick={() => setModelKey(m.key)}
                    className={cn(
                      "flex w-full items-center justify-between gap-3 rounded-md border px-3 py-2 text-left text-xs transition-colors disabled:opacity-50",
                      m.key === model.key
                        ? "border-primary bg-primary/15"
                        : "bg-background/60 hover:bg-accent/60"
                    )}
                  >
                    <span className="min-w-0">
                      <span className="block font-medium">{m.label}</span>
                      <span className="block text-[11px] text-muted-foreground">{m.note}</span>
                    </span>
                    <span className="shrink-0 tabular-nums text-muted-foreground">
                      {usd(m.usd_per_sec * 5)} / 5 s
                    </span>
                  </button>
                ))}
              </div>
            </section>

            <section className="space-y-2">
              <h2 className="text-xs font-semibold">Länge und Format</h2>
              <div className="flex flex-wrap gap-1.5">
                {model.durations.map((d) => (
                  <Chip
                    key={d}
                    selected={d === duration}
                    disabled={locked}
                    onClick={() => setWantedDuration(d)}
                  >
                    {d} s
                  </Chip>
                ))}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {catalogue.formats.map((f) => (
                  <Chip
                    key={f}
                    selected={f === format}
                    disabled={locked}
                    onClick={() => setFormat(f)}
                  >
                    {FORMAT_LABELS[f] ?? f}
                  </Chip>
                ))}
              </div>
              <div className="flex items-center justify-between gap-3 pt-1">
                <Label htmlFor="transition-upscale" className="text-xs font-normal">
                  Übergang lokal nachschärfen (braucht NVIDIA-Karte)
                </Label>
                <Switch
                  id="transition-upscale"
                  checked={upscale}
                  disabled={locked}
                  onCheckedChange={setUpscale}
                />
              </div>
            </section>

            <section className="space-y-1.5">
              <div className="flex items-center justify-between gap-3">
                <Label htmlFor="transition-limit" className="text-xs font-normal">
                  Monatslimit in Dollar
                </Label>
                <Input
                  id="transition-limit"
                  type="number"
                  min={0}
                  step={1}
                  className="w-20 text-right"
                  value={limit}
                  disabled={locked}
                  onChange={(e) => updateLimit(e.target.value)}
                />
              </div>
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                Diesen Monat auf diesem PC: ca. {usd(monthUsd)}. Preise laut fal.ai, Stand{" "}
                {catalogue.prices_checked_on.split("-").reverse().join(".")}, ohne Steuern. An
                fal.ai gehen nur die zwei Bilder am Schnitt und der Text, nicht die ganzen Videos.
              </p>
            </section>
          </div>
        </ScrollArea>

        <div className="space-y-1.5 border-t p-4">
          <Button
            type="button"
            className="w-full gap-2"
            disabled={Boolean(blocker) || locked}
            onClick={() => void start()}
          >
            {locked ? <Loader2 className="h-4 w-4 animate-spin" /> : <Wand2 className="h-4 w-4" />}
            Übergang erzeugen · ca. {usd(cost)}
          </Button>
          <p className="flex items-center justify-center gap-1.5 text-center text-[11px] text-muted-foreground">
            {blocker ?? (
              <>
                <Sparkles className="h-3 w-3" />
                {labelOf(model.key)}, {duration} Sekunden. Jeder Versuch kostet.
              </>
            )}
          </p>
        </div>
      </aside>
    </div>
  );
}
