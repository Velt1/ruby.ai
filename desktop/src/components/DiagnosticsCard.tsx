import { useEffect, useState } from "react";
import { Check, Copy, FolderOpen, Gauge, Loader2, Send, Stethoscope } from "lucide-react";
import { SystemCheckList } from "@/components/SystemCheckList";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import type { DiagnosticsResult } from "@/lib/types";

interface DiagnosticsCardProps {
  isJobRunning: boolean;
  disabled: boolean;
  /** An own export runs right now, so the graphics card is not free for a test. */
  isGpuBusy: boolean;
  /** Name of the paired PC that can receive the report. */
  peerName: string | null;
  onRun: (options: { deep: boolean; send: boolean }) => Promise<DiagnosticsResult>;
  onRevealPath: (path: string) => void;
}

export function DiagnosticsCard({
  isJobRunning,
  isGpuBusy,
  disabled,
  peerName,
  onRun,
  onRevealPath,
}: DiagnosticsCardProps) {
  const [running, setRunning] = useState<"short" | "deep" | null>(null);
  const [seconds, setSeconds] = useState(0);
  const [result, setResult] = useState<DiagnosticsResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!running) return;
    const begin = Date.now();
    setSeconds(0);
    const timer = window.setInterval(
      () => setSeconds(Math.round((Date.now() - begin) / 1000)),
      1000
    );
    return () => window.clearInterval(timer);
  }, [running]);

  const run = async (deep: boolean) => {
    setRunning(deep ? "deep" : "short");
    setResult(null);
    setError(null);
    setCopied(false);
    try {
      setResult(await onRun({ deep, send: deep && peerName !== null }));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(null);
    }
  };

  const copy = async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.text);
      setCopied(true);
    } catch {
      setError("Kopieren hat nicht geklappt. Bitte stattdessen die Datei verschicken.");
    }
  };

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle>Zu langsam? Diagnose erstellen</CardTitle>
            <CardDescription>
              {isJobRunning
                ? "Beobachtet den laufenden Export, ohne ihn zu unterbrechen."
                : "Misst Grafikkarte, KI und Video-Export mit deinen Einstellungen."}
            </CardDescription>
          </div>
          <Button
            type="button"
            size="sm"
            className="h-8 gap-1.5 text-xs"
            variant="outline"
            disabled={disabled || running !== null}
            onClick={() => void run(false)}
          >
            {running === "short" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Stethoscope className="h-3.5 w-3.5" />
            )}
            {running === "short" ? "Diagnose läuft…" : "Kurze Diagnose"}
          </Button>
        </div>
      </CardHeader>
      <CardContent className="space-y-3 text-xs">
        <div className="flex flex-wrap items-center gap-3 rounded-lg border bg-background/40 p-3">
          <div className="min-w-0 flex-1 basis-64 space-y-1">
            <p className="font-semibold">Ausführliche Diagnose mit Testvideo</p>
            <p className="text-muted-foreground">
              Exportiert im Hintergrund ein Testvideo auf diesem PC und misst dabei Grafikkarte,
              Prozessor, Arbeitsspeicher und Festplatte. Dauert etwa 2 bis 4 Minuten.
              {peerName && ` Der Bericht geht danach an „${peerName}“.`}
            </p>
            {isGpuBusy && running === null && (
              <p className="text-muted-foreground">Möglich, sobald der Export fertig ist.</p>
            )}
          </div>
          <Button
            type="button"
            size="sm"
            className="h-8 gap-1.5 text-xs"
            disabled={disabled || isGpuBusy || running !== null}
            onClick={() => void run(true)}
          >
            {running === "deep" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : peerName ? (
              <Send className="h-3.5 w-3.5" />
            ) : (
              <Gauge className="h-3.5 w-3.5" />
            )}
            {running === "deep"
              ? "Test läuft…"
              : peerName
                ? `Testen und an „${peerName}“ senden`
                : "Ausführlich testen"}
          </Button>
        </div>
        {running && (
          <p className="text-muted-foreground">
            {running === "deep"
              ? "Bitte ruby.ai offen lassen und keinen Export starten."
              : "Das dauert meist unter einer Minute. Bitte keinen Export starten."}{" "}
            Läuft seit {seconds} Sekunden.
          </p>
        )}
        {result?.sent_to && (
          <p className="text-emerald-400">Bericht an „{result.sent_to}“ gesendet.</p>
        )}
        {result?.send_error && (
          <p className="break-words text-destructive">
            Der Bericht ist fertig, konnte aber nicht gesendet werden: {result.send_error}
          </p>
        )}
        {error && <p className="break-words text-destructive">{error}</p>}
        {result && (
          <>
            <SystemCheckList
              checks={result.findings.map((finding, index) => ({
                ...finding,
                id: String(index),
                code: "diagnostics",
                action: null,
                action_label: null,
                action_url: null,
              }))}
            />
            <div className="flex flex-wrap items-center gap-2">
              <Button
                type="button"
                size="sm"
                className="h-8 gap-1.5 text-xs"
                onClick={() => void copy()}
              >
                {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? "Kopiert" : "Bericht kopieren"}
              </Button>
              <Button
                type="button"
                variant="outline"
                size="sm"
                className="h-8 gap-1.5 text-xs"
                onClick={() => onRevealPath(result.path)}
              >
                <FolderOpen className="h-3.5 w-3.5" />
                Datei anzeigen
              </Button>
            </div>
            <p className="text-muted-foreground">
              Der Bericht enthält Hardware, Einstellungen, Messwerte und Namen laufender
              Programme. Benutzername, Dateinamen und Pfade werden entfernt. Gesendet wird er nur
              bei „Testen und senden“ und nur an den verbundenen PC.
            </p>
            <details>
              <summary className="cursor-pointer text-muted-foreground">Bericht ansehen</summary>
              <pre className="mt-2 max-h-72 overflow-auto rounded-md border bg-background/60 p-3 text-[11px]">
                {result.text}
              </pre>
            </details>
          </>
        )}
      </CardContent>
    </Card>
  );
}
