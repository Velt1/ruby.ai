import { useState } from "react";
import { Check, Copy, FolderOpen, Loader2, Stethoscope } from "lucide-react";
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
  onRun: () => Promise<DiagnosticsResult>;
  onRevealPath: (path: string) => void;
}

export function DiagnosticsCard({
  isJobRunning,
  disabled,
  onRun,
  onRevealPath,
}: DiagnosticsCardProps) {
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<DiagnosticsResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const run = async () => {
    setRunning(true);
    setResult(null);
    setError(null);
    setCopied(false);
    try {
      setResult(await onRun());
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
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
            disabled={disabled || running}
            onClick={() => void run()}
          >
            {running ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Stethoscope className="h-3.5 w-3.5" />
            )}
            {running ? "Diagnose läuft…" : "Diagnose erstellen"}
          </Button>
        </div>
      </CardHeader>
      {(running || result || error) && (
        <CardContent className="space-y-3 text-xs">
          {running && (
            <p className="text-muted-foreground">
              Das dauert meist unter einer Minute. Bitte keinen Export starten.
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
                Es wird nichts automatisch verschickt. Der Bericht enthält Hardware, Einstellungen,
                Messwerte und Namen laufender Programme, die die Grafikkarte nutzen. Benutzername,
                Dateinamen und Pfade werden entfernt.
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
      )}
    </Card>
  );
}
