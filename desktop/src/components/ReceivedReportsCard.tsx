import { useState } from "react";
import { FolderOpen, Loader2, Scale, Trash2 } from "lucide-react";
import { SystemCheckList } from "@/components/SystemCheckList";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { engineClient } from "@/lib/engine-client";
import type { OpenedReport, ReceivedReport } from "@/lib/types";

interface ReceivedReportsCardProps {
  reports: ReceivedReport[];
  isGpuBusy: boolean;
  disabled: boolean;
  onChanged: () => Promise<void>;
  onRevealPath: (path: string) => void;
}

const number = (value: number) =>
  value.toLocaleString("de-DE", { maximumFractionDigits: value < 10 ? 2 : 0 });

/** Diagnoses that paired PCs sent here, next to the same test on this PC. */
export function ReceivedReportsCard({
  reports,
  isGpuBusy,
  disabled,
  onChanged,
  onRevealPath,
}: ReceivedReportsCardProps) {
  const [opened, setOpened] = useState<OpenedReport | null>(null);
  const [busy, setBusy] = useState<"open" | "measure" | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (reports.length === 0) return null;

  const attempt = async (kind: "open" | "measure", action: () => Promise<OpenedReport | null>) => {
    setBusy(kind);
    setError(null);
    try {
      setOpened(await action());
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  const remove = (name: string) =>
    attempt("open", async () => {
      await engineClient.deleteReport(name);
      await onChanged();
      return opened?.name === name ? null : opened;
    });

  return (
    <Card>
      <CardHeader>
        <CardTitle>Erhaltene Diagnosen</CardTitle>
        <CardDescription>
          Von verbundenen PCs geschickt. Der Vergleich zeigt, was dort langsamer ist als hier.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3 text-xs">
        <ul className="space-y-1">
          {reports.map((report) => (
            <li key={report.name} className="flex items-center gap-2">
              <span className="min-w-0 flex-1 truncate">
                <strong>{report.client}</strong>{" "}
                <span className="text-muted-foreground">{report.created}</span>
              </span>
              <Button
                type="button"
                variant={opened?.name === report.name ? "default" : "outline"}
                size="sm"
                className="h-7 text-xs"
                disabled={disabled || busy !== null}
                onClick={() => void attempt("open", () => engineClient.openReport(report.name))}
              >
                Ansehen
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="h-7 w-7"
                title="Diagnose löschen"
                disabled={disabled || busy !== null}
                onClick={() => void remove(report.name)}
              >
                <Trash2 className="h-3.5 w-3.5" />
              </Button>
            </li>
          ))}
        </ul>
        {error && <p className="break-words text-destructive">{error}</p>}
        {opened && (
          <div className="space-y-3 border-t pt-3">
            {opened.comparison && (
              <>
                {opened.comparison.summary && (
                  <p className="text-sm font-medium">{opened.comparison.summary}</p>
                )}
                <table className="w-full tabular-nums">
                  <thead className="text-muted-foreground">
                    <tr className="border-b">
                      <th className="py-1.5 text-left font-normal">Test (höher ist besser)</th>
                      <th className="px-2 text-right font-normal">{opened.client}</th>
                      <th className="px-2 text-right font-normal">Dieser PC</th>
                      <th className="text-right font-normal">Unterschied</th>
                    </tr>
                  </thead>
                  <tbody>
                    {opened.comparison.rows.map((row) => (
                      <tr key={row.label} className="border-b border-border/50">
                        <td className="py-1.5">{row.label}</td>
                        <td className="px-2 text-right">{number(row.theirs)}</td>
                        <td className="px-2 text-right">{number(row.own)}</td>
                        <td
                          className={
                            row.factor >= 3 ? "text-right text-destructive" : "text-right"
                          }
                        >
                          {number(row.factor)}×
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
            <SystemCheckList
              checks={opened.findings.map((finding, index) => ({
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
                disabled={disabled || isGpuBusy || busy !== null}
                onClick={() =>
                  void attempt("measure", () => engineClient.openReport(opened.name, true))
                }
              >
                {busy === "measure" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Scale className="h-3.5 w-3.5" />
                )}
                {busy === "measure"
                  ? "Test läuft auf diesem PC…"
                  : opened.comparison
                    ? "Noch einmal vergleichen"
                    : "Mit diesem PC vergleichen"}
              </Button>
              <Button
                type="button"
                variant="outline"
                size="sm"
                className="h-8 gap-1.5 text-xs"
                onClick={() => onRevealPath(opened.path)}
              >
                <FolderOpen className="h-3.5 w-3.5" />
                Datei anzeigen
              </Button>
              <span className="text-muted-foreground">
                {isGpuBusy
                  ? "Vergleichen geht, sobald der laufende Export fertig ist."
                  : "Der Vergleich macht denselben Test hier und dauert etwa 2 Minuten."}
              </span>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
