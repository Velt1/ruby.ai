import { useEffect, useState } from "react";
import { Check, Copy, Link2, Loader2, MonitorUp, RefreshCw, Unlink, X } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import type { RemotePc } from "@/lib/use-remote-pc";

interface RemotePcCardProps {
  remote: RemotePc;
  isJobRunning: boolean;
  disabled: boolean;
}

export function RemotePcCard({ remote, isJobRunning, disabled }: RemotePcCardProps) {
  const [code, setCode] = useState("");
  const [copied, setCopied] = useState(false);
  const [asking, setAsking] = useState<string | null>(null);
  const { sharing, sharingBusy, hostJobs, access, peer, pairing, found, searching, search } =
    remote;

  useEffect(() => {
    if (!disabled) void search();
  }, [disabled, search]);

  const pcs = found?.pcs ?? [];
  const sharedPcs = pcs.filter((pc) => pc.shares);
  const addable = pcs.filter((pc) => !access.allowed.some((device) => device.ip === pc.ip));

  const connectTo = async (ip: string) => {
    setAsking(ip);
    await remote.connect({ device: ip });
    setAsking(null);
  };

  const copy = async () => {
    if (!sharing) return;
    try {
      await navigator.clipboard.writeText(sharing.code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2500);
    } catch {
      setCopied(false);
    }
  };

  const connect = async () => {
    if (await remote.connect({ code })) setCode("");
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle>Auf einem anderen PC rechnen</CardTitle>
        <CardDescription>
          Ein PC mit starker Grafikkarte übernimmt die Exporte eines langsameren PCs.
        </CardDescription>
      </CardHeader>
      <CardContent className="grid gap-4 text-xs md:grid-cols-2">
        <section className="space-y-2.5 rounded-lg border bg-background/40 p-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-semibold">Diesen PC freigeben</h3>
            {sharing && <Badge variant="success">Freigegeben</Badge>}
          </div>
          {sharing ? (
            <>
              {access.firewall_blocked && (
                <p className="text-destructive">
                  Die Windows-Firewall blockiert ruby.ai. Bitte in den Windows-Einstellungen unter
                  „Eine App durch die Firewall zulassen“ den Eintrag „python.exe“ erlauben.
                </p>
              )}
              {access.requests.map((device) => (
                <div
                  key={device.ip}
                  className="flex flex-wrap items-center gap-2 rounded-md border border-primary/50 bg-primary/10 p-2"
                >
                  <span className="min-w-0 flex-1">
                    <strong>{device.name}</strong> möchte hier rechnen.
                  </span>
                  <Button
                    type="button"
                    size="sm"
                    className="h-7 text-xs"
                    onClick={() => void remote.manageDevice("allow", device.ip, device.name)}
                  >
                    Erlauben
                  </Button>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    className="h-7 text-xs"
                    onClick={() => void remote.manageDevice("deny", device.ip)}
                  >
                    Ablehnen
                  </Button>
                </div>
              ))}
              {(access.allowed.length > 0 || addable.length > 0) && (
                <div className="space-y-1">
                  <p className="text-muted-foreground">PCs in deinem Tailscale-Netz:</p>
                  {access.allowed.map((device) => (
                    <div key={device.ip} className="flex h-7 items-center gap-2">
                      <Check className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                      <span className="min-w-0 flex-1 truncate" title={device.ip}>
                        {device.name} darf hier rechnen
                      </span>
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon"
                        className="h-6 w-6"
                        title="Erlaubnis entfernen"
                        onClick={() => void remote.manageDevice("remove", device.ip)}
                      >
                        <X className="h-3.5 w-3.5" />
                      </Button>
                    </div>
                  ))}
                  {addable.map((pc) => (
                    <div key={pc.ip} className="flex h-7 items-center gap-2">
                      <span className="min-w-0 flex-1 truncate pl-[22px]" title={pc.ip}>
                        {pc.name}
                      </span>
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        className="h-6 px-2 text-[11px]"
                        onClick={() => void remote.manageDevice("allow", pc.ip, pc.name)}
                      >
                        Erlauben
                      </Button>
                    </div>
                  ))}
                </div>
              )}
              <p className="text-muted-foreground">
                Für alle anderen PCs gilt dieser Code. Schick ihn nur an Personen, die hier rechnen
                dürfen:
              </p>
              <div className="flex gap-1.5">
                <Input readOnly value={sharing.code} className="font-mono text-[11px]" />
                <Button
                  type="button"
                  size="sm"
                  className="h-9 shrink-0 gap-1.5 text-xs"
                  onClick={() => void copy()}
                >
                  {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                  {copied ? "Kopiert" : "Kopieren"}
                </Button>
              </div>
              {hostJobs.length > 0 ? (
                hostJobs.map((job) => (
                  <p key={job.id} className="flex items-center gap-2">
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-primary" />
                    <span className="min-w-0 truncate">
                      {job.client}: {job.name}
                    </span>
                    <span className="ml-auto shrink-0 tabular-nums text-muted-foreground">
                      {job.state === "waiting"
                        ? "wartet"
                        : job.percent != null
                          ? `${Math.floor(job.percent)} %`
                          : "startet"}
                    </span>
                  </p>
                ))
              ) : (
                <p className="text-muted-foreground">Bereit. Gerade rechnet niemand hier.</p>
              )}
              <p className="text-muted-foreground">
                {sharing.tailscale
                  ? "Erreichbar im Heimnetz und über Tailscale."
                  : "Nur im selben Heimnetz erreichbar. Für unterwegs auf beiden PCs Tailscale installieren und die Freigabe neu starten."}{" "}
                ruby.ai muss offen bleiben, der PC geht so lange nicht in den Ruhezustand.
              </p>
              <div className="flex flex-wrap gap-2">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  className="h-8 text-xs"
                  disabled={sharingBusy}
                  onClick={() => void remote.stopSharing()}
                >
                  Freigabe beenden
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className="h-8 gap-1.5 text-xs"
                  disabled={sharingBusy}
                  title="Der alte Code funktioniert danach nicht mehr"
                  onClick={() => void remote.share(true)}
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Neuer Code
                </Button>
              </div>
            </>
          ) : (
            <>
              <p className="text-muted-foreground">
                Der andere PC kann nur Videos zum Exportieren schicken. Er sieht keine deiner
                Dateien. Fragt Windows nach der Firewall, bitte „Zulassen“ wählen.
              </p>
              <Button
                type="button"
                size="sm"
                className="h-8 gap-1.5 text-xs"
                disabled={disabled || sharingBusy}
                onClick={() => void remote.share()}
              >
                {sharingBusy ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <MonitorUp className="h-3.5 w-3.5" />
                )}
                {sharingBusy ? "Startet…" : "Diesen PC freigeben"}
              </Button>
            </>
          )}
          {remote.sharingError && (
            <p className="break-words text-destructive">{remote.sharingError}</p>
          )}
        </section>

        <section className="space-y-2.5 rounded-lg border bg-background/40 p-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-semibold">Mit einem anderen PC verbinden</h3>
            {peer && <Badge variant="success">Verbunden</Badge>}
          </div>
          {peer ? (
            <>
              <p className="text-muted-foreground">
                Gekoppelt mit <strong className="text-foreground">{peer.name}</strong>. Im Studio
                wählst du über dem Export-Knopf, welcher PC rechnet.
              </p>
              <Button
                type="button"
                variant="outline"
                size="sm"
                className="h-8 gap-1.5 text-xs"
                disabled={isJobRunning}
                onClick={() => void remote.disconnect()}
              >
                <Unlink className="h-3.5 w-3.5" />
                Trennen
              </Button>
            </>
          ) : (
            <>
              <div className="flex items-center justify-between gap-2">
                <p className="text-muted-foreground">
                  {searching
                    ? "Suche PCs in deinem Tailscale-Netz…"
                    : sharedPcs.length > 0
                      ? "In deinem Tailscale-Netz gefunden:"
                      : found?.tailscale
                        ? "Kein freigegebener PC in deinem Tailscale-Netz gefunden."
                        : "Ohne Tailscale geht es nur mit einem Code."}
                </p>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  className="h-7 w-7 shrink-0"
                  title="Noch einmal suchen"
                  disabled={disabled || searching}
                  onClick={() => void search()}
                >
                  <RefreshCw className={searching ? "h-3.5 w-3.5 animate-spin" : "h-3.5 w-3.5"} />
                </Button>
              </div>
              {sharedPcs.map((pc) => (
                <div key={pc.ip} className="flex items-center gap-2">
                  <span className="min-w-0 flex-1 truncate font-medium" title={pc.ip}>
                    {pc.name}
                  </span>
                  <Button
                    type="button"
                    size="sm"
                    className="h-8 gap-1.5 text-xs"
                    disabled={disabled || pairing}
                    onClick={() => void connectTo(pc.ip)}
                  >
                    {asking === pc.ip ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Link2 className="h-3.5 w-3.5" />
                    )}
                    Verbinden
                  </Button>
                </div>
              ))}
              {asking && (
                <p className="text-muted-foreground">
                  Warte, bis auf dem anderen PC jemand auf „Erlauben“ klickt…
                </p>
              )}
              <p className="text-muted-foreground">
                Oder füge den Code ein, den der andere PC unter „Diesen PC freigeben“ anzeigt:
              </p>
              <form
                className="flex gap-1.5"
                onSubmit={(e) => {
                  e.preventDefault();
                  void connect();
                }}
              >
                <Input
                  value={code}
                  placeholder="ruby-…"
                  className="font-mono text-[11px]"
                  onChange={(e) => setCode(e.target.value)}
                />
                <Button
                  type="submit"
                  size="sm"
                  className="h-9 shrink-0 gap-1.5 text-xs"
                  disabled={disabled || pairing || !code.trim()}
                >
                  {pairing && !asking ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Link2 className="h-3.5 w-3.5" />
                  )}
                  {pairing && !asking ? "Verbinde…" : "Verbinden"}
                </Button>
              </form>
            </>
          )}
          {remote.pairError && <p className="break-words text-destructive">{remote.pairError}</p>}
        </section>
      </CardContent>
    </Card>
  );
}
