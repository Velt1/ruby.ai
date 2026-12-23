import { useState } from "react";
import { openUrl } from "@tauri-apps/plugin-opener";
import { ExternalLink, KeyRound, Loader2, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { engineClient } from "@/lib/engine-client";

interface CloudKeyCardProps {
  hasKey: boolean;
  disabled: boolean;
  onChange: (hasKey: boolean) => void;
}

/** Stores the user's own fal.ai key. The key is write-only: it is never read back into the UI. */
export function CloudKeyCard({ hasKey, disabled, onChange }: CloudKeyCardProps) {
  const [draft, setDraft] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async (action: () => Promise<void>, next: boolean) => {
    setSaving(true);
    setError(null);
    try {
      await action();
      setDraft("");
      onChange(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  if (hasKey) {
    return (
      <div className="space-y-1">
        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="flex items-center gap-1.5 text-muted-foreground">
            <KeyRound className="h-3.5 w-3.5 text-emerald-400" />
            fal.ai verbunden
          </span>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-6 gap-1 px-2 text-[11px]"
            disabled={saving || disabled}
            onClick={() => void run(() => engineClient.deleteCloudKey(), false)}
          >
            <Trash2 className="h-3 w-3" />
            Schlüssel entfernen
          </Button>
        </div>
        {error && <p className="text-[11px] text-red-400">{error}</p>}
      </div>
    );
  }

  return (
    <form
      className="space-y-2.5 rounded-lg border border-primary/40 bg-primary/10 p-3 text-xs"
      onSubmit={(e) => {
        e.preventDefault();
        void run(() => engineClient.setCloudKey(draft), true);
      }}
    >
      <p className="flex items-center gap-1.5 font-medium">
        <KeyRound className="h-3.5 w-3.5" />
        Einmalig mit fal.ai verbinden
      </p>
      <ol className="list-decimal space-y-1 pl-4 text-muted-foreground">
        <li>Konto auf fal.ai anlegen und etwas Guthaben aufladen</li>
        <li>Einen API-Schlüssel erstellen und kopieren</li>
        <li>Hier einfügen</li>
      </ol>
      <Button
        type="button"
        variant="outline"
        size="sm"
        className="h-7 w-full gap-1.5 text-xs"
        onClick={() => void openUrl("https://fal.ai/dashboard/keys")}
      >
        <ExternalLink className="h-3.5 w-3.5" />
        Schlüssel auf fal.ai erstellen
      </Button>
      <div className="flex gap-2">
        <Input
          type="password"
          autoComplete="off"
          aria-label="fal.ai API-Schlüssel"
          placeholder="Schlüssel einfügen"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
        />
        <Button type="submit" size="sm" className="h-8 text-xs" disabled={!draft.trim() || saving}>
          {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : "Speichern"}
        </Button>
      </div>
      {error && <p className="text-[11px] text-red-400">{error}</p>}
      <p className="text-[11px] text-muted-foreground">
        Der Schlüssel liegt nur auf diesem PC in der Windows-Anmeldeinformationsverwaltung.
      </p>
    </form>
  );
}
