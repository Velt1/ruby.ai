import { openUrl } from "@tauri-apps/plugin-opener";
import { ExternalLink } from "lucide-react";
import { Button } from "@/components/ui/button";
import { explainEngineError } from "@/lib/explain-error";

/** Shows what to do about an engine error, keeping the raw text for support. */
export function EngineErrorHint({ error }: { error: string }) {
  const known = explainEngineError(error);
  if (!known) return <>{error}</>;
  const { hint, actionLabel, actionUrl } = known;

  return (
    <div className="space-y-2">
      <p>{hint}</p>
      {actionUrl && (
        <Button
          type="button"
          size="sm"
          className="h-7 gap-1.5 text-xs"
          onClick={() => void openUrl(actionUrl)}
        >
          <ExternalLink className="h-3.5 w-3.5" />
          {actionLabel}
        </Button>
      )}
      <details>
        <summary className="cursor-pointer opacity-70">Technische Details</summary>
        <p className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap break-words font-mono text-[11px]">
          {error}
        </p>
      </details>
    </div>
  );
}
