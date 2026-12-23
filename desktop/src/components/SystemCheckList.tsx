import { openUrl } from "@tauri-apps/plugin-opener";
import { AlertTriangle, CheckCircle2, ExternalLink, Info, Wrench, XCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { SystemCheck } from "@/lib/types";
import { cn } from "@/lib/utils";

const STATUS_STYLE = {
  ok: { Icon: CheckCircle2, icon: "text-emerald-400", box: "border-border" },
  info: { Icon: Info, icon: "text-muted-foreground", box: "border-border" },
  warning: {
    Icon: AlertTriangle,
    icon: "text-amber-400",
    box: "border-amber-500/40 bg-amber-500/10",
  },
  error: {
    Icon: XCircle,
    icon: "text-destructive",
    box: "border-destructive/50 bg-destructive/10",
  },
} as const;

interface SystemCheckListProps {
  checks: SystemCheck[];
  /** Omit when the runtime is not managed by the app and cannot be repaired. */
  onRepair?: () => void;
  disabled?: boolean;
}

export function SystemCheckList({ checks, onRepair, disabled }: SystemCheckListProps) {
  return (
    <ul className="space-y-2">
      {checks.map((check) => {
        const { Icon, icon, box } = STATUS_STYLE[check.status];
        const url = check.action === "open_url" ? check.action_url : null;
        const repair = check.action === "repair" ? onRepair : undefined;
        return (
          <li
            key={check.id}
            className={cn("flex items-start gap-3 rounded-lg border px-3 py-2.5 text-xs", box)}
          >
            <Icon className={cn("mt-0.5 h-4 w-4 shrink-0", icon)} />
            <div className="min-w-0 flex-1 space-y-1">
              <p className="font-medium">{check.title}</p>
              <p className="break-words leading-relaxed text-muted-foreground">{check.detail}</p>
            </div>
            {(url || repair) && (
              <Button
                type="button"
                size="sm"
                className="h-8 shrink-0 gap-1.5 text-xs"
                disabled={Boolean(repair) && disabled}
                onClick={() => (url ? void openUrl(url) : repair?.())}
              >
                {url ? <ExternalLink className="h-3.5 w-3.5" /> : <Wrench className="h-3.5 w-3.5" />}
                {check.action_label}
              </Button>
            )}
          </li>
        );
      })}
    </ul>
  );
}
