export interface ErrorExplanation {
  title: string;
  hint: string;
  actionLabel?: string;
  actionUrl?: string;
}

interface ErrorRule extends ErrorExplanation {
  pattern: RegExp;
}

/** Known setup/start failures that happen before the Python self-diagnosis can run. */
const RULES: ErrorRule[] = [
  {
    pattern: /WinError 126|WinError 1114|vcruntime|msvcp140|c10\.dll/i,
    title: "Microsoft Visual C++ Runtime fehlt",
    hint: "Windows fehlt ein Baustein, den PyTorch braucht. Bitte herunterladen, installieren, den PC neu starten und ruby.ai wieder öffnen.",
    actionLabel: "Visual C++ Runtime herunterladen",
    actionUrl: "https://aka.ms/vs/17/release/vc_redist.x64.exe",
  },
  {
    pattern: /os error 112|no space left|not enough space|nicht genügend Speicherplatz/i,
    title: "Zu wenig Speicherplatz",
    hint: "Für die Einrichtung werden mehrere Gigabyte benötigt. Bitte Platz auf dem Laufwerk schaffen und dann erneut versuchen.",
  },
  {
    pattern: /os error 5\b|os error 32\b|access is denied|zugriff verweigert/i,
    title: "Windows blockiert den Zugriff auf eine Datei",
    hint: "Bitte alle ruby.ai-Fenster schließen und neu starten. Hilft das nicht, blockiert vermutlich der Virenscanner den Ordner.",
  },
  {
    pattern: /dns error|error sending request|timed out|connection (refused|reset|closed)|failed to fetch|certificate/i,
    title: "Download fehlgeschlagen",
    hint: "Bitte Internetverbindung, VPN und Firewall prüfen und dann erneut versuchen.",
  },
];

export function explainEngineError(error: string): ErrorExplanation | null {
  return RULES.find((rule) => rule.pattern.test(error)) ?? null;
}
