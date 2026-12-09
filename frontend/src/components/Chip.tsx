import type { ReactNode } from "react";
import type { ReqStatus, Verdict } from "@/lib/types";

export type Tone = "ok" | "warn" | "bad" | "mute";

export function Chip({ tone, children }: { tone: Tone; children: ReactNode }) {
  return <span className={`chip ${tone}`}>{children}</span>;
}

export const VERDICT: Record<Verdict, { label: string; tone: Tone }> = {
  sufficient: { label: "Supported", tone: "ok" },
  partial: { label: "Partially supported", tone: "warn" },
  insufficient: { label: "Insufficient evidence", tone: "bad" },
  unrated: { label: "Evidence not rated yet", tone: "mute" },
};

export const REQ: Record<ReqStatus, { label: string; tone: Tone }> = {
  supported: { label: "Supported", tone: "ok" },
  partial: { label: "Partial", tone: "warn" },
  unsupported: { label: "Not found", tone: "bad" },
};
