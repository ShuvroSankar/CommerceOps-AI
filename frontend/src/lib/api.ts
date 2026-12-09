import { MOCK_RESULTS, UNKNOWN_RESULT } from "./mock";
import type { ChatResult, Requirement, SourceRef, Verdict } from "./types";

const USE_MOCK = process.env.NEXT_PUBLIC_USE_MOCK !== "0";

// Shape of POST /chat today. verdict and requirements are optional so the
// client keeps working when the backend starts returning them (Phase D).
interface ApiChat {
  answer: string;
  sources: { source: string; section?: string | null; score?: number }[];
  verdict?: Verdict;
  requirements?: Requirement[];
  missing?: string[];
}

export async function askQuestion(question: string): Promise<ChatResult> {
  if (USE_MOCK) {
    await new Promise((r) => setTimeout(r, 600));
    return MOCK_RESULTS.find((m) => m.question === question) ?? UNKNOWN_RESULT(question);
  }

  const res = await fetch("/api/backend/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, k: 5 }),
  });
  if (!res.ok) throw new Error(`The API returned ${res.status}.`);

  const data = (await res.json()) as ApiChat;
  const sources: SourceRef[] = data.sources.map((s) => ({ file: s.source, section: s.section, score: s.score }));
  // Today the API returns no sources only when it abstains; otherwise the
  // sufficient/partial split is unknown, so the UI shows "unrated".
  const verdict: Verdict = data.verdict ?? (sources.length ? "unrated" : "insufficient");

  return { question, verdict, answer: data.answer, missing: data.missing ?? [], requirements: data.requirements ?? [], sources };
}
