import { MOCK_RESULTS, UNKNOWN_RESULT } from "./mock";
import type { ChatResult, Requirement, SourceRef, Verdict } from "./types";

const USE_MOCK = process.env.NEXT_PUBLIC_USE_MOCK !== "0";

interface ApiChat {
  answer: string;
  sources: { source: string; section?: string | null; score?: number }[];
  verdict?: Verdict;
  requirements?: Requirement[];
  missing?: string[];
}

export interface SearchResult {
  source: string;
  chunk_index: number;
  section: string | null;
  content: string;
  score: number;
}

export interface SearchResponse {
  query: string;
  k: number;
  results: SearchResult[];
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
  const sources: SourceRef[] = data.sources.map((s) => ({
    file: s.source,
    section: s.section,
    score: s.score,
  }));

  const verdict: Verdict =
    data.verdict ?? (sources.length ? "unrated" : "insufficient");

  return {
    origin: "live",
    question,
    verdict,
    answer: data.answer,
    missing: data.missing ?? [],
    requirements: data.requirements ?? [],
    sources,
  };
}

export async function searchDocuments(
  query: string,
  k = 5,
): Promise<SearchResponse> {
  const params = new URLSearchParams({
    q: query.trim(),
    k: String(k),
  });

  const res = await fetch(`/api/backend/search?${params.toString()}`, {
    method: "GET",
    cache: "no-store",
  });

  if (!res.ok) {
    const data = await res.json().catch(() => null);
    throw new Error(
      data && typeof data.error === "string"
        ? data.error
        : `The retrieval API returned ${res.status}.`,
    );
  }

  return (await res.json()) as SearchResponse;
}
