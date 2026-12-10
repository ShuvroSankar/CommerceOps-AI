export type Verdict = "sufficient" | "partial" | "insufficient" | "unrated";
export type ReqStatus = "supported" | "partial" | "unsupported";

export interface Quote { file: string; section?: string | null; text: string }
export interface Requirement {
  text: string; status: ReqStatus;
  supporting?: Quote; limiting?: Quote; note?: string;
}
export interface SourceRef { file: string; section?: string | null; score?: number }

export interface ChatResult {
  origin: "mock" | "live";
  question: string;
  verdict: Verdict;       // "unrated" until the API returns the assessor verdict
  answer: string;
  missing: string[];
  requirements: Requirement[]; // empty until the API returns quotes
  sources: SourceRef[];
}

export interface DocRow { name: string; summary: string; status: "Ingested" | "Processing" | "Failed"; chunks: number; updated: string }
