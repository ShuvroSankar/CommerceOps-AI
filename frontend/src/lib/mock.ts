import type { ChatResult, DocRow, Verdict } from "./types";

export const MOCK_RESULTS: ChatResult[] = [
  { origin: "mock", question: "How long does delivery take outside Dhaka?", verdict: "sufficient",
    answer: "Delivery outside Dhaka takes 3–5 business days after dispatch.", missing: [], sources: [],
    requirements: [{ text: "Delivery duration outside Dhaka", status: "supported",
      supporting: { file: "delivery-policy.txt", section: "3. Delivery Times", text: "Orders to areas outside Dhaka are delivered within 3–5 business days of dispatch." } }] },
  { origin: "mock", question: "Is accidental damage covered by the warranty?", verdict: "partial",
    answer: "Electronics carry a 12-month limited warranty from the date of purchase.",
    missing: ["Whether accidental damage is covered"], sources: [],
    requirements: [
      { text: "Warranty duration", status: "supported",
        supporting: { file: "warranty-policy.txt", section: "1. Coverage Period", text: "All electronics carry a 12-month limited warranty from the date of purchase." } },
      { text: "Whether accidental damage is covered", status: "partial",
        limiting: { file: "warranty-policy.txt", section: "2. Exclusions", text: "Damage caused by misuse or unauthorized repair is excluded." } }] },
  { origin: "mock", question: "What is the customer support phone number?", verdict: "insufficient", answer: "", missing: [], sources: [],
    requirements: [{ text: "The telephone number for customer support", status: "unsupported",
      note: "The retrieved text lists an email address and support hours, but no telephone number." }] },
];

export const UNKNOWN_RESULT = (question: string): ChatResult => ({
  origin: "mock", question, verdict: "insufficient", answer: "", missing: [], sources: [],
  requirements: [{ text: "The information requested in the question", status: "unsupported", note: "No text in the sample documents addresses this." }],
});

export const RECENT: [string, Verdict, string][] = [
  ["How long does delivery take outside Dhaka?", "sufficient", "9.8 s"],
  ["Is accidental damage covered by the warranty?", "partial", "12.4 s"],
  ["Do you accept bank transfer?", "sufficient", "8.1 s"],
  ["What is the customer support phone number?", "insufficient", "6.3 s"],
  ["Can I exchange a sale item?", "partial", "11.7 s"],
];

// From the README's curated benchmarks (not held-out).
export const METRICS: [string, string][] = [
  ["Precision@5 (semantic)", "0.3167"], ["Recall@5", "1.0000"], ["MRR", "0.9375"],
  ["Verdict accuracy, 50 curated questions", "100%"], ["Correctness, 12 cases", "1.50 / 2"],
  ["Groundedness, 12 cases", "1.58 / 2"], ["Completeness, 12 cases", "1.42 / 2"],
];

export const DOCS: DocRow[] = [
  { name: "delivery-policy.txt", summary: "Delivery times, charges and areas", status: "Ingested", chunks: 14, updated: "2 days ago" },
  { name: "warranty-policy.txt", summary: "Coverage period and exclusions", status: "Ingested", chunks: 9, updated: "2 days ago" },
  { name: "returns-faq.txt", summary: "Returns, exchanges and refunds", status: "Ingested", chunks: 22, updated: "5 days ago" },
  { name: "payment-methods.txt", summary: "Cards, bank transfer and cash on delivery", status: "Processing", chunks: 6, updated: "Just now" },
  { name: "product-catalog.txt", summary: "Product records, prices and stock labels", status: "Ingested", chunks: 48, updated: "1 week ago" },
  { name: "supplier-contract.pdf", summary: "No extractable text found", status: "Failed", chunks: 0, updated: "1 week ago" },
];
