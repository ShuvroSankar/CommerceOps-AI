"use client";
import { useState } from "react";
import { Chip, REQ, VERDICT } from "@/components/Chip";
import { askQuestion } from "@/lib/api";
import type { ChatResult, Quote } from "@/lib/types";

type Msg = { kind: "user"; text: string } | { kind: "pending" } | { kind: "error"; text: string } | { kind: "result"; result: ChatResult };

function QuoteBlock({ label, quote, neg }: { label: string; quote: Quote; neg?: boolean }) {
  return (
    <>
      <div className="lbl">{label}</div>
      <div className={`q${neg ? " neg" : ""}`}>
        <div className="src">{quote.file}{quote.section ? `, ${quote.section}` : ""}</div>
        <code>{quote.text}</code>
      </div>
    </>
  );
}

function Answer({ r }: { r: ChatResult }) {
  const liveHasSources = r.origin === "live" && r.sources.length > 0;
  const insufficient =
    r.origin === "live" ? r.sources.length === 0 : r.verdict === "insufficient";
  const v = VERDICT[r.verdict];
  const label = liveHasSources ? "Answer with sources" : v.label;
  const tone = liveHasSources ? "mute" : v.tone;

  return (
    <div className={`a ${tone}`}>
      <Chip tone={tone}>{label}</Chip>
      {insufficient ? (
        <p>I couldn’t find enough information in the available documents to answer that question reliably.</p>
      ) : (
        <>
          <p>{r.answer}</p>
          {r.missing.length > 0 && (
            <>
              <p className="lbl">Not established by the documents</p>
              <ul>{r.missing.map((m) => <li key={m}>{m}</li>)}</ul>
            </>
          )}
        </>
      )}
    </div>
  );
}
function Evidence({ r }: { r: ChatResult | null }) {
  if (!r) return <p className="mute">Ask a question to see the exact text behind the answer.</p>;

  if (r.origin === "live") {
    if (r.sources.length === 0) {
      return <p className="mute">No supporting source references were returned. The available documents did not establish a reliable answer.</p>;
    }

    return (
      <>
        <p className="mute">Retrieved source references. Requirement-level evidence assessments are not included in the live API response.</p>
        {r.sources.map((s, i) => (
          <div className="row" key={i}>
            <span>{s.file}{s.section ? `, ${s.section}` : ""}</span>
            <span className="mute num">{s.score?.toFixed(2)}</span>
          </div>
        ))}
      </>
    );
  }

  return (
    <>
      {r.requirements.map((q) => (
        <details className="req" open key={q.text}>
          <summary><Chip tone={REQ[q.status].tone}>{REQ[q.status].label}</Chip><span>{q.text}</span></summary>
          <div className="rb">
            {q.supporting && <QuoteBlock label="Supporting text" quote={q.supporting} />}
            {q.limiting && <QuoteBlock label="Limits or contradicts" quote={q.limiting} neg />}
            {!q.supporting && !q.limiting && <p className="mute" style={{ margin: "8px 0 0" }}>{q.note}</p>}
          </div>
        </details>
      ))}
      {r.verdict === "insufficient" && <p className="mute">No sources are cited because nothing in the retrieved text supports an answer.</p>}
    </>
  );
}
export default function Chat() {
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [current, setCurrent] = useState<ChatResult | null>(null);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);

  async function ask(text: string) {
    const q = text.trim();
    if (!q || busy) return;
    setBusy(true);
    setDraft("");
    setMsgs((m) => [...m, { kind: "user", text: q }, { kind: "pending" }]);
    try {
      const result = await askQuestion(q);
      setCurrent(result);
      setMsgs((m) => [...m.slice(0, -1), { kind: "result", result }]);
    } catch (e) {
      const text = e instanceof Error ? e.message : "Something went wrong.";
      setMsgs((m) => [...m.slice(0, -1), { kind: "error", text: `${text} Check that the backend service is available.` }]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <h1>Ask the documents</h1>
      <p className="sub">Ask questions and review answers alongside their retrieved document sources. Requirement-level evidence assessments are not yet available through the API.</p>
      <div className="chat">
        <div className="card">
          <div className="msgs" aria-live="polite">
            {msgs.length === 0 && <p className="mute">Pick a sample question below, or type your own.</p>}
            {msgs.map((m, i) =>
              m.kind === "user" ? <div className="u" key={i}>{m.text}</div>
              : m.kind === "pending" ? <div className="a" key={i}><span className="mute">Checking the retrieved documents…</span></div>
              : m.kind === "error" ? <div className="a bad" key={i}>{m.text}</div>
              : <Answer r={m.result} key={i} />
            )}
          </div>
          <div className="sug">
            {[
              "How long does delivery take outside Dhaka?",
              "Is accidental damage covered by the warranty?",
              "What is the customer support phone number?",
            ].map((question) => (
              <button key={question} onClick={() => ask(question)}>{question}</button>
            ))}
          </div>
          <div className="ask">
            <input aria-label="Question" placeholder="Ask a question about your documents" value={draft}
              onChange={(e) => setDraft(e.target.value)} onKeyDown={(e) => e.key === "Enter" && ask(draft)} />
            <button className="pri" disabled={busy} onClick={() => ask(draft)}>Ask</button>
          </div>
        </div>
        <div className="card pad"><h2>Evidence</h2><Evidence r={current} /></div>
      </div>
    </>
  );
}
