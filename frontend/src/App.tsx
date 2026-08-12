import { useEffect, useState, type FormEvent } from "react";
import {
  AgentResponse,
  askQuestion,
  checkHealth,
  runAgent,
  StructuredAnswer,
} from "./api";

type Mode = "ask" | "agent";

const SUGGESTIONS = [
  "How does authentication work?",
  "Where is the password hashed?",
  "How are users stored?",
];

export default function App() {
  const [mode, setMode] = useState<Mode>("ask");
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [answer, setAnswer] = useState<StructuredAnswer | null>(null);
  const [trace, setTrace] = useState<AgentResponse["trace"] | null>(null);
  const [apiUp, setApiUp] = useState<boolean | null>(null);
  const [hasAsked, setHasAsked] = useState(false);

  useEffect(() => {
    checkHealth().then(setApiUp);
  }, []);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const q = question.trim();
    if (!q || loading) return;
    setLoading(true);
    setError(null);
    setHasAsked(true);
    try {
      if (mode === "ask") {
        const result = await askQuestion(q);
        setAnswer(result);
        setTrace(null);
      } else {
        const result = await runAgent(q);
        setAnswer(result.answer);
        setTrace(result.trace ?? []);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
      setAnswer(null);
      setTrace(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className={`shell ${hasAsked ? "shell--results" : ""}`}>
      <div className="atmosphere" aria-hidden="true" />
      <div className="grid-overlay" aria-hidden="true" />

      <header className="topbar">
        <p className="status" data-up={apiUp === true ? "1" : apiUp === false ? "0" : ""}>
          {apiUp === null ? "Checking API…" : apiUp ? "API online" : "API offline — start uvicorn"}
        </p>
      </header>

      <main className="stage">
        <section className="hero">
          <p className="eyebrow">Local RAG · ReAct</p>
          <h1 className="brand">
            Codebase
            <span>Helper</span>
          </h1>
          <p className="lede">
            Ask your indexed repo. Retrieve code, reason with citations, or let the agent walk the files.
          </p>

          <form className="ask" onSubmit={onSubmit}>
            <div className="mode-row" role="tablist" aria-label="Query mode">
              <button
                type="button"
                role="tab"
                aria-selected={mode === "ask"}
                className={mode === "ask" ? "mode is-active" : "mode"}
                onClick={() => setMode("ask")}
              >
                Ask
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "agent"}
                className={mode === "agent" ? "mode is-active" : "mode"}
                onClick={() => setMode("agent")}
              >
                Agent
              </button>
            </div>

            <label className="field">
              <span className="sr-only">Question</span>
              <textarea
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="How does authentication work?"
                rows={3}
                disabled={loading}
              />
            </label>

            <div className="actions">
              <button type="submit" className="submit" disabled={loading || !question.trim()}>
                {loading ? (mode === "agent" ? "Tracing…" : "Retrieving…") : mode === "agent" ? "Run agent" : "Ask repo"}
              </button>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    className="chip"
                    onClick={() => setQuestion(s)}
                    disabled={loading}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          </form>
        </section>

        {(answer || error || loading) && (
          <section className="result" aria-live="polite">
            {loading && <div className="pulse-line" />}
            {error && <p className="error">{error}</p>}
            {answer && !loading && (
              <>
                <div className="answer-block">
                  <h2>Answer</h2>
                  <p className="answer-text">{answer.answer}</p>
                  <p className="confidence">
                    Confidence <strong>{Math.round((answer.confidence ?? 0) * 100)}%</strong>
                  </p>
                </div>

                {answer.reasoning?.length > 0 && (
                  <div className="reason-block">
                    <h3>Reasoning</h3>
                    <ol>
                      {answer.reasoning.map((step, i) => (
                        <li key={i} style={{ animationDelay: `${i * 60}ms` }}>
                          {step}
                        </li>
                      ))}
                    </ol>
                  </div>
                )}

                {answer.citations?.length > 0 && (
                  <div className="cite-block">
                    <h3>Citations</h3>
                    <ul>
                      {answer.citations.map((c, i) => (
                        <li key={`${c.path}-${c.start_line}-${i}`} style={{ animationDelay: `${i * 80}ms` }}>
                          <code>
                            {c.path}:{c.start_line}-{c.end_line}
                          </code>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {trace && trace.length > 0 && (
                  <div className="trace-block">
                    <h3>Agent trace</h3>
                    <ol>
                      {trace.map((step, i) => (
                        <li key={i} style={{ animationDelay: `${i * 90}ms` }}>
                          <span className="trace-action">{step.action}</span>
                          {step.thought ? <span className="trace-thought">{step.thought}</span> : null}
                        </li>
                      ))}
                    </ol>
                  </div>
                )}
              </>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
