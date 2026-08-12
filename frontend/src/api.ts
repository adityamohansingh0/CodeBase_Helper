export type Citation = {
  path: string;
  start_line: number;
  end_line: number;
};

export type StructuredAnswer = {
  answer: string;
  reasoning: string[];
  citations: Citation[];
  confidence: number;
};

export type AgentResponse = {
  question: string;
  trace: Array<{
    thought?: string | null;
    action: string;
    arguments?: Record<string, unknown>;
    observation?: unknown;
  }>;
  answer: StructuredAnswer;
};

const API_BASE = import.meta.env.VITE_API_URL ?? "/api";

export async function askQuestion(question: string): Promise<StructuredAnswer> {
  const res = await fetch(`${API_BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, k: 5, mode: "fewshot_cot" }),
  });
  if (!res.ok) {
    throw new Error(`Ask failed (${res.status})`);
  }
  return res.json();
}

export async function runAgent(question: string): Promise<AgentResponse> {
  const res = await fetch(`${API_BASE}/agent`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  if (!res.ok) {
    throw new Error(`Agent failed (${res.status})`);
  }
  return res.json();
}

export async function checkHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/health`);
    return res.ok;
  } catch {
    return false;
  }
}
