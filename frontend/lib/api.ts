// Typed client for the Mehnat kodeksi RAG API. All network access lives in this file.

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
export const TOP_K = 5;
export const NOT_FOUND = "Ma'lumot topilmadi";

export type Db = "qdrant" | "milvus";
export type DbChoice = Db | "compare";
export type Mode = "dense" | "hybrid";

export interface Source {
  article_key: string;
  article_no: number;
  title: string;
  url: string;
  score: number;
  cited: boolean;
}

export interface Latency {
  embed: number;
  retrieval: number;
  llm: number;
  total: number;
}

export interface AskResult {
  answer: string;
  sources: Source[];
  latency_ms: Latency;
}

export interface AskError {
  error: string;
}

export type CompareEntry = AskResult | AskError;

export interface CompareResult {
  qdrant: CompareEntry;
  milvus: CompareEntry;
}

export interface DbHealth {
  status: "ok" | "down";
  count?: number;
  error?: string;
}

export interface Health {
  status: "ok" | "degraded";
  databases: Record<Db, DbHealth>;
  llm: { provider: string; model: string; configured: boolean };
}

export function isAskError(entry: CompareEntry): entry is AskError {
  return "error" in entry;
}

/** A failed API call. `code` is the API's error code (e.g. "llm_error"), if it sent one. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly kind: "network" | "server",
    readonly status?: number,
    readonly code?: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init: RequestInit = {}, timeoutMs = 120_000): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init.headers },
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (err) {
    const timedOut = err instanceof DOMException && err.name === "TimeoutError";
    throw new ApiError(timedOut ? "timeout" : "unreachable", "network");
  }
  if (!response.ok) {
    let body: { error?: string; message?: string; detail?: unknown } = {};
    try {
      body = await response.json();
    } catch {
      // Non-JSON error body: fall through with the status only.
    }
    const message =
      body.message ?? (typeof body.detail === "string" ? body.detail : `HTTP ${response.status}`);
    throw new ApiError(message, "server", response.status, body.error);
  }
  return (await response.json()) as T;
}

const post = <T>(path: string, body: unknown) =>
  request<T>(path, { method: "POST", body: JSON.stringify(body) });

export function ask(question: string, db: Db, mode: Mode): Promise<AskResult> {
  return post("/ask", { question, db, mode, top_k: TOP_K });
}

export function compare(question: string, mode: Mode): Promise<CompareResult> {
  return post("/ask/compare", { question, mode, top_k: TOP_K });
}

export function getHealth(): Promise<Health> {
  return request("/health", {}, 5_000);
}

/** Uzbek, user-facing description of a failed call (the chat shows it as a message). */
export function describeError(err: unknown): string {
  if (!(err instanceof ApiError)) return "Kutilmagan xatolik yuz berdi.";
  if (err.kind === "network") {
    return err.message === "timeout"
      ? "Server javob bermadi (vaqt tugadi). Birozdan so'ng qayta urinib ko'ring."
      : "Serverga ulanib bo'lmadi. API ishga tushganini tekshiring.";
  }
  switch (err.code) {
    case "llm_not_configured":
      return `LLM sozlanmagan: serverda API kalit kiritilmagan (${err.message}).`;
    case "llm_error":
      return `LLM xatosi: ${err.message}`;
    case "all_vector_stores_unavailable":
      return `Ikkala baza ham ishlamayapti. ${err.message}`;
    case "vector_store_unavailable":
      return `Baza ishlamayapti: ${err.message}`;
  }
  if (err.status === 422) return "So'rov noto'g'ri. Savolni tekshirib, qayta yuboring.";
  return `Server xatosi (${err.status}): ${err.message}`;
}
