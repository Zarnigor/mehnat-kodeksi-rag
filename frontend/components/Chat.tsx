"use client";

import { useEffect, useRef, useState } from "react";
import {
  ask,
  compare,
  describeError,
  isAskError,
  type AskResult,
  type CompareResult,
  type Db,
  type DbChoice,
  type Mode,
} from "@/lib/api";
import AnswerView from "./AnswerView";
import Segmented from "./Segmented";

type TurnState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "single"; result: AskResult }
  | { status: "compare"; result: CompareResult };

interface Turn {
  id: number;
  question: string;
  db: DbChoice;
  mode: Mode;
  state: TurnState;
}

const DB_OPTIONS: { value: DbChoice; label: string }[] = [
  { value: "qdrant", label: "Qdrant" },
  { value: "milvus", label: "Milvus" },
  { value: "compare", label: "Taqqoslash" },
];
const MODE_OPTIONS: { value: Mode; label: string }[] = [
  { value: "dense", label: "Dense" },
  { value: "hybrid", label: "Hybrid" },
];
const DB_NAMES: Record<Db, string> = { qdrant: "Qdrant", milvus: "Milvus" };

function Loading() {
  return (
    <div role="status" className="flex items-center gap-2 text-sm text-slate-500">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-300 border-t-slate-700" />
      Javob izlanmoqda…
    </div>
  );
}

function Column({ db, entry }: { db: Db; entry: CompareResult[Db] }) {
  return (
    <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-4">
      <h3 className="mb-3 text-sm font-semibold text-slate-900">{DB_NAMES[db]}</h3>
      {isAskError(entry) ? (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">
          <p className="font-medium">Bu baza javob bermadi</p>
          <p className="mt-1 break-words text-red-700">{entry.error}</p>
        </div>
      ) : (
        <AnswerView result={entry} />
      )}
    </div>
  );
}

function TurnView({ turn }: { turn: Turn }) {
  const { state } = turn;
  const modeLabel = MODE_OPTIONS.find((m) => m.value === turn.mode)?.label;
  const dbLabel = DB_OPTIONS.find((d) => d.value === turn.db)?.label;

  return (
    <article className="space-y-3">
      <div className="ml-auto w-fit max-w-[90%] rounded-2xl rounded-br-sm bg-slate-900 px-4 py-2 text-white sm:max-w-[75%]">
        <p className="whitespace-pre-wrap break-words">{turn.question}</p>
        <p className="mt-1 text-[11px] text-slate-300">
          {dbLabel} · {modeLabel}
        </p>
      </div>

      {state.status === "loading" && <Loading />}

      {state.status === "error" && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">
          {state.message}
        </div>
      )}

      {state.status === "single" && (
        <div className="max-w-3xl rounded-xl border border-slate-200 bg-white p-4">
          <AnswerView result={state.result} />
        </div>
      )}

      {state.status === "compare" && (
        <div className="grid gap-4 md:grid-cols-2">
          <Column db="qdrant" entry={state.result.qdrant} />
          <Column db="milvus" entry={state.result.milvus} />
        </div>
      )}
    </article>
  );
}

export default function Chat() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [db, setDb] = useState<DbChoice>("compare");
  const [mode, setMode] = useState<Mode>("hybrid");
  const nextId = useRef(1);
  const inputRef = useRef<HTMLInputElement>(null);
  const endRef = useRef<HTMLDivElement>(null);

  const loading = turns.some((t) => t.state.status === "loading");

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns]);

  useEffect(() => {
    if (!loading) inputRef.current?.focus();
  }, [loading]);

  const update = (id: number, state: TurnState) =>
    setTurns((prev) => prev.map((t) => (t.id === id ? { ...t, state } : t)));

  async function send(event: React.FormEvent) {
    event.preventDefault();
    const question = input.trim();
    if (!question || loading) return;

    const id = nextId.current++;
    setTurns((prev) => [...prev, { id, question, db, mode, state: { status: "loading" } }]);
    setInput("");
    try {
      if (db === "compare") {
        update(id, { status: "compare", result: await compare(question, mode) });
      } else {
        update(id, { status: "single", result: await ask(question, db, mode) });
      }
    } catch (err) {
      update(id, { status: "error", message: describeError(err) });
    }
  }

  return (
    <>
      <main className="flex-1 overflow-y-auto px-4 py-4">
        <div className="mx-auto max-w-5xl space-y-6" aria-live="polite">
          {turns.length === 0 && (
            <p className="rounded-xl border border-dashed border-slate-300 p-6 text-center text-sm text-slate-500">
              O&apos;zbekiston Respublikasi Mehnat kodeksi bo&apos;yicha savol bering.
              Javob faqat topilgan moddalarga tayanadi.
            </p>
          )}
          {turns.map((turn) => (
            <TurnView key={turn.id} turn={turn} />
          ))}
          <div ref={endRef} />
        </div>
      </main>

      <form onSubmit={send} className="border-t border-slate-200 bg-white px-4 py-3">
        <div className="mx-auto max-w-5xl space-y-2">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            <Segmented label="Baza" value={db} options={DB_OPTIONS} onChange={setDb} />
            <Segmented label="Rejim" value={mode} options={MODE_OPTIONS} onChange={setMode} />
          </div>
          <div className="flex gap-2">
            <input
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={loading}
              maxLength={2000}
              placeholder="Savolingizni yozing…"
              aria-label="Savol"
              className="min-w-0 flex-1 rounded-lg border border-slate-300 px-3 py-2 text-slate-900 outline-none focus:border-slate-900 disabled:bg-slate-100"
            />
            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="rounded-lg bg-slate-900 px-4 py-2 font-medium text-white hover:bg-slate-700 disabled:cursor-not-allowed disabled:bg-slate-400"
            >
              Yuborish
            </button>
          </div>
        </div>
      </form>
    </>
  );
}
