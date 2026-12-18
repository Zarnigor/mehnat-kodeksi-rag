"use client";

import { useEffect, useState } from "react";
import { getHealth, type Db, type Health } from "@/lib/api";

const POLL_MS = 15_000;
const LABELS: Record<Db, string> = { qdrant: "Qdrant", milvus: "Milvus" };

type State = { kind: "loading" } | { kind: "unreachable" } | { kind: "ok"; health: Health };

function dotFor(state: State, db: Db): { color: string; title: string } {
  if (state.kind === "loading") return { color: "bg-slate-300", title: "Tekshirilmoqda…" };
  if (state.kind === "unreachable") return { color: "bg-slate-400", title: "API bilan aloqa yo'q" };
  const info = state.health.databases[db];
  return info.status === "ok"
    ? { color: "bg-emerald-500", title: `Ishlayapti (${info.count} ta yozuv)` }
    : { color: "bg-red-500", title: `Ishlamayapti: ${info.error ?? ""}` };
}

export default function Header() {
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    let active = true;
    const poll = () =>
      getHealth()
        .then((health) => active && setState({ kind: "ok", health }))
        .catch(() => active && setState({ kind: "unreachable" }));
    poll();
    const timer = setInterval(poll, POLL_MS);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  return (
    <header className="flex items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 py-3">
      <h1 className="text-base font-semibold text-slate-900 sm:text-lg">
        Mehnat kodeksi · savol-javob
      </h1>
      <ul className="flex items-center gap-3 text-xs text-slate-600" aria-label="Bazalar holati">
        {(Object.keys(LABELS) as Db[]).map((db) => {
          const { color, title } = dotFor(state, db);
          return (
            <li key={db} className="flex items-center gap-1.5" title={title}>
              <span className={`h-2.5 w-2.5 rounded-full ${color}`} aria-hidden />
              {LABELS[db]}
            </li>
          );
        })}
      </ul>
    </header>
  );
}
