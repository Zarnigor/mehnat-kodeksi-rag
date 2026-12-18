import { NOT_FOUND, type AskResult } from "@/lib/api";
import SourceCard from "./SourceCard";

const ms = (value: number) => `${Math.round(value)} ms`;

export default function AnswerView({ result }: { result: AskResult }) {
  const cited = result.sources.filter((s) => s.cited);
  const other = result.sources.filter((s) => !s.cited);
  const { latency_ms: t } = result;

  return (
    <div className="space-y-3">
      {result.answer === NOT_FOUND ? (
        <div
          role="status"
          className="rounded-lg border border-sky-200 bg-sky-50 p-3 text-sm text-sky-900"
        >
          <p className="font-medium">{NOT_FOUND}</p>
          <p className="mt-1 text-sky-800">
            Savolga mos modda topilmadi. Savolni boshqacha ifodalab ko&apos;ring.
          </p>
        </div>
      ) : (
        <p className="whitespace-pre-wrap text-slate-900">{result.answer}</p>
      )}

      {cited.length > 0 && (
        <section>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-emerald-800">
            Manbalar
          </h3>
          <ul className="space-y-2">
            {cited.map((s) => (
              <SourceCard key={s.article_key} source={s} />
            ))}
          </ul>
        </section>
      )}

      {other.length > 0 && (
        <details className="group rounded-lg border border-slate-200 bg-slate-50 p-3">
          <summary className="cursor-pointer text-sm font-medium text-slate-700">
            Boshqa topilgan moddalar ({other.length})
          </summary>
          <ul className="mt-2 space-y-2">
            {other.map((s) => (
              <SourceCard key={s.article_key} source={s} />
            ))}
          </ul>
        </details>
      )}

      <p className="text-xs text-slate-500">
        Qidiruv: {ms(t.retrieval)} · LLM: {ms(t.llm)} · Embedding: {ms(t.embed)} ·{" "}
        <span className="font-medium text-slate-700">Jami: {ms(t.total)}</span>
      </p>
    </div>
  );
}
