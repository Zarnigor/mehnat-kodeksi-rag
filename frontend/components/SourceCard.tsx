import type { Source } from "@/lib/api";

export default function SourceCard({ source }: { source: Source }) {
  return (
    <li
      className={`rounded-lg border p-3 text-sm ${
        source.cited
          ? "border-emerald-400 bg-emerald-50"
          : "border-slate-200 bg-white"
      }`}
    >
      <div className="flex items-start justify-between gap-3">
        <span
          className={`font-semibold ${source.cited ? "text-emerald-800" : "text-slate-700"}`}
        >
          {source.article_key}-modda
        </span>
        <span className="shrink-0 text-xs text-slate-500" title="O'xshashlik bahosi">
          ball: {source.score.toFixed(3)}
        </span>
      </div>
      <p className="mt-1 text-slate-700">{source.title}</p>
      <a
        href={source.url}
        target="_blank"
        rel="noopener noreferrer"
        className="mt-2 inline-block text-xs font-medium text-blue-700 underline underline-offset-2 hover:text-blue-900"
      >
        lex.uz&apos;da ochish ↗
      </a>
    </li>
  );
}
