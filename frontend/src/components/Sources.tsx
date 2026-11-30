// Texte Markdown avec citations cliquables, suivi de la liste des sources EUR-Lex.
import Markdown from "react-markdown";

import { type Citation, linkCitations } from "@/lib/api";

export function CitedText({ text, citations }: { text: string; citations: Citation[] }) {
  return (
    <div className="prose-answer">
      <Markdown>{linkCitations(text, citations)}</Markdown>
    </div>
  );
}

export function Sources({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null;
  return (
    <ol className="mt-4 space-y-1 border-t border-zinc-200 pt-3 text-sm dark:border-zinc-800">
      {citations.map((c) => (
        <li key={c.number} id={`source-${c.number}`}>
          <span className="font-mono text-zinc-500">[{c.number}]</span>{" "}
          {/* rel="noopener" : la page EUR-Lex ouverte n'a pas accès à la nôtre */}
          <a href={c.url} target="_blank" rel="noopener noreferrer" className="underline">
            {c.citation}
          </a>
        </li>
      ))}
    </ol>
  );
}
