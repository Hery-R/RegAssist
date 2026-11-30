"use client"; // composant interactif : il tourne dans le navigateur

import { useEffect, useRef, useState } from "react";

import { CitedText, Sources } from "@/components/Sources";
import { type Answer, STEPS, type Step, streamAsk } from "@/lib/api";

// Questions cliquables pour une démo rapide.
const EXAMPLES = [
  "Dans quel délai notifier une violation de données à l'autorité ?",
  "Le scoring de crédit par IA est-il un système à haut risque ?",
  "Qu'est-ce qu'un test de pénétration fondé sur la menace dans DORA ?",
];

// Onglet « Poser une question » : saisie, progression en direct, réponse citée.
export function AskPanel() {
  // useState : chaque changement de valeur redessine le composant.
  const [question, setQuestion] = useState("");
  const [done, setDone] = useState<Step[]>([]); // étapes terminées, dans l'ordre
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false); // bloque les boutons pendant la requête
  // useRef : garde le contrôleur d'annulation sans redessiner.
  const abort = useRef<AbortController | null>(null);

  useEffect(() => () => abort.current?.abort(), []); // page quittée : on coupe le flux

  // Envoie la question et met à jour l'affichage à chaque événement reçu.
  async function ask(q: string) {
    abort.current?.abort(); // une nouvelle question annule la précédente
    const controller = new AbortController();
    abort.current = controller;
    // On repart d'un affichage vide.
    setQuestion(q);
    setDone([]);
    setAnswer(null);
    setError(null);
    setLoading(true);
    try {
      for await (const event of streamAsk(q, controller.signal)) {
        // forme (d) => … : part de la valeur la plus récente de `done`
        if (event.type === "step") setDone((d) => [...d, event.node]);
        else if (event.type === "answer") setAnswer(event.answer);
        else setError(event.message);
      }
    } catch {
      // réseau coupé ou API éteinte ; une annulation volontaire n'est pas une erreur
      if (!controller.signal.aborted) setError("Impossible de joindre l'API RegAssist.");
    } finally {
      // Seule la requête en cours débloque les boutons, pas une ancienne annulée.
      if (abort.current === controller) setLoading(false);
    }
  }

  return (
    <section className="space-y-4">
      {/* preventDefault : pas de rechargement de page à l'envoi du formulaire */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (question.trim().length >= 3) ask(question.trim());
        }}
        className="flex gap-2"
      >
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          maxLength={1000} // même limite que l'API (qui revérifie de son côté)
          placeholder="Posez une question sur l'AI Act, le RGPD ou DORA"
          aria-label="Question"
          className="flex-1 rounded-md border border-zinc-300 bg-transparent px-3 py-2 dark:border-zinc-700"
        />
        <button
          disabled={loading || question.trim().length < 3}
          className="rounded-md bg-blue-700 px-4 py-2 font-medium text-white disabled:opacity-50"
        >
          Demander
        </button>
      </form>

      <div className="flex flex-wrap gap-2">
        {EXAMPLES.map((q) => (
          <button
            key={q}
            onClick={() => ask(q)}
            disabled={loading}
            className="rounded-full border border-zinc-300 px-3 py-1 text-sm hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-700 dark:hover:bg-zinc-900"
          >
            {q}
          </button>
        ))}
      </div>

      {/* Progression visible tant qu'il n'y a ni réponse ni erreur */}
      {(loading || done.length > 0) && !answer && !error && <Progress done={done} />}

      {error && (
        <p role="alert" className="rounded-md bg-red-50 p-3 text-red-800 dark:bg-red-950 dark:text-red-200">
          {error}
        </p>
      )}

      {/* Un refus est encadré en orange : visible, mais ce n'est pas une erreur */}
      {answer && (
        <article
          className={`rounded-md border p-4 ${
            answer.refused
              ? "border-amber-300 bg-amber-50 dark:border-amber-800 dark:bg-amber-950"
              : "border-zinc-200 dark:border-zinc-800"
          }`}
        >
          {answer.refused && <p className="mb-2 text-sm font-semibold">Réponse refusée</p>}
          <CitedText text={answer.text} citations={answer.citations} />
          <Sources citations={answer.citations} />
        </article>
      )}
    </section>
  );
}

// Les 5 étapes de l'agent : faites, en cours, ou à venir.
function Progress({ done }: { done: Step[] }) {
  const steps = Object.keys(STEPS) as Step[]; // les 5 étapes, dans l'ordre du graphe
  return (
    // aria-live : un lecteur d'écran annonce chaque étape qui avance
    <ol aria-live="polite" className="space-y-1 text-sm">
      {steps.map((step, i) => {
        // La première étape non terminée est celle en cours.
        const state = done.includes(step) ? "done" : i === done.length ? "running" : "todo";
        return (
          <li key={step} className={state === "todo" ? "text-zinc-400" : ""}>
            {state === "done" ? "✓" : state === "running" ? "…" : "○"} {STEPS[step]}
          </li>
        );
      })}
    </ol>
  );
}
