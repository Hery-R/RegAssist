"use client"; // composant interactif : il tourne dans le navigateur

import { useRef, useState } from "react";

import { CitedText, Sources } from "@/components/Sources";
import { type Classification, type RiskLevel, classify } from "@/lib/api";

// Libellé et couleur de chaque niveau de risque AI Act.
// Record<RiskLevel, …> : un niveau oublié = erreur de compilation.
const LEVELS: Record<RiskLevel, { label: string; color: string }> = {
  prohibited: { label: "Pratique interdite", color: "bg-red-700" },
  high: { label: "Haut risque", color: "bg-orange-600" },
  limited: { label: "Risque limité (transparence)", color: "bg-yellow-600" },
  minimal: { label: "Risque minimal", color: "bg-green-700" },
};

// Cas du crédit (attendu : haut risque), rempli par le bouton « Exemple ».
const EXAMPLE =
  "Une banque utilise un modèle d'IA qui évalue la solvabilité des particuliers et accepte ou refuse automatiquement leurs demandes de crédit.";

// Onglet « Classer un système d'IA » : description -> niveau de risque justifié.
export function ClassifyPanel() {
  const [description, setDescription] = useState("");
  const [result, setResult] = useState<Classification | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const abort = useRef<AbortController | null>(null); // annule une classification en cours

  // Une seule requête (pas de flux) : on attend le JSON complet (~1 min).
  async function run(text: string) {
    abort.current?.abort(); // un nouveau lancement remplace le précédent
    const controller = new AbortController();
    abort.current = controller;
    setResult(null);
    setError(null);
    setLoading(true);
    try {
      setResult(await classify(text, controller.signal));
    } catch (e) {
      // Annulation volontaire : pas d'erreur à afficher.
      if (!controller.signal.aborted)
        setError(e instanceof Error ? e.message : "Impossible de joindre l'API RegAssist.");
    } finally {
      if (abort.current === controller) setLoading(false); // seule la requête en cours
    }
  }

  const ready = description.trim().length >= 10; // même minimum que l'API
  return (
    <section className="space-y-4">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (ready) run(description.trim());
        }}
        className="space-y-2"
      >
        <textarea
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          maxLength={2000}
          rows={4}
          placeholder="Décrivez le système d'IA : qui l'utilise, pour quoi faire, sur qui."
          aria-label="Description du système d'IA"
          className="w-full rounded-md border border-zinc-300 bg-transparent px-3 py-2 dark:border-zinc-700"
        />
        <div className="flex gap-2">
          <button
            disabled={loading || !ready}
            className="rounded-md bg-blue-700 px-4 py-2 font-medium text-white disabled:opacity-50"
          >
            {loading ? "Classification… (environ 1 min)" : "Classer"}
          </button>
          <button
            type="button"
            onClick={() => setDescription(EXAMPLE)}
            disabled={loading}
            className="rounded-md border border-zinc-300 px-3 py-2 text-sm dark:border-zinc-700"
          >
            Exemple
          </button>
        </div>
      </form>

      {error && (
        <p role="alert" className="rounded-md bg-red-50 p-3 text-red-800 dark:bg-red-950 dark:text-red-200">
          {error}
        </p>
      )}

      {result && (
        <article className="space-y-3 rounded-md border border-zinc-200 p-4 dark:border-zinc-800">
          <span
            className={`inline-block rounded-full px-3 py-1 text-sm font-semibold text-white ${LEVELS[result.risk_level].color}`}
          >
            {LEVELS[result.risk_level].label}
          </span>
          {/* grounded = false : niveau non minimal sans source valide (phase 5) */}
          {!result.grounded && (
            <p className="text-sm text-amber-700 dark:text-amber-300">
              Aucune source valide n&apos;appuie ce niveau : résultat à relire.
            </p>
          )}
          <CitedText text={result.justification} citations={result.citations} />
          {result.obligations.length > 0 && (
            <div>
              <h3 className="font-semibold">Obligations principales</h3>
              <ul className="list-disc pl-5">
                {result.obligations.map((o) => (
                  <li key={o}>
                    <CitedText text={o} citations={result.citations} />
                  </li>
                ))}
              </ul>
            </div>
          )}
          <Sources citations={result.citations} />
        </article>
      )}
    </section>
  );
}
