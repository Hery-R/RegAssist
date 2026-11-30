"use client"; // l'onglet actif est un état : composant client

import { useState } from "react";

import { AskPanel } from "@/components/AskPanel";
import { ClassifyPanel } from "@/components/ClassifyPanel";

// Identifiant de chaque onglet -> libellé affiché.
const TABS = { ask: "Poser une question", classify: "Classer un système d'IA" } as const;
type Tab = keyof typeof TABS; // "ask" | "classify"

// Deux onglets ; les deux panneaux restent montés pour garder leur état.
export function Assistant() {
  const [tab, setTab] = useState<Tab>("ask");
  return (
    <div className="space-y-6">
      {/* role / aria-selected : onglets reconnus par les lecteurs d'écran */}
      <div role="tablist" className="flex gap-1 border-b border-zinc-200 dark:border-zinc-800">
        {(Object.keys(TABS) as Tab[]).map((t) => (
          <button
            key={t}
            role="tab"
            aria-selected={tab === t}
            onClick={() => setTab(t)}
            className={`-mb-px border-b-2 px-4 py-2 ${
              tab === t ? "border-blue-700 font-semibold" : "border-transparent text-zinc-500"
            }`}
          >
            {TABS[t]}
          </button>
        ))}
      </div>
      {/* hidden cache sans supprimer : une classification continue si on change d'onglet */}
      <div hidden={tab !== "ask"}>
        <AskPanel />
      </div>
      <div hidden={tab !== "classify"}>
        <ClassifyPanel />
      </div>
    </div>
  );
}
