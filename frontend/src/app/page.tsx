// Page d'accueil : composant serveur (rendu statique), l'interactif est dans <Assistant />.
import { Assistant } from "@/components/Assistant";

// Route « / » : en-tête, les deux onglets, avertissement juridique.
export default function Home() {
  return (
    <main className="mx-auto w-full max-w-3xl flex-1 space-y-6 px-4 py-10">
      <header className="space-y-1">
        <h1 className="text-2xl font-bold">RegAssist</h1>
        <p className="text-zinc-600 dark:text-zinc-400">
          Assistant sur l&apos;AI Act, le RGPD et DORA. Chaque réponse cite les articles officiels,
          ou est refusée si les textes ne suffisent pas.
        </p>
      </header>
      <Assistant />
      <footer className="border-t border-zinc-200 pt-4 text-xs text-zinc-500 dark:border-zinc-800">
        {/* Transparence (AI Act, art. 50) : l'utilisateur sait qu'il échange avec une IA. */}
        Réponses générées par une IA, à vérifier sur les textes cités. Outil d&apos;aide à la
        lecture, pas un avis juridique. Sources : EUR-Lex.
      </footer>
    </main>
  );
}
