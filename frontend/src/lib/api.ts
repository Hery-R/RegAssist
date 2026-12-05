// Client de l'API RegAssist (backend FastAPI, phase 6).

// Adresse de l'API, figée au build (préfixe NEXT_PUBLIC_ = visible du navigateur).
// 127.0.0.1 et non localhost : le navigateur peut résoudre localhost en IPv6 (::1),
// alors que `regassist serve` n'écoute qu'en IPv4.
export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

// Mêmes formes que les modèles Pydantic du backend.
// Une source citée : [number] dans le texte, lien EUR-Lex dans `url`.
export type Citation = { number: number; id: string; citation: string; url: string };
// Réponse de /ask : texte cité, ou refus (refused = true).
export type Answer = { text: string; citations: Citation[]; refused: boolean };
// Les 4 niveaux de l'AI Act ; toute autre valeur est une erreur de compilation.
export type RiskLevel = "prohibited" | "high" | "limited" | "minimal";
// Réponse de /classify ; grounded = false -> résultat à relire.
export type Classification = {
  risk_level: RiskLevel;
  justification: string;
  obligations: string[];
  citations: Citation[];
  grounded: boolean;
};

// Étapes du graphe, dans l'ordre, avec leur libellé affiché.
export const STEPS = {
  route: "Analyse de la question",
  retrieve: "Recherche dans les textes",
  grade: "Tri des extraits",
  generate: "Rédaction de la réponse",
  check: "Vérification des sources",
} as const; // as const : valeurs figées, types exacts
export type Step = keyof typeof STEPS; // "route" | "retrieve" | …

// Ce que /ask envoie : une étape, la réponse, ou une erreur.
// Le champ `type` dit de quel cas il s'agit (union discriminée).
export type AskEvent =
  | { type: "step"; node: Step }
  | { type: "answer"; answer: Answer }
  | { type: "error"; message: string };

// Même message générique que le backend : aucun détail technique montré.
const FAILURE = "Le service est momentanément indisponible. Réessayez dans un instant.";

// Message à afficher pour une réponse en erreur : celui de l'API pour une 429, sinon générique.
async function errorMessage(res: Response): Promise<string> {
  if (res.status !== 429) return FAILURE;
  try {
    const body = await res.json(); // { "detail": "Trop de requêtes : …" }
    return typeof body.detail === "string" ? body.detail : FAILURE;
  } catch {
    return FAILURE; // corps illisible
  }
}

// Découpe le texte reçu en événements SSE complets ; `rest` = début d'un événement incomplet.
export function parseSSE(buffer: string): { events: AskEvent[]; rest: string } {
  const blocks = buffer.replaceAll("\r\n", "\n").split("\n\n");
  const rest = blocks.pop() ?? ""; // après le dernier "\n\n" : pas encore fini
  const events: AskEvent[] = [];
  // Un bloc = « event: step » + « data: {...} ».
  for (const block of blocks) {
    let name = "";
    let data = "";
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) name = line.slice(6).trim();
      else if (line.startsWith("data:")) data += line.slice(5).trim();
    }
    if (!data) continue; // bloc sans données (commentaire SSE) : ignoré
    const payload = JSON.parse(data);
    // Événement inconnu : ignoré, pour rester compatible si l'API en ajoute.
    if (name === "step") events.push({ type: "step", node: payload.node });
    else if (name === "answer") events.push({ type: "answer", answer: payload });
    else if (name === "error") events.push({ type: "error", message: payload.message });
  }
  return { events, rest };
}

// POST /ask : renvoie les événements au fil de l'eau (EventSource ne gère que GET).
export async function* streamAsk(question: string, signal?: AbortSignal): AsyncGenerator<AskEvent> {
  const res = await fetch(`${API_URL}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
    signal, // permet d'annuler la requête (nouvelle question, page quittée)
  });
  if (!res.ok || !res.body) {
    // 422, 429, 500… : un seul événement d'erreur, puis fin du flux
    yield { type: "error", message: await errorMessage(res) };
    return;
  }
  const reader = res.body.getReader(); // lit le corps morceau par morceau
  const decoder = new TextDecoder(); // UTF-8 ; { stream: true } gère un accent coupé en deux
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read(); // value = des octets
    if (done) break; // l'API a fermé le flux
    buffer += decoder.decode(value, { stream: true });
    const { events, rest } = parseSSE(buffer);
    buffer = rest; // on garde l'événement incomplet pour le morceau suivant
    yield* events; // transmet chaque événement complet, un par un
  }
}

// POST /classify : le JSON du classifieur, ou une erreur lisible.
export async function classify(description: string, signal?: AbortSignal): Promise<Classification> {
  const res = await fetch(`${API_URL}/classify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ description }),
    signal,
  });
  if (!res.ok) throw new Error(await errorMessage(res)); // 422, 429, 502… : message lisible
  return res.json(); // déjà validé par Pydantic côté backend
}

// « [1] » -> lien Markdown vers la source n°1 ; numéros inconnus laissés tels quels.
export function linkCitations(text: string, citations: Citation[]): string {
  const known = new Set(citations.map((c) => c.number));
  return text.replace(/\[(\d+)\]/g, (match, n) =>
    known.has(Number(n)) ? `[[${n}]](#source-${n})` : match,
  );
}
