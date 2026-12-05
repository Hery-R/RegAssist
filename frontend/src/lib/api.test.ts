// Tests du client API, avec un faux fetch (aucun backend nécessaire).
import { afterEach, describe, expect, it, vi } from "vitest";

import { type AskEvent, classify, linkCitations, parseSSE, streamAsk } from "@/lib/api";

// Une réponse avec un accent (« é ») pour tester le décodage UTF-8.
const ANSWER = { text: "Délai de 72 heures [1].", citations: [], refused: false };
// Ce que l'API enverrait : une étape, puis la réponse.
const STREAM = [
  'event: step\ndata: {"node": "route"}\n\n',
  `event: answer\ndata: ${JSON.stringify(ANSWER)}\n\n`,
].join("");

// Faux fetch dont le corps arrive en plusieurs morceaux d'octets.
function fakeFetch(chunks: Uint8Array[], status = 200) {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      chunks.forEach((c) => controller.enqueue(c)); // chaque morceau = un reader.read()
      controller.close(); // fin du flux, comme quand l'API ferme la connexion
    },
  });
  vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { status }))); // remplace fetch
}

// Lit tout le générateur et renvoie la liste des événements.
async function collect(gen: AsyncGenerator<AskEvent>): Promise<AskEvent[]> {
  const out: AskEvent[] = [];
  for await (const e of gen) out.push(e);
  return out;
}

afterEach(() => vi.unstubAllGlobals()); // remet le vrai fetch après chaque test

// Découpage du texte SSE, sans réseau.
describe("parseSSE", () => {
  it("garde de côté un événement incomplet", () => {
    // Un événement complet, puis le début d'un second (« event: st »).
    const { events, rest } = parseSSE('event: step\ndata: {"node": "route"}\n\nevent: st');
    expect(events).toEqual([{ type: "step", node: "route" }]);
    expect(rest).toBe("event: st"); // sera complété par le morceau suivant
  });

  it("accepte les fins de ligne Windows (\\r\\n)", () => {
    // Même événement, avec \r\n au lieu de \n.
    const { events } = parseSSE('event: error\r\ndata: {"message": "panne"}\r\n\r\n');
    expect(events).toEqual([{ type: "error", message: "panne" }]);
  });
});

// Lecture du flux complet, avec le faux fetch.
describe("streamAsk", () => {
  it("reconstitue les événements coupés n'importe où, même au milieu d'un accent", async () => {
    const bytes = new TextEncoder().encode(STREAM); // texte -> octets UTF-8
    // Avant « é », tout est ASCII (1 octet par caractère) : +1 tombe entre ses 2 octets.
    const cut = STREAM.indexOf("é") + 1;
    // 3 morceaux : le 1er coupe « event: step » en plein milieu.
    fakeFetch([bytes.slice(0, 10), bytes.slice(10, cut), bytes.slice(cut)]);
    // Malgré les coupures : exactement 2 événements, « Délai » intact.
    expect(await collect(streamAsk("question"))).toEqual([
      { type: "step", node: "route" },
      { type: "answer", answer: ANSWER },
    ]);
  });

  it("transforme une réponse HTTP en erreur générique", async () => {
    fakeFetch([], 422); // corps vide, statut d'erreur
    const [event] = await collect(streamAsk("q")); // le premier (et seul) événement
    expect(event.type).toBe("error");
  });
});

// Appel simple (sans flux) de /classify.
describe("classify", () => {
  it("lève une erreur lisible si l'API échoue", async () => {
    fakeFetch([], 502); // 502 = le LLM est tombé côté backend
    // rejects : la promesse échoue, avec le message générique affiché à l'utilisateur.
    await expect(classify("une description")).rejects.toThrow("indisponible");
  });

  it("affiche le message de l'API quand la limite de débit est atteinte", async () => {
    // Corps JSON d'une 429 FastAPI, envoyé en un seul morceau.
    fakeFetch([new TextEncoder().encode('{"detail": "Trop de requêtes."}')], 429);
    await expect(classify("une description")).rejects.toThrow("Trop de requêtes.");
  });
});

// Transformation des [n] en liens vers la liste des sources.
describe("linkCitations", () => {
  it("rend cliquables les seules citations connues", () => {
    // Seule la source [1] existe ; [9] est un numéro inventé par le modèle.
    const citations = [{ number: 1, id: "gdpr:art-33:1", citation: "RGPD, art. 33", url: "u" }];
    expect(linkCitations("Voir [1] et [9].", citations)).toBe("Voir [[1]](#source-1) et [9].");
  });
});
