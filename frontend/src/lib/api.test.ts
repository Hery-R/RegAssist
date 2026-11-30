// Tests du client API, avec un faux fetch (aucun backend nécessaire).
import { afterEach, describe, expect, it, vi } from "vitest";

import { type AskEvent, classify, linkCitations, parseSSE, streamAsk } from "@/lib/api";

const ANSWER = { text: "Délai de 72 heures [1].", citations: [], refused: false };
const STREAM = [
  'event: step\ndata: {"node": "route"}\n\n',
  `event: answer\ndata: ${JSON.stringify(ANSWER)}\n\n`,
].join("");

// Faux fetch dont le corps arrive en plusieurs morceaux d'octets.
function fakeFetch(chunks: Uint8Array[], status = 200) {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      chunks.forEach((c) => controller.enqueue(c));
      controller.close();
    },
  });
  vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { status })));
}

async function collect(gen: AsyncGenerator<AskEvent>): Promise<AskEvent[]> {
  const out: AskEvent[] = [];
  for await (const e of gen) out.push(e);
  return out;
}

afterEach(() => vi.unstubAllGlobals());

describe("parseSSE", () => {
  it("garde de côté un événement incomplet", () => {
    const { events, rest } = parseSSE('event: step\ndata: {"node": "route"}\n\nevent: st');
    expect(events).toEqual([{ type: "step", node: "route" }]);
    expect(rest).toBe("event: st");
  });

  it("accepte les fins de ligne Windows (\\r\\n)", () => {
    const { events } = parseSSE('event: error\r\ndata: {"message": "panne"}\r\n\r\n');
    expect(events).toEqual([{ type: "error", message: "panne" }]);
  });
});

describe("streamAsk", () => {
  it("reconstitue les événements coupés n'importe où, même au milieu d'un accent", async () => {
    const bytes = new TextEncoder().encode(STREAM);
    const cut = STREAM.indexOf("é") + 1; // coupe entre les 2 octets UTF-8 de « é »
    fakeFetch([bytes.slice(0, 10), bytes.slice(10, cut), bytes.slice(cut)]);
    expect(await collect(streamAsk("question"))).toEqual([
      { type: "step", node: "route" },
      { type: "answer", answer: ANSWER },
    ]);
  });

  it("transforme une réponse HTTP en erreur générique", async () => {
    fakeFetch([], 422);
    const [event] = await collect(streamAsk("q"));
    expect(event.type).toBe("error");
  });
});

describe("classify", () => {
  it("lève une erreur lisible si l'API échoue", async () => {
    fakeFetch([], 502);
    await expect(classify("une description")).rejects.toThrow("indisponible");
  });
});

describe("linkCitations", () => {
  it("rend cliquables les seules citations connues", () => {
    const citations = [{ number: 1, id: "gdpr:art-33:1", citation: "RGPD, art. 33", url: "u" }];
    expect(linkCitations("Voir [1] et [9].", citations)).toBe("Voir [[1]](#source-1) et [9].");
  });
});
