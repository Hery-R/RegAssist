import json

import httpx
import pytest

from regassist.retrieval import encoders
from regassist.retrieval.encoders import Bm25Encoder, MistralEmbedder, _batches


def test_batches_respect_count_and_size_limits() -> None:
    assert _batches(["a", "b", "c"], max_texts=2, max_chars=100) == [["a", "b"], ["c"]]
    assert _batches(["aaaa", "bbbb", "c"], max_texts=10, max_chars=5) == [["aaaa"], ["bbbb", "c"]]
    assert _batches(["x" * 50], max_texts=10, max_chars=5) == [["x" * 50]]  # oversize alone


def _mistral(responses: list[httpx.Response]) -> tuple[MistralEmbedder, list[dict[str, object]]]:
    """An embedder whose HTTP calls are answered by `responses`, in order."""
    sent: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return responses[len(sent) - 1]

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return MistralEmbedder("sk-test", requests_per_second=1000, client=client), sent


def _ok(*vectors: list[float]) -> httpx.Response:
    # Returned out of order on purpose: the embedder must sort by "index".
    data = [{"index": i, "embedding": v} for i, v in enumerate(vectors)]
    return httpx.Response(200, json={"data": list(reversed(data))})


def test_mistral_embed_sends_batches_and_keeps_order() -> None:
    embedder, sent = _mistral([_ok([1.0], [2.0]), _ok([3.0])])
    embedder.MAX_BATCH_TEXTS = 2

    vectors = embedder.embed(["a", "b", "c"])

    assert vectors == [[1.0], [2.0], [3.0]]
    assert [body["input"] for body in sent] == [["a", "b"], ["c"]]
    assert sent[0]["model"] == "mistral-embed"


def test_mistral_retries_on_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(encoders.time, "sleep", sleeps.append)
    embedder, sent = _mistral([httpx.Response(429), _ok([1.0])])

    assert embedder.embed(["a"]) == [[1.0]]
    assert len(sent) == 2
    assert 1 in sleeps  # backoff before the retry


def test_mistral_gives_up_after_max_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(encoders.time, "sleep", lambda _: None)
    embedder, _ = _mistral([httpx.Response(503)] * MistralEmbedder.MAX_RETRIES)
    with pytest.raises(RuntimeError, match="failed after"):
        embedder.embed(["a"])


def test_mistral_raises_on_client_error() -> None:
    embedder, _ = _mistral([httpx.Response(401, request=httpx.Request("POST", "https://x"))])
    with pytest.raises(httpx.HTTPStatusError):
        embedder.embed(["a"])


def test_bm25_french_stemming_matches_inflections(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Real fastembed BM25 (small download, cached): 'notifier' and 'notification' share a stem."""
    bm25 = Bm25Encoder(tmp_path_factory.getbasetemp() / "models")
    doc = bm25.encode_documents(["Le responsable notifie la violation à l'autorité."])[0]
    query = bm25.encode_query("notification des violations")
    assert set(doc.indices) & set(query.indices)
    assert not set(bm25.encode_query("le la les de des").indices)  # stopwords removed
