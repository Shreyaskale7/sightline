"""Indexing must process a document in fixed-size batches.

A 124-page 10-K becomes ~300+ embedding units. Embedding and upserting them in one call — on
top of the models already resident — pushed a 4 GiB serving container past its limit and got it
OOM-killed mid-upload. Batching keeps peak memory flat in the size of the document, so ingestion
cost scales with the batch, not with the file.
"""
from __future__ import annotations

from dataclasses import dataclass

from sightline.retrieval.text_baseline import _INDEX_BATCH, TextRetriever


@dataclass
class _Page:
    accession: str
    page_no: int
    text: str
    ticker: str = "TEST"
    form: str = "10-K"


class _FakeClient:
    """Records how the upsert work was split."""

    def __init__(self):
        self.batches: list[int] = []

    def collection_exists(self, name):
        return True

    def upsert(self, collection, points):
        self.batches.append(len(points))


def _retriever(client):
    r = TextRetriever(collection="t", chunked=False, client=client)
    r._model = object()                      # bypass the real embedder
    r._embed_passages = lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    return r


def test_large_document_is_indexed_in_bounded_batches():
    client = _FakeClient()
    r = _retriever(client)
    pages = [_Page("0000000000-99-000001", i, f"page {i} revenue 60,922") for i in range(1, 251)]

    written = r.index(pages)

    assert written == 250                                  # nothing dropped
    assert len(client.batches) > 1                         # actually split, not one giant call
    assert max(client.batches) <= _INDEX_BATCH             # every batch is bounded
    assert sum(client.batches) == 250                      # and they add up


def test_small_document_still_takes_a_single_batch():
    client = _FakeClient()
    r = _retriever(client)
    pages = [_Page("0000000000-99-000002", i, f"page {i}") for i in range(1, 6)]
    assert r.index(pages) == 5
    assert client.batches == [5]


def test_empty_text_pages_are_skipped():
    client = _FakeClient()
    r = _retriever(client)
    pages = [_Page("0000000000-99-000003", 1, ""), _Page("0000000000-99-000003", 2, "real text")]
    assert r.index(pages) == 1
