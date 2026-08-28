"""Routed retrieval: pick the retrieval config that the ablation proved best PER question type.

The M2 ablation surfaced a real tension no single config resolves:
  - `grand` (chunk + filter + decompose + rerank) tops basic/multi_hop (0.656 / 0.333) but the
    reranker re-crowds the candidate pool and craters cross_company back to 0.125.
  - `champion` (chunk + filter + decompose, NO rerank) keeps cross_company's per-company
    guarantee (0.375) but trails elsewhere.

So route by question shape (the same router that hits 100% on the golden slices):
  - COMPARISON  -> decomposition WITHOUT rerank  (protect the per-company interleave)
  - everything  -> grand (rerank)                (max precision where rerank helps)

This is "agents where decomposition earns its cost" made literal — the router is a cost/quality
switch backed by measured per-slice numbers, not a guess. It shares one Qdrant client and one
reranker across both paths so the API pays the model-load cost once.
"""
from __future__ import annotations

from pathlib import Path

from ..agents.router import Route, route
from ..config import settings
from ..observability import span
from .decompose import decomposed_retrieve
from .filters import QueryFilters
from .text_baseline import Hit, TextRetriever


class RoutedRetriever:
    def __init__(self, statement_boost: bool = True) -> None:
        # statement_boost: for financial-figure questions, lift income-statement pages above
        # narrative pages within the reranked pool. ON by default — measured lift 0.582 -> 0.731
        # on the 54-case benchmark, with non-financial questions provably unchanged (they skip
        # the boost). The `routed_noboost` eval config turns it off for the ablation.
        self.statement_boost = statement_boost
        from qdrant_client import QdrantClient

        from ..ingest.store import MetadataStore
        from .rerank import Reranker

        qdrant_path = str(Path(settings.data_dir) / "qdrant")
        try:
            self._client = QdrantClient(path=qdrant_path)
        except RuntimeError as e:
            if "already accessed" in str(e):
                # Embedded Qdrant is one-process-per-path. The usual cause: a demo server
                # (make api / uvicorn) is running. Say so plainly instead of a portalocker dump.
                raise SystemExit(
                    "The Sightline database is already in use by another process — usually a "
                    "running server (`make api` / uvicorn). Stop it and try again.\n"
                    "  Windows:  Get-Process python | Stop-Process -Force\n"
                    "  macOS/Linux:  pkill -f 'uvicorn sightline'"
                ) from e
            raise
        self._chunked = TextRetriever(chunked=True, client=self._client)
        self._store = MetadataStore(settings.data_dir / "sightline.db")
        self._reranker = Reranker()

    def _rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        pairs = [
            (h, (p.text if (p := self._store.get_page(h.accession, h.page_no)) else ""))
            for h in hits
        ]

        if self.statement_boost:
            from .statement_boost import is_financial_metric_question, looks_like_income_statement

            if is_financial_metric_question(query):
                stmt = [h for h, t in pairs if looks_like_income_statement(t)]
                if stmt:
                    # FAST PATH: the answer to a figure question is the statement page, which the
                    # boost puts at rank 1 regardless of rerank score — so reranking the fillers
                    # can't change whether the gold page is in the top-k. Skip the cross-encoder
                    # entirely (the ~7s cost) and fill remaining slots in dense order. Measured to
                    # hold Recall@5 while making most financial queries near-instant.
                    rest = [h for h, t in pairs if not looks_like_income_statement(t)]
                    return (stmt + rest)[:k]
                # no statement page in the pool -> the reranker is needed to find the right page.
            # non-financial (or no statement hit): fuse the cross-encoder with the dense rank.
            return self._fused_rerank(query, pairs, k)

        return self._reranker.rerank(query, pairs, k=k)

    def _fused_rerank(self, query: str, pairs: list[tuple[Hit, str]], k: int) -> list[Hit]:
        """Reciprocal-Rank-Fusion of the cross-encoder rank and the dense first-stage rank.

        Measured problem (diagnostic on the golden set): the cross-encoder alone dropped 8 gold
        pages from the top-5 that WERE in the top-20 pool — mostly employee-count questions, where
        the headcount is one sentence deep in a long Item 1 page that the reranker's head-only view
        (_MAX_CHARS) misses, even though the dense chunk retriever found that exact sentence. So
        don't trust the cross-encoder outright: RRF(rank) blends both, letting a strong dense hit
        survive a mediocre cross-encoder score (and vice-versa). k0=60 is the standard RRF constant.
        `pairs` arrives in dense-best-first order, so the list index IS the dense rank.
        """
        k0 = 60
        ce_scores = self._reranker.score(query, [t for _, t in pairs])
        ce_order = sorted(range(len(pairs)), key=lambda i: ce_scores[i], reverse=True)
        ce_rank = {i: r for r, i in enumerate(ce_order)}  # candidate index -> cross-encoder rank
        fused = sorted(
            range(len(pairs)),
            key=lambda i: 1.0 / (k0 + i) + 1.0 / (k0 + ce_rank[i]),  # i == dense rank
            reverse=True,
        )
        return [pairs[i][0] for i in fused[:k]]

    def retrieve(
        self, query: str, k: int = 5, filter_override: "QueryFilters | None" = None
    ) -> list[Hit]:
        # filter_override: an explicit search scope from serving (e.g. "only my uploaded docs").
        # When set, skip SEC cross-company decomposition and always rerank — a single user
        # corpus benefits from the cross-encoder, and there's no per-company interleave to protect.
        with span("route") as s:
            decision = route(query)
            s["decision"] = decision.route.value
            s["reason"] = decision.reason
            s["tickers"] = decision.tickers
        # Fan out per company/filing regardless — decomposition never hurts recall of candidates.
        with span("retrieve.candidates") as s:
            candidates = decomposed_retrieve(
                query, 20, self._chunked.retrieve, self._store.list_accessions,
                filter_override=filter_override,
            )
            s["n_candidates"] = len(candidates)
        if filter_override is None and decision.route is Route.COMPARISON:
            # Reranking would re-crowd one company out; keep the interleaved order, take top-k.
            with span("rerank") as s:
                s["skipped"] = "comparison — preserving per-company interleave"
            return candidates[:k]
        with span("rerank") as s:
            out = self._rerank(query, candidates, k)
            s["reranked_to"] = len(out)
        return out

    def export_points(self, accession: str) -> list[dict]:
        """Every indexed vector for one filing, as plain dicts.

        Lets an uploaded document be archived *already embedded*. Re-embedding a 124-page filing
        on a serving CPU takes minutes; replaying stored vectors takes seconds, which is the
        difference between an upload that comes back after a restart and one that appears to be
        missing for several minutes.
        """
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        flt = Filter(must=[FieldCondition(key="accession", match=MatchValue(value=accession))])
        out: list[dict] = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._chunked.collection, scroll_filter=flt, limit=256,
                with_payload=True, with_vectors=True, offset=offset,
            )
            for p in points:
                out.append({"id": str(p.id), "vector": list(p.vector), "payload": dict(p.payload)})
            if offset is None:
                return out

    def import_points(self, points: list[dict]) -> int:
        """Replay archived vectors straight into the index — no embedding model involved."""
        from qdrant_client.models import PointStruct

        if not points:
            return 0
        # Deliberately does NOT touch the embedding model. Upserting precomputed vectors needs
        # only the Qdrant client, which is already open — so restoring uploads can run before
        # (and independently of) model warmup, instead of queueing behind minutes of loading
        # while a returning user sees their document as missing.
        self._client.upsert(
            self._chunked.collection,
            points=[
                PointStruct(id=p["id"], vector=p["vector"], payload=p["payload"])
                for p in points
            ],
        )
        return len(points)

    def index_pages(self, pages: list) -> int:
        """Index freshly ingested pages (e.g. an upload) into the chunked collection.

        Lives on the routed retriever because embedded Qdrant allows ONE client per path —
        any indexing at serving time must reuse this instance's client, never open its own.
        """
        return self._chunked.index(pages)

    def close(self) -> None:
        self._chunked.close()
        self._store.close()
        self._client.close()

    def __enter__(self) -> "RoutedRetriever":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
