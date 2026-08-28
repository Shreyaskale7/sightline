"""Durable home for uploaded PDFs, so they survive the container that received them.

A serving container's filesystem is ephemeral and per-instance: on Cloud Run it is memory-backed
and disappears when the instance scales to zero. That makes an in-container upload a *session*,
not a document — you upload a report, come back later, and the system has quietly forgotten it
while still answering confidently from everything else.

So the PDF — the only piece that can't be recomputed — is archived to object storage on upload,
and re-ingested at startup. Page text, page images and the vector index are all derived from that
PDF, so nothing else needs storing: restoring is just running the same ingest path again, which
takes a few seconds per document.

Degrades to a no-op when no bucket is configured. Local development and tests then behave exactly
as before, and a missing bucket can never break an upload — the document still lands in the
running container, it just doesn't outlive it.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import settings
from .observability import span

_PREFIX = "uploads/"


@dataclass
class ArchivedDoc:
    accession: str
    filename: str


class UploadArchive:
    """Object-storage archive of uploaded PDFs, keyed by their synthetic accession.

    The backend client is injected in tests; in production it is created lazily so importing
    this module never requires cloud credentials.
    """

    def __init__(self, bucket_name: str | None = None, client: object | None = None) -> None:
        self.bucket_name = bucket_name if bucket_name is not None else settings.uploads_bucket
        self._client = client
        self._bucket = None
        self._broken = False

    @property
    def enabled(self) -> bool:
        return bool(self.bucket_name) and not self._broken

    def _get_bucket(self):
        if self._bucket is not None or not self.enabled:
            return self._bucket
        try:
            if self._client is None:
                from google.cloud import storage

                self._client = storage.Client()
            self._bucket = self._client.bucket(self.bucket_name)
        except Exception as e:
            # No credentials, no network, no such bucket — archiving is a durability nicety, so
            # losing it must never take the upload path down with it.
            self._broken = True
            print(f"[uploads-archive] disabled ({type(e).__name__}: {e})")
        return self._bucket

    def save(self, accession: str, filename: str, pdf_bytes: bytes) -> bool:
        """Archive one uploaded PDF. Returns whether it was stored."""
        bucket = self._get_bucket()
        if bucket is None:
            return False
        try:
            blob = bucket.blob(f"{_PREFIX}{accession}.pdf")
            # The original filename is display identity (the sidebar label), not derivable from
            # the accession, so it rides along as metadata.
            blob.metadata = {"filename": filename}
            blob.upload_from_string(pdf_bytes, content_type="application/pdf")
            return True
        except Exception as e:
            print(f"[uploads-archive] save failed for {accession}: {type(e).__name__}: {e}")
            return False

    def list_documents(self) -> list[ArchivedDoc]:
        bucket = self._get_bucket()
        if bucket is None:
            return []
        try:
            out = []
            for blob in self._client.list_blobs(self.bucket_name, prefix=_PREFIX):
                # The PDF is the document; the sibling .json.gz is its derived bundle. Listing
                # both would invent a second document whose accession ends in ".json.gz".
                if not blob.name.endswith(".pdf"):
                    continue
                accession = blob.name[len(_PREFIX):].removesuffix(".pdf")
                meta = blob.metadata or {}
                out.append(ArchivedDoc(accession, meta.get("filename") or f"{accession}.pdf"))
            return out
        except Exception as e:
            print(f"[uploads-archive] list failed: {type(e).__name__}: {e}")
            return []

    def save_bundle(self, accession: str, bundle: dict) -> bool:
        """Archive the *derived* state — page rows and their vectors — beside the PDF.

        Without this, restoring means re-running ingestion and re-embedding, which on a serving
        CPU takes minutes for a large filing and blocks the instance while it happens. With it,
        restoring is a database write plus a vector upsert: seconds, no model involved.
        """
        bucket = self._get_bucket()
        if bucket is None:
            return False
        try:
            import gzip
            import json

            blob = bucket.blob(f"{_PREFIX}{accession}.json.gz")
            blob.upload_from_string(
                gzip.compress(json.dumps(bundle).encode()),
                content_type="application/gzip",
            )
            return True
        except Exception as e:
            print(f"[uploads-archive] bundle save failed for {accession}: {type(e).__name__}: {e}")
            return False

    def fetch_bundle(self, accession: str) -> dict | None:
        bucket = self._get_bucket()
        if bucket is None:
            return None
        try:
            import gzip
            import json

            blob = bucket.blob(f"{_PREFIX}{accession}.json.gz")
            return json.loads(gzip.decompress(blob.download_as_bytes()).decode())
        except Exception:
            return None      # absent bundle is normal for older uploads — caller falls back

    def fetch(self, accession: str) -> bytes | None:
        bucket = self._get_bucket()
        if bucket is None:
            return None
        try:
            blob = bucket.blob(f"{_PREFIX}{accession}.pdf")
            return blob.download_as_bytes()
        except Exception as e:
            print(f"[uploads-archive] fetch failed for {accession}: {type(e).__name__}: {e}")
            return None


def build_bundle(store, accession: str, filename: str, points: list[dict]) -> dict:
    """The derived state worth archiving: the filing row, its page text, and its vectors."""
    row = store._conn.execute(
        "SELECT accession, cik, ticker, form, filing_date, primary_document "
        "FROM filings WHERE accession = ?", (accession,)
    ).fetchone()
    pages = store._conn.execute(
        "SELECT page_no, image_path, text FROM pages WHERE accession = ? ORDER BY page_no",
        (accession,),
    ).fetchall()
    return {
        "accession": accession,
        "filename": filename,
        "filing": dict(row) if row else {},
        "pages": [{"page_no": p["page_no"], "image_path": p["image_path"], "text": p["text"]}
                  for p in pages],
        "points": points,
    }


def _write_bundle(store, data_dir, bundle: dict) -> bool:
    """Replay an archived bundle into this container's store. No parsing, no embedding."""
    from datetime import datetime, timezone

    f = bundle.get("filing") or {}
    pages = bundle.get("pages") or []
    if not f or not pages:
        return False
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with store._conn:
        store._conn.execute("DELETE FROM pages WHERE accession = ?", (bundle["accession"],))
        store._conn.execute(
            "INSERT OR REPLACE INTO filings (accession, cik, ticker, form, filing_date,"
            " primary_document, n_pages, ingested_at) VALUES (?,?,?,?,?,?,?,?)",
            (f["accession"], f["cik"], f["ticker"], f["form"], f["filing_date"],
             f["primary_document"], len(pages), now),
        )
        store._conn.executemany(
            "INSERT INTO pages (accession, page_no, image_path, text, char_count)"
            " VALUES (?,?,?,?,?)",
            [(bundle["accession"], p["page_no"], p["image_path"], p["text"], len(p["text"]))
             for p in pages],
        )
    return True


def _materialize_pdf(archive: "UploadArchive", data_dir, accession: str) -> bool:
    """Put the source PDF back on disk so cited page images can be rendered from it.

    Page images are derived data rendered on demand (ingest.rasterize.ensure_page_image), and
    what they are derived *from* is this file. Restoring text and vectors alone produces a system
    that answers correctly but cannot show you the page it cited.
    """
    from pathlib import Path

    target = Path(data_dir) / "pages" / accession.replace("-", "") / "filing.pdf"
    if target.exists():
        return True
    data = archive.fetch(accession)
    if not data:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return True


def restore_uploads(
    store, data_dir, index_pages, archive: UploadArchive | None = None,
    import_points=None,
) -> int:
    """Bring archived uploads back into this container. Returns how many landed.

    Prefers replaying the archived bundle — page rows plus already-computed vectors — which
    needs no PDF parsing and no embedding model, so a large filing returns in seconds rather
    than minutes. Falls back to full re-ingestion when a bundle is missing (an upload archived
    before bundles existed, or a partial write).

    Idempotent on accession, the same key ingestion uses everywhere, so it is safe to run on
    every start. One unreadable document must not stop the rest from coming back.
    """
    archive = archive or UploadArchive()
    if not archive.enabled:
        return 0

    from .ingest.upload import ingest_upload

    restored = 0
    with span("uploads.restore") as s:
        docs = archive.list_documents()
        fast = slow = 0
        for doc in docs:
            if store.is_ingested(doc.accession):
                continue
            try:
                bundle = archive.fetch_bundle(doc.accession) if import_points else None
                if bundle and _write_bundle(store, data_dir, bundle):
                    import_points(bundle.get("points") or [])
                    # The bundle restores text and vectors, which is enough to ANSWER — but a
                    # cited page image is rendered from the PDF, so without it every citation
                    # 404s and the evidence panel comes up empty. An answer whose evidence
                    # can't be shown is the failure this whole project exists to avoid.
                    _materialize_pdf(archive, data_dir, doc.accession)
                    fast += 1
                else:
                    data = archive.fetch(doc.accession)
                    if not data:
                        continue
                    filing, _ = ingest_upload(data, doc.filename, store, data_dir)
                    index_pages(list(store.iter_pages_for(filing.accession)))
                    slow += 1
                restored += 1
            except Exception as e:
                print(f"[uploads-archive] restore failed for {doc.accession}: {type(e).__name__}: {e}")
        s["archived"] = len(docs)
        s["restored"] = restored
        s["from_bundle"] = fast
        s["reingested"] = slow
    if restored:
        print(f"[uploads-archive] restored {restored} document(s) "
              f"({fast} from bundle, {slow} re-ingested)")
    return restored
