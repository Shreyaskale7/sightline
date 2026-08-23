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
                accession = blob.name[len(_PREFIX):].removesuffix(".pdf")
                meta = blob.metadata or {}
                out.append(ArchivedDoc(accession, meta.get("filename") or f"{accession}.pdf"))
            return out
        except Exception as e:
            print(f"[uploads-archive] list failed: {type(e).__name__}: {e}")
            return []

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


def restore_uploads(store, data_dir, index_pages, archive: UploadArchive | None = None) -> int:
    """Re-ingest archived uploads that this container doesn't hold. Returns how many landed.

    `index_pages` is the retriever's indexing callable — passed in rather than imported because
    embedded Qdrant allows one client per path, so indexing must reuse the serving instance's.

    Restoring is deliberately idempotent on accession, the same key ingestion uses everywhere:
    a document already in the store is skipped, so this is safe to run on every start.
    """
    archive = archive or UploadArchive()
    if not archive.enabled:
        return 0

    from .ingest.upload import ingest_upload

    restored = 0
    with span("uploads.restore") as s:
        docs = archive.list_documents()
        for doc in docs:
            if store.is_ingested(doc.accession):
                continue
            data = archive.fetch(doc.accession)
            if not data:
                continue
            try:
                filing, _ = ingest_upload(data, doc.filename, store, data_dir)
                index_pages(list(store.iter_pages_for(filing.accession)))
                restored += 1
            except Exception as e:
                # One unreadable archived file must not stop the rest from coming back.
                print(f"[uploads-archive] restore failed for {doc.accession}: {type(e).__name__}")
        s["archived"] = len(docs)
        s["restored"] = restored
    if restored:
        print(f"[uploads-archive] restored {restored} document(s)")
    return restored
