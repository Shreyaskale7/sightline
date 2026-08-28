"""Uploaded documents must outlive the container that received them.

A serving container's filesystem is ephemeral and per-instance, so an un-archived upload is a
session rather than a document: you upload a report, come back later, and the system has quietly
forgotten it while still answering confidently from everything else. These tests pin the archive
and restore path, and — just as important — that a missing or broken archive never takes the
upload path down with it.
"""
from __future__ import annotations

import fitz

from sightline.ingest.store import MetadataStore
from sightline.ingest.upload import ingest_upload, synthetic_accession
from sightline.uploads_archive import UploadArchive, restore_uploads


def _pdf(text: str) -> bytes:
    doc = fitz.open()
    doc.new_page(width=612, height=792).insert_text((72, 100), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


class _FakeBlob:
    def __init__(self, store, name):
        self.store, self.name, self.metadata = store, name, None

    def upload_from_string(self, data, content_type=None):
        self.store.blobs[self.name] = (data, dict(self.metadata or {}))

    def download_as_bytes(self):
        if self.name not in self.store.blobs:
            raise KeyError(self.name)
        return self.store.blobs[self.name][0]


class _FakeBucket:
    def __init__(self, store):
        self.store = store

    def blob(self, name):
        return _FakeBlob(self.store, name)


class _FakeGCS:
    """In-memory stand-in for the storage client — same surface, no credentials."""

    def __init__(self):
        self.blobs: dict[str, tuple[bytes, dict]] = {}

    def bucket(self, name):
        return _FakeBucket(self)

    def list_blobs(self, bucket, prefix=""):
        for name, (_data, meta) in self.blobs.items():
            if name.startswith(prefix):
                b = _FakeBlob(self, name)
                b.metadata = meta
                yield b


def _archive():
    return UploadArchive(bucket_name="test-bucket", client=_FakeGCS())


def test_saved_document_is_listed_and_fetchable():
    a = _archive()
    data = _pdf("Total contract value $7,412 million")
    acc = synthetic_accession(data)
    assert a.save(acc, "deal.pdf", data) is True

    docs = a.list_documents()
    assert [(d.accession, d.filename) for d in docs] == [(acc, "deal.pdf")]
    assert a.fetch(acc) == data          # byte-identical, so re-ingest reproduces the same doc


def test_restore_reingests_a_document_this_container_lost(tmp_path):
    """The real scenario: the archive holds it, the container was replaced and has nothing."""
    a = _archive()
    data = _pdf("Monthly rent $4,500")
    acc = synthetic_accession(data)
    a.save(acc, "lease.pdf", data)

    store = MetadataStore(tmp_path / "sightline.db")       # a fresh, empty container
    assert store.is_ingested(acc) is False
    indexed = []
    n = restore_uploads(store, tmp_path, lambda pages: indexed.extend(pages), archive=a)

    assert n == 1
    assert store.is_ingested(acc) is True                  # the document is back...
    assert indexed and indexed[0].text                     # ...and was handed to the indexer
    store.close()


def test_restore_is_idempotent(tmp_path):
    """Safe to run on every start: a document already held is skipped, not duplicated."""
    a = _archive()
    data = _pdf("Revenue 60,922")
    acc = synthetic_accession(data)
    a.save(acc, "r.pdf", data)

    store = MetadataStore(tmp_path / "sightline.db")
    ingest_upload(data, "r.pdf", store, tmp_path)          # already present
    n = restore_uploads(store, tmp_path, lambda pages: None, archive=a)
    assert n == 0
    store.close()


def test_one_bad_archived_file_does_not_stop_the_others(tmp_path):
    a = _archive()
    good = _pdf("Revenue 60,922")
    good_acc = synthetic_accession(good)
    a.save(good_acc, "good.pdf", good)
    a.save("0000000000-99-000999", "broken.pdf", b"not a pdf at all")

    store = MetadataStore(tmp_path / "sightline.db")
    n = restore_uploads(store, tmp_path, lambda pages: None, archive=a)
    assert n == 1 and store.is_ingested(good_acc)
    store.close()


def test_no_bucket_configured_is_a_silent_no_op(tmp_path):
    """Local development has no bucket. That's a durability trade-off, never a failure."""
    a = UploadArchive(bucket_name="", client=None)
    assert a.enabled is False
    assert a.save("acc", "f.pdf", b"%PDF-1.4") is False
    assert a.list_documents() == []

    store = MetadataStore(tmp_path / "sightline.db")
    assert restore_uploads(store, tmp_path, lambda pages: None, archive=a) == 0
    store.close()


def test_broken_backend_disables_itself_instead_of_raising():
    class _Exploding:
        def bucket(self, name):
            raise RuntimeError("no credentials")

    a = UploadArchive(bucket_name="b", client=_Exploding())
    assert a.save("acc", "f.pdf", b"x") is False   # returns False, does not raise
    assert a.enabled is False                       # and latches off after the first failure


def test_bundle_restore_needs_no_embedding_and_no_pdf_parsing(tmp_path):
    """The fast path: replay page rows and stored vectors instead of recomputing them.

    Re-embedding a large filing on a serving CPU takes minutes and blocks the instance while it
    happens — long enough that a returning user sees their document as missing.
    """
    from sightline.uploads_archive import build_bundle

    a = _archive()
    data = _pdf("Revenue 60,922 for the year")
    acc = synthetic_accession(data)

    # Container A: ingest once, then archive the derived state alongside the PDF.
    src = MetadataStore(tmp_path / "a.db")
    filing, _ = ingest_upload(data, "r.pdf", src, tmp_path / "a")
    points = [{"id": "p1", "vector": [0.1, 0.2], "payload": {"accession": acc, "page_no": 1}}]
    a.save(acc, "r.pdf", data)
    a.save_bundle(acc, build_bundle(src, acc, "r.pdf", points))
    src.close()

    # Container B: empty. Restore must not touch the embedder or the PDF.
    dst = MetadataStore(tmp_path / "b.db")
    imported: list[dict] = []

    def _no_embedding(pages):
        raise AssertionError("re-ingestion path used — the bundle should have been replayed")

    n = restore_uploads(dst, tmp_path / "b", _no_embedding, archive=a,
                        import_points=lambda pts: imported.extend(pts))

    assert n == 1
    assert dst.is_ingested(acc)
    assert imported == points                      # vectors replayed, not recomputed
    page = dst.get_page(acc, 1)
    assert page is not None and "60,922" in page.text
    dst.close()


def test_missing_bundle_falls_back_to_reingestion(tmp_path):
    """Uploads archived before bundles existed must still come back."""
    a = _archive()
    data = _pdf("Net income 29,760")
    acc = synthetic_accession(data)
    a.save(acc, "old.pdf", data)                   # PDF only, no bundle

    store = MetadataStore(tmp_path / "sightline.db")
    indexed: list = []
    n = restore_uploads(store, tmp_path, lambda pages: indexed.extend(pages), archive=a,
                        import_points=lambda pts: None)
    assert n == 1 and store.is_ingested(acc) and indexed
    store.close()


def test_listing_ignores_the_derived_bundle(tmp_path):
    """The PDF is the document; its sibling .json.gz is derived state, not a second document."""
    a = _archive()
    data = _pdf("Revenue 1,234")
    acc = synthetic_accession(data)
    a.save(acc, "r.pdf", data)
    a.save_bundle(acc, {"accession": acc, "filing": {}, "pages": [], "points": []})

    docs = a.list_documents()
    assert [d.accession for d in docs] == [acc]      # exactly one, not one-plus-a-bundle


def test_bundle_restore_also_puts_the_pdf_back(tmp_path):
    """Answering isn't enough — the cited page has to be showable.

    Page images are rendered on demand from the source PDF. Restoring only text and vectors
    produced a system that answered correctly while every citation 404'd, which defeats the
    point of citing at all.
    """
    from sightline.ingest.rasterize import ensure_page_image
    from sightline.uploads_archive import build_bundle

    a = _archive()
    data = _pdf("Revenue 60,922 for the year")
    acc = synthetic_accession(data)

    src = MetadataStore(tmp_path / "a.db")
    ingest_upload(data, "r.pdf", src, tmp_path / "a")
    a.save(acc, "r.pdf", data)
    a.save_bundle(acc, build_bundle(src, acc, "r.pdf", []))
    src.close()

    dst_dir = tmp_path / "b"
    dst = MetadataStore(tmp_path / "b.db")
    restore_uploads(dst, dst_dir, lambda pages: None, archive=a, import_points=lambda p: None)

    pdf = dst_dir / "pages" / acc.replace("-", "") / "filing.pdf"
    assert pdf.exists(), "source PDF must be restored, or cited pages cannot render"

    page = dst.get_page(acc, 1)
    img = ensure_page_image(dst_dir / "pages" / acc.replace("-", "") / "p0001.png", page_no=1)
    assert img is not None and img.exists()      # the cited page actually renders
    assert page is not None
    dst.close()
