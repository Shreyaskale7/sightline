"""Answerer: turn retrieved pages + a question into a cited answer (or an abstention).

Two answer modes share one citation protocol:
  - answer(...)             — M1 text baseline: pastes page TEXT into the prompt.
  - answer_from_images(...) — M2 visual path: sends the page IMAGES themselves; the model
    reads tables/charts/layout directly. Each image is preceded by a text label carrying its
    [p:accession#page] tag (a model can't read an accession out of pixels), so citations work
    identically in both modes.

Rules in both: answer ONLY from the provided pages, tag every claim, say ABSTAIN otherwise.
Abstention is a feature, not a failure: for questions the corpus can't support, the correct
behavior is a refusal. The eval set contains deliberately-unanswerable questions to check it.

Cost note for the visual mode: images are token-heavy, so pages are downscaled to ~1024px
width and capped at `max_images` (default 3). The response cache in llm.py applies to both
modes (image bytes are part of the cache key via the message hash).

The LLM client is injected (constructor arg) so tests can pass a fake — parsing, prompt
assembly, and abstention logic are all tested without network calls or API spend.
"""
from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

from .config import settings
# Prompts live in the registry (prompts.py) so eval numbers pin to a prompt version.
from .prompts import (
    ANSWERER_V2,
    ANSWERER_VISUAL_V1,
    COMPARE_CELL_V1,
    DIFF_V1,
    SCREEN_CELL_V1,
)
from .observability import span

# The model must tag claims like: [p:0001045810-26-000021#51]
_CITE_RE = re.compile(r"\[p:([0-9-]+)#(\d+)\]")
_ABSTAIN_TOKEN = "ABSTAIN"

# Cap how much of a page we paste into the prompt. Filing pages are ~2-5k chars; the cap
# guards against pathological pages blowing up cost. (Cost discipline is a hard constraint.)
_MAX_PAGE_CHARS = 6000

_PROMPT = ANSWERER_V2.text
_VISUAL_INSTRUCTIONS = ANSWERER_VISUAL_V1.text
_CELL_PROMPT = COMPARE_CELL_V1.text
_SCREEN_PROMPT = SCREEN_CELL_V1.text
_DIFF_PROMPT = DIFF_V1.text

_MAX_IMAGE_WIDTH = 1024  # downscale before sending: filings stay legible, tokens stay sane

# Room for the answer AND whatever the model spends thinking first. Reasoning models emit hidden
# reasoning tokens against the same budget, and a vague question can cost hundreds of them — a
# 500-token cap was being consumed entirely by reasoning, so the model never emitted its answer,
# returned zero citations, and the verifier (correctly) forced an abstention. The user saw
# "I don't know" for a question the document plainly answered.
_MAX_ANSWER_TOKENS = 1600


class PageLike(Protocol):
    """Anything with page identity + text (e.g. ingest.store.StoredPage)."""

    accession: str
    page_no: int
    text: str
    ticker: str
    form: str


class ImagePageLike(Protocol):
    """A page with an image on disk (e.g. ingest.store.StoredPage)."""

    accession: str
    page_no: int
    image_path: Path
    ticker: str
    form: str


@dataclass
class Citation:
    accession: str
    page_no: int


@dataclass
class AnswerResult:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False


def build_prompt(question: str, pages: Sequence[PageLike]) -> str:
    """Assemble the prompt. Pure function -> easy to unit-test and to version later (M4)."""
    blocks = []
    for p in pages:
        header = f"--- PAGE [p:{p.accession}#{p.page_no}] ({p.ticker} {p.form}) ---"
        blocks.append(f"{header}\n{p.text[:_MAX_PAGE_CHARS]}")
    return _PROMPT.format(abstain=_ABSTAIN_TOKEN, pages="\n\n".join(blocks), question=question)


def _encode_image(path: Path, page_no: int = 0, max_width: int = _MAX_IMAGE_WIDTH) -> str:
    """Load a page PNG, downscale to max_width, return a base64 data URL.

    Renders the PNG from the stored filing PDF if it isn't on disk (the deployed image ships
    PDFs only — see ingest.rasterize.ensure_page_image).
    """
    from PIL import Image

    from .ingest.rasterize import ensure_page_image

    if page_no:
        path = ensure_page_image(Path(path), page_no) or path
    img = Image.open(path)
    if img.width > max_width:
        img = img.resize((max_width, int(img.height * max_width / img.width)))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


def build_visual_content(question: str, pages: Sequence[ImagePageLike]) -> list[dict[str, Any]]:
    """Assemble the multimodal message content (OpenAI-compatible format): instructions,
    then per page a citation label + the image, then the question. Pure-ish (reads images
    from disk) and unit-testable with tiny PNGs."""
    content: list[dict[str, Any]] = [
        {"type": "text", "text": _VISUAL_INSTRUCTIONS.format(abstain=_ABSTAIN_TOKEN)}
    ]
    for p in pages:
        content.append({
            "type": "text",
            "text": f"[p:{p.accession}#{p.page_no}] ({p.ticker} {p.form})",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": _encode_image(Path(p.image_path), p.page_no)},
        })
    content.append({"type": "text", "text": f"Question: {question}"})
    return content


def parse_answer(raw: str) -> AnswerResult:
    """Turn the model's reply into a structured result. Pure function, unit-tested."""
    text = raw.strip()
    # Tolerate minor deviation ("ABSTAIN." etc.) — an abstention should never be lost to
    # formatting noise, because a lost abstention becomes a silent wrong answer downstream.
    if text.upper().startswith(_ABSTAIN_TOKEN):
        return AnswerResult(answer="I don't know — the indexed filings don't contain this.",
                            citations=[], abstained=True)
    seen: set[tuple[str, int]] = set()
    citations: list[Citation] = []
    for acc, page in _CITE_RE.findall(text):
        key = (acc, int(page))
        if key not in seen:  # dedupe, keep first-mention order
            seen.add(key)
            citations.append(Citation(accession=acc, page_no=int(page)))
    return AnswerResult(answer=text, citations=citations, abstained=False)


class Answerer:
    def __init__(self, model: str | None = None, client: object | None = None) -> None:
        self.model = model or settings.llm_model
        self._client = client  # injected fake in tests; real Anthropic client otherwise

    def _ensure_client(self) -> None:
        if self._client is None:
            from .llm import make_client  # lazy: keeps import-time light

            self._client = make_client()

    def answer(self, question: str, pages: Sequence[PageLike]) -> AnswerResult:
        """One retrieval-grounded answer from page TEXT (M1 baseline mode)."""
        if not pages:
            return AnswerResult(answer="I don't know — nothing relevant was retrieved.",
                                citations=[], abstained=True)
        self._ensure_client()
        prompt = build_prompt(question, pages)
        with span("answer", model=self.model, n_pages=len(pages)) as s:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=_MAX_ANSWER_TOKENS,
                messages=[{"role": "user", "content": prompt}],
            )
            result = parse_answer(resp.content[0].text)
            s["abstained"] = result.abstained
            s["n_citations"] = len(result.citations)
            s["usage"] = getattr(resp, "usage", None)
        return result

    def answer_cell(
        self, question: str, company: str, pages: Sequence[PageLike]
    ) -> AnswerResult:
        """One CELL of a comparison table: a bare value plus its citation, or an abstention.

        Separate from answer() because the output contract is different — a table cell must be a
        value, not a sentence, so it can sit in a column and be scanned. Each cell is answered
        from that company's own retrieved pages, which is what lets a 15-company table be built
        at all: nothing has to fit in one context window, and a wrong cell is individually
        checkable against its own cited page.
        """
        if not pages:
            return AnswerResult(answer="", citations=[], abstained=True)
        self._ensure_client()
        blocks = []
        for p in pages:
            header = f"--- PAGE [p:{p.accession}#{p.page_no}] ({p.ticker} {p.form}) ---"
            blocks.append(f"{header}\n{p.text[:_MAX_PAGE_CHARS]}")
        prompt = _CELL_PROMPT.format(
            company=company, question=question, abstain=_ABSTAIN_TOKEN,
            pages="\n\n".join(blocks),
        )
        with span("answer_cell", model=self.model, company=company, n_pages=len(pages)) as s:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=120,      # a cell is a value + a tag; anything longer is the model rambling
                messages=[{"role": "user", "content": prompt}],
            )
            result = parse_answer(resp.content[0].text)
            s["abstained"] = result.abstained
            s["n_citations"] = len(result.citations)
        return result

    def screen_cell(
        self, question: str, company: str, pages: Sequence[PageLike]
    ) -> tuple[bool, AnswerResult]:
        """Screen ONE company against a criterion: (matched, evidence).

        Distinct from answer_cell because the useful output is a filtered list, not a figure —
        but the discipline is the same: a YES has to quote the sentence that justifies it and
        cite the page, so a screening hit is auditable rather than asserted. Pages that simply
        don't address the criterion are a NO, not a guess about what the company probably does.
        """
        if not pages:
            return False, AnswerResult(answer="", citations=[], abstained=True)
        self._ensure_client()
        blocks = []
        for p in pages:
            header = f"--- PAGE [p:{p.accession}#{p.page_no}] ({p.ticker} {p.form}) ---"
            blocks.append(f"{header}\n{p.text[:_MAX_PAGE_CHARS]}")
        prompt = _SCREEN_PROMPT.format(
            company=company, question=question, pages="\n\n".join(blocks)
        )
        with span("screen_cell", model=self.model, company=company, n_pages=len(pages)) as s:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = (resp.content[0].text or "").strip()
            matched = raw.upper().lstrip("*_ ").startswith("YES")
            result = parse_answer(raw) if matched else AnswerResult(answer=raw, citations=[])
            s["matched"] = matched
        return matched, result

    def answer_diff(
        self,
        topic: str,
        company: str,
        old_label: str,
        old_pages: Sequence[PageLike],
        new_label: str,
        new_pages: Sequence[PageLike],
    ) -> AnswerResult:
        """Describe what changed on `topic` between two filings of the same company.

        Both sides go into one prompt, clearly separated and individually labelled, because a
        claim about *change* has to be supported from both — which is also why the verifier
        downstream is given the union of both page sets.
        """
        if not old_pages or not new_pages:
            return AnswerResult(answer="", citations=[], abstained=True)
        self._ensure_client()

        def _block(header: str, pages: Sequence[PageLike]) -> str:
            out = [header]
            for p in pages:
                out.append(
                    f"--- PAGE [p:{p.accession}#{p.page_no}] ({p.ticker} {p.form}) ---\n"
                    f"{p.text[:_MAX_PAGE_CHARS]}"
                )
            return "\n\n".join(out)

        pages_text = (
            _block(f"===== EARLIER FILING: {old_label} =====", old_pages)
            + "\n\n"
            + _block(f"===== LATER FILING: {new_label} =====", new_pages)
        )
        prompt = _DIFF_PROMPT.format(
            company=company, topic=topic, old_label=old_label,
            new_label=new_label, pages=pages_text,
        )
        with span("answer_diff", model=self.model, company=company,
                  n_old=len(old_pages), n_new=len(new_pages)) as s:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=600,
                messages=[{"role": "user", "content": prompt}],
            )
            result = parse_answer(resp.content[0].text)
            s["n_citations"] = len(result.citations)
        return result

    def answer_from_images(
        self, question: str, pages: Sequence[ImagePageLike], max_images: int = 3
    ) -> AnswerResult:
        """One retrieval-grounded answer from page IMAGES (M2 mode — the point of Sightline).

        Uses the VLM model from config and the OpenAI-compatible multimodal format (works via
        OpenRouter/Gemini gateways; direct-Anthropic support lands with M4's provider work).
        Caps images because vision tokens are the expensive part.
        """
        if not pages:
            return AnswerResult(answer="I don't know — nothing relevant was retrieved.",
                                citations=[], abstained=True)
        self._ensure_client()
        content = build_visual_content(question, pages[:max_images])
        model = settings.vlm_model or self.model
        with span("answer_visual", model=model, n_images=min(len(pages), max_images)) as s:
            resp = self._client.messages.create(
                model=model,
                max_tokens=_MAX_ANSWER_TOKENS,
                messages=[{"role": "user", "content": content}],
            )
            result = parse_answer(resp.content[0].text)
            s["abstained"] = result.abstained
            s["n_citations"] = len(result.citations)
            s["usage"] = getattr(resp, "usage", None)
        return result
