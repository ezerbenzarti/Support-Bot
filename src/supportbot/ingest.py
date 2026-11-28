"""Turn the Transformers Markdown docs into clean, section-aware chunks.

Steps: select files -> clean doc-builder syntax -> split by headings -> chunk with overlap.
Output: one JSON object per line in data/processed/chunks.jsonl.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import ROOT, load_config, path

# Doc-builder tags whose *content* is dropped entirely (TensorFlow / JAX variants, media).
DROP_BLOCKS = re.compile(r"<(tf|jax)>.*?</\1>", re.S)
DROP_TAGS = re.compile(
    r"<(?:PipelineTag|Youtube|img|image|video|iframe|source)\b[^>]*/?>", re.I
)
# Wrapper tags we remove but whose content we keep.
WRAPPER_TAGS = re.compile(
    r"</?(?:frameworkcontent|pt|hfoptions|div|small|a|br|figcaption|figure|p|span|"
    r"table|thead|tbody|tr|td|th|ul|li|ol|b|i|em|strong|center|kbd|sup|sub)\b[^>]*>",
    re.I,
)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
AUTODOC = re.compile(r"^\s*\[\[(autodoc|open-in-colab)[^\]]*\]\].*$", re.M)
HEADING_ANCHOR = re.compile(r"\[\[[\w-]+\]\]")
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
HEADING = re.compile(r"^(#{1,4})\s+(.*)$")


@dataclass
class Chunk:
    id: str
    source: str      # path relative to docs/source/en, e.g. "installation.md"
    url: str
    title: str       # page H1
    section: str     # heading path inside the page
    text: str

    def embed_text(self) -> str:
        return f"{self.title} > {self.section}\n{self.text}" if self.section else f"{self.title}\n{self.text}"


def select_files(docs_dir: Path, cfg: dict) -> list[Path]:
    keep = set(cfg["corpus"]["model_doc_whitelist"])
    skip = set(cfg["corpus"]["skip_dirs"])
    files = []
    for p in sorted(docs_dir.rglob("*.md")):
        rel = p.relative_to(docs_dir)
        if rel.parts[0] in skip:
            continue
        if rel.parts[0] == "model_doc" and p.stem not in keep:
            continue
        files.append(p)
    return files


def clean_prose(text: str) -> str:
    """Clean a piece of text that is outside code fences."""
    text = DROP_TAGS.sub("", text)
    text = re.sub(r"<Tip[^>]*>", "\nNote: ", text)
    text = text.replace("</Tip>", "\n")
    text = re.sub(r'<hfoption id="([^"]+)">', r"\nOption \1:\n", text)
    text = text.replace("</hfoption>", "\n")
    text = WRAPPER_TAGS.sub("", text)
    text = AUTODOC.sub("", text)
    text = HEADING_ANCHOR.sub("", text)
    text = MD_LINK.sub(r"\1", text)
    return text


def clean_markdown(raw: str) -> str:
    raw = HTML_COMMENT.sub("", raw)
    # TF/JAX variants wrap whole code blocks, so drop them before splitting on fences.
    raw = DROP_BLOCKS.sub("", raw)
    # Clean prose only; code fences are kept verbatim (they contain things like <mask>).
    parts = re.split(r"(```.*?```)", raw, flags=re.S)
    out = [p if p.startswith("```") else clean_prose(p) for p in parts]
    text = "".join(out)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (page title, [(heading path, body)]) without splitting inside code fences."""
    title, stack, sections, buf = "", [], [], []
    in_code = False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append((" > ".join(h for _, h in stack[1:]), body))
        buf.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        m = None if in_code else HEADING.match(line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2).strip()
            if level == 1 and not title:
                title = heading
            stack = [s for s in stack if s[0] < level] + [(level, heading)]
        else:
            buf.append(line)
    flush()
    return title, sections


def _nwords(s: str) -> int:
    return len(s.split())


def _paragraphs(body: str) -> list[str]:
    """Split on blank lines, but keep each fenced code block in one piece."""
    blocks, buf, in_code = [], [], False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code and not line.strip():
            if buf:
                blocks.append("\n".join(buf))
                buf = []
        else:
            buf.append(line)
    if buf:
        blocks.append("\n".join(buf))
    return blocks


def _split_long(block: str, max_words: int) -> list[str]:
    """Split an oversized block on line boundaries (keeps code formatting)."""
    lines = []
    for line in block.splitlines():  # a single very long line is split on words
        words = line.split()
        if len(words) > max_words:
            lines.extend(" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words))
        else:
            lines.append(line)
    pieces, cur = [], []
    for line in lines:
        if cur and _nwords("\n".join(cur + [line])) > max_words:
            pieces.append("\n".join(cur))
            cur = []
        cur.append(line)
    if cur:
        pieces.append("\n".join(cur))
    # Keep every piece of a split code block a valid fenced block.
    fence = block.lstrip().splitlines()[0] if block.lstrip().startswith("```") else None
    if fence and len(pieces) > 1:
        pieces = [
            (p if i == 0 else fence + "\n" + p) + ("" if i == len(pieces) - 1 else "\n```")
            for i, p in enumerate(pieces)
        ]
    return pieces


def chunk_words(body: str, max_words: int, overlap: int) -> list[str]:
    """Pack paragraphs into chunks of <= max_words. Consecutive chunks share the last
    paragraph of the previous chunk when it is short (<= overlap words), for context."""
    paras = []
    for p in _paragraphs(body):
        paras.extend(_split_long(p, max_words) if _nwords(p) > max_words else [p])
    chunks, cur = [], []
    for para in paras:
        if cur and _nwords("\n\n".join(cur + [para])) > max_words:
            chunks.append("\n\n".join(cur))
            cur = [cur[-1]] if _nwords(cur[-1]) <= overlap else []
        cur.append(para)
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def build_chunks() -> list[Chunk]:
    cfg = load_config()
    docs_dir = ROOT / cfg["corpus"]["repo_dir"]
    if not docs_dir.exists():
        raise SystemExit(f"Docs not found at {docs_dir}. Run scripts/download_docs.py first.")
    ch = cfg["chunking"]
    out: list[Chunk] = []
    for f in select_files(docs_dir, cfg):
        rel = f.relative_to(docs_dir).as_posix()
        title, sections = split_sections(clean_markdown(f.read_text(encoding="utf-8")))
        title = title or f.stem.replace("_", " ").title()
        url = cfg["corpus"]["doc_url"] + rel.removesuffix(".md")
        n = 0
        for section, body in sections:
            for text in chunk_words(body, ch["max_words"], ch["overlap_words"]):
                if len(text.split()) < ch["min_words"]:
                    continue
                out.append(Chunk(f"{rel}#{n}", rel, url, title, section, text))
                n += 1
    return out


def main() -> None:
    chunks = build_chunks()
    dest = path("chunks")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    n_files = len({c.source for c in chunks})
    words = sum(len(c.text.split()) for c in chunks)
    print(f"{len(chunks)} chunks from {n_files} files ({words:,} words) -> {dest}")


if __name__ == "__main__":
    main()
