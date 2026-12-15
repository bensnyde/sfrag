"""Salesforce-aware chunking for an SFDX source tree.

- Apex classes are split on top-level member boundaries (methods, properties,
  inner classes) and small members are packed together; every chunk carries
  the class declaration so the embedding knows where it lives.
- Metadata XML (objects, fields, flows, ...) is flattened to "key: value" lines,
  which embed far better than raw XML.
- Markdown is split on headings.
- Everything else falls back to a line-based sliding window.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import PurePosixPath


# Bump when chunking output changes, so the next ingest re-chunks every file.
CHUNKER_VERSION = "3"


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- globs

def glob_to_regex(pattern: str) -> re.Pattern:
    """Translate a gitignore-style glob (supports **) to a regex on POSIX paths."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("^" + "".join(out) + "$")


class PathFilter:
    def __init__(self, include: list[str], exclude: list[str]):
        self._inc = [glob_to_regex(p) for p in include]
        self._exc = [glob_to_regex(p) for p in exclude]

    def __call__(self, rel_path: str) -> bool:
        return any(r.match(rel_path) for r in self._inc) and not any(r.match(rel_path) for r in self._exc)

    def is_excluded_dir(self, rel_dir: str) -> bool:
        """True if every descendant path under rel_dir matches an exclude glob."""
        return any(r.match(f"{rel_dir}/_") and r.match(f"{rel_dir}/a/b") for r in self._exc)


# --------------------------------------------------------------------------- classification

def classify(rel_path: str) -> dict:
    """Derive Salesforce metadata (kind, api name, parent object) from an SFDX path."""
    p = PurePosixPath(rel_path)
    name = p.name
    meta: dict = {"path": rel_path}

    if name.endswith("-meta.xml"):
        stem = name[: -len("-meta.xml")]
        api_name, _, kind = stem.rpartition(".")
        meta.update(kind=kind or "metadata", api_name=api_name or stem)
        parts = p.parts
        if "objects" in parts:
            idx = parts.index("objects")
            if idx + 1 < len(parts) - 1:
                meta["sobject"] = parts[idx + 1]
    elif name.endswith(".cls"):
        meta.update(kind="apex_class", api_name=p.stem)
        if re.search(r"(^Test|_?Tests?$)", p.stem):
            meta["is_test"] = True
    elif name.endswith(".trigger"):
        meta.update(kind="apex_trigger", api_name=p.stem)
    elif name.endswith(".md"):
        meta.update(kind="doc")
    elif "lwc" in p.parts:
        idx = p.parts.index("lwc")
        comp = p.parts[idx + 1] if idx + 1 < len(p.parts) - 1 else p.stem
        meta.update(kind="lwc", component=comp)
    elif "aura" in p.parts:
        idx = p.parts.index("aura")
        comp = p.parts[idx + 1] if idx + 1 < len(p.parts) - 1 else p.stem
        meta.update(kind="aura", component=comp)
    else:
        meta.update(kind=p.suffix.lstrip(".") or "file")
    return meta


# --------------------------------------------------------------------------- generic window

def window_split(text: str, max_chars: int, overlap: int) -> list[str]:
    """Pack whole lines into windows of <= max_chars, overlapping by ~overlap chars."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError(f"overlap ({overlap}) must satisfy 0 <= overlap < max_chars ({max_chars})")
    lines = text.splitlines()
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for line in lines:
        # Hard-wrap pathological lines (minified JS, giant formulas).
        while len(line) > max_chars:
            if cur:
                chunks.append("\n".join(cur))
                cur, size = [], 0
            chunks.append(line[:max_chars])
            line = line[max_chars - overlap:]
        if size + len(line) + 1 > max_chars and cur:
            chunks.append("\n".join(cur))
            # carry trailing lines forward as overlap
            carry: list[str] = []
            csize = 0
            for prev in reversed(cur):
                if csize + len(prev) + 1 > overlap:
                    break
                carry.insert(0, prev)
                csize += len(prev) + 1
            # Drop the overlap if it would push this window past the limit.
            if csize + len(line) + 1 > max_chars:
                carry, csize = [], 0
            cur, size = carry, csize
        cur.append(line)
        size += len(line) + 1
    if cur and any(ln.strip() for ln in cur):
        chunks.append("\n".join(cur))
    return [c for c in chunks if c.strip()]


def pack(segments: list[str], max_chars: int, overlap: int) -> list[str]:
    """Greedily merge small segments; window-split segments that are too big."""
    out: list[str] = []
    cur = ""
    for seg in segments:
        if len(seg) > max_chars:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(window_split(seg, max_chars, overlap))
            continue
        candidate = f"{cur}\n{seg}" if cur else seg
        if len(candidate) > max_chars:
            out.append(cur)
            cur = seg
        else:
            cur = candidate
    if cur.strip():
        out.append(cur)
    return out


# --------------------------------------------------------------------------- apex

def _code_only(line: str, in_block: bool) -> tuple[str, bool]:
    """Strip string literals and comments so braces can be counted. Returns (code, in_block_comment)."""
    out = []
    i = 0
    n = len(line)
    while i < n:
        if in_block:
            end = line.find("*/", i)
            if end == -1:
                return "".join(out), True
            i, in_block = end + 2, False
        elif line.startswith("/*", i):
            in_block, i = True, i + 2
        elif line.startswith("//", i):
            break
        elif line[i] == "'":
            out.append("''")
            i += 1
            while i < n:
                if line[i] == "\\":
                    i += 2
                elif line[i] == "'":
                    i += 1
                    break
                else:
                    i += 1
        else:
            out.append(line[i])
            i += 1
    return "".join(out), in_block


def split_apex(source: str) -> tuple[str, list[str]]:
    """Return (class_header, member_segments) for an Apex class."""
    lines = source.splitlines()
    depth = 0
    in_block = False
    header_lines: list[tuple[str, str]] = []
    segments: list[list[str]] = []
    cur: list[str] = []
    last_code_char = ""
    seen_body = False

    for line in lines:
        code, in_block = _code_only(line, in_block)
        depth_before = depth
        depth += code.count("{") - code.count("}")

        if not seen_body:
            header_lines.append((line, code))
            if depth >= 1:
                seen_body = True
            continue

        stripped = code.strip()
        if depth_before == 1 and cur and last_code_char in {"}", ";"} and line.strip():
            segments.append(cur)
            cur = []
            last_code_char = ""
        if depth_before == 0 and depth == 0 and not stripped:
            continue  # trailing blank lines after the class closes
        cur.append(line)
        if stripped:
            last_code_char = stripped[-1]

    if cur:
        segments.append(cur)

    decl_re = re.compile(r"\b(class|interface|enum)\s+\w+", re.I)
    code_lines = [code.strip() for _, code in header_lines
                  if code.strip() and not code.strip().startswith("@")]
    header = next((ln for ln in code_lines if decl_re.search(ln)), code_lines[-1] if code_lines else "")
    # Drop a lone closing brace segment for the outer class.
    seg_texts = ["\n".join(s) for s in segments if "\n".join(s).strip() not in {"", "}"}]
    return header, seg_texts


# --------------------------------------------------------------------------- xml

def _local(tag: str) -> str:
    return tag.split("}", 1)[-1]


def flatten_xml(source: str) -> str:
    root = ET.fromstring(source)
    lines: list[str] = []

    def walk(el: ET.Element, indent: str) -> None:
        children = list(el)
        tag = _local(el.tag)
        if not children:
            val = (el.text or "").strip()
            if val:
                lines.append(f"{indent}{tag}: {val}")
            return
        lines.append(f"{indent}{tag}:")
        for child in children:
            walk(child, indent + "  ")

    for child in root:
        walk(child, "")
    return "\n".join(lines)


# --------------------------------------------------------------------------- markdown

_FENCE_OPEN = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_MD_HEADING = re.compile(r"^#{1,6} ")


def split_markdown(source: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    for line in source.splitlines():
        if fence_char is not None:
            if re.match(rf"^\s{{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$", line):
                fence_char = None
                fence_len = 0
        else:
            m = _FENCE_OPEN.match(line)
            if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
                fence_char = m.group(1)[0]
                fence_len = len(m.group(1))
            elif _MD_HEADING.match(line) and cur:
                chunk = "\n".join(cur).strip()
                if chunk:
                    parts.append(chunk)
                cur = []
        cur.append(line)

    if cur:
        chunk = "\n".join(cur).strip()
        if chunk:
            parts.append(chunk)
    return parts


# --------------------------------------------------------------------------- entry point

def _describe(meta: dict) -> str:
    kind = meta.get("kind", "file")
    bits = [f"Salesforce {kind.replace('_', ' ')}"]
    if meta.get("sobject"):
        bits.append(f"on {meta['sobject']}")
    if meta.get("api_name"):
        bits.append(meta["api_name"])
    if meta.get("component"):
        bits.append(f"component {meta['component']}")
    return " ".join(bits) + f" ({meta['path']})"


def chunk_file(rel_path: str, source: str, max_chars: int = 1500, overlap: int = 200) -> list[Chunk]:
    meta = classify(rel_path)
    kind = meta["kind"]
    header = _describe(meta)

    if kind == "apex_class":
        if re.search(r"@isTest\b", source, re.I):
            meta["is_test"] = True
        decl, segments = split_apex(source)
        decl_limit = min(300, max(80, max_chars // 4))
        prefix = f"// {header}\n// {decl[:decl_limit]}\n"
        budget = max(100, max_chars - len(prefix))
        eff_overlap = min(max(0, overlap), budget // 2)
        bodies = pack(segments, budget, eff_overlap) if segments else window_split(source, budget, eff_overlap)
        texts = [prefix + b for b in bodies]
    elif rel_path.endswith("-meta.xml"):
        try:
            flat = flatten_xml(source)
        except ET.ParseError:
            flat = source
        prefix = f"{header}\n"
        budget = max(100, max_chars - len(prefix))
        eff_overlap = min(max(0, overlap), budget // 2)
        texts = [prefix + b for b in window_split(flat, budget, eff_overlap)]
    elif kind == "doc":
        prefix = f"{header}\n"
        budget = max(100, max_chars - len(prefix))
        eff_overlap = min(max(0, overlap), budget // 2)
        texts = [prefix + b for b in pack(split_markdown(source), budget, eff_overlap)]
    else:
        prefix = f"// {header}\n"
        budget = max(100, max_chars - len(prefix))
        eff_overlap = min(max(0, overlap), budget // 2)
        texts = [prefix + b for b in window_split(source, budget, eff_overlap)]

    return [Chunk(text=t, metadata={**meta, "chunk": i, "chunks": len(texts)}) for i, t in enumerate(texts)]
