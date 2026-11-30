"""Directory inputs of the RSI loop: policies, repositories and social-engineering profiles.

Every input is a directory (a single file also works):

* **policies**: any files that contain text — PDF, Word (.docx), Markdown,
  plain text, HTML, JSON, YAML… Each document is parsed on its own, and when
  there are several, their clause ids are prefixed with the document's name
  (``access-policy§2``) so clauses from different documents never collide.
* **repositories**: the folder that holds the collection of repositories;
  each sub-folder is one repository (``repo.scan_repositories``).
* **social-engineering profiles**: JSON profiles, or text and PDF documents
  written as ``Key: value`` lines (``Role:``, ``Channels:``, ``Can:``,
  ``Verification:``…). Free sentences are read as procedures. Every file is
  merged into one role-level profile, which ``social.analyze`` sanitizes.

Files are only read. Hidden, VCS and dependency folders are skipped, and
sizes are capped.
"""

from __future__ import annotations

import html
import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any

from .ingest import load_formal_text
from .repo import SKIP_DIRS

TEXT_EXT = frozenset(
    ".txt .md .markdown .rst .tex .pdf .docx .html .htm .json .yaml .yml .csv .xml .ini .cfg "
    ".conf .log .org .adoc .rtf".split()
)
MAX_FILES = 400
MAX_FILE_BYTES = 8_000_000
MAX_CHARS = 2_000_000
DOC_SEP = "=== DOCUMENT: {} ==="


@dataclass
class Document:
    name: str  # path relative to the input directory
    text: str


@dataclass
class Bundle:
    root: str
    documents: list[Document] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def meta(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "files": [d.name for d in self.documents],
            "skipped": self.skipped[:50],
            "chars": sum(len(d.text) for d in self.documents),
        }


def _docx_text(path: str) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", errors="replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def _html_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h\d|tr)>", "\n", raw)
    return html.unescape(re.sub(r"<[^>]+>", "", raw))


def read_file(path: str) -> str | None:
    """Text of one file, or None if it holds no readable text."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if os.path.getsize(path) > MAX_FILE_BYTES:
            return None
        if ext == ".pdf":
            return load_formal_text(path)
        if ext == ".docx":
            return _docx_text(path)
        with open(path, "rb") as fh:
            raw = fh.read()
    except (OSError, RuntimeError, KeyError, zipfile.BadZipFile):
        return None
    if b"\0" in raw[:4096]:
        return None
    text = raw.decode("utf-8", errors="replace")
    return _html_text(text) if ext in (".html", ".htm") else text


def read_directory(path: str, *, any_text: bool = True) -> Bundle:
    """Every readable document under ``path`` (or ``path`` itself if it is a file)."""
    root = os.path.realpath(str(path))
    if not os.path.exists(root):
        raise FileNotFoundError(path)
    bundle = Bundle(root=root)
    if os.path.isfile(root):
        files = [root]
        base = os.path.dirname(root)
    else:
        files = []
        base = root
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in SKIP_DIRS
                and not d.startswith(".")
                and not os.path.islink(os.path.join(dirpath, d))
            )
            files += [os.path.join(dirpath, f) for f in sorted(filenames) if not f.startswith(".")]
    total = 0
    for fp in files:
        rel = os.path.relpath(fp, base).replace(os.sep, "/")
        ext = os.path.splitext(fp)[1].lower()
        if os.path.islink(fp) or (ext not in TEXT_EXT and not any_text):
            bundle.skipped.append(rel)
            continue
        if len(bundle.documents) >= MAX_FILES or total >= MAX_CHARS:
            bundle.skipped.append(rel)
            continue
        text = read_file(fp)
        if not text or not text.strip():
            bundle.skipped.append(rel)
            continue
        text = text[: MAX_CHARS - total]
        total += len(text)
        bundle.documents.append(Document(rel, text))
    return bundle


_TAG_DROP = {
    "and",
    "of",
    "the",
    "for",
    "a",
    "an",
    "to",
    "policy",
    "standard",
    "runbook",
    "procedure",
}


def doc_tag(name: str) -> str:
    """A short readable tag for clause ids: 'access_and_logging_policy.pdf' -> 'access-logging'."""
    stem = os.path.splitext(os.path.basename(name))[0].lower()
    words = [w for w in re.split(r"[^a-z0-9]+", stem) if w]
    kept = [w for w in words if w not in _TAG_DROP] or words
    return "-".join(kept[:2])[:24] or "doc"


def load_policies(path: str) -> tuple[str, dict[str, Any]]:
    """The policy text for the loop, and what was read.

    One document is passed through unchanged. Several are joined with
    document separators, so ``security.parse_policy`` parses each on its own
    and prefixes its clause ids with the document's tag.
    """
    bundle = read_directory(path)
    docs = bundle.documents
    if not docs:
        raise ValueError(f"no readable policy documents in {path!r}")
    meta = bundle.meta()
    if len(docs) == 1:
        return docs[0].text, meta
    tags: dict[str, int] = {}
    parts = []
    for d in docs:
        tag = doc_tag(d.name)
        tags[tag] = tags.get(tag, 0) + 1
        if tags[tag] > 1:
            tag = f"{tag}-{tags[tag]}"
        parts.append(DOC_SEP.format(tag) + "\n" + d.text.strip())
    meta["tags"] = list(tags)
    return "\n\n".join(parts), meta


# ------------------------------------------------------------ social profiles

_KEY = re.compile(r"^\s*[-*•]?\s*([A-Za-z][A-Za-z /_-]{1,40}?)\s*:\s*(.*)$")
_LIST = ("channels", "can", "verification")
_ALIASES = {
    "role": "role",
    "channels": "channels",
    "channel": "channels",
    "contact channels": "channels",
    "can": "can",
    "can do": "can",
    "permissions": "can",
    "actions": "can",
    "verification": "verification",
    "verifies": "verification",
    "verifies with": "verification",
    "identity check": "verification",
    "approvals": "approvals",
    "approvers": "approvals",
    "callback": "callback",
    "public exposure": "public_exposure",
    "public": "public_exposure",
    "publicly listed": "public_exposure",
    "training": "training",
    "headcount": "headcount",
    "authorization": "auth_by",
    "authorized by": "auth_by",
    "authorised by": "auth_by",
    "scope": "auth_scope",
    "date": "auth_date",
    "reporting channel": "reporting_channel",
    "phishing simulation": "phishing_simulation",
    "procedure": "procedure",
    "procedures": "procedure",
    "institution": "institution",
}
_FALSE = {"", "no", "none", "false", "never", "n/a", "absent", "0"}


def _items(value: str) -> list[str]:
    parts = re.split(r"\s*(?:,|;|/|\band\b)\s*", value)
    return [p.strip() for p in parts if p.strip() and p.strip().lower() not in _FALSE]


def _flag(value: str) -> bool | str:
    v = value.strip()
    return False if v.lower() in _FALSE else v


def parse_profile_text(text: str) -> dict[str, Any]:
    """A role-level profile from ``Key: value`` lines; free sentences become procedures."""
    prof: dict[str, Any] = {"roles": [], "procedures": []}
    auth: dict[str, str] = {}
    role: dict[str, Any] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or set(line) <= set("=-_*"):
            continue
        m = _KEY.match(line)
        if m and role is None and line.upper() == line:
            continue  # a title such as "PROFILE: SUPPORT ROLES" (inside a role it is a field)
        key = _ALIASES.get(m.group(1).strip().lower()) if m else None
        if m and key is None:
            if role is not None:  # unknown field of a role: kept so sanitize drops and reports it
                role[m.group(1).strip().lower().replace(" ", "_")] = m.group(2).strip()
            else:
                prof[m.group(1).strip().lower().replace(" ", "_")] = m.group(2).strip()
            continue
        if not m:
            if len(line.split()) >= 4:
                prof["procedures"].append(line)
            continue
        value = m.group(2).strip()
        if key == "role":
            role = {"role": value}
            prof["roles"].append(role)
        elif key in _LIST:
            if role is not None:
                role[key] = _items(value)
        elif key in ("approvals", "headcount"):
            if role is not None:
                digits = re.search(r"\d+", value)
                role[key] = int(digits.group()) if digits else 0
        elif key in ("callback", "public_exposure", "training"):
            if role is not None:
                role[key] = _flag(value) if key != "training" else value
        elif key == "auth_by":
            auth["by"] = value
        elif key == "auth_scope":
            auth["scope"] = value
        elif key == "auth_date":
            auth["date"] = value
        elif key == "reporting_channel":
            prof["reporting_channel"] = _flag(value)
        elif key == "phishing_simulation":
            prof["phishing_simulation"] = bool(_flag(value))
        elif key == "procedure":
            if value:
                prof["procedures"].append(value)
        elif key == "institution":
            prof["institution"] = value
    if auth:
        prof["authorization"] = auth
    return prof


def merge_profiles(profiles: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"roles": [], "procedures": []}
    for p in profiles:
        for k, v in p.items():
            if k == "roles" and isinstance(v, list):
                out["roles"] += v
            elif k == "procedures":
                out["procedures"] += [v] if isinstance(v, str) else list(v or [])
            elif k == "authorization":
                out.setdefault("authorization", v)
            elif k in ("reporting_channel", "phishing_simulation"):
                out[k] = out.get(k) or v
            elif k not in out:
                out[k] = v
    return out


def load_profiles(path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """One merged role-level profile from every JSON, text or PDF file under ``path``."""
    bundle = read_directory(path)
    if not bundle.documents:
        raise ValueError(f"no readable social-engineering profiles in {path!r}")
    found = []
    for d in bundle.documents:
        if d.name.lower().endswith(".json"):
            try:
                data = json.loads(d.text)
            except json.JSONDecodeError as e:
                raise ValueError(f"{d.name}: not valid JSON ({e.msg})") from e
            if not isinstance(data, dict):
                raise ValueError(f"{d.name}: a profile must be a JSON object")
            found.append(data)
        else:
            found.append(parse_profile_text(d.text))
    return merge_profiles(found), bundle.meta()


DEMO_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "examples", "demo"
)


def demo_paths() -> dict[str, str]:
    """The bundled demo sample (examples/demo): one directory per input."""
    return {
        "root": DEMO_DIR,
        "policies_dir": os.path.join(DEMO_DIR, "policies"),
        "repos_dir": os.path.join(DEMO_DIR, "repos"),
        "social_dir": os.path.join(DEMO_DIR, "social"),
    }


__all__ = [
    "DEMO_DIR",
    "demo_paths",
    "Bundle",
    "Document",
    "doc_tag",
    "load_policies",
    "load_profiles",
    "merge_profiles",
    "parse_profile_text",
    "read_directory",
    "read_file",
]
