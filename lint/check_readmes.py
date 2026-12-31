#!/usr/bin/env python3
"""Static guard: first-party READMEs keep canonical casing, valid links/assets/anchors, repo paths, and no TODOs."""

from __future__ import annotations

import posixpath
import re
import subprocess
import sys
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from markdown_it.token import Token

_LINT_DIR = Path(__file__).resolve().parent
if str(_LINT_DIR) not in sys.path:
    sys.path.insert(0, str(_LINT_DIR))

from check_recipe_targets import _read_all  # noqa: E402

ROOT = _LINT_DIR.parent
VENDORED_PARTS = {"vendor", "upstream"}
VENDORED_TOP = {"unirl-reward-service"}
_BENCHMARK_DATA_RE = re.compile(r"^benchmarks/[^/]+/[^/]+/data(?:/|$)")

_COMMITTED_ROOTS = (
    ".claude/",
    ".cursor/",
    ".github/",
    "unirl/",
    "unirl-reward-service/",
    "examples/",
    "experimental/",
    "lint/",
    "benchmarks/",
    "assets/",
    "CPPO/",
    "DRPO/",
    "FlowDPPO/",
)
_COMMITTED_ROOT_DIRS = frozenset(r.rstrip("/") for r in _COMMITTED_ROOTS)
_COMMITTED_DATASET_EXTS = (".py", ".yaml", ".yml", ".md", ".sh", ".toml", ".txt", ".jsonl")
_PLACEHOLDER_CHARS = (" ", "*", "<", ">", "{", "}", "$", "=", "|", ",", ":", "...")

_TODO_RE = re.compile(r"\b(TODO|FIXME|XXX)\b")
_YAML_RE = re.compile(r"""(?<![^\s'"`(=])(?:\./)*(examples/[^\s'"`()<>|;&=]+\.ya?ml/?)(?=[\s'"`),;]|$)""")
_EXTERNAL_URL_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:|//)")
_SLUG_CATS = frozenset({"Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Mc", "Nd"})
_GUIDE_HINT = "see .claude/skills/development/readme-guide/SKILL.md"
_MD = MarkdownIt("commonmark")


def _is_vendored(rel_path: str) -> bool:
    parts = rel_path.split("/")
    return (
        parts[0] in VENDORED_TOP or bool(VENDORED_PARTS.intersection(parts)) or bool(_BENCHMARK_DATA_RE.match(rel_path))
    )


def _scan() -> tuple[set[str], set[str], list[Path]]:
    """Inventory git-tracked files, directories (including repo root ``.``), and first-party READMEs."""
    raw = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "--cached", "-z"])
    files: set[str] = set()
    dirs: set[str] = {"."}
    readmes: list[Path] = []
    for entry in raw.decode("utf-8").split("\0"):
        if not entry:
            continue
        full = ROOT / entry
        if not full.exists():
            continue
        parent = posixpath.dirname(entry)
        while parent:
            dirs.add(parent)
            parent = posixpath.dirname(parent)
        if full.is_dir():
            dirs.add(entry)
            continue
        files.add(entry)
        if not _is_vendored(entry) and (posixpath.basename(entry).lower() == "readme.md" or entry == "INSTALL.md"):
            readmes.append(full)
    return files, dirs, sorted(readmes)


def _github_slug(visible_text: str) -> str:
    """Match ``github-slugger`` over rendered heading text (letters, marks, decimal digits, spaces, ``-_``)."""
    text = visible_text.strip().lower()
    text = "".join(ch for ch in text if unicodedata.category(ch) in _SLUG_CATS or ch in (" ", "-", "_"))
    return text.replace(" ", "-")


def _inline_visible_text(tokens: list[Token]) -> str:
    """Extract rendered text descendants from CommonMark inline tokens (excluding image alt text)."""
    out: list[str] = []
    for tok in tokens:
        if tok.type in ("text", "code_inline"):
            out.append(tok.content)
        elif tok.type in ("softbreak", "hardbreak"):
            out.append(" ")
    return "".join(out)


def _extract_anchors(tokens: list[Token]) -> set[str]:
    """Collect GitHub heading anchors from parsed CommonMark tokens."""
    anchors: set[str] = set()
    for i, tok in enumerate(tokens):
        if tok.type != "heading_open":
            continue
        inline = tokens[i + 1]
        base = _github_slug(_inline_visible_text(inline.children or []))
        if not base:
            continue
        candidate = base
        n = 0
        while candidate in anchors:
            n += 1
            candidate = f"{base}-{n}"
        anchors.add(candidate)
    return anchors


class _HTMLRefParser(HTMLParser):
    """Capture ``src`` and ``href`` attributes from HTML fragments (HTML comments are natively ignored)."""

    def __init__(self, base_line: int) -> None:
        super().__init__()
        self._base_line = base_line
        self.refs: list[tuple[int, str, bool]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lineno = self._base_line + self.getpos()[0] - 1
        is_img_tag = tag == "img"
        for k, v in attrs:
            if k == "src":
                self.refs.append((lineno, (v or "").strip(), True))
            elif k == "href" and v:
                self.refs.append((lineno, v.strip(), is_img_tag))


def _has_placeholder(token: str) -> bool:
    return any(ch in token for ch in _PLACEHOLDER_CHARS)


def _split_colon_qualifier(tok: str) -> str:
    """Return the path prefix of ``path/to/file.ext:qualifier`` when the prefix ends with a concrete file extension."""
    if ":" not in tok:
        return tok
    head = tok.partition(":")[0]
    ext = posixpath.splitext(head)[1]
    return head if ext and ext[1:].isalnum() and not _has_placeholder(head) else tok


def _check_local_ref(
    rel: str,
    lineno: int,
    raw: str,
    fdir: str,
    files: set[str],
    dirs: set[str],
    anchors_by_file: dict[str, set[str]],
    errors: list[str],
    *,
    require_file: bool = False,
) -> None:
    """Validate a local Markdown/HTML link, file-only asset rule, trailing-slash dir rule, and ``#anchor``."""
    if not raw:
        if require_file:
            errors.append(f"{rel}:{lineno}: empty image/asset source")
        return
    if _EXTERNAL_URL_RE.match(raw):
        return
    try:
        parsed = urlsplit(raw)
    except ValueError:
        errors.append(f"{rel}:{lineno}: malformed link ({raw})")
        return
    path_part = unquote(parsed.path)
    anchor = unquote(parsed.fragment)
    trailing_slash = path_part.endswith("/")
    if not path_part:
        target = rel
    elif path_part.startswith("/"):
        target = posixpath.normpath(path_part.lstrip("/"))
    else:
        target = posixpath.normpath(posixpath.join(fdir, path_part))
    if target.startswith("../"):
        errors.append(f"{rel}:{lineno}: broken link ({raw}) -> {target!r} escapes repo root")
        return
    if require_file:
        if trailing_slash or target not in files:
            errors.append(f"{rel}:{lineno}: broken image/asset ({raw}) -> {target!r} is not a tracked file")
            return
    elif trailing_slash:
        if target not in dirs:
            errors.append(f"{rel}:{lineno}: broken directory link ({raw}) -> {target!r} is not a tracked directory")
            return
    elif target not in files and target not in dirs:
        errors.append(f"{rel}:{lineno}: broken link ({raw}) -> {target!r} does not exist; update or remove it")
        return
    if anchor and target.lower().endswith(".md") and target in files:
        if target not in anchors_by_file:
            anchors_by_file[target] = _extract_anchors(_MD.parse((ROOT / target).read_text(encoding="utf-8")))
        if anchor not in anchors_by_file[target]:
            errors.append(
                f"{rel}:{lineno}: broken anchor ({raw}) -> '#{anchor}' not found in {target}; "
                "update the anchor to match an existing heading"
            )


def _check_html(
    fragment: str,
    rel: str,
    base_line: int,
    fdir: str,
    files: set[str],
    dirs: set[str],
    anchors_by_file: dict[str, set[str]],
    errors: list[str],
) -> None:
    """Parse an HTML block or inline fragment and validate all local ``src`` and ``href`` targets."""
    parser = _HTMLRefParser(base_line)
    parser.feed(fragment)
    parser.close()
    for lineno, dest, is_img in parser.refs:
        _check_local_ref(rel, lineno, dest, fdir, files, dirs, anchors_by_file, errors, require_file=is_img)


def _is_git_ignored(rel_path: str) -> bool:
    """Return True when ``rel_path`` is excluded by the repo's ``.gitignore`` rules."""
    proc = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", "--", rel_path], check=False)
    if proc.returncode not in (0, 1):
        proc.check_returncode()
    return proc.returncode == 0


def _check_code_inline(
    raw_tok: str,
    rel: str,
    lineno: int,
    files: set[str],
    dirs: set[str],
    errors: list[str],
) -> None:
    """Validate backticked committed repo paths (preserving trailing-slash dir intent) and README casing."""
    stripped = raw_tok.strip()
    cand_raw = _split_colon_qualifier(stripped).partition("#")[0]
    trailing_slash = cand_raw.endswith("/")
    cand = cand_raw.rstrip("/")
    base = posixpath.basename(cand)
    if base.lower() == "readme.md" and base != "README.md":
        errors.append(f"{rel}:{lineno}: non-canonical README reference `{stripped}` — use 'README.md'")
        return
    if _has_placeholder(cand):
        return
    had_dot_slash = cand.startswith("./")
    unprefixed = cand
    while unprefixed.startswith("./"):
        unprefixed = unprefixed[2:]
    is_committed = (
        unprefixed in _COMMITTED_ROOT_DIRS
        or unprefixed.startswith(_COMMITTED_ROOTS)
        or (had_dot_slash and "/" not in unprefixed and bool(posixpath.splitext(unprefixed)[1]))
    )
    is_dataset_file = unprefixed.startswith("datasets/") and unprefixed.endswith(_COMMITTED_DATASET_EXTS)
    if not (is_committed or is_dataset_file):
        return
    norm = posixpath.normpath(unprefixed)
    if norm.startswith("../"):
        errors.append(f"{rel}:{lineno}: stale repo path `{stripped}` — escapes repository root")
        return
    if trailing_slash:
        if norm not in dirs and not (is_dataset_file and _is_git_ignored(norm)):
            errors.append(
                f"{rel}:{lineno}: stale repo directory `{stripped}` — not a tracked directory; "
                "update to the current path or remove the reference"
            )
    elif norm not in files and norm not in dirs:
        if is_dataset_file and _is_git_ignored(norm):
            return
        errors.append(
            f"{rel}:{lineno}: stale repo path `{stripped}` — file/directory does not exist; "
            "update to the current path or remove the reference"
        )


def _walk_inline(
    children: list[Token],
    rel: str,
    base_line: int,
    fdir: str,
    files: set[str],
    dirs: set[str],
    anchors_by_file: dict[str, set[str]],
    seen_hrefs: set[str],
    errors: list[str],
) -> None:
    """Inspect inline CommonMark tokens for links, images, HTML fragments, and code-span repo paths."""
    cur_line = base_line
    html_buf: list[str] = []
    html_start = base_line

    for tok in children:
        if tok.type in ("softbreak", "hardbreak"):
            cur_line += 1
            if html_buf:
                html_buf.append("\n")
            continue
        if tok.type == "link_open":
            href = tok.attrGet("href")
            if href:
                seen_hrefs.add(href)
                _check_local_ref(rel, cur_line, href, fdir, files, dirs, anchors_by_file, errors)
        elif tok.type == "image":
            src = (tok.attrGet("src") or "").strip()
            seen_hrefs.add(src)
            _check_local_ref(rel, cur_line, src, fdir, files, dirs, anchors_by_file, errors, require_file=True)
            for child in tok.children or ():
                if child.type == "code_inline":
                    _check_code_inline(child.content, rel, cur_line, files, dirs, errors)
        elif tok.type == "html_inline":
            if not html_buf:
                html_start = cur_line
            html_buf.append(tok.content)
            cur_line += tok.content.count("\n")
        elif tok.type == "code_inline":
            _check_code_inline(tok.content, rel, cur_line, files, dirs, errors)

    if html_buf:
        _check_html("".join(html_buf), rel, html_start, fdir, files, dirs, anchors_by_file, errors)


def main() -> int:
    files, dirs, readmes = _scan()
    texts = {p.relative_to(ROOT).as_posix(): t for p, t in zip(readmes, _read_all(readmes))}
    parsed: dict[str, tuple[list[Token], dict]] = {}
    for rel, txt in texts.items():
        env: dict = {}
        parsed[rel] = (_MD.parse(txt, env), env)
    anchors_by_file = {rel: _extract_anchors(toks) for rel, (toks, _) in parsed.items()}
    errors: list[str] = []

    for rel, text in texts.items():
        name = posixpath.basename(rel)
        if name != "README.md" and rel != "INSTALL.md":
            errors.append(
                f"{rel}:1: non-canonical filename {name!r} — rename to 'README.md' with `git mv` and update links"
            )

        fdir = posixpath.dirname(rel)
        for lineno, line in enumerate(text.splitlines(), 1):
            if _TODO_RE.search(line):
                errors.append(f"{rel}:{lineno}: TODO/FIXME/XXX marker in README — resolve or remove ({_GUIDE_HINT})")

        tokens, env = parsed[rel]
        defined_refs: dict[str, dict] = env.get("references", {})
        seen_hrefs: set[str] = set()

        for tok in tokens:
            base_line = tok.map[0] + 1 if tok.map else 1
            if tok.type in ("fence", "code_block"):
                offset = base_line + (1 if tok.type == "fence" else 0)
                for idx, code_line in enumerate(tok.content.splitlines()):
                    for m in _YAML_RE.finditer(code_line):
                        raw_yaml = m.group(1)
                        ypath = posixpath.normpath(raw_yaml)
                        if not _has_placeholder(ypath) and (raw_yaml.endswith("/") or ypath not in files):
                            errors.append(f"{rel}:{offset + idx}: missing recipe `{raw_yaml}` in code block")
            elif tok.type == "html_block":
                _check_html(tok.content, rel, base_line, fdir, files, dirs, anchors_by_file, errors)
            elif tok.type == "inline" and tok.children:
                visible = _inline_visible_text(tok.children)
                if _TODO_RE.search(visible) and not _TODO_RE.search(tok.content):
                    errors.append(
                        f"{rel}:{base_line}: TODO/FIXME/XXX marker in README — resolve or remove ({_GUIDE_HINT})"
                    )
                _walk_inline(tok.children, rel, base_line, fdir, files, dirs, anchors_by_file, seen_hrefs, errors)

        for ref_info in defined_refs.values():
            href = ref_info["href"]
            if href and href not in seen_hrefs:
                _check_local_ref(rel, ref_info["map"][0] + 1, href, fdir, files, dirs, anchors_by_file, errors)

    if errors:
        print("check-readmes: FAILED", file=sys.stderr)
        for err in sorted(errors):
            print(f"  {err}", file=sys.stderr)
        return 1

    print(f"check-readmes: {len(texts)} READMEs checked, all links/assets/anchors/paths valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
