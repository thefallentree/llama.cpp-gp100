#!/usr/bin/env python3
"""Build binary int32 reduced-vocabulary ID tables for Qwen4 MTP drafting.

Used with `LLAMA_MTP_DRAFT_VOCAB=<ids.bin>` (see `src/models/qwen4exp.cpp`),
which synthesizes `d2t` and `blk.40.nextn.shared_head_head.weight` at load time
by gathering the selected rows from `output.weight` without modifying the GGUF.
The target model verifies every drafted token, so vocabulary reduction is
strictly lossless in output distribution.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np

SCRIPT_MARKERS = (
    "LATIN",
    "CYRILLIC",
    "GREEK",
    "ARABIC",
    "HEBREW",
    "DEVANAGARI",
    "HANGUL",
    "HIRAGANA",
    "KATAKANA",
    "CJK",
    "IDEOGRAPH",
)

# True LaTeX, math, and code operator characters (excludes ordinary prose punctuation ,.;:?!'").
MATH_CODE_OP_CHARS = frozenset("\\^_{}$[]()=<>+-*/%|&~")

UNICODE_MATH_EXTRA = frozenset(
    "∀∃∈∉∋⊂⊃⊆⊇∪∩∧∨¬⇒⇔↔→←↑↓↦↪≤≥≠≈≡≢∝∞∂∇∑∏∫∮√∛∜±∓×÷⋅∘∙⊕⊗⊥∥∠∟⌊⌋⌈⌉⟨⟩"
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ℕℤℚℝℂℙℵℓℏ"
)

# High-value LaTeX macro names, mathematical proof vocabulary, and STEM/CS stems
# whose BPE merge IDs sit above 50K..248K when local corpora lack LaTeX proof text.
# Prefix-anchored (after optional leading whitespace) so short 2-3 char LaTeX macros
# never false-match inside unrelated words (e.g. 'to' in 'into', 'pi' in 'topic').
MATH_LATEX_STEM_RE = re.compile(
    r"^\s*(?:"
    r"(?:theorem|lemma|corollar|proposit|conjectur|hypothes|axiom|postulat"
    r"|inducti|factori|binomial|binom|polynom|monomi|asymptot|logarith|exponent|primorial"
    r"|derivat|integr|determinant|eigen|matric|matrix|vector|tensor|manifold|topolog"
    r"|isomorph|homomorph|automorph|endomorph|biject|surject|injectiv|homeomorph"
    r"|converg|diverg|inequal|suprem|infim|maxima|minima|extrem|monoton|convex|concav"
    r"|modulo|congruen|divisib|coprime|totient|valuat|prime"
    r"|equiv|forall|exists|subset|supset|wedge|implies|mapsto|infty"
    r"|mathcal|mathbb|mathrm|mathbf|mathsf|mathtt|mathfrak|mathscr|textbf|textit|textrm"
    r"|operatorname|displaystyle|textstyle|frac|dfrac|tfrac|sqrt|prod|oint"
    r"|limsup|liminf|sinh|cosh|tanh|arcsin|arccos|arctan"
    r"|alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa"
    r"|lambda|varpi|varrho|sigma|varsigma|upsilon|varphi|omega"
    r"|cdot|cdots|ldots|vdots|ddots|times|circ|bullet|oplus|otimes|perp|parallel"
    r"|leq|geq|neq|approx|simeq|cong|propto|partial|nabla|lfloor|rfloor|lceil|rceil"
    r"|bigg|langle|rangle|lvert|rvert|lVert|rVert|quad|qquad"
    r"|align|equation|multiline|pmatrix|bmatrix|vmatrix"
    r"|eqref| proof|remark|definition"
    r"|bertrand|chebyshev|kummer|ummer|legendre|euler|fermat|cauchy|riemann|gauss|fourier"
    r"|laplace|taylor|stirling|dirichlet|dedekind|noether|galois|jacobi|lagrange"
    r"|hamilton|hermit|hilbert|banach|lebesgue|borel|markov|poisson|bernoulli|ramsey)[a-zA-Z]*"
    r"|(?:cup|cap|vee|neg|iff|to|sum|int|lim|sup|inf|max|min|arg|deg|det|dim|gcd|lcm|hom|ker"
    r"|lg|ln|log|Pr|sec|csc|sin|cos|tan|cot|exp|mu|nu|xi|pi|rho|tau|phi|chi|psi"
    r"|div|pm|mp|sim|big|Big|Bigg|begin|end|cases|array|label|ref|cite)"
    r")$",
    re.IGNORECASE,
)

DIAGNOSTIC_PROBES = (
    " theorem",
    " Lemma",
    " lemma",
    " proof",
    "^n",
    "{k",
    " factorial",
    "equiv",
    "Lambda",
    " ∀",
    "ummer",
    " Bertrand",
    " prime",
    " floor",
    "frac",
)

# Pre-tokenization regex matching Qwen3.5 / Qwen4 (single-digit numbers, contractions,
# optional leading non-alnum before letter runs, punctuation+newlines, whitespace).
PRETOKEN_RE = re.compile(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\w]?[^\W\d_]+"
    r"|\d"
    r"| ?[^\s\w]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+",
    re.UNICODE,
)


def build_byte_codec() -> tuple[dict[int, str], dict[str, int]]:
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    enc = {b: chr(c) for b, c in zip(bs, cs)}
    dec = {chr(c): b for b, c in zip(bs, cs)}
    return enc, dec


BYTE_ENC, BYTE_DEC = build_byte_codec()


class Qwen4BPETokenizer:
    """Exact GPT-2 byte-level BPE with Qwen4 `ignore_merges=True` fast path."""

    def __init__(
        self,
        vocab: dict[str, int],
        merges: list[tuple[str, str]],
        special_tokens: dict[str, int],
        n_vocab: int,
    ) -> None:
        self.vocab = vocab
        self.id_to_token = {i: t for t, i in vocab.items()}
        for s, i in special_tokens.items():
            self.id_to_token[i] = s
        self.ranks = {pair: idx for idx, pair in enumerate(merges)}
        self.special_tokens = special_tokens
        self.n_vocab = n_vocab
        self.cache: dict[str, tuple[int, ...]] = {}

        if special_tokens:
            ordered = sorted(special_tokens.keys(), key=len, reverse=True)
            self.special_re = re.compile("(" + "|".join(re.escape(k) for k in ordered) + ")")
        else:
            self.special_re = None

    @classmethod
    def from_tokenizer_json(cls, path: Path, n_vocab: int = 248320) -> "Qwen4BPETokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        vocab: dict[str, int] = {k: int(v) for k, v in data["model"]["vocab"].items()}
        raw_merges = data["model"].get("merges", [])
        merges: list[tuple[str, str]] = []
        for entry in raw_merges:
            if isinstance(entry, list):
                merges.append((entry[0], entry[1]))
            else:
                a, b = entry.split(" ", 1)
                merges.append((a, b))
        specials: dict[str, int] = {}
        for item in data.get("added_tokens", []):
            tid = int(item["id"])
            if 0 <= tid < n_vocab:
                specials[item["content"]] = tid
        return cls(vocab=vocab, merges=merges, special_tokens=specials, n_vocab=n_vocab)

    @classmethod
    def from_gguf(cls, path: Path) -> "Qwen4BPETokenizer":
        gguf_py = Path(__file__).resolve().parents[1] / "gguf-py"
        if str(gguf_py) not in sys.path:
            sys.path.insert(0, str(gguf_py))
        import gguf  # type: ignore

        reader = gguf.GGUFReader(str(path))
        tokens = reader.fields["tokenizer.ggml.tokens"].contents()
        tok_types = (
            reader.fields["tokenizer.ggml.token_type"].contents()
            if "tokenizer.ggml.token_type" in reader.fields
            else [1] * len(tokens)
        )
        raw_merges = (
            reader.fields["tokenizer.ggml.merges"].contents()
            if "tokenizer.ggml.merges" in reader.fields
            else []
        )
        vocab: dict[str, int] = {}
        specials: dict[str, int] = {}
        for idx, (tok, ttype) in enumerate(zip(tokens, tok_types)):
            # token_type 3 = CONTROL, 4 = USER_DEFINED, 5 = UNUSED
            if int(ttype) in (3, 4):
                specials[tok] = idx
            elif int(ttype) != 5:
                vocab[tok] = idx
        merges = [tuple(m.split(" ", 1)) for m in raw_merges]  # type: ignore[misc]
        return cls(vocab=vocab, merges=merges, special_tokens=specials, n_vocab=len(tokens))

    def _bpe_piece(self, piece: str) -> tuple[int, ...]:
        # Qwen4 sets ignore_merges = true: direct vocab match bypasses merge tree.
        direct = self.vocab.get(piece)
        if direct is not None:
            return (direct,)
        cached = self.cache.get(piece)
        if cached is not None:
            return cached

        word = tuple(piece)
        if len(word) <= 1:
            tid = self.vocab.get(piece)
            res = (tid,) if tid is not None else ()
            self.cache[piece] = res
            return res

        while len(word) > 1:
            best_rank = 1 << 30
            best_pair: tuple[str, str] | None = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            merged: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i + 1 < n and word[i] == first and word[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)

        out = tuple(self.vocab[sym] for sym in word if sym in self.vocab)
        if len(self.cache) < 500_000:
            self.cache[piece] = out
        return out

    def encode_counts(self, text: str, counter: collections.Counter[int]) -> int:
        total = 0
        chunks = self.special_re.split(text) if self.special_re else [text]
        for chunk in chunks:
            if not chunk:
                continue
            sp_id = self.special_tokens.get(chunk)
            if sp_id is not None:
                counter[sp_id] += 1
                total += 1
                continue
            for m in PRETOKEN_RE.finditer(chunk):
                raw = m.group(0).encode("utf-8")
                piece = "".join(BYTE_ENC[b] for b in raw)
                tids = self._bpe_piece(piece)
                for tid in tids:
                    counter[tid] += 1
                total += len(tids)
        return total


def decode_token_scripts(token: str) -> set[str]:
    try:
        payload = bytes(BYTE_DEC[ch] for ch in token)
        decoded = payload.decode("utf-8", errors="ignore")
    except KeyError:
        decoded = token
    scripts: set[str] = set()
    for ch in decoded:
        try:
            name = unicodedata.name(ch)
        except ValueError:
            continue
        for marker in SCRIPT_MARKERS:
            if marker in name:
                scripts.add("HAN" if marker in {"CJK", "IDEOGRAPH"} else marker)
                break
    return scripts


def read_capped(path: Path, max_bytes: int = 450_000) -> str:
    try:
        raw = path.read_bytes()
    except OSError:
        return ""
    if len(raw) > max_bytes:
        # Sample head + middle + tail to preserve variety in large logs/docs.
        third = max_bytes // 3
        mid = len(raw) // 2
        raw = raw[:third] + b"\n" + raw[mid : mid + third] + b"\n" + raw[-third:]
    return raw.decode("utf-8", errors="ignore")


def extract_jsonl_texts(path: Path, max_bytes: int = 1_500_000) -> str:
    out: list[str] = []
    used = 0
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if used >= max_bytes:
                    break
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    out.append(s[:4096])
                    used += min(len(s), 4096)
                    continue
                texts: list[str] = []

                def walk(node: object) -> None:
                    if isinstance(node, str):
                        if node and not node.startswith("data:image/"):
                            texts.append(node[:8192])
                    elif isinstance(node, dict):
                        for k, v in node.items():
                            if k in ("data", "base64", "image_url", "signature"):
                                continue
                            walk(v)
                    elif isinstance(node, list):
                        for item in node[:32]:
                            walk(item)

                walk(obj)
                joined = "\n".join(texts)
                out.append(joined)
                used += len(joined)
    except OSError:
        return ""
    return "\n".join(out)


def default_domain_corpora(workspace: Path) -> dict[str, list[str]]:
    repo = workspace / "llama.cpp-rb4"

    # 1. Code: C++, CUDA, Python, TypeScript/MJS, shell
    code_paths: list[Path] = []
    for pat in (
        "src/*.cpp",
        "src/models/qwen4exp.cpp",
        "src/models/deepseek41.cpp",
        "common/*.cpp",
        "tools/server/*.cpp",
        "ggml/src/ggml-cuda/*.cu",
        "ggml/src/ggml-cuda/*.cuh",
        "gguf-py/gguf/*.py",
    ):
        code_paths.extend(sorted(repo.glob(pat))[:18])
    for pat in (
        "tools/*.py",
        "tools/*.sh",
        "tools/pi-browser/*.mjs",
        "tools/pi-browser/extensions/*.ts",
        "tools/pi-browser/public/*.js",
        "profile-control/*.py",
    ):
        code_paths.extend(sorted(workspace.glob(pat))[:18])
    code_texts = [read_capped(p, 180_000) for p in code_paths if p.is_file()]

    # 2. Docs & architecture markdown
    doc_paths: list[Path] = []
    for pat in ("*.md", "tools/*.md", "runs/pi-browser/skills/**/*.md"):
        doc_paths.extend(sorted(workspace.glob(pat)))
    for pat in ("README.md", "docs/*.md"):
        doc_paths.extend(sorted(repo.glob(pat))[:10])
    doc_texts = [read_capped(p, 500_000) for p in doc_paths if p.is_file()]

    # 3. Chat / reasoning / agent tool-use sessions
    chat_texts: list[str] = []
    for pat in (
        "runs/qwen4/*.jsonl",
        "runs/pi-browser/sessions/*.jsonl",
        "runs/pi-browser/sessions/swarms/**/*.jsonl",
    ):
        for p in sorted(workspace.glob(pat))[:12]:
            if p.is_file():
                chat_texts.append(extract_jsonl_texts(p, 1_200_000))
    for p in (
        workspace / "runs/qwen4-opt/qwen4_perf_cases.txt",
        workspace / "llama.cpp-rb4/models/templates/Qwen4-35B-A3B.jinja",
    ):
        if p.is_file():
            chat_texts.append(read_capped(p, 400_000))

    # 4. Wikitext & general prose calibration
    wiki_texts: list[str] = []
    for p in (
        workspace / "eval/wiki.test.raw",
        workspace / "eval/imatrix-calib.txt",
    ):
        if p.is_file():
            wiki_texts.append(read_capped(p, 1_500_000))

    return {
        "code": [t for t in code_texts if t],
        "docs": [t for t in doc_texts if t],
        "chat": [t for t in chat_texts if t],
        "wikitext": [t for t in wiki_texts if t],
    }


def decode_token_utf8(token: str) -> str | None:
    try:
        payload = bytes(BYTE_DEC[ch] for ch in token)
        return payload.decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


def classify_unobserved_tiers(
    tok: Qwen4BPETokenizer,
    excluded: set[int],
    base_hi: int,
    per_script: int,
) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    """Partition unobserved base tokens into priority fill tiers across all 0..base_hi IDs:
    1. math_code_op_ids: pure-ASCII tokens containing LaTeX/math/code operators (\\ ^ _ { } $ [ ] ( ) = < > + - * / % | & ~)
    2. unicode_math_greek_ids: tokens containing Unicode math symbols (Sm / UNICODE_MATH_EXTRA) or Greek letters
    3. math_stem_ids: pure-ASCII tokens matching LaTeX macro / proof / STEM stems (e.g. ' theorem', ' factorial', ' Bertrand')
    4. script_reserve: compact per-script reserve (default 128/script) for non-Latin scripts
    5. pure_ascii_ids: remaining pure-ASCII English/identifier stems in BPE merge-rank order
    """
    math_code_op_ids: list[int] = []
    unicode_math_greek_ids: list[int] = []
    math_stem_ids: list[int] = []
    script_reserve: list[int] = []
    pure_ascii_ids: list[int] = []
    sc_counts: dict[str, int] = collections.defaultdict(int)

    hi = min(base_hi, tok.n_vocab)
    for tid in range(hi):
        if tid in excluded:
            continue
        tstr = tok.id_to_token.get(tid)
        if not tstr:
            continue
        dec = decode_token_utf8(tstr)
        if dec is not None and dec and all((32 <= ord(c) < 127) or c in "\n\r\t" for c in dec):
            if any(c in MATH_CODE_OP_CHARS for c in dec):
                math_code_op_ids.append(tid)
            elif MATH_LATEX_STEM_RE.search(dec):
                math_stem_ids.append(tid)
            else:
                pure_ascii_ids.append(tid)
            continue

        if dec is not None and dec:
            is_umath = False
            for ch in dec:
                if ch in UNICODE_MATH_EXTRA or unicodedata.category(ch) == "Sm":
                    is_umath = True
                    break
                if "\u0370" <= ch <= "\u03ff" or "\u1f00" <= ch <= "\u1fff":
                    # Greek and Coptic / Greek Extended
                    is_umath = True
                    break
            if is_umath:
                unicode_math_greek_ids.append(tid)
                continue

        if per_script > 0:
            added_any = False
            for sc in decode_token_scripts(tstr):
                if sc != "LATIN" and sc_counts[sc] < per_script:
                    sc_counts[sc] += 1
                    added_any = True
            if added_any:
                script_reserve.append(tid)

    return math_code_op_ids, unicode_math_greek_ids, math_stem_ids, script_reserve, pure_ascii_ids


def select_vocab(
    tok: Qwen4BPETokenizer,
    domain_counts: dict[str, collections.Counter[int]],
    domain_totals: dict[str, int],
    limit: int,
    per_script: int,
    special_pad_hi: int = 248128,
) -> tuple[np.ndarray, dict[str, int]]:
    if not (16 <= limit <= tok.n_vocab):
        raise ValueError(f"invalid limit {limit} for vocab size {tok.n_vocab}")

    mandatory: set[int] = set(range(min(256, tok.n_vocab)))
    mandatory.update(tid for tid in tok.special_tokens.values() if 0 <= tid < tok.n_vocab)
    # Guard any Qwen4-specific added/control tokens in the [max_base..248128) tail.
    base_hi = max(tok.vocab.values()) + 1 if tok.vocab else 248044
    for tid in range(base_hi, min(special_pad_hi, tok.n_vocab)):
        mandatory.add(tid)

    if len(mandatory) > limit:
        raise ValueError(f"mandatory set ({len(mandatory)}) exceeds limit {limit}")

    # Equal-weight normalized frequency across all non-empty domains.
    scores: dict[int, float] = collections.defaultdict(float)
    active_domains = [d for d, tot in domain_totals.items() if tot > 0]
    for d in active_domains:
        inv_tot = 1.0 / float(domain_totals[d])
        for tid, cnt in domain_counts[d].items():
            if 0 <= tid < tok.n_vocab:
                scores[tid] += cnt * inv_tot

    ranked_observed = [
        tid
        for tid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        if tid not in mandatory
    ]

    selected: list[int] = sorted(mandatory)
    seen = set(selected)
    tier_added: dict[str, int] = {"mandatory": len(selected)}

    # Keep room for multiscript backoff even when observed corpus exceeds small limits (e.g. 32K).
    reserve_floor = min(per_script * 8, max(0, limit // 24)) if per_script > 0 else 0
    obs_cap = max(0, limit - len(selected) - reserve_floor)
    n_before = len(selected)
    for tid in ranked_observed[:obs_cap]:
        if tid not in seen:
            selected.append(tid)
            seen.add(tid)
    tier_added["observed"] = len(selected) - n_before

    (
        math_code_op_ids,
        unicode_math_greek_ids,
        math_stem_ids,
        script_reserve,
        pure_ascii_ids,
    ) = classify_unobserved_tiers(tok, seen, base_hi, per_script)

    fill_plan: tuple[tuple[str, Iterable[int]], ...] = (
        ("script_reserve", script_reserve),
        ("math_code_operators", math_code_op_ids),
        ("unicode_math_greek", unicode_math_greek_ids),
        ("math_latex_stems", math_stem_ids),
        ("observed_tail", ranked_observed[obs_cap:]),
        ("pure_ascii_bpe_rank", pure_ascii_ids),
        ("bpe_rank_fallback", range(tok.n_vocab)),
    )
    for tier_name, iterable in fill_plan:
        n_tier0 = len(selected)
        if len(selected) < limit:
            for tid in iterable:
                if tid not in seen:
                    selected.append(tid)
                    seen.add(tid)
                    if len(selected) >= limit:
                        break
        tier_added[tier_name] = len(selected) - n_tier0

    arr = np.array(sorted(selected), dtype="<i4")
    assert arr.shape == (limit,), f"expected {limit} ids, got {arr.shape}"
    assert int(arr[0]) >= 0 and int(arr[-1]) < tok.n_vocab
    assert np.all(np.diff(arr) > 0), "token ids must be strictly increasing"
    return arr, tier_added


def coverage_pct(selected_set: set[int], counts: collections.Counter[int], total: int) -> float:
    if total <= 0:
        return 100.0
    hit = sum(cnt for tid, cnt in counts.items() if tid in selected_set)
    return 100.0 * hit / float(total)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tokenizer-json",
        type=Path,
        default=Path("/home/sunyc/models/candidates/Qwen3.8-27B-tokenizer.json"),
        help="HuggingFace tokenizer.json path",
    )
    ap.add_argument("--gguf", type=Path, default=None, help="Optional GGUF path to read vocab from")
    ap.add_argument("--vocab-size", type=int, default=248320, help="Full model vocab size (default: 248320)")
    ap.add_argument(
        "--workspace",
        type=Path,
        default=Path("/home/sunyc/models"),
        help="Workspace root for balanced local corpora",
    )
    ap.add_argument(
        "--out",
         action="append",
        default=[],
        metavar="LIMIT:PATH",
        help="Output spec LIMIT:PATH (repeatable, e.g. 32768:/path/mtp_vocab_32k.bin)",
    )
    ap.add_argument("--per-script", type=int, default=128, help="Multiscript backoff reserve per non-Latin script")
    args = ap.parse_args()

    t0 = time.time()
    if args.gguf is not None:
        tok = Qwen4BPETokenizer.from_gguf(args.gguf)
    else:
        tok = Qwen4BPETokenizer.from_tokenizer_json(args.tokenizer_json, n_vocab=args.vocab_size)

    corpora = default_domain_corpora(args.workspace)
    domain_counts: dict[str, collections.Counter[int]] = {}
    domain_totals: dict[str, int] = {}
    for domain, texts in corpora.items():
        c: collections.Counter[int] = collections.Counter()
        tot = 0
        for txt in texts:
            tot += tok.encode_counts(txt, c)
        domain_counts[domain] = c
        domain_totals[domain] = tot

    all_observed = set().union(*(c.keys() for c in domain_counts.values()))
    t_tok = time.time() - t0

    specs: list[tuple[int, Path]] = []
    if args.out:
        for item in args.out:
            lim_s, path_s = item.split(":", 1)
            specs.append((int(lim_s), Path(path_s)))
    else:
        out_dir = args.workspace / "runs/qwen4-opt"
        specs = [
            (65536, out_dir / "mtp_vocab_64k_v2.bin"),
            (98304, out_dir / "mtp_vocab_96k_v2.bin"),
        ]

    summary: dict[str, object] = {
        "n_vocab": tok.n_vocab,
        "tokenize_sec": round(t_tok, 2),
        "domain_tokens": domain_totals,
        "domain_unique_ids": {d: len(c) for d, c in domain_counts.items()},
        "total_unique_observed_ids": len(all_observed),
        "outputs": {},
    }

    for limit, out_path in specs:
        arr, tier_added = select_vocab(
            tok=tok,
            domain_counts=domain_counts,
            domain_totals=domain_totals,
            limit=limit,
            per_script=args.per_script,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arr.tofile(out_path)
        sel_set = set(int(x) for x in arr)
        cov = {
            d: round(coverage_pct(sel_set, domain_counts[d], domain_totals[d]), 3)
            for d in corpora
        }
        mean_cov = round(sum(cov.values()) / max(1, len(cov)), 3)
        probe_hits: dict[str, dict[str, object]] = {}
        n_probe_present = 0
        n_probe_hit = 0
        for p in DIAGNOSTIC_PROBES:
            enc = "".join(BYTE_ENC[b] for b in p.encode("utf-8"))
            tid = tok.vocab.get(enc)
            if tid is not None:
                n_probe_present += 1
                hit = tid in sel_set
                n_probe_hit += int(hit)
                probe_hits[p] = {"tid": tid, "hit": hit}
        summary["outputs"][str(out_path)] = {
            "limit": limit,
            "bytes": out_path.stat().st_size,
            "min_id": int(arr[0]),
            "max_id": int(arr[-1]),
            "tier_counts": tier_added,
            "coverage_pct": cov,
            "mean_domain_coverage_pct": mean_cov,
            "math_latex_probes_hit": f"{n_probe_hit}/{n_probe_present}",
            "math_latex_probes": probe_hits,
        }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
