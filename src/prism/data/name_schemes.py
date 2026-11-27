"""Region naming schemes for e22 name-robustness training and evaluation.

One module for the corpus builder (``scripts/e22_geo_v2_schemes.py``) and the
eval variant builder (``scripts/e22_name_variants.py``), so a scheme means the
same thing in training and in evaluation.

Training schemes:
  descriptive  names unchanged (the identity map).
  shuffled     a derangement of the graph's own descriptive names.
  region_n     ``region_17`` (k is a seeded permutation of 1..N).
  number       ``17`` (bare integer, a seeded permutation of 1..N).
  random       lowercase alphanumeric, 3-5 chars, first char a letter, never a
               reserved word (task / template / object / region vocabulary).
Held-out schemes (evaluation only, never produced for training):
  code         ``C14`` (one uppercase letter + an integer).
  prefix_alt   ``wp_017`` (zero-padded to 3 digits, 4 when N > 999).

Every map is a bijection onto names unique within the graph. Maps are a pure
function of ``(names, rng)``; :func:`scheme_rng` gives the corpus rng from
``(seed, graph id, scheme)``. ``region_n`` and ``shuffled`` keep the exact rng
use of the 2026-11-24 diagnostic variants (``neutral`` / ``shuffled``), so those
eval files rebuild byte-identically.

Text mentions: descriptive / shuffled names keep the template styles
(``region_forms``). Every other scheme renders a mention as the name with ``_``
replaced by a space (``region_17`` -> "region 17", ``wp_017`` -> "wp 017",
``C14`` -> "C14"); the id style (``{S|id}``) keeps the raw name.
"""
import hashlib
import re
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

TRAIN_SCHEMES = ("descriptive", "shuffled", "region_n", "number", "random")
HELDOUT_SCHEMES = ("code", "prefix_alt")
SCHEMES = TRAIN_SCHEMES + HELDOUT_SCHEMES
# Per-graph shares of the geo_v2_schemes training corpus.
TRAIN_MIX = {"descriptive": 0.5, "shuffled": 0.125, "region_n": 0.125,
             "number": 0.125, "random": 0.125}
# A held-out name must never occur in training data (checked by the validator).
HELDOUT_PATTERNS = {
    "code": re.compile(r"^[A-Z]\d+$"),
    "prefix_alt": re.compile(r"^wp_\d{3,4}$"),
}
_SCHEME_IDX = {s: i for i, s in enumerate(SCHEMES)}
_ALNUM = "abcdefghijklmnopqrstuvwxyz0123456789"
_WORD = re.compile(r"[a-z0-9]+")
# Prompt-scaffold words a random name must not collide with (the template /
# criteria / object vocabulary is added by :func:`reserved_words`).
_STATIC_RESERVED = set("""
the a an and or of to in on at by via from for with without into onto then
region regions node nodes object objects robot location task scene graph answer
route path edge edges start goal area room zone hall plan list give find go get
avoid avoiding through never not use using entering pass passing way
""".split())


def heldout_scheme_of(name: str) -> Optional[str]:
    """The held-out scheme whose pattern ``name`` matches, else None."""
    for s, pat in HELDOUT_PATTERNS.items():
        if pat.match(name):
            return s
    return None


def graph_id(region_names: Iterable[str]) -> int:
    """A stable 63-bit id of a graph from its region-name set."""
    h = hashlib.md5("\n".join(sorted(region_names)).encode()).hexdigest()
    return int(h[:15], 16)


def scheme_rng(seed: int, gid: int, scheme: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), _SCHEME_IDX[scheme], int(gid)])


def derangement(names: Sequence[str], rng) -> Dict[str, str]:
    """A seeded permutation of ``names`` with no fixed point (rejection loop)."""
    names = list(names)
    if len(names) < 2:
        raise ValueError("a derangement needs at least 2 names")
    while True:
        p = rng.permutation(len(names))
        if all(int(p[i]) != i for i in range(len(names))):
            return {names[i]: names[int(p[i])] for i in range(len(names))}


def reserved_words(*texts: str, graph: Optional[dict] = None, vocab: Optional[dict] = None) -> set:
    """Lowercase word tokens a ``random`` name must avoid: the static scaffold
    words, ``texts``, every token of ``vocab`` (templates, criteria), and the
    graph's region / object name tokens and descriptions."""
    out = set(_STATIC_RESERVED)
    for t in texts:
        out.update(_WORD.findall((t or "").lower()))
    if vocab:
        for key in ("templates", "criteria"):
            for counts in (vocab.get(key) or {}).values():
                for t in counts:
                    out.update(_WORD.findall(t.lower()))
    if graph:
        for r in (*graph.get("regions", []), *graph.get("objects", [])):
            out.update(_WORD.findall(r["name"].lower()))
            out.add(r["name"].lower())
            out.update(_WORD.findall((r.get("description") or "").lower()))
    return out


def _random_names(n: int, rng, reserved: set) -> List[str]:
    out, used = [], set()
    while len(out) < n:
        length = int(rng.integers(3, 6))
        first = _ALNUM[int(rng.integers(26))]
        rest = "".join(_ALNUM[int(i)] for i in rng.integers(len(_ALNUM), size=length - 1))
        s = first + rest
        if s in used or s in reserved:
            continue
        used.add(s)
        out.append(s)
    return out


def _codes(n: int, rng) -> List[str]:
    k_max = max(20, -(-2 * n // 26))  # >= 2x headroom over N
    pool = rng.choice(26 * k_max, size=n, replace=False)
    return [f"{chr(65 + int(i) % 26)}{int(i) // 26 + 1}" for i in pool]


def scheme_map(scheme: str, names: Sequence[str], rng, reserved: Iterable[str] = ()) -> Dict[str, str]:
    """{old name: new name} for every name in ``names`` (order matters for the rng).

    ``reserved`` is used by ``random`` only (see :func:`reserved_words`).
    """
    names = list(names)
    n = len(names)
    if scheme == "descriptive":
        return {x: x for x in names}
    if scheme == "shuffled":
        return derangement(names, rng)
    if scheme in ("region_n", "number", "prefix_alt"):
        order = rng.permutation(n)
        width = 3 if n <= 999 else 4
        fmt = {"region_n": lambda k: f"region_{k}", "number": str,
               "prefix_alt": lambda k: f"wp_{k:0{width}d}"}[scheme]
        return {names[int(i)]: fmt(k) for k, i in enumerate(order, start=1)}
    if scheme == "random":
        res = {w.lower() for w in reserved} | _STATIC_RESERVED
        return dict(zip(names, _random_names(n, rng, res)))
    if scheme == "code":
        return dict(zip(names, _codes(n, rng)))
    raise ValueError(f"unknown naming scheme {scheme!r}")


def mention(scheme: str, new_name: str) -> str:
    """Text form of a region mention under a non-descriptive scheme."""
    if scheme in ("descriptive", "shuffled"):
        raise ValueError(f"{scheme} mentions use template_populate.region_forms")
    return new_name.replace("_", " ")


def rename_graph(graph: dict, m: Dict[str, str]) -> dict:
    """Copy of a scene graph with region names mapped by ``m`` (objects unchanged).
    Key order and every other field are kept, so ``json.dumps`` of the identity
    rename reproduces the source bytes."""
    import copy
    g = copy.deepcopy(graph)
    for r in g["regions"]:
        r["name"] = m.get(r["name"], r["name"])
    g["region_connections"] = [[m.get(a, a), m.get(b, b)] for a, b in g["region_connections"]]
    g["object_connections"] = [[m.get(a, a), m.get(b, b)] for a, b in g["object_connections"]]
    if "robot_location" in g:
        g["robot_location"] = m.get(g["robot_location"], g["robot_location"])
    return g


def check_map(m: Dict[str, str], scheme: str, object_names: Iterable[str] = ()) -> None:
    """Raise unless ``m`` is a bijection onto unique names, disjoint from the
    object names, and (for training schemes) free of held-out patterns."""
    vals = list(m.values())
    if len(set(vals)) != len(vals):
        raise ValueError(f"{scheme}: names not unique")
    if scheme != "descriptive" and set(vals) & set(object_names):
        raise ValueError(f"{scheme}: region name collides with an object name")
    if scheme in TRAIN_SCHEMES:
        bad = [v for v in vals if heldout_scheme_of(v)]
        if bad:
            raise ValueError(f"{scheme}: held-out pattern in training names {bad[:3]}")


# --------------------------------------------------------------------------- text mentions

def _stem_counts(names: Iterable[str]):
    from prism.data import template_populate as tp
    import collections
    return collections.Counter(tp.split_name(n)[0] for n in names)


def region_mention_forms(name: str, scheme: str, unique_stem: bool) -> Dict[str, str]:
    """{style: surface form} of one region mention. Descriptive / shuffled names
    get every ``region_forms`` style for every candidate zone prefix (a token
    prefix of the stem; the true zone prefix is not stored in the corpus rows),
    keyed ``style`` or ``style@prefix``. Other schemes: ``id`` = raw name, every
    other style = :func:`mention`."""
    from prism.data import template_populate as tp
    if scheme not in ("descriptive", "shuffled"):
        return {"id": name, "num": mention(scheme, name)}
    out = dict(tp.region_forms(name, unique_stem, ()))
    toks = tp.split_name(name)[0].split("_")
    for i in range(1, len(toks)):
        pre = "_".join(toks[:i])
        for style, form in tp.region_forms(name, unique_stem, [pre]).items():
            if style.startswith(("zposs", "ord_in", "ord_of")):
                out[f"{style}@{pre}"] = form
    return out


class MentionIndex:
    """Every region / object surface form of one scene graph, for finding the
    mentions in a task text (case-insensitive, word-bounded, leftmost-longest;
    objects compete with regions so "the kiosk 1" is never read as a region)."""

    def __init__(self, graph: dict, scheme: str = "descriptive"):
        from prism.data import template_populate as tp
        regions = [r["name"] for r in graph["regions"]]
        sc = _stem_counts(regions)
        oc = _stem_counts(o["name"] for o in graph["objects"])
        self.forms: Dict[str, set] = {}
        for r in regions:
            uniq = sc[tp.split_name(r)[0]] == 1
            for style, f in region_mention_forms(r, scheme, uniq).items():
                self.forms.setdefault(f.lower(), set()).add(("region", r, style.split("@")[0]))
        for o in graph["objects"]:
            uniq = oc[tp.split_name(o["name"])[0]] == 1
            for style, f in tp.object_forms(o["name"], o.get("description", ""), uniq).items():
                self.forms.setdefault(f.lower(), set()).add(("object", o["name"], style))
        alts = sorted(self.forms, key=len, reverse=True)
        self.regex = re.compile(r"(?<![\w])(?:" + "|".join(map(re.escape, alts)) + r")(?![\w])",
                                re.IGNORECASE)

    def find(self, text: str) -> List[tuple]:
        """[(start, end, kind, name, style)]; kind "ambiguous" when a form names
        more than one node (name is then the sorted candidate tuple)."""
        out = []
        for mt in self.regex.finditer(text):
            cands = self.forms[mt.group(0).lower()]
            nodes = {(k, n) for k, n, _ in cands}
            if len(nodes) > 1:
                out.append((mt.start(), mt.end(), "ambiguous", tuple(sorted(nodes)), None))
                continue
            # one node, maybe several styles with the same text: the most specific
            k, n, _ = next(iter(cands))
            styles = [s for _, _, s in cands]
            style = min(styles, key=_STYLE_ORDER.get)
            out.append((mt.start(), mt.end(), k, n, style))
        return out


_STYLE_ORDER = {s: i for i, s in enumerate(
    ("id", "ord_the", "num_the", "num", "bare_the", "zposs_num", "zposs_ord",
     "ord_in_zone", "ord_of_zone", "desc_the"))}


def render_mention(scheme: str, new_name: str, style: str, graph_new: dict) -> str:
    """Mention text of ``new_name`` in the slot style ``style``."""
    from prism.data import template_populate as tp
    if scheme not in ("descriptive", "shuffled"):
        return new_name if style == "id" else mention(scheme, new_name)
    sc = _stem_counts(r["name"] for r in graph_new["regions"])
    forms = tp.region_forms(new_name, sc[tp.split_name(new_name)[0]] == 1, ())
    return tp._styled(forms, style)


def rename_text(text: str, index: MentionIndex, m: Dict[str, str], scheme: str,
                graph_new: dict) -> tuple:
    """(new text, region mentions in order). Raises ValueError on an ambiguous
    mention. Objects are left unchanged. A capitalised mention stays capitalised
    for descriptive-style output (shuffled, region_n); other schemes keep the
    name verbatim (case is part of the name)."""
    out, pos, regs = [], 0, []
    for s, e, kind, name, style in index.find(text):
        if kind == "ambiguous":
            raise ValueError(f"ambiguous mention {text[s:e]!r} -> {name}")
        if kind != "region":
            continue
        rep = render_mention(scheme, m[name], style, graph_new)
        if (text[s:s + 1].isupper() and rep[:1].islower()
                and scheme in ("descriptive", "shuffled", "region_n")):
            rep = rep[:1].upper() + rep[1:]
        out.append(text[pos:s])
        out.append(rep)
        pos = e
        regs.append(name)
    out.append(text[pos:])
    return "".join(out), regs
