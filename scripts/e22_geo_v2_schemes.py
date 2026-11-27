"""e22 corpus geo_v2_schemes: geo_v2_mix with a per-graph region naming scheme.

Same rows, same order, same graphs / tasks / thirds as geo_v2_mix. Each graph
gets one scheme (prism.data.name_schemes), stratified by graph size:
  descriptive 50%, shuffled / region_n / number / random 12.5% each.
A descriptive row is copied unchanged (byte-identical). A renamed row has the
scene graph, the task text (user prompt and primary_goal) and the oracle route
renamed with one map per graph.

Post-hoc renaming, not populate-time: 1473 rows carry Gemma-written task text
with no template record, so only a text-level rename covers every row. Region
mentions are found with every template_populate surface form of every region
(and object, so object phrases are never read as regions); a row is renamed
only if the round trip holds — the mentions found in the NEW text, mapped back,
equal the mentions in the old text — and (for non-shuffled schemes) no old
region form remains. A row that fails stays descriptive and is listed in the
manifest under "fallback".

  build:    python scripts/e22_geo_v2_schemes.py build --src DIR --out DIR
  validate: python scripts/e22_geo_v2_schemes.py validate --src DIR --out DIR
  subset:   python scripts/e22_geo_v2_schemes.py subset --src DIR --out DIR --fraction F
            (whole graphs, stratified by scheme and graph size; val copied unchanged)
"""
import argparse
import collections
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from prism.data import name_schemes as ns  # noqa: E402
from prism.data import template_populate as tp  # noqa: E402

VOCAB = REPO / "scripts/e22_template_vocab.json"
SEED = 20261126
SG = "Scene graph:"
USER = re.compile(r"^task: (?P<task>.*?)" + SG, re.DOTALL)
ANS = re.compile(r"^\[answer\((?P<route>.*)\)\]$", re.DOTALL)
TOK = re.compile(r"[A-Za-z0-9_]+")
SPLITS = ("train", "val")


def fname(split):
    return f"formatted_all_new__{split}.json"


# ------------------------------------------------------------------ row parsing

def parse_row(row):
    """(task text, scene graph, assistant dict, route list); asserts the dumps
    round-trip so a rename can rebuild the row exactly."""
    sysm, user, asst = row["conversations"]
    k = user["content"].rfind(SG)
    sg = json.loads(user["content"][k + len(SG):])
    assert json.dumps(sg) == user["content"][k + len(SG):], "scene graph dump mismatch"
    mt = USER.match(user["content"][:k + len(SG)])
    assert mt, user["content"][:200]
    a = json.loads(asst["content"])
    assert json.dumps(a) == asst["content"], "assistant dump mismatch"
    r = ANS.match(a["plan"])
    assert r, a["plan"][:200]
    route = [x.strip() for x in r["route"].split("->")]
    return mt["task"], sg, a, route


def build_row(row, task, sg, a, route):
    sysm, user, asst = row["conversations"]
    a = dict(a, plan="[answer(" + " -> ".join(route) + ")]")
    return {"conversations": [
        dict(sysm),
        dict(user, content=f"task: {task}{SG}{json.dumps(sg)}"),
        dict(asst, content=json.dumps(a)),
    ]}


def region_names(sg):
    return [r["name"] for r in sg["regions"]]


# ------------------------------------------------------------------ scheme assignment

def assign_schemes(graphs, seed):
    """{gid: scheme}: per graph-size bucket, a seeded shuffle of graph ids and
    largest-remainder quotas of TRAIN_MIX (so each size keeps the 50/12.5x4 mix)."""
    by_n = collections.defaultdict(list)
    for gid, info in graphs.items():
        by_n[info["n_regions"]].append(gid)
    out = {}
    for n in sorted(by_n):
        gids = sorted(by_n[n])
        rng = np.random.default_rng([seed, n])
        gids = [gids[int(i)] for i in rng.permutation(len(gids))]
        quota = {s: ns.TRAIN_MIX[s] * len(gids) for s in ns.TRAIN_SCHEMES}
        cnt = {s: int(q) for s, q in quota.items()}
        rest = len(gids) - sum(cnt.values())
        for s in sorted(ns.TRAIN_SCHEMES, key=lambda s: (-(quota[s] - cnt[s]), ns.TRAIN_SCHEMES.index(s)))[:rest]:
            cnt[s] += 1
        i = 0
        for s in ns.TRAIN_SCHEMES:
            for gid in gids[i:i + cnt[s]]:
                out[gid] = s
            i += cnt[s]
    return out


# ------------------------------------------------------------------ rename one row

def unresolved_stem(text, idx, sg):
    """A region stem phrase (2+ words, not an object stem) in ``text`` outside the
    mentions ``idx`` finds, e.g. Gemma's "the admin wing hall" for a non-unique stem
    or "the entry lobby waiting area 2": a mention no surface form covers."""
    masked = list(text.lower())
    for s, e, *_ in idx.find(text):
        masked[s:e] = " " * (e - s)
    masked = "".join(masked)
    ostems = {tp.split_name(o["name"])[0].replace("_", " ") for o in sg["objects"]}
    for r in sg["regions"]:
        w = tp.split_name(r["name"])[0].replace("_", " ")
        if len(w.split()) >= 2 and w not in ostems and re.search(rf"(?<![\w]){re.escape(w)}(?![\w])", masked):
            return w
    return None


def rename_row(task, sg, a, route, m, scheme, idx_old, idx_new):
    """(task', sg', a', route') or raises ValueError (row stays descriptive)."""
    for t in (task, a["primary_goal"]):
        left = unresolved_stem(t, idx_old, sg)
        if left:
            raise ValueError(f"unresolved region phrase {left!r}")
    sg2 = ns.rename_graph(sg, m)
    t2, regs = ns.rename_text(task, idx_old, m, scheme, sg2)
    if a["primary_goal"] == task:
        g2 = t2
    else:
        g2, _ = ns.rename_text(a["primary_goal"], idx_old, m, scheme, sg2)
    # round trip: mentions in the new text map back to the old mentions
    inv = {v: k for k, v in m.items()}
    for old, new in ((task, t2), (a["primary_goal"], g2)):
        want = [x[3] for x in idx_old.find(old) if x[2] == "region"]
        got = []
        for x in idx_new.find(new):
            if x[2] == "ambiguous":
                raise ValueError(f"ambiguous mention in new text: {new[x[0]:x[1]]!r}")
            if x[2] == "region":
                got.append(inv[x[3]])
        if got != want:
            raise ValueError(f"round trip {want} != {got}")
        if scheme != "shuffled":
            left = [new[x[0]:x[1]] for x in idx_old.find(new) if x[2] in ("region", "ambiguous")]
            if left:
                raise ValueError(f"old region form left in text: {left}")
    route2 = [m.get(x, x) for x in route]
    return t2, sg2, dict(a, primary_goal=g2), route2


# ------------------------------------------------------------------ build

def load_split(src, split):
    return json.loads((src / fname(split)).read_text())


def build(args):
    vocab = json.loads(VOCAB.read_text())
    rows = {s: load_split(args.src, s) for s in SPLITS}
    parsed = {s: [parse_row(r) for r in rows[s]] for s in SPLITS}
    graphs = {}
    row_gid = {s: [] for s in SPLITS}
    for s in SPLITS:
        for task, sg, a, route in parsed[s]:
            names = region_names(sg)
            gid = ns.graph_id(names)
            info = graphs.setdefault(gid, {"n_regions": len(names), "names": sorted(names),
                                           "rows": {x: 0 for x in SPLITS}, "texts": [],
                                           "objects": set()})
            info["rows"][s] += 1
            info["texts"].append(task)
            info["objects"].update(o["name"] for o in sg["objects"])
            row_gid[s].append(gid)
    scheme = assign_schemes(graphs, args.seed)
    maps = {}
    for gid, info in graphs.items():
        sch = scheme[gid]
        res = ns.reserved_words(*info["texts"], *info["objects"], *info["names"], vocab=vocab,
                                graph=None)
        res.update(ns._WORD.findall(" ".join(tp.AVOID_CLAUSES).lower()))
        res.update(tp.ORDINALS)
        m = ns.scheme_map(sch, info["names"], ns.scheme_rng(args.seed, gid, sch), reserved=res)
        ns.check_map(m, sch, info["objects"])
        maps[gid] = m
    out_rows = {s: [] for s in SPLITS}
    row_scheme = {s: [] for s in SPLITS}
    fallback = []
    idx_cache = {}
    for s in SPLITS:
        for i, (row, (task, sg, a, route), gid) in enumerate(zip(rows[s], parsed[s], row_gid[s])):
            sch = scheme[gid]
            if sch == "descriptive":
                out_rows[s].append(row)
                row_scheme[s].append(sch)
                continue
            m = maps[gid]
            key_old = (gid, json.dumps(sg["objects"]))
            if key_old not in idx_cache:
                idx_cache.clear()  # rows of a graph are not contiguous everywhere; keep it small
                sg2 = ns.rename_graph(sg, m)
                idx_cache[key_old] = (ns.MentionIndex(sg, "descriptive"), ns.MentionIndex(sg2, sch))
            idx_old, idx_new = idx_cache[key_old]
            try:
                t2, sg2, a2, r2 = rename_row(task, sg, a, route, m, sch, idx_old, idx_new)
            except ValueError as e:
                fallback.append({"split": s, "idx": i, "gid": str(gid), "scheme": sch,
                                 "reason": str(e)[:300], "task": task})
                out_rows[s].append(row)
                row_scheme[s].append("descriptive")
                continue
            out_rows[s].append(build_row(row, t2, sg2, a2, r2))
            row_scheme[s].append(sch)
    args.out.mkdir(parents=True, exist_ok=True)
    md5 = {}
    for s in SPLITS:
        txt = json.dumps(out_rows[s])
        (args.out / fname(s)).write_text(txt)
        md5[s] = hashlib.md5(txt.encode()).hexdigest()
    (args.out / "name_maps.json").write_text(json.dumps({str(g): maps[g] for g in sorted(maps)
                                                         if scheme[g] != "descriptive"}))
    man = {
        "source": str(args.src), "seed": args.seed, "mix": ns.TRAIN_MIX,
        "md5": md5, "src_md5": {s: hashlib.md5((args.src / fname(s)).read_bytes()).hexdigest()
                                for s in SPLITS},
        "rows": {s: len(out_rows[s]) for s in SPLITS},
        "graphs": {str(g): {"n_regions": graphs[g]["n_regions"], "scheme": scheme[g],
                            "rows": graphs[g]["rows"]} for g in sorted(graphs)},
        "row_gid": {s: [str(g) for g in row_gid[s]] for s in SPLITS},
        "row_scheme": row_scheme,
        "fallback": fallback,
    }
    (args.out / "schemes_manifest.json").write_text(json.dumps(man, indent=1))
    print(summary(man))
    print(f"-> {args.out}")


def summary(man):
    lines = []
    gs = collections.Counter(v["scheme"] for v in man["graphs"].values())
    lines.append("graphs per scheme: " + json.dumps(dict(gs)))
    for s in SPLITS:
        rs = collections.Counter(man["row_scheme"][s])
        lines.append(f"{s} rows per scheme (after fallback): " + json.dumps(dict(rs)))
    fb = collections.Counter((f["split"], f["scheme"]) for f in man["fallback"])
    lines.append(f"fallback rows (stay descriptive): {len(man['fallback'])} "
                 + json.dumps({f"{a}/{b}": n for (a, b), n in sorted(fb.items())}))
    return "\n".join(lines)


# ------------------------------------------------------------------ validate

HELD_TEXT = re.compile(r"\b(?:[A-Z]\d+|wp[_ ]\d{3,4})\b")


def validate(args):
    import networkx as nx
    man = json.loads((args.out / "schemes_manifest.json").read_text())
    maps = json.loads((args.out / "name_maps.json").read_text())
    problems = collections.Counter()
    notes = []
    for s in SPLITS:
        src = load_split(args.src, s)
        out = load_split(args.out, s)
        if len(src) != len(out) or len(out) != man["rows"][s]:
            problems[f"{s}: row count {len(src)} vs {len(out)}"] += 1
        n_ok = collections.Counter()
        for i, (a, b) in enumerate(zip(src, out)):
            sch = man["row_scheme"][s][i]
            gid = man["row_gid"][s][i]
            if sch == "descriptive":
                if json.dumps(a) != json.dumps(b):
                    problems[f"{s}: descriptive row not byte-identical"] += 1
                n_ok[sch] += 1
                continue
            m = maps[gid]
            ta, sga, aa, ra = parse_row(a)
            tb, sgb, ab, rb = parse_row(b)
            if sga["objects"] != sgb["objects"]:
                problems["objects changed"] += 1
            if sorted(region_names(sgb)) != sorted(m.values()):
                problems["renamed region set != map values"] += 1
            if [m.get(x, x) for x in ra] != rb:
                problems["route != mapped route"] += 1
            G = nx.Graph()
            G.add_nodes_from(region_names(sgb) + [o["name"] for o in sgb["objects"]])
            G.add_edges_from(map(tuple, sgb["region_connections"] + sgb["object_connections"]))
            if not all(x in G for x in rb):
                problems["route node missing in renamed graph"] += 1
            if not all(G.has_edge(u, v) for u, v in zip(rb[:-1], rb[1:])):
                problems["route edge missing in renamed graph"] += 1
            ea = {frozenset((m.get(u, u), m.get(v, v)))
                  for u, v in sga["region_connections"] + sga["object_connections"]}
            if ea != {frozenset(e) for e in sgb["region_connections"] + sgb["object_connections"]}:
                problems["edges not isomorphic under map"] += 1
            if sgb["robot_location"] != m.get(sga["robot_location"], sga["robot_location"]):
                problems["robot_location not mapped"] += 1
            idx_new = ns.MentionIndex(sgb, sch)
            ments = [x for x in idx_new.find(tb) if x[2] == "region"]
            if not all(x[3] in G for x in ments):
                problems["start/goal/avoid/via mention not a node"] += 1
            # start / goal / via / avoid: every old region mention maps to a new mention
            idx_old = ns.MentionIndex(sga, "descriptive")
            if [m[x[3]] for x in idx_old.find(ta) if x[2] == "region"] != [x[3] for x in ments]:
                problems["mentions not mapped"] += 1
            if unresolved_stem(ta, idx_old, sga):
                problems["renamed row has an unresolved region phrase"] += 1
            if sch != "shuffled" and unresolved_stem(tb, idx_new, sga):
                problems["old region phrase left in renamed text"] += 1
            if ab["primary_goal"] != tb and aa["primary_goal"] == ta:
                problems["primary_goal != task"] += 1
            for txt in (b["conversations"][1]["content"], b["conversations"][2]["content"]):
                new_held = set(HELD_TEXT.findall(txt)) - set(HELD_TEXT.findall(
                    a["conversations"][1]["content"] + a["conversations"][2]["content"]))
                if new_held:
                    problems["held-out pattern in renamed text"] += 1
            n_ok[sch] += 1
        for b in out:
            _, sgb, _, _ = parse_row(b)
            if any(ns.heldout_scheme_of(r) for r in region_names(sgb)):
                problems["held-out pattern in a region name"] += 1
        notes.append(f"{s}: {len(out)} rows (source {len(src)}); checked per scheme {dict(n_ok)}")
    src_man = json.loads((args.src / "merge_manifest.json").read_text())
    if src_man.get("train") != man["rows"]["train"] or src_man.get("val") != man["rows"]["val"]:
        problems["row counts != merge_manifest"] += 1
    if src_man.get("md5_train") != man["src_md5"]["train"]:
        problems["source train md5 != geo_v2_mix merge_manifest md5_train"] += 1
    gs = collections.Counter(v["scheme"] for v in man["graphs"].values())
    notes.append("graphs per scheme: " + json.dumps(dict(gs)))
    notes.append(f"fallback rows: {len(man['fallback'])}")
    print("\n".join(notes))
    if problems:
        print("PROBLEMS:", json.dumps(dict(problems), indent=1))
        sys.exit(1)
    print("VALID: all checks passed")


# ------------------------------------------------------------------ subset (TRAIN_FRACTION)

def subset(args):
    """Whole graphs, stratified by (scheme, graph size); keeps train row order.
    Val is copied unchanged. Writes subset_manifest.json; reuses an identical one."""
    man = json.loads((args.src / "schemes_manifest.json").read_text())
    key = {"source": str(args.src), "source_md5": man["md5"]["train"],
           "fraction": args.fraction, "seed": args.seed}
    out_man = args.out / "subset_manifest.json"
    if out_man.exists() and (args.out / fname("train")).exists():
        old = json.loads(out_man.read_text())
        if {k: old.get(k) for k in key} == key:
            print(old["log"])
            print(f"reusing {args.out}")
            return
        raise SystemExit(f"{args.out} holds a different subset ({ {k: old.get(k) for k in key} })")
    train_g = sorted({g for g in man["row_gid"]["train"]})
    strata = collections.defaultdict(list)
    for g in train_g:
        info = man["graphs"][g]
        strata[(info["scheme"], info["n_regions"])].append(g)
    keep = set()
    for (sch, n), gs in sorted(strata.items()):
        rng = np.random.default_rng([args.seed, ns.SCHEMES.index(sch), n])
        k = max(1, int(round(args.fraction * len(gs))))
        keep.update(gs[int(i)] for i in rng.permutation(len(gs))[:k])
    rows = load_split(args.src, "train")
    idx = [i for i, g in enumerate(man["row_gid"]["train"]) if g in keep]
    args.out.mkdir(parents=True, exist_ok=True)
    txt = json.dumps([rows[i] for i in idx])
    (args.out / fname("train")).write_text(txt)
    shutil.copyfile(args.src / fname("val"), args.out / fname("val"))
    g_s = collections.Counter(man["graphs"][g]["scheme"] for g in keep)
    g_all = collections.Counter(man["graphs"][g]["scheme"] for g in train_g)
    r_s = collections.Counter(man["graphs"][man["row_gid"]["train"][i]]["scheme"] for i in idx)
    r_eff = collections.Counter(man["row_scheme"]["train"][i] for i in idx)
    log = "\n".join(
        [f"[subset] fraction {args.fraction} seed {args.seed}: {len(keep)}/{len(train_g)} graphs, "
         f"{len(idx)}/{len(rows)} train rows"]
        + [f"[subset] {s:12s} graphs {g_s[s]:4d}/{g_all[s]:<4d} rows on these graphs {r_s[s]:5d} "
           f"rows named {s} {r_eff[s]:5d}" for s in ns.TRAIN_SCHEMES])
    out_man.write_text(json.dumps(dict(key, log=log, md5_train=hashlib.md5(txt.encode()).hexdigest(),
                                       graphs=sorted(keep), n_rows=len(idx)), indent=1))
    print(log)
    print(f"-> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "validate", "subset"))
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--fraction", type=float, default=1.0)
    a = ap.parse_args()
    {"build": build, "validate": validate, "subset": subset}[a.cmd](a)


if __name__ == "__main__":
    main()
