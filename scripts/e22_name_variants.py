"""e22 diagnostic: region-name variants of existing EVAL graph files (data only).

Variants (topology, objects, placement, start, goal, via/avoid, hops unchanged):
  neutral    geo_scale n0040/n0130: every region -> region_k (k in a seeded random
             order); region mentions in task text rendered "region k" (hospital
             neutral wording), id-style mentions rendered "region_k".
  shuffled   geo_scale n0040/n0130 + hospital descriptive file: seeded derangement of
             the existing region names (whole names permuted). Hospital: plaza_1
             (robot_location, "starting area") stays fixed, as in the neutral copy.
  named_goal both hospital files: "the area containing the X" -> goal region name in
             the start-region style; the criterion's "(the area containing x_k)" dropped.
  obj_hint   both hospital files: append "The X is in <goal region>."
  base       both hospital files, unmodified.
  number | random | code | prefix_alt   (2026-11-26, prism.data.name_schemes)
             geo_scale n0040/n0130 (geo_<size>_<scheme>) + hospital descriptive file
             (hosp_<scheme>): every region renamed by the scheme (hospital: plaza_1
             too; "the starting area" wording unchanged). Mentions render as the
             name with "_" -> " " (scheme_map / mention), the id style keeps the raw
             name; no sentence-initial capitalisation of a case-carrying name.
             code / prefix_alt are held out of the geo_v2_schemes training corpus.

geo_scale task text is re-rendered from the generator's own templates: the populate
step (scripts/e22_template_populate.py populate, args from e22_geo_v2_local.sh scale)
is re-run in a temp dir with render_task patched to record (template, criterion
template, object); the reproduced files must be byte-identical to the eval files,
and re-rendering with the identity map must reproduce every task exactly.

Run (repo root): python scripts/e22_name_variants.py [--out DIR]
Not committed (diagnostic, 2026-11-24).
"""
import argparse
import collections
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import networkx as nx
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from prism.data import graph_gen, name_schemes as ns, template_populate as tp  # noqa: E402
from prism.eval import path_validator as pv  # noqa: E402

GEO = REPO / "outputs/e22_geometric_scale/geo_v2_local/geo_scale"
HOSP = REPO / "outputs/e22_geometric_scale/notebook_data/hospital_c/graphs"
HFILES = ("hospital_v4_length_sweep", "hospital_v4_length_sweep_neutral")
VOCAB = REPO / "scripts/e22_template_vocab.json"
SEED = 20261124
# Schemes added 2026-11-26; rng streams 10+ keep the neutral (0) / shuffled (1, 2)
# variants byte-identical.
NEW_SCHEMES = ("number", "random", "code", "prefix_alt")
_NEW_IDX = {s: 10 + i for i, s in enumerate(NEW_SCHEMES)}

# ------------------------------------------------------------------ geo: reproduce + record
_REC = []


def render_task_rec(c, graph, vocab, rng, start_area, prefixes=()):
    """tp.render_task with identical rng use, also recording the template."""
    ostem_count = collections.Counter(tp.split_name(o["name"])[0] for o in graph["objects"])
    init, goal, via, avoid = c["init"], c["goal"], c.get("via"), c.get("avoid")
    obj = None
    if c.get("object_goal"):
        hosted = sorted(a for a, b in graph["object_connections"] if b == goal)
        obj = hosted[int(rng.integers(len(hosted)))] if hosted else None
    named = not start_area
    sig = tp._signature(named, obj is not None, via is not None)
    if avoid:
        tmpl, crit_tmpl = tp.avoid_template(rng, vocab, sig)
    else:
        tmpl = tp._draw(rng, vocab["templates"][sig])
        crit_tmpl = tp._draw(rng, vocab["criteria"][sig])
    rec = dict(tmpl=tmpl, crit_tmpl=crit_tmpl, init=init, goal=goal, via=via, avoid=avoid,
               obj=obj, named_start=bool(c.get("named_start")), prefixes=list(prefixes))
    _REC.append(rec)
    return render_from_rec(rec, graph, {}, mode="std")


def region_forms_mode(name, graph, prefixes, mode):
    if mode == "neutral":
        k = tp.split_name(name)[1]
        f = f"region {k}"
        return {s: f for s in tp.REGION_STYLES} | {"id": name}
    if mode in NEW_SCHEMES:
        return {s: ns.mention(mode, name) for s in tp.REGION_STYLES} | {"id": name}
    stem_count = collections.Counter(tp.split_name(r["name"])[0] for r in graph["regions"])
    return tp.region_forms(name, stem_count[tp.split_name(name)[0]] == 1, prefixes)


def render_from_rec(rec, graph, m, mode):
    """Task dict from a recorded template; m maps source region ids -> variant ids."""
    mp = lambda n: m.get(n, n) if n else n  # noqa: E731
    node = {"S": mp(rec["init"]), "G": mp(rec["goal"]), "V": mp(rec["via"]),
            "O": rec["obj"], "A": mp(rec["avoid"])}
    ostem_count = collections.Counter(tp.split_name(o["name"])[0] for o in graph["objects"])
    odesc = {o["name"]: o.get("description", "") for o in graph["objects"]}

    def fill(mt):
        slot, style = mt.group(1), mt.group(2)
        n = node[slot]
        if slot == "O":
            forms = tp.object_forms(n, odesc.get(n, ""), ostem_count[tp.split_name(n)[0]] == 1)
        else:
            forms = region_forms_mode(n, graph, rec["prefixes"], mode)
        return tp._styled(forms, style)

    text = tp.STYLED_SLOT.sub(fill, rec["tmpl"])
    # A sentence-initial random / code / wp name keeps its case ("qxv", "C14").
    if not (mode in NEW_SCHEMES and tp.STYLED_SLOT.match(rec["tmpl"])):
        text = tp._capitalize_first(text)
    crit = rec["crit_tmpl"]
    for slot, key in (("{S}", "S"), ("{G}", "G"), ("{V}", "V"), ("{O}", "O"), ("{A}", "A")):
        if node[key]:
            crit = crit.replace(slot, node[key])
    chain = [node["S"]] + ([node["V"]] if node["V"] else []) + [node["G"]]
    answer = "(?i)" + r".*".join(rf"\b{n}\b" for n in chain)
    task = {"task": text, "answer": answer, "init_node": node["S"], "acceptance_criterion": crit}
    if rec["named_start"]:
        task["keep_robot_location"] = True
    return task


def reproduce_geo(size):
    """Re-run populate for geo_scale/<size>; return {stem: (populated, recs)}."""
    import e22_template_populate as etp
    vocab = json.loads(VOCAB.read_text())
    args = argparse.Namespace(hop_strata="1-6,7-15,16-30,31-999", n_tasks=6,
                              named_start_frac=0.5, start_area_frac=0.46, via_frac=0.2,
                              object_goal_frac=0.5, seed=7, hop_weights=None)
    orig = tp.render_task
    tp.render_task = render_task_rec
    out = {}
    try:
        skels = sorted((GEO / size / "skeletons").glob("*graph*json"))
        for idx, path in enumerate(skels):
            skel = json.loads(path.read_text())
            seed = skel.get("_metadata", {}).get("seed", idx)
            populated = None
            for attempt in range(5):
                rng = np.random.default_rng([args.seed, int(seed), attempt])
                _REC.clear()
                try:
                    cons = etp._sample_constraints(skel["graph"], args, rng, idx)
                    populated, final = tp.populate_skeleton(
                        skel, cons, vocab, rng, start_area_frac=args.start_area_frac)
                    graph_gen.assert_graph_refs_resolve(populated["graph"])
                    graph_gen.validate_task_refs(populated["tasks"], populated["graph"])
                    graph_gen.validate_longhop_tasks(populated["tasks"], final, populated["graph"])
                    break
                except Exception:
                    populated = None
            assert populated is not None, f"{size} {path.name}: populate failed"
            out[f"data_gen_{idx:03d}"] = (populated, list(_REC))
    finally:
        tp.render_task = orig
    return out


def rename_graph(graph, m):
    g = json.loads(json.dumps(graph))
    for r in g["regions"]:
        r["name"] = m.get(r["name"], r["name"])
    g["region_connections"] = [[m.get(a, a), m.get(b, b)] for a, b in g["region_connections"]]
    g["object_connections"] = [[m.get(a, a), m.get(b, b)] for a, b in g["object_connections"]]
    g["robot_location"] = m.get(g["robot_location"], g["robot_location"])
    return g


def derangement(names, rng):
    names = list(names)
    while True:
        p = rng.permutation(len(names))
        if all(int(p[i]) != i for i in range(len(names))):
            return {names[i]: names[int(p[i])] for i in range(len(names))}


def build_geo(out_root, log):
    meta = {}
    for size in ("n0040", "n0130"):
        rep = reproduce_geo(size)
        src_dir = GEO / size / "test_graphs"
        for stem, (pop, recs) in rep.items():
            src_text = (src_dir / f"{stem}.json").read_text()
            if json.dumps(pop, indent=2) != src_text:
                raise SystemExit(f"{size}/{stem}: reproduced populate != eval file (bytes)")
            assert len(recs) == len(pop["tasks"])
            for r, t in zip(recs, pop["tasks"]):  # identity re-render must be exact
                if render_from_rec(r, pop["graph"], {}, "std") != t:
                    raise SystemExit(f"{size}/{stem}: identity re-render mismatch")
        log.append(f"geo {size}: populate reproduced byte-identical for {len(rep)} files; "
                   f"identity re-render exact for {sum(len(p['tasks']) for p, _ in rep.values())} tasks")
        vocab = json.loads(VOCAB.read_text())
        for variant in ("neutral", "shuffled") + NEW_SCHEMES:
            d = out_root / f"geo_{size}_{variant}" / "test_graphs"
            d.mkdir(parents=True, exist_ok=True)
            for gi, (stem, (pop, recs)) in enumerate(sorted(rep.items())):
                names = [r["name"] for r in pop["graph"]["regions"]]
                idx = {"neutral": 0, "shuffled": 1, **_NEW_IDX}[variant]
                rng = np.random.default_rng([SEED, idx, int(size[1:]), gi])
                # neutral = name_schemes region_n (same rng use as the 11-24 build).
                scheme = "region_n" if variant == "neutral" else variant
                m = ns.scheme_map(scheme, names, rng, ns.reserved_words(
                    *(t["task"] for t in pop["tasks"]), *(t["acceptance_criterion"] for t in pop["tasks"]),
                    graph=pop["graph"], vocab=vocab))
                ns.check_map(m, scheme, [o["name"] for o in pop["graph"]["objects"]])
                g = rename_graph(pop["graph"], m)
                mode = {"neutral": "neutral", "shuffled": "std"}.get(variant, variant)
                tasks = [render_from_rec(r, g, m, mode) for r in recs]
                (d / f"{stem}.json").write_text(json.dumps(
                    {"graph": g, "tasks": tasks,
                     "description": pop["description"] + f" | diag_names {variant}"}, indent=2))
                meta[(f"geo_{size}_{variant}", stem)] = dict(src=str(src_dir / f"{stem}.json"), map=m)
    return meta


# ------------------------------------------------------------------ hospital
HTASK = re.compile(r"^From (?P<start>.+?), provide the route to the area containing "
                   r"(?P<obj>the .+?); give the full path and its connecting edges\.$")
HCRIT = re.compile(r" \(the area containing (?P<oid>[a-z0-9_]+)\)")


def hosp_form(name, graph, neutral):
    stem, k = tp.split_name(name)
    if neutral:
        return f"region {k}"
    uniq = sum(tp.split_name(r["name"])[0] == stem for r in graph["regions"]) == 1
    words = stem.replace("_", " ")
    return f"the {words}" if uniq else f"the {tp.ORDINALS[k]} {words}"


def hosp_parse(t, graph, neutral):
    mt = HTASK.match(t["task"])
    assert mt, t["task"]
    start = mt["start"]
    if start == "the starting area":
        assert t["init_node"] == graph["robot_location"]
    else:
        assert start == hosp_form(t["init_node"], graph, neutral), (start, t["init_node"])
    goal, *_ = pv.derive_targets(graph, init_node=t["init_node"], answer=t["answer"],
                                 criterion=t["acceptance_criterion"], task=t["task"])
    oid = HCRIT.search(t["acceptance_criterion"])["oid"]
    host = {a: b for a, b in graph["object_connections"]}
    assert host[oid] == goal
    return start, mt["obj"], goal, oid


def hosp_render(start_phrase, goal_phrase):
    return (f"From {start_phrase}, provide the route to {goal_phrase}; "
            "give the full path and its connecting edges.")


def build_hosp(out_root, log):
    meta = {}
    src = {h: json.loads((HOSP / f"{h}.json").read_text()) for h in HFILES}
    for h, j in src.items():  # identity re-render check
        neutral = h.endswith("neutral")
        for t in j["tasks"]:
            s, o, g, _ = hosp_parse(t, j["graph"], neutral)
            assert hosp_render(s, "the area containing " + o) == t["task"]
    log.append("hospital: template parse + identity re-render exact for 120/120 tasks")
    # base
    d = out_root / "hosp_base" / "test_graphs"
    d.mkdir(parents=True, exist_ok=True)
    for h in HFILES:
        shutil.copyfile(HOSP / f"{h}.json", d / f"{h}.json")
        meta[("hosp_base", h)] = dict(src=str(HOSP / f"{h}.json"), map={})
    # named_goal / obj_hint
    for variant in ("named_goal", "obj_hint"):
        d = out_root / f"hosp_{variant}" / "test_graphs"
        d.mkdir(parents=True, exist_ok=True)
        for h, j in src.items():
            neutral = h.endswith("neutral")
            tasks = []
            for t in j["tasks"]:
                s, o, g, oid = hosp_parse(t, j["graph"], neutral)
                nt = dict(t)
                gp = hosp_form(g, j["graph"], neutral)
                if variant == "named_goal":
                    nt["task"] = hosp_render(s, gp)
                    nt["acceptance_criterion"] = HCRIT.sub("", t["acceptance_criterion"])
                else:
                    nt["task"] = t["task"] + f" {tp._capitalize_first(o)} is in {gp}."
                tasks.append(nt)
            (d / f"{h}.json").write_text(json.dumps({"graph": j["graph"], "tasks": tasks}, indent=2))
            meta[(f"hosp_{variant}", h)] = dict(src=str(HOSP / f"{h}.json"), map={})
    # shuffled (descriptive file only; plaza_1 fixed)
    h = HFILES[0]
    j = src[h]
    d = out_root / "hosp_named_shuffled" / "test_graphs"
    d.mkdir(parents=True, exist_ok=True)
    rl = j["graph"]["robot_location"]
    names = [r["name"] for r in j["graph"]["regions"] if r["name"] != rl]
    m = derangement(names, np.random.default_rng([SEED, 2]))
    g = rename_graph(j["graph"], m)
    tasks = []
    for t in j["tasks"]:
        s, o, goal, oid = hosp_parse(t, j["graph"], False)
        sp = s if s == "the starting area" else hosp_form(m[t["init_node"]], g, False)
        init, gl = m.get(t["init_node"], t["init_node"]), m.get(goal, goal)
        nt = dict(t, task=hosp_render(sp, "the area containing " + o), init_node=init,
                  answer="(?i)" + r".*".join(rf"\b{n}\b" for n in (init, gl)),
                  acceptance_criterion=re.sub(
                      r"(?<![\w])(" + "|".join(sorted(map(re.escape, m), key=len, reverse=True)) + r")(?![\w])",
                      lambda x: m[x.group(1)], t["acceptance_criterion"]))
        tasks.append(nt)
    (d / f"{h}.json").write_text(json.dumps({"graph": g, "tasks": tasks}, indent=2))
    meta[("hosp_named_shuffled", h)] = dict(src=str(HOSP / f"{h}.json"), map=m)
    # number / random / code / prefix_alt (descriptive file; every region renamed)
    names = [r["name"] for r in j["graph"]["regions"]]
    for scheme in NEW_SCHEMES:
        d = out_root / f"hosp_{scheme}" / "test_graphs"
        d.mkdir(parents=True, exist_ok=True)
        m = ns.scheme_map(scheme, names, np.random.default_rng([SEED, _NEW_IDX[scheme]]),
                          ns.reserved_words(*(t["task"] for t in j["tasks"]),
                                            *(t["acceptance_criterion"] for t in j["tasks"]),
                                            graph=j["graph"]))
        ns.check_map(m, scheme, [o["name"] for o in j["graph"]["objects"]])
        g = rename_graph(j["graph"], m)
        old_re = re.compile(r"(?<![\w])(" + "|".join(sorted(map(re.escape, m), key=len, reverse=True))
                            + r")(?![\w])")
        tasks = []
        for t in j["tasks"]:
            s, o, goal, oid = hosp_parse(t, j["graph"], False)
            sp = s if s == "the starting area" else ns.mention(scheme, m[t["init_node"]])
            init, gl = m[t["init_node"]], m[goal]
            tasks.append(dict(t, task=hosp_render(sp, "the area containing " + o), init_node=init,
                              answer="(?i)" + r".*".join(rf"\b{n}\b" for n in (init, gl)),
                              acceptance_criterion=old_re.sub(lambda x: m[x.group(1)],
                                                              t["acceptance_criterion"])))
        (d / f"{h}.json").write_text(json.dumps({"graph": g, "tasks": tasks}, indent=2))
        meta[(f"hosp_{scheme}", h)] = dict(src=str(HOSP / f"{h}.json"), map=m)
    log.append(f"hospital: {', '.join('hosp_' + s for s in NEW_SCHEMES)} built from {h} "
               f"({len(j['tasks'])} tasks each)")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "outputs/e22_geometric_scale/diag_names")
    a = ap.parse_args()
    for p in a.out.glob("*/test_graphs"):
        shutil.rmtree(p)
    log = []
    meta = build_geo(a.out, log)
    meta.update(build_hosp(a.out, log))
    (a.out / "name_maps.json").write_text(json.dumps(
        {f"{v}/{s}": x for (v, s), x in meta.items()}, indent=1))
    print("\n".join(log))
    print(f"-> {a.out} ({len(meta)} files); name maps in name_maps.json")


if __name__ == "__main__":
    main()
