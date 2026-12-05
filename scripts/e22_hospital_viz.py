"""Build an offline HTML visualizer for e22 route-planning rollouts on the hospital graphs.

Run from the repo root with no arguments:
    python scripts/e22_hospital_viz.py

Reads
  - data/hospital_graphs/<set>.json and <set>.sim_meta.json (graph, tasks, reference routes)
  - outputs/e22_geometric_scale/postfix_results/<run>/hospital_c[_repN]/<set>.json (rollouts)
  - outputs/e22_geometric_scale/diag_names/hosp_<scheme>/test_graphs/<set>.json (renamed graphs)
    and outputs/e22_geometric_scale/diag_names/results/<run>/hosp_<scheme>/<set>.json (rollouts)
Writes
  - outputs/e22_geometric_scale/hospital_viz/hospital_viz.html (one self-contained page)
Prints, per file entry and model, the tasks loaded and the accuracy.

2026-11-30 extension (graph shapes):
  - outputs/e22_geometric_scale/notebook_data/geo_test/graphs/data_gen_*.json (held-out floor plans)
    and geo_v2_local/geo_scale/n<size>/test_graphs/data_gen_*.json, each with the five models'
    rollouts from postfix_results/<run>/geo_test and geo_scale_n<size>.
  - the 518 unique training graph structures of corpus geo_v2_mix
    (geo_v2_local/n_geo_v2_mix/split/formatted_all_new__train.json; graph = scene graph of a
    training conversation, keyed by its sorted region names; tasks = the training conversations).
  - shape measures per graph, ported from the graph-statistics study (partA.py): region-graph
    measures on the region graph, "nodes within 3 hops" on the full graph (objects + regions,
    both edge lists, unweighted). The page adds a Shapes scatter, a Compare view and a
    "most hospital-like" ranking.
  - Requires networkx (present in the GREP-PRISM-v3 env).

2026-12-03 extension (thin floor plans of the thin-graph fine-tunes):
  - geo_v2_local/n_geo_v2_thin/split/formatted_all_new__train.json: the 150 training graphs of
    corpus geo_v2_thin (set "thin training"), and geo_v2_local/geo_thin_scale/n0040/test_graphs
    (set "thin test", rollouts from postfix_results/<run>/geo_thin_scale_n0040 when present).
  - Three more models, hidden by default: the warm-start fine-tunes 6xyxobox, aqxsdtxm, kxa7k4mb.
    Their rollouts are on betty; rsync them into postfix_results/ and diag_names/results/ to show them.

2026-12-05 extension (all local datasets):
  - geo_v2_local/geo_scale_constraints/n<size>/test_graphs (set "constraints"; via and avoid per task from
    constraints_manifest.json), rollouts from postfix_results/<run>/geo_scale_constraints_n<size>.
  - SBM set A = the n60_v3 test graphs, local copy data/eval/e17_n60_analysis/dataset/split/test_graphs
    (set "sbm_a"), rollouts from postfix_results/<run>/sbm_a.
  - training corpora geo_v2 (n_geo_v2, trained e22_grep) and geo_v2_schemes (n_geo_v2_schemes, trained
    e22b_grep__lg_multilabel; same structures as geo_v2_mix, renamed with one naming scheme per graph).
  - Not loaded: geo_v2_mixhalf and geo_v2_thinmix, because they are mixtures of geo_v2_mix and geo_v2_thin.

The renamed graphs keep the region order of the data file they come from, so task metadata
(start, goal, via, avoid, reference route) is mapped from data/hospital_graphs by region position.
The result files store only the model's final answer text (response.plan), so the "raw text"
shown is that answer string.
"""
import glob
import json
import os
import re
import statistics
import sys
from collections import Counter

import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HG = os.path.join(ROOT, "data", "hospital_graphs")
E22 = os.path.join(ROOT, "outputs", "e22_geometric_scale")
PF = os.path.join(E22, "postfix_results")
DIAG = os.path.join(E22, "diag_names")
OUT = os.path.join(E22, "hospital_viz", "hospital_viz.html")

MODELS = [  # key, display name, run folder, colour, shown by default
    ("e22_grep", "e22_grep", "e22_geo_greg_9ansnx0j", "#6fa8dc", True),
    ("e22a_grep__lg", "e22a_grep__lg", "e22_geo_mix_greg_k54eyujs", "#0b3d91", True),
    ("e22b_grep__lg_multilabel", "e22b_grep__lg_multilabel", "e22_geo_schemes_greg_in1jrk2y", "#7b3294", True),
    ("text_edges", "text_edges", "e22_geo_mix_text_edges_3ep_bu267sdr", "#e07b00", False),
    ("base", "base", "gemma4_31b_text_edges_untrained", "#8a8a8a", False),
    # 2026-12-01 warm-start fine-tunes of e22a_grep__lg (thin-graph pilot note, sections 11-12).
    # Their rollouts are on betty; they show here after an rsync into postfix_results/ and diag_names/results/.
    ("ft_thin", "thin only (pilot 6xyxobox)", "e22_geo_thin_greg_ws_6xyxobox", "#1baf7a", False),
    ("ft_thinmix", "thin + mix (aqxsdtxm)", "e22_geo_thinmix_greg_ws_aqxsdtxm", "#c99a06", False),
    ("ft_mixhalf", "mix only, control (kxa7k4mb)", "e22_geo_mixhalf_greg_ws_kxa7k4mb", "#c2185b", False),
]
SETS = ["hospital_v3", "hospital_v4", "hospital_v4_length_sweep", "hospital_v4_length_sweep_neutral"]
SWEEPS = {"hospital_v4_length_sweep", "hospital_v4_length_sweep_neutral"}


def fm_of(x):
    """Failure mode; copied from outputs/e22_geometric_scale/diag_names/tally.py."""
    pm = x.get("path_metrics") or {}
    ok = str(x.get("correct")) == "True"
    if ok: return "ok"
    if not pm.get("parsed_nodes"): return "no path"
    if pm.get("nodes_exist_rate", 1) < 1: return "bad name"
    if pm.get("edge_validity_rate", 1) < 1: return "bad edge"
    if not pm.get("start_goal_ok", True): return "wrong start/end"
    if pm.get("avoid_ok") is False: return "avoid crossed"
    if pm.get("waypoints_ok") is False: return "via skipped"
    return "other"


def jload(p):
    with open(p) as f:
        return json.load(f)


def route_list(s):
    return [t.strip() for t in s.split("->")] if s else []


def raw_text(x):
    """The generated text stored in the result file (all fields of every planner response)."""
    parts = []
    trace = x.get("interaction_trace") or []
    resps = [t.get("planner_response") for t in trace] if len(trace) > 1 else [x.get("response")]
    for i, r in enumerate(resps):
        if len(resps) > 1:
            parts.append(f"--- iteration {i} ---")
        if isinstance(r, str):
            parts.append(r)
            continue
        r = r or {}
        for k in ("primary_goal", "relevant_graph", "reasoning"):
            if r.get(k):
                parts.append(f"[{k}]\n{r[k]}")
        for a in r.get("plan") or []:
            if isinstance(a, (list, tuple)) and len(a) == 2:
                parts.append(a[1] if a[0] == "answer" and len(r.get("plan")) == 1 else f"[{a[0]}] {a[1]}")
            else:
                parts.append(str(a))
        if len(trace) > 1 and trace[i].get("environment_feedback"):
            parts.append(f"[feedback] {trace[i]['environment_feedback']}")
    if x.get("error"):
        parts.append(f"[error] {x['error']}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- graphs
V4_DESC = jload(os.path.join(HG, "hospital_v4_length_sweep.json"))["graph"]["regions"]
V4_NEUT = jload(os.path.join(HG, "hospital_v4_length_sweep_neutral.json"))["graph"]["regions"]
V4_META = jload(os.path.join(HG, "hospital_v4_length_sweep.sim_meta.json"))["regions"]
V3_META = jload(os.path.join(HG, "hospital_v3.sim_meta.json"))["regions"]
V4_COORDS = [tuple(r["coords"]) for r in V4_DESC]


def build_graph(gpath, base_set, warn):
    """Graph + tasks for one graph file. base_set names the data/hospital_graphs set whose
    sim_meta holds the task metadata (mapped by region position for renamed copies)."""
    g = jload(gpath)
    base = jload(os.path.join(HG, base_set + ".json"))
    meta = jload(os.path.join(HG, base_set + ".sim_meta.json"))
    regs = g["graph"]["regions"]
    names = [r["name"] for r in regs]
    bnames = [r["name"] for r in base["graph"]["regions"]]
    if [tuple(r["coords"]) for r in regs] != [tuple(r["coords"]) for r in base["graph"]["regions"]]:
        warn.append(f"{gpath}: region coords differ from {base_set}; metadata mapping unsafe")
    to_new = dict(zip(bnames, names))
    idx = {n: i for i, n in enumerate(names)}
    is_v4 = [tuple(r["coords"]) for r in regs] == V4_COORDS
    obj_region = {}
    for o, rr in g["graph"]["object_connections"]:
        obj_region[o] = rr
    objs = [{"n": o["name"], "x": o["coords"][0], "y": o["coords"][1], "r": obj_region.get(o["name"])}
            for o in g["graph"]["objects"]]
    out_regs = []
    for i, r in enumerate(regs):
        if is_v4:
            desc, neut = V4_DESC[i]["name"], V4_NEUT[i]["name"]
            alt = neut if r["name"] == desc else desc
            alt_kind = "region_<k> name" if r["name"] == desc else "original descriptive name"
            m = V4_META.get(desc, {})
        else:
            alt, alt_kind = None, None
            m = V3_META.get(bnames[i], {})
        out_regs.append({
            "n": r["name"], "x": r["coords"][0], "y": r["coords"][1],
            "alt": alt if alt != r["name"] else None, "altKind": alt_kind,
            "zone": m.get("zone"), "area": m.get("area_m2"),
            "props": m.get("verified_props") or {},
            "objs": [o for o, rr in obj_region.items() if rr == r["name"]],
        })
    edges = []
    for a, b in g["graph"]["region_connections"]:
        if a in idx and b in idx:
            edges.append([idx[a], idx[b]])
        else:
            warn.append(f"{gpath}: edge {a}-{b} names a missing region")
    tasks = []
    for t_i, (t, mt) in enumerate(zip(g["tasks"], meta["tasks"])):
        mp = lambda n: to_new.get(n, n) if n else None
        init, goal = mp(mt["init_node"]), mp(mt["goal_node"])
        ref = [mp(n) for n in route_list(mt["reference_route"])]
        if init != t.get("init_node"):
            warn.append(f"{gpath} task {t_i}: mapped start {init} != task init_node {t.get('init_node')}")
        ans_goal = re.findall(r"\\b(.+?)\\b", t.get("answer", ""))
        if ans_goal and ans_goal[-1] != goal:
            warn.append(f"{gpath} task {t_i}: mapped goal {goal} != answer-key goal {ans_goal[-1]}")
        tasks.append({
            "idx": t_i, "text": t["task"], "init": init, "goal": goal,
            "gobj": mt.get("goal_object"), "via": mp(mt.get("via_node")), "avoid": mp(mt.get("avoid_node")),
            "ref": ref, "hops": mt["hops"] if mt.get("hops") is not None else len(ref) - 1,
        })
    if len(g["tasks"]) != len(meta["tasks"]):
        warn.append(f"{gpath}: {len(g['tasks'])} tasks but {len(meta['tasks'])} in sim_meta")
    return {"regions": out_regs, "edges": edges, "objects": objs, "tasks": tasks,
            "robot": g["graph"].get("robot_location")}


def load_results(path, graph_name):
    if not os.path.exists(path):
        return None
    j = jload(path)
    out = {}
    for x in j.get("samples") or []:
        if graph_name and x.get("graph_name") != graph_name:
            continue
        pm = x.get("path_metrics") or {}
        out[int(x["idx"])] = [1 if str(x.get("correct")) == "True" else 0, fm_of(x),
                              pm.get("parsed_nodes") or [], raw_text(x)]
    return out


# ---------------------------------------------------------------- shape measures (ported from partA.py)
TRAIN_SPLIT = os.path.join(E22, "geo_v2_local", "n_geo_v2_mix", "split", "formatted_all_new__train.json")
GEO_TEST_DIR = os.path.join(E22, "notebook_data", "geo_test", "graphs")
GEO_SCALE_DIR = os.path.join(E22, "geo_v2_local", "geo_scale")
GEO_SIZES = [40, 130, 200, 400, 550, 700, 1000]
# 2026-12-03: thin floor plans of the thin-graph fine-tunes (docs/2026-11-30 e22_thin_graph_finetune_pilot.md)
THIN_SPLIT = os.path.join(E22, "geo_v2_local", "n_geo_v2_thin", "split", "formatted_all_new__train.json")
THIN_TEST_DIR = os.path.join(E22, "geo_v2_local", "geo_thin_scale", "n0040", "test_graphs")
# 2026-12-05: remaining local datasets
CONS_DIR = os.path.join(E22, "geo_v2_local", "geo_scale_constraints")
CONS_SIZES = [40, 130, 200, 400, 1000]
SBM_A_DIR = os.path.join(ROOT, "data", "eval", "e17_n60_analysis", "dataset", "split", "test_graphs")
V2_SPLIT = os.path.join(E22, "geo_v2_local", "n_geo_v2", "split", "formatted_all_new__train.json")
SCHEMES_DIR = os.path.join(E22, "geo_v2_local", "n_geo_v2_schemes", "split")


def nx_build(g):
    """Encoder graph G (objects + regions, both edge lists, unweighted) and region graph R."""
    regs = [r["name"] if isinstance(r, dict) else r for r in g["regions"]]
    objs = [o["name"] if isinstance(o, dict) else o for o in g["objects"]]
    G = nx.Graph()
    for o in objs: G.add_node(o, t="o")
    for r in regs: G.add_node(r, t="r")
    for a, b in list(g["object_connections"]) + list(g["region_connections"]):
        if a in G and b in G and a != b: G.add_edge(a, b)
    R = nx.Graph(); R.add_nodes_from(regs)
    R.add_edges_from((a, b) for a, b in g["region_connections"] if a in R and b in R and a != b)
    return G, R, regs, objs


def shape_measures(g):
    """partA.py definitions. Returns (measures, periphery region names, bridge edge set)."""
    G, R, regs, objs = nx_build(g)
    rd = [R.degree(r) for r in regs]
    m = {"regions": len(regs), "objects": len(objs)}
    C = nx.number_connected_components(R)
    m["cycles"] = R.number_of_edges() - R.number_of_nodes() + C
    oncyc = set()
    for bc in nx.biconnected_components(R):
        if len(bc) >= 3: oncyc |= bc
    m["share_on_cycle"] = len(oncyc) / len(regs)
    Rc = R.subgraph(max(nx.connected_components(R), key=len))
    ecc = nx.eccentricity(Rc)
    m["diameter"] = max(ecc.values())
    m["diam_over_regions"] = m["diameter"] / len(regs)
    m["reg_deg_max"] = max(rd)
    m["reg_deg1_share"] = sum(d == 1 for d in rd) / len(regs)
    n3 = [len(nx.single_source_shortest_path_length(G, r, cutoff=3)) - 1 for r in regs]
    m["nb3_mean"] = sum(n3) / len(n3)
    m["components"] = C
    peri = {v for v, e in ecc.items() if e == m["diameter"]}
    bridges = {frozenset(e) for e in nx.bridges(R)}
    return m, peri, bridges


def attach_shape(gd, graph_json):
    """Add measures, periphery indices and per-edge cycle flags to a page graph dict."""
    m, peri, bridges = shape_measures(graph_json)
    gd["meas"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()}
    gd["peri"] = [i for i, r in enumerate(gd["regions"]) if r["n"] in peri]
    gd["cyc"] = "".join("0" if frozenset((gd["regions"][a]["n"], gd["regions"][b]["n"])) in bridges else "1"
                        for a, b in gd["edges"])


ACC_RE = re.compile(r"from (\S+) to (\S+?)[ ,.(]")
GOBJ_RE = re.compile(r"\((?:which contains|containing) ([^)]+)\)")
VIA_RE = re.compile(r"\b(?:via|passing through) (\S+?)[ ,.]")
AVOID_RE = re.compile(r"\bwithout (?:using|passing through|going through|entering) (\S+?)[ ,.]")


def build_generic_graph(gpath, warn, cmeta=None):
    """Graph + tasks for a geo test graph (no sim_meta): start from init_node, goal from the answer
    key, goal object, via and avoid from the acceptance criterion (or from cmeta, the per-task list of a
    constraints manifest); reference = a shortest route in hops that keeps the via and avoid conditions."""
    j = jload(gpath)
    g = j["graph"]
    regs = g["regions"]
    idx = {r["name"]: i for i, r in enumerate(regs)}
    obj_region = {o: rr for o, rr in g["object_connections"]}
    R = nx.Graph(); R.add_nodes_from(idx)
    R.add_edges_from((a, b) for a, b in g["region_connections"] if a in idx and b in idx and a != b)
    out_regs = [{"n": r["name"], "x": r["coords"][0], "y": r["coords"][1], "alt": None, "altKind": None,
                 "zone": None, "area": None, "props": {}, "objs": []} for r in regs]
    for o, rr in obj_region.items():
        if rr in idx: out_regs[idx[rr]]["objs"].append(o)
    tasks = []
    for t_i, t in enumerate(j["tasks"]):
        acc = t.get("acceptance_criterion", "")
        keys = re.findall(r"\\b(.+?)\\b", t.get("answer", ""))
        init = t.get("init_node")
        goal = keys[-1] if keys else None
        m = ACC_RE.search(acc)
        if m and m.group(2) != goal:
            warn.append(f"{gpath} task {t_i}: acceptance goal {m.group(2)} != answer-key goal {goal}")
        mo = GOBJ_RE.search(acc); mv = VIA_RE.search(acc); ma = AVOID_RE.search(acc)
        via = mv.group(1) if mv and mv.group(1) in idx else (keys[1] if len(keys) == 3 and keys[1] in idx else None)
        avoid = ma.group(1) if ma and ma.group(1) in idx else None
        if cmeta is not None:
            cm = cmeta[t_i] if t_i < len(cmeta) else {}
            for k, v in (("init", init), ("goal", goal)):
                if cm.get(k) and cm[k] != v:
                    warn.append(f"{gpath} task {t_i}: manifest {k} {cm[k]} != task {v}")
            via, avoid = cm.get("via") or via, cm.get("avoid") or avoid
        Ra = R.subgraph([n for n in R if n != avoid]) if avoid else R
        ref = []
        try:
            if via:
                ref = nx.shortest_path(Ra, init, via) + nx.shortest_path(Ra, via, goal)[1:]
            else:
                ref = nx.shortest_path(Ra, init, goal)
        except Exception:
            warn.append(f"{gpath} task {t_i}: no route {init} -> {goal}")
        tasks.append({"idx": t_i, "text": t["task"], "init": init, "goal": goal,
                      "gobj": mo.group(1).split(" and ")[0].strip() if mo else None, "via": via, "avoid": avoid,
                      "ref": ref, "hops": len(ref) - 1, "refNote": "a shortest route in hops, computed here"})
    gd = {"regions": out_regs, "edges": [[idx[a], idx[b]] for a, b in g["region_connections"] if a in idx and b in idx],
          "objects": [{"n": o["name"], "x": o["coords"][0], "y": o["coords"][1], "r": obj_region.get(o["name"])}
                      for o in g["objects"]],
          "tasks": tasks, "robot": g.get("robot_location")}
    attach_shape(gd, g)
    return gd


SG = "Scene graph:"
ANS_RE = re.compile(r"^\[answer\((?P<route>.*)\)\]$", re.DOTALL)
TASK_RE = re.compile(r"task:\s*(.*)")


def load_training(warn, split=TRAIN_SPLIT, prefix="train", row_tag=None):
    """Unique training graph structures of a corpus (default geo_v2_mix; ported from extract_train.py),
    with their training conversations as tasks (text, start, goal, the training answer route)."""
    rows = jload(split)
    graphs, order = {}, []
    nbad = 0
    for ri, row in enumerate(rows):
        conv = row["conversations"]
        user, asst = conv[-2], conv[-1]
        k = user["content"].rfind(SG)
        sg = json.loads(user["content"][k + len(SG):])
        key = tuple(sorted(r["name"] for r in sg["regions"]))
        if key not in graphs:
            graphs[key] = {"sg": sg, "tasks": [], "tag": row_tag(ri) if row_tag else ""}
            order.append(key)
        tm = TASK_RE.findall(user["content"][:k])
        try:
            m = ANS_RE.match(json.loads(asst["content"])["plan"])
            route = [x.strip() for x in m["route"].split("->")]
        except Exception:
            nbad += 1
            continue
        graphs[key]["tasks"].append((tm[-1].strip() if tm else "", route))
    del rows
    if nbad:
        warn.append(f"training corpus {os.path.relpath(split, ROOT)}: {nbad} answers not parsed")
    out, per_size = [], Counter()
    for key in order:
        sg, tl = graphs[key]["sg"], graphs[key]["tasks"]
        regs = sg["regions"]
        idx = {r["name"]: i for i, r in enumerate(regs)}
        obj_region = {o: rr for o, rr in sg["object_connections"]}
        n = len(regs); per_size[n] += 1
        gd = {"regions": [{"n": r["name"], "x": r["coords"][0], "y": r["coords"][1]} for r in regs],
              "edges": [[idx[a], idx[b]] for a, b in sg["region_connections"] if a in idx and b in idx],
              "objects": [{"n": o["name"], "x": o["coords"][0], "y": o["coords"][1], "r": obj_region.get(o["name"])}
                          for o in sg["objects"]],
              "tasks": [{"idx": i, "text": text, "init": route[0], "goal": route[-1], "ref": route,
                         "hops": len(route) - 1, "gobj": None, "via": None, "avoid": None,
                         "refNote": "the training answer route"} for i, (text, route) in enumerate(tl)],
              "robot": sg.get("robot_location"), "compact": True}
        attach_shape(gd, sg)
        tag = graphs[key]["tag"]
        out.append((f"{prefix} n{n:03d} #{per_size[n]:03d}" + (f" [{tag}]" if tag else ""), gd))
    return out


Z_KEYS = ["diam_over_regions", "nb3_mean", "share_on_cycle", "reg_deg_max", "reg_deg1_share"]


def hospital_like(train, hosp):
    """Euclidean distance to hospital v4 over the five measures, z-scored over the training graphs."""
    mu = {k: statistics.fmean(g["meas"][k] for _, g in train) for k in Z_KEYS}
    sd = {k: statistics.pstdev([g["meas"][k] for _, g in train]) or 1.0 for k in Z_KEYS}
    d = [(sum(((g["meas"][k] - hosp[k]) / sd[k]) ** 2 for k in Z_KEYS) ** 0.5, name, g) for name, g in train]
    return sorted(d, key=lambda x: x[0])


def main():
    warn = []
    graphs, entries = {}, []

    def add_entry(label, group, gid, gpath, base_set, res_paths, sweep):
        if gid not in graphs:
            if base_set is None:
                graphs[gid] = build_generic_graph(gpath, warn)
            else:
                graphs[gid] = build_graph(gpath, base_set, warn)
                attach_shape(graphs[gid], jload(gpath)["graph"])
        gname = os.path.splitext(os.path.basename(gpath))[0]
        res = {}
        for key, path in res_paths.items():
            r = load_results(path, gname)
            if r is not None:
                res[key] = {"src": os.path.relpath(path, ROOT), "s": r}
        if res:
            entries.append({"label": label, "group": group, "graph": gid, "sweep": sweep, "res": res})

    for s in SETS:
        add_entry(s, "hospital_c (postfix_results)", "data/" + s, os.path.join(HG, s + ".json"), s,
                  {k: os.path.join(PF, run, "hospital_c", s + ".json") for k, _, run, _, _ in MODELS},
                  s in SWEEPS)
    for rep in ("rep1", "rep2"):
        for s in SETS:
            add_entry(f"{s} [{rep}, e22a_grep__lg only]", f"hospital_c_{rep} (repeat runs)", "data/" + s,
                      os.path.join(HG, s + ".json"), s,
                      {"e22a_grep__lg": os.path.join(PF, "e22_geo_mix_greg_k54eyujs", f"hospital_c_{rep}", s + ".json")},
                      s in SWEEPS)
    for v in sorted(d for d in os.listdir(DIAG) if d.startswith("hosp_")):
        for s in sorted(SWEEPS):
            gpath = os.path.join(DIAG, v, "test_graphs", s + ".json")
            if not os.path.exists(gpath):
                continue
            add_entry(f"{v}: {s}", "diag_names (renamed copies)", f"diag/{v}/{s}", gpath, s,
                      {k: os.path.join(DIAG, "results", run, v, s + ".json") for k, _, run, _, _ in MODELS}, True)

    # ---- geo test graphs with rollouts (one entry per graph file)
    shapes = [{"gid": "data/hospital_v4", "set": "hospital", "label": "hospital_v4"},
              {"gid": "data/hospital_v3", "set": "hospital", "label": "hospital_v3"}]
    for f in sorted(glob.glob(os.path.join(GEO_TEST_DIR, "data_gen_*.json"))):
        stem = os.path.splitext(os.path.basename(f))[0]
        gid = f"geo_test/{stem}"
        n0 = len(entries)
        add_entry(f"geo_test/{stem}", "held-out floor plans (geo_test)", gid, f, None,
                  {k: os.path.join(PF, run, "geo_test", stem + ".json") for k, _, run, _, _ in MODELS}, False)
        if gid not in graphs:
            graphs[gid] = build_generic_graph(f, warn)
        if len(entries) > n0:
            entries[-1]["label"] += f" ({graphs[gid]['meas']['regions']} regions)"
        shapes.append({"gid": gid, "set": "held-out", "label": f"geo_test/{stem}"})
    for n in GEO_SIZES:
        for f in sorted(glob.glob(os.path.join(GEO_SCALE_DIR, f"n{n:04d}", "test_graphs", "data_gen_*.json"))):
            stem = os.path.splitext(os.path.basename(f))[0]
            gid = f"geo_scale/n{n:04d}/{stem}"
            add_entry(f"geo_scale n{n:04d}/{stem} ({n} regions)", "geo_scale test graphs", gid, f, None,
                      {k: os.path.join(PF, run, f"geo_scale_n{n:04d}", stem + ".json") for k, _, run, _, _ in MODELS},
                      False)
            if gid not in graphs:
                graphs[gid] = build_generic_graph(f, warn)
            shapes.append({"gid": gid, "set": "geo_scale", "label": f"geo_scale n{n:04d}/{stem}"})
    # thin test graphs (geo_thin_scale n0040); rollouts only where rsynced from betty
    for f in sorted(glob.glob(os.path.join(THIN_TEST_DIR, "data_gen_*.json"))):
        stem = os.path.splitext(os.path.basename(f))[0]
        gid = f"geo_thin_scale/n0040/{stem}"
        add_entry(f"geo_thin_scale n0040/{stem}", "thin test graphs (geo_thin_scale)", gid, f, None,
                  {k: os.path.join(PF, run, "geo_thin_scale_n0040", stem + ".json") for k, _, run, _, _ in MODELS},
                  False)
        if gid not in graphs:
            graphs[gid] = build_generic_graph(f, warn)
        shapes.append({"gid": gid, "set": "thin test", "label": f"geo_thin_scale n0040/{stem} ({graphs[gid]['meas']['regions']} regions)"})

    # constraint floor plans (geo_scale_constraints): via and avoid tasks, metadata from the manifest
    for n in CONS_SIZES:
        d = os.path.join(CONS_DIR, f"n{n:04d}")
        mpath = os.path.join(d, "constraints_manifest.json")
        man = jload(mpath) if os.path.exists(mpath) else {}
        for f in sorted(glob.glob(os.path.join(d, "test_graphs", "data_gen_*.json"))):
            stem = os.path.splitext(os.path.basename(f))[0]
            gid = f"geo_scale_constraints/n{n:04d}/{stem}"
            graphs[gid] = build_generic_graph(f, warn, man.get(stem))
            add_entry(f"geo_scale_constraints n{n:04d}/{stem} ({n} regions)", "constraint test graphs (geo_scale_constraints)",
                      gid, f, None,
                      {k: os.path.join(PF, run, f"geo_scale_constraints_n{n:04d}", stem + ".json") for k, _, run, _, _ in MODELS},
                      False)
            shapes.append({"gid": gid, "set": "constraints", "label": f"geo_scale_constraints n{n:04d}/{stem}"})
    # SBM set A (n60_v3 test graphs); the result files name the betty copy of the same graph files
    for f in sorted(glob.glob(os.path.join(SBM_A_DIR, "data_gen_*.json"))):
        stem = os.path.splitext(os.path.basename(f))[0]
        gid = f"sbm_a/{stem}"
        graphs[gid] = build_generic_graph(f, warn)
        n0 = len(entries)
        add_entry(f"sbm_a/{stem}", "SBM set A (n60_v3 test graphs)", gid, f, None,
                  {k: os.path.join(PF, run, "sbm_a", stem + ".json") for k, _, run, _, _ in MODELS}, False)
        if len(entries) > n0:
            entries[-1]["label"] += f" ({graphs[gid]['meas']['regions']} regions)"
            texts = [t["text"] for t in graphs[gid]["tasks"]]
            for k, r in entries[-1]["res"].items():
                for x in jload(os.path.join(ROOT, r["src"]))["samples"]:
                    i = int(x["idx"])
                    if i >= len(texts) or x.get("task") != texts[i]:
                        warn.append(f"sbm_a/{stem} {k} task {i}: result task text differs from the local graph file")
        shapes.append({"gid": gid, "set": "sbm_a", "label": f"sbm_a/{stem}"})

    # ---- training graphs (no rollouts)
    train = load_training(warn)
    for name, gd in train:
        gid = "train/" + name.split(" ", 1)[1].replace(" ", "")
        graphs[gid] = gd
        shapes.append({"gid": gid, "set": "training", "label": name})
    thin = load_training(warn, THIN_SPLIT, "thin")
    for name, gd in thin:
        gid = "thin/" + name.split(" ", 1)[1].replace(" ", "")
        graphs[gid] = gd
        shapes.append({"gid": gid, "set": "thin training", "label": name})
    if os.path.exists(V2_SPLIT):
        for name, gd in load_training(warn, V2_SPLIT, "geo_v2"):
            gid = "geo_v2/" + name.split(" ", 1)[1].replace(" ", "")
            graphs[gid] = gd
            shapes.append({"gid": gid, "set": "geo_v2 training", "label": name})
    sch_split = os.path.join(SCHEMES_DIR, "formatted_all_new__train.json")
    if os.path.exists(sch_split):
        sm = jload(os.path.join(SCHEMES_DIR, "schemes_manifest.json"))
        rg = sm.get("row_gid", {})
        rg = rg.get("train", rg) if isinstance(rg, dict) else rg
        def tag(i):
            gid_ = rg[i] if isinstance(rg, list) else rg.get(str(i))
            return (sm["graphs"].get(str(gid_)) or {}).get("scheme", "") if gid_ is not None else ""
        for name, gd in load_training(warn, sch_split, "schemes", tag):
            gid = "schemes/" + name.split(" ", 1)[1].split(" [")[0].replace(" ", "")
            graphs[gid] = gd
            shapes.append({"gid": gid, "set": "schemes training", "label": name})

    # ---- accuracy printout
    names = {k: n for k, n, _, _, _ in MODELS}
    geo_acc = {}
    for e in entries:
        if e["group"] in ("held-out floor plans (geo_test)", "geo_scale test graphs", "thin test graphs (geo_thin_scale)",
                          "constraint test graphs (geo_scale_constraints)", "SBM set A (n60_v3 test graphs)"):
            setname = "geo_test" if e["graph"].startswith("geo_test") else e["graph"].rsplit("/", 1)[0]
            for k, r in e["res"].items():
                a = geo_acc.setdefault((setname, k), [0, 0, 0])
                a[0] += sum(v[0] for v in r["s"].values()); a[1] += len(r["s"]); a[2] += 1
            continue
        nt = len(graphs[e["graph"]]["tasks"])
        print(f"== {e['label']}  ({nt} tasks in graph file)")
        for k, _, _, _, _ in MODELS:
            if k not in e["res"]:
                continue
            s = e["res"][k]["s"]
            c = sum(v[0] for v in s.values())
            print(f"   {names[k]:26s} loaded {len(s):3d}  correct {c:3d}/{len(s):<3d} = {100 * c / max(1, len(s)):5.1f}%")
    print("== geo test sets (all graph files of the set pooled)")
    for (setname, k), (c, n, nf) in geo_acc.items():
        print(f"   {setname:20s} {names[k]:26s} nG={nf}  correct {c:3d}/{n:<3d} = {100 * c / max(1, n):5.1f}%")
    for w in warn:
        print("WARNING:", w)

    # ---- shape checks
    tm = [g["meas"] for _, g in train]
    print(f"== shapes: training nG={len(train)} (sizes {sorted(Counter(m['regions'] for m in tm).items())}), "
          f"geo_test nG={sum(s['set'] == 'held-out' for s in shapes)}, geo_scale nG={sum(s['set'] == 'geo_scale' for s in shapes)}")
    for hk in ("data/hospital_v4", "data/hospital_v3"):
        m = graphs[hk]["meas"]
        print(f"   {hk}: " + ", ".join(f"{k}={m[k]:.4g}" for k in
              ("regions", "diameter", "diam_over_regions", "nb3_mean", "reg_deg_max", "share_on_cycle", "cycles", "reg_deg1_share")))
    thm = [g["meas"] for _, g in thin]
    print(f"== shapes: thin training nG={len(thin)} (sizes {sorted(Counter(m['regions'] for m in thm).items())}), "
          f"thin test nG={sum(s['set'] == 'thin test' for s in shapes)}")
    for k in ("diam_over_regions", "nb3_mean", "share_on_cycle", "reg_deg_max", "reg_deg1_share", "diameter"):
        for lab, ms in (("training", tm), ("thin    ", thm)):
            xs = [m[k] for m in ms]
            print(f"   {lab} {k:18s} min {min(xs):.4g}  median {statistics.median(xs):.4g}  max {max(xs):.4g}")
    rank = hospital_like(train, graphs["data/hospital_v4"]["meas"])
    print("   most hospital-like training graphs (z-distance over " + ", ".join(Z_KEYS) + "):")
    for d, name, g in rank[:5]:
        m = g["meas"]
        print(f"     {name}  dist {d:.3f}  regions {m['regions']}  " + "  ".join(f"{k} {m[k]:.3g}" for k in Z_KEYS))

    data = {"models": [{"key": k, "name": n, "run": r, "color": c, "on": d} for k, n, r, c, d in MODELS],
            "graphs": graphs, "entries": entries, "shapes": shapes, "zkeys": Z_KEYS}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    side = os.path.join(os.path.dirname(OUT), "hospital_viz_data.js")
    if len(blob) > 25e6:  # too large to inline: training data goes into a sibling script
        tr_ids = [s["gid"] for s in shapes if s["set"].endswith("training")]
        tr = {gid: graphs.pop(gid) for gid in tr_ids}
        blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
        with open(side, "w") as f:
            f.write("window.HOSPITAL_VIZ_TRAIN = " + json.dumps(tr, separators=(",", ":")) + ";\n")
        html = HTML.replace("/*__DATA__*/", blob).replace("<!--__SIDE__-->", '<script src="hospital_viz_data.js"></script>')
        print(f"wrote {os.path.relpath(side, ROOT)} ({os.path.getsize(side) / 1e6:.2f} MB)")
    else:
        html = HTML.replace("/*__DATA__*/", blob).replace("<!--__SIDE__-->", "")
        if os.path.exists(side):
            os.remove(side)
    with open(OUT, "w") as f:
        f.write(html)
    print(f"wrote {os.path.relpath(OUT, ROOT)} ({os.path.getsize(OUT) / 1e6:.2f} MB), "
          f"{len(entries)} file entries, {len(graphs)} graphs inline")


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hospital Rollout Viewer</title>
<style>
:root{--bg:#fafafa;--panel:#fff;--ink:#1d1d1f;--muted:#666;--line:#ddd;--sel:#fff4c2;--bad:#d62728;--ok:#2a9d3a}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--ink);font:13px/1.35 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
#top{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center;padding:6px 10px;border-bottom:1px solid var(--line);background:var(--panel)}
#top label{white-space:nowrap}
#top select{max-width:420px}
.sw{display:inline-block;width:11px;height:11px;border-radius:2px;vertical-align:-1px;margin-right:3px}
#main{display:grid;grid-template-columns:minmax(260px,330px) 1fr minmax(320px,440px);height:calc(100% - 44px)}
#left,#right{overflow:auto;background:var(--panel);border-right:1px solid var(--line)}
#right{border-right:0;border-left:1px solid var(--line);padding:8px}
#center{position:relative;overflow:hidden;display:flex;flex-direction:column}
#filters{padding:6px 8px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--panel);z-index:2}
#filters input[type=number]{width:44px}
#acchead{font-size:12px;color:var(--muted);margin-top:4px}
.trow{padding:4px 8px;border-bottom:1px solid #eee;cursor:pointer;display:grid;grid-template-columns:30px 28px 1fr auto;gap:4px;align-items:start}
.trow:hover{background:#f3f6fb}
.trow.sel{background:var(--sel)}
.trow .tx{overflow:hidden;text-overflow:ellipsis;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;font-size:12px}
.trow .id{font-weight:600}
.trow .hp{color:var(--muted);font-size:12px}
.mk{display:inline-block;width:15px;height:15px;line-height:13px;text-align:center;font-size:11px;font-weight:700;border:2px solid;border-radius:3px;margin-left:2px}
.mk.p{color:var(--ok)}.mk.f{color:#fff;background:var(--bad)}.mk.n{color:#bbb}
#taskbar{padding:6px 10px;border-bottom:1px solid var(--line);background:var(--panel);min-height:44px}
#taskbar .t{font-weight:600}
#svgwrap{flex:1;position:relative}
svg{width:100%;height:100%;display:block;cursor:grab;background:#fff}
svg.drag{cursor:grabbing}
#legend{position:absolute;left:8px;bottom:8px;background:rgba(255,255,255,.93);border:1px solid var(--line);border-radius:4px;padding:5px 8px;font-size:11.5px;max-width:330px}
#tip{position:fixed;pointer-events:none;background:#fff;border:1px solid #999;border-radius:4px;padding:6px 8px;font-size:12px;box-shadow:0 2px 6px rgba(0,0,0,.15);display:none;z-index:10;max-width:340px}
#info{position:absolute;right:8px;top:8px;background:rgba(255,255,255,.95);border:1px solid var(--line);border-radius:4px;padding:6px 8px;font-size:12px;max-width:300px;display:none}
#zoombtns{position:absolute;right:8px;bottom:8px}
#zoombtns button{width:30px;height:26px}
.card{border:1px solid var(--line);border-left:6px solid;border-radius:4px;padding:6px 8px;margin-bottom:8px;background:#fff}
.card h3{margin:0 0 4px;font-size:13.5px;display:flex;justify-content:space-between;gap:6px}
.badge{font-size:11px;font-weight:700;padding:1px 6px;border-radius:3px;color:#fff}
.badge.p{background:var(--ok)}.badge.f{background:var(--bad)}
.kv{font-size:12px;margin:2px 0}.kv b{font-weight:600}
.chips{margin:4px 0;line-height:1.9}
.chip{display:inline-block;padding:0 5px;border:1px solid #bbb;border-radius:10px;font-size:11.5px;cursor:pointer;background:#f7f7f7}
.chip:hover{background:#fff4c2}
.chip.inv{border-color:var(--bad);color:var(--bad);text-decoration:line-through;cursor:default}
.chip.st{border-color:#2a9d3a}.chip.gl{border-color:#000;font-weight:600}
.arr{color:#999;font-size:11px;margin:0 1px}.arr.bad{color:var(--bad);font-weight:700}
pre.raw{max-height:180px;overflow:auto;background:#f6f6f6;border:1px solid #e3e3e3;padding:5px;font-size:11.5px;white-space:pre-wrap;word-break:break-word;margin:4px 0 0}
pre.raw mark{background:#dfeaff;color:inherit;padding:0 1px;border-radius:2px}
table.acc{border-collapse:collapse;font-size:12px;margin:6px 0 10px;width:100%}
table.acc th,table.acc td{border:1px solid #ddd;padding:3px 5px;text-align:right}
table.acc th:first-child,table.acc td:first-child{text-align:left}
.muted{color:var(--muted)}
h4{margin:6px 0 2px;font-size:13px}
#views label{margin-right:6px}
.hide{display:none!important}
#shapesC,#cmpC{flex:1;display:flex;flex-direction:column;min-height:0}
#shapebar,#cmpbar{padding:6px 10px;border-bottom:1px solid var(--line);background:var(--panel);display:flex;flex-wrap:wrap;gap:4px 14px;align-items:center}
#ssvgwrap{flex:1;position:relative;min-height:0}
#cmpPanels{flex:1;display:grid;grid-template-columns:1fr 1fr;gap:4px;min-height:240px}
.cpanel{position:relative;border:1px solid var(--line);background:#fff;display:flex;flex-direction:column;min-height:0}
.cpanel .ttl{padding:3px 6px;font-size:12px;border-bottom:1px solid #eee;background:#fafafa}
.cpanel svg{flex:1;cursor:default}
#cmpTable{max-height:42%;overflow:auto;border-top:1px solid var(--line);background:#fff;padding:4px 8px}
#likeL{padding:6px 8px}
.lrow{cursor:pointer}.lrow:hover{background:#f3f6fb}.lrow.sel{background:var(--sel)}
table.like{border-collapse:collapse;font-size:11.5px;width:100%}
table.like th,table.like td{border-bottom:1px solid #eee;padding:2px 3px;text-align:right}
table.like th:nth-child(2),table.like td:nth-child(2){text-align:left}
.ext{font-size:12px;margin:4px 0 8px}
.trrow{padding:3px 4px;border-bottom:1px solid #eee;cursor:pointer;font-size:12px}.trrow:hover{background:#f3f6fb}.trrow.sel{background:var(--sel)}
button.lnk{font-size:12px;margin:3px 4px 3px 0}
</style></head>
<body>
<div id="top">
  <span id="views"><b>View</b>
    <label><input type="radio" name="view" value="tasks" checked> Tasks</label>
    <label><input type="radio" name="view" value="summary"> Summary</label>
    <label><input type="radio" name="view" value="shapes"> Shapes</label>
    <label><input type="radio" name="view" value="compare"> Compare</label></span>
  <label class="tv">File <select id="fsel"></select></label>
  <span id="mchk" class="tv"></span>
  <label class="tv">Labels <select id="lab"><option value="auto">auto (all up to 150 regions)</option><option value="all">all labels</option><option value="route">route labels only</option></select></label>
</div>
<div id="main">
  <div id="left">
   <div id="likeL" class="hide"></div>
   <div id="tasksL">
    <div id="filters">
      <div><label><input type="radio" name="flt" value="all" checked> all</label>
      <label><input type="radio" name="flt" value="any"> failed by any</label>
      <label><input type="radio" name="flt" value="every"> failed by all</label></div>
      <div>hops <input type="number" id="hmin" min="0"> to <input type="number" id="hmax" min="0"> <span id="tcount" class="muted"></span></div>
      <div id="acchead"></div>
    </div>
    <div id="tlist"></div>
   </div>
  </div>
  <div id="center">
   <div id="tasksC" style="display:flex;flex-direction:column;flex:1;min-height:0">
    <div id="taskbar"></div>
    <div id="svgwrap"><svg id="svg" xmlns="http://www.w3.org/2000/svg"></svg>
      <div id="legend"></div><div id="info"></div>
      <div id="zoombtns"><button id="zin" title="zoom in">+</button><button id="zout" title="zoom out">&minus;</button><button id="zfit" title="fit">fit</button></div>
    </div>
   </div>
   <div id="shapesC" class="hide">
    <div id="shapebar">
      <label>X <select id="sx"></select></label> <label><input type="checkbox" id="slogx"> log</label>
      <label>Y <select id="sy"></select></label> <label><input type="checkbox" id="slogy"> log</label>
      <span id="ssets"></span>
    </div>
    <div id="ssvgwrap"><svg id="ssvg" xmlns="http://www.w3.org/2000/svg"></svg></div>
   </div>
   <div id="cmpC" class="hide">
    <div id="cmpbar">
      <label>Left <select id="cleft"><option value="data/hospital_v4">hospital_v4</option><option value="data/hospital_v3">hospital_v3</option></select></label>
      <label><input type="checkbox" id="cobj"> show objects</label>
      <label><input type="checkbox" id="clab" checked> labels up to 60 regions</label>
      <span class="muted" style="font-size:11.5px"><span style="color:#2b6cb0">&#9644;</span> edge on a cycle &nbsp;<span style="color:#aaa">&#9476;</span> bridge &nbsp;&#9633; dead end &nbsp;<span style="color:#e6550d">&#9711;</span> periphery (eccentricity = diameter)</span>
    </div>
    <div id="cmpPanels">
      <div class="cpanel"><div class="ttl" id="cLt"></div><svg id="cL" xmlns="http://www.w3.org/2000/svg"></svg></div>
      <div class="cpanel"><div class="ttl" id="cRt"></div><svg id="cR" xmlns="http://www.w3.org/2000/svg"></svg></div>
    </div>
    <div id="cmpTable"></div>
   </div>
  </div>
  <div id="right"></div>
</div>
<div id="tip"></div>
<script type="application/json" id="data">/*__DATA__*/</script>
<!--__SIDE__-->
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
if (typeof window !== "undefined" && window.HOSPITAL_VIZ_TRAIN) Object.assign(D.graphs, window.HOSPITAL_VIZ_TRAIN);
const MODELS = D.models;
const MBY = Object.fromEntries(MODELS.map(m => [m.key, m]));
const st = {entry: 0, shown: new Set(MODELS.filter(m => m.on).map(m => m.key)), task: null,
            flt: "all", hmin: null, hmax: null, summary: false, labels: "auto", hl: null, pinned: null, vb: null,
            view: "tasks", sel: null, sx: "regions", sy: "diam_over_regions", logx: false, logy: false,
            sets: new Set(["training", "thin training", "geo_v2 training", "schemes training", "held-out", "geo_scale", "thin test", "constraints", "sbm_a", "hospital"]), likeSize: "all", likePool: "training", left: "data/hospital_v4",
            cobj: false, clab: true, ctask: null};
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const pct = (k, n) => n ? (100 * k / n).toFixed(1) + "%" : "n/a";

// ---------- derived graph structures (cached per graph id)
const GC = {};
function G() { return GG(D.entries[st.entry].graph); }
function GG(gid) {
  if (GC[gid]) return GC[gid];
  const g = D.graphs[gid];
  g.regions.forEach(r => { if (!r.objs) r.objs = []; if (!r.props) r.props = {}; });
  if (g.compact) g.objects.forEach(o => { const r = g.regions.find(x => x.n === o.r); if (r) r.objs.push(o.n); });
  g.compact = false;
  const idx = {}; g.regions.forEach((r, i) => idx[r.n] = i);
  const adj = g.regions.map(() => []);
  const eset = new Set();
  g.edges.forEach(([a, b]) => { adj[a].push(b); adj[b].push(a); eset.add(a + "," + b); eset.add(b + "," + a); });
  const xs = g.regions.map(r => r.x).concat(g.objects.map(o => o.x));
  const ys = g.regions.map(r => r.y).concat(g.objects.map(o => o.y));
  const box = {x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys)};
  const names = g.regions.map(r => r.n).slice().sort((a, b) => b.length - a.length);
  const re = new RegExp("(?<![A-Za-z0-9_])(" + names.map(n => n.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")(?![A-Za-z0-9_])", "g");
  GC[gid] = {g, idx, adj, eset, box, re, objIdx: Object.fromEntries(g.objects.map(o => [o.n, o])), peri: new Set(g.peri || [])};
  return GC[gid];
}
function bfs(src, gc) {
  const {adj} = gc || G(); const d = adj.map(() => Infinity); d[src] = 0; const q = [src];
  while (q.length) { const u = q.shift(); for (const v of adj[u]) if (d[v] === Infinity) { d[v] = d[u] + 1; q.push(v); } }
  return d;
}
const E = () => D.entries[st.entry];
const shownModels = () => MODELS.filter(m => st.shown.has(m.key));
const sample = (mk, idx) => { const r = E().res[mk]; return r ? r.s[idx] : undefined; };

// ---------- controls
function initControls() {
  const fs = $("fsel"); let grp = null, og = null;
  D.entries.forEach((e, i) => {
    if (e.group !== grp) { og = document.createElement("optgroup"); og.label = e.group; fs.appendChild(og); grp = e.group; }
    const o = document.createElement("option"); o.value = i; o.textContent = e.label; og.appendChild(o);
  });
  fs.onchange = () => { st.entry = +fs.value; st.task = null; st.hl = null; st.pinned = null; st.vb = null; renderAll(); };
  $("mchk").innerHTML = MODELS.map(m => `<label><input type="checkbox" data-m="${m.key}" ${m.on ? "checked" : ""}> <span class="sw" style="background:${m.color}"></span>${esc(m.name)}</label>`).join(" ");
  $("mchk").querySelectorAll("input").forEach(c => c.onchange = () => { c.checked ? st.shown.add(c.dataset.m) : st.shown.delete(c.dataset.m); renderAll(); });
  document.querySelectorAll("input[name=flt]").forEach(r => r.onchange = () => { st.flt = r.value; renderList(); });
  $("hmin").oninput = () => { st.hmin = $("hmin").value === "" ? null : +$("hmin").value; renderList(); };
  $("hmax").oninput = () => { st.hmax = $("hmax").value === "" ? null : +$("hmax").value; renderList(); };
  document.querySelectorAll("input[name=view]").forEach(r => r.onchange = () => setView(r.value));
  $("lab").onchange = () => { st.labels = $("lab").value; drawGraph(); };
  initShapeControls();
  document.addEventListener("keydown", ev => {
    if (ev.key !== "ArrowDown" && ev.key !== "ArrowUp") return;
    if (st.view === "shapes" || st.view === "compare") return;
    const t = ev.target; if (t && (t.tagName === "SELECT" || (t.tagName === "INPUT" && t.type === "number"))) return;
    const vis = filteredTasks(); if (!vis.length) return;
    ev.preventDefault();
    let i = vis.findIndex(t => t.idx === st.task);
    i = i < 0 ? 0 : Math.max(0, Math.min(vis.length - 1, i + (ev.key === "ArrowDown" ? 1 : -1)));
    selectTask(vis[i].idx, true);
  });
  $("zin").onclick = () => zoomBy(0.75); $("zout").onclick = () => zoomBy(1 / 0.75); $("zfit").onclick = () => { st.vb = null; drawGraph(); };
  initPanZoom();
}

function failed(mk, idx) { const s = sample(mk, idx); return s ? !s[0] : null; }
function filteredTasks() {
  const ms = shownModels().filter(m => E().res[m.key]);
  return G().g.tasks.filter(t => {
    if (st.hmin !== null && t.hops < st.hmin) return false;
    if (st.hmax !== null && t.hops > st.hmax) return false;
    const fl = ms.map(m => failed(m.key, t.idx)).filter(v => v !== null);
    if (st.flt === "any") return fl.some(v => v);
    if (st.flt === "every") return fl.length > 0 && fl.every(v => v);
    return true;
  });
}
function renderList() {
  const ts = filteredTasks(), ms = shownModels();
  const nAll = G().g.tasks.length;
  $("tcount").textContent = `${ts.length} of ${nAll} tasks`;
  $("acchead").innerHTML = ms.map(m => {
    const r = E().res[m.key]; if (!r) return `<div><span class="sw" style="background:${m.color}"></span>${esc(m.name)}: no results</div>`;
    const v = Object.values(r.s); const k = v.filter(s => s[0]).length;
    return `<div><span class="sw" style="background:${m.color}"></span>${esc(m.name)}: ${pct(k, v.length)} (${k}/${v.length}, n = ${v.length})</div>`;
  }).join("");
  $("tlist").innerHTML = ts.map(t => {
    const marks = ms.map(m => { const s = sample(m.key, t.idx);
      if (!s) return `<span class="mk n" style="border-color:${m.color}" title="${esc(m.name)}: no result">&middot;</span>`;
      return s[0] ? `<span class="mk p" style="border-color:${m.color}" title="${esc(m.name)}: pass">&#10003;</span>`
                  : `<span class="mk f" style="border-color:${m.color}" title="${esc(m.name)}: fail (${esc(s[1])})">&#10007;</span>`; }).join("");
    return `<div class="trow${t.idx === st.task ? " sel" : ""}" data-i="${t.idx}"><span class="id">#${t.idx}</span><span class="hp">${t.hops}h</span><span class="tx" title="${esc(t.text)}">${esc(t.text)}</span><span>${marks}</span></div>`;
  }).join("") || `<div class="muted" style="padding:8px">No task matches the filter.</div>`;
  $("tlist").querySelectorAll(".trow").forEach(r => r.onclick = () => selectTask(+r.dataset.i, false));
}
function selectTask(i, scroll) {
  st.task = i; st.hl = null; st.pinned = null;
  if (st.view !== "tasks") { setView("tasks"); }
  renderList(); drawGraph(); renderRight(); renderTaskbar();
  if (scroll) { const el = $("tlist").querySelector(`.trow[data-i="${i}"]`); if (el) el.scrollIntoView({block: "nearest"}); }
}

// ---------- pan / zoom (viewBox in svg units: x = metres, y = -metres)
function fitVB() {
  const {box} = G(); const pad = 3;
  const w = box.x1 - box.x0 + 2 * pad, h = box.y1 - box.y0 + 2 * pad;
  const el = $("svg"), W = el.clientWidth || 800, H = el.clientHeight || 600;
  const s = Math.max(w / W, h / H);
  const cx = (box.x0 + box.x1) / 2, cy = -(box.y0 + box.y1) / 2;
  return [cx - W * s / 2, cy - H * s / 2, W * s, H * s];
}
function zoomBy(f, px, py) {
  const vb = st.vb || fitVB(); const el = $("svg");
  const W = el.clientWidth, H = el.clientHeight;
  const ux = px === undefined ? 0.5 : px / W, uy = py === undefined ? 0.5 : py / H;
  const nx = vb[0] + ux * vb[2] * (1 - f), ny = vb[1] + uy * vb[3] * (1 - f);
  st.vb = [nx, ny, vb[2] * f, vb[3] * f]; drawGraph();
}
function initPanZoom() {
  const el = $("svg"); let drag = null;
  el.addEventListener("wheel", ev => { ev.preventDefault(); const r = el.getBoundingClientRect();
    zoomBy(ev.deltaY > 0 ? 1.15 : 1 / 1.15, ev.clientX - r.left, ev.clientY - r.top); }, {passive: false});
  el.addEventListener("mousedown", ev => { if (ev.button !== 0) return; drag = {x: ev.clientX, y: ev.clientY, vb: (st.vb || fitVB()).slice(), moved: false}; });
  window.addEventListener("mousemove", ev => { if (!drag) return;
    const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) { drag.moved = true; el.classList.add("drag"); }
    if (!drag.moved) return;
    const s = drag.vb[2] / el.clientWidth;
    st.vb = [drag.vb[0] - dx * s, drag.vb[1] - dy * s, drag.vb[2], drag.vb[3]]; drawGraph(); });
  window.addEventListener("mouseup", () => { if (drag && drag.moved) { el.dataset.justDragged = "1"; setTimeout(() => delete el.dataset.justDragged, 0); } drag = null; el.classList.remove("drag"); });
  window.addEventListener("resize", () => { drawGraph(); drawShapes(); drawCompare(); });
}

// ---------- summary counts
function summaryCounts() {
  const g = G().g, idx = G().idx; const endC = g.regions.map(() => 0), goalC = g.regions.map(() => 0);
  const endBy = g.regions.map(() => ({})), goalTasks = g.regions.map(() => new Set());
  for (const m of shownModels()) { const r = E().res[m.key]; if (!r) continue;
    for (const t of g.tasks) { const s = r.s[t.idx]; if (!s || s[0]) continue;
      const ex = s[2].filter(n => n in idx); if (ex.length) { const e = idx[ex[ex.length - 1]]; endC[e]++; endBy[e][m.name] = (endBy[e][m.name] || 0) + 1; }
      if (t.goal in idx) { goalC[idx[t.goal]]++; goalTasks[idx[t.goal]].add(t.idx); } } }
  return {endC, goalC, endBy, goalTasks};
}
function heat(v, mx) { // white -> red
  if (!v) return "#ffffff"; const u = Math.min(1, v / Math.max(1, mx));
  const r = 255, g = Math.round(235 - 190 * u), b = Math.round(225 - 200 * u); return `rgb(${r},${g},${b})`;
}

// ---------- graph drawing
function drawGraph() {
  if (st.view === "shapes" || st.view === "compare") return;
  const el = $("svg"); const {g, idx, adj, eset} = G(); const W = el.clientWidth || 800;
  const vb = st.vb || fitVB(); el.setAttribute("viewBox", vb.join(" "));
  const s = vb[2] / W; // metres per pixel
  const P = i => [g.regions[i].x, -g.regions[i].y];
  const t = st.task !== null && !st.summary ? g.tasks[st.task] : null;
  const out = [];
  out.push(`<defs>${MODELS.concat([{key: "ref", color: "#222"}]).map(m => `<marker id="ar-${m.key}" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="${3.2}" markerHeight="${3.2}" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="${m.color}"/></marker>`).join("")}<marker id="ar-bad" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="3.2" markerHeight="3.2" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#d62728"/></marker></defs>`);
  // edges
  for (const [a, b] of g.edges) { const [x1, y1] = P(a), [x2, y2] = P(b);
    out.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#c9c9c9" stroke-width="${2 * s}"/>`); }
  // routes
  const labelSet = new Set(); let SC = null;
  const routes = [];
  if (t) {
    routes.push({key: "ref", color: "#222", nodes: t.ref, w: 6, op: 0.18});
    for (const m of shownModels()) { const smp = sample(m.key, t.idx); if (smp) routes.push({key: m.key, color: m.color, nodes: smp[2], w: 3, op: 0.95}); }
    const nR = routes.length; const gap = 4.2 * s;
    routes.forEach((r, ri) => {
      const off = (ri - (nR - 1) / 2) * gap;
      const ex = r.nodes.filter(n => n in idx).map(n => idx[n]);
      ex.forEach(i => labelSet.add(i));
      for (let k = 0; k + 1 < ex.length; k++) {
        const a = ex[k], b = ex[k + 1]; if (a === b) continue;
        const [lo, hi] = g.regions[a].n < g.regions[b].n ? [a, b] : [b, a];
        const [lx, ly] = P(lo), [hx, hy] = P(hi); const L = Math.hypot(hx - lx, hy - ly) || 1;
        const nx = -(hy - ly) / L * off, ny = (hx - lx) / L * off;
        const [x1, y1] = P(a), [x2, y2] = P(b); const good = eset.has(a + "," + b);
        const mx = (x1 + x2) / 2 + nx, my = (y1 + y2) / 2 + ny;
        if (r.key === "ref") out.push(`<path d="M${x1 + nx},${y1 + ny} L${mx},${my} L${x2 + nx},${y2 + ny}" stroke="${r.color}" stroke-opacity="${r.op}" stroke-width="${7 * s}" fill="none" stroke-linecap="round"/>`);
        else out.push(`<path d="M${x1 + nx},${y1 + ny} L${mx},${my} L${x2 + nx},${y2 + ny}" stroke="${good ? r.color : "#d62728"}" stroke-width="${(good ? 2.6 : 2.2) * s}" fill="none" stroke-linecap="round" ${good ? "" : `stroke-dasharray="${5 * s},${3 * s}"`} marker-mid="url(#ar-${good ? r.key : "bad"})"><title>${esc(MBY[r.key].name)}: ${esc(g.regions[a].n)} -> ${esc(g.regions[b].n)}${good ? "" : " (not an edge)"}</title></path>`);
      }
    });
  }
  if (st.summary) SC = summaryCounts();
  const mxEnd = SC ? Math.max(1, ...SC.endC) : 1, mxGoal = SC ? Math.max(1, ...SC.goalC) : 1;
  // goal object
  if (t && t.gobj && G().objIdx[t.gobj] && idx[t.goal] !== undefined) { const o = G().objIdx[t.gobj]; const [gx, gy] = P(idx[t.goal]);
    out.push(`<line x1="${o.x}" y1="${-o.y}" x2="${gx}" y2="${gy}" stroke="#a0522d" stroke-dasharray="${2 * s},${2 * s}" stroke-width="${1.2 * s}"/>`);
    const q = 5 * s; out.push(`<path d="M${o.x},${-o.y - q} L${o.x + q},${-o.y} L${o.x},${-o.y + q} L${o.x - q},${-o.y} z" fill="#a0522d"><title>goal object ${esc(t.gobj)}</title></path>`);
    out.push(`<text x="${o.x + 7 * s}" y="${-o.y + 4 * s}" font-size="${11 * s}" fill="#a0522d" font-style="italic">${esc(t.gobj)}</text>`); }
  // end markers
  if (t) { const ends = {}; for (const m of shownModels()) { const smp = sample(m.key, t.idx); if (!smp) continue;
      const ex = smp[2].filter(n => n in idx); if (!ex.length) continue; const e = idx[ex[ex.length - 1]]; (ends[e] = ends[e] || []).push(m); }
    for (const e in ends) ends[e].forEach((m, k) => { const [x, y] = P(+e);
      out.push(`<circle cx="${x}" cy="${y}" r="${(12 + 3.5 * k) * s}" fill="none" stroke="${m.color}" stroke-width="${2.6 * s}"><title>${esc(m.name)} route ends here</title></circle>`); }); }
  // nodes
  const lab = new Set(labelSet);
  if (t) [t.init, t.goal, t.via, t.avoid].forEach(n => { if (n in idx) lab.add(idx[n]); });
  if (st.hl !== null) lab.add(st.hl); if (st.pinned !== null) lab.add(st.pinned);
  g.regions.forEach((r, i) => {
    const [x, y] = P(i); const deg = adj[i].length; const rad = 5.5 * s;
    let fill = "#4a6fa5", stroke = "#fff", sw = 1.2 * s;
    if (SC) { fill = heat(SC.endC[i], mxEnd); stroke = "#555"; sw = 1 * s; }
    if (SC && SC.goalC[i]) out.push(`<circle cx="${x}" cy="${y}" r="${rad + (3 + 1.5 * Math.min(8, SC.goalC[i] * 8 / mxGoal)) * s}" fill="none" stroke="#111" stroke-width="${(1.5 + 4 * SC.goalC[i] / mxGoal) * s}" stroke-opacity="0.75"/>`);
    if (t && r.n === t.init) out.push(`<circle cx="${x}" cy="${y}" r="${10 * s}" fill="#2a9d3a" opacity="0.9"/>`);
    if (t && r.n === t.goal) out.push(`<circle cx="${x}" cy="${y}" r="${10 * s}" fill="#ffd23f" stroke="#000" stroke-width="${2 * s}"/>`);
    if (t && r.n === t.via) out.push(`<circle cx="${x}" cy="${y}" r="${10 * s}" fill="none" stroke="#9b59b6" stroke-width="${2.5 * s}" stroke-dasharray="${3 * s},${2 * s}"/>`);
    if (SC && G().peri.has(i)) { const q = 9.5 * s; out.push(`<path d="M${x},${y - q - 4 * s} L${x + q * 0.8},${y - q + 3 * s} L${x - q * 0.8},${y - q + 3 * s} z" fill="#e6550d"><title>periphery region (eccentricity = diameter)</title></path>`); }
    if (st.hl === i || st.pinned === i) out.push(`<circle cx="${x}" cy="${y}" r="${16 * s}" fill="#ffeb3b" fill-opacity="0.55" stroke="#f0a500" stroke-width="${2 * s}"/>`);
    const shape = deg === 1
      ? `<rect x="${x - rad}" y="${y - rad}" width="${2 * rad}" height="${2 * rad}" fill="${SC ? fill : "#fff"}" stroke="${SC ? "#555" : "#4a6fa5"}" stroke-width="${2 * s}"/>`
      : `<circle cx="${x}" cy="${y}" r="${rad}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`;
    out.push(`<g class="nd" data-i="${i}" style="cursor:pointer">${shape}<circle cx="${x}" cy="${y}" r="${rad * 2}" fill="transparent"/></g>`);
    if (t && r.n === t.avoid) { const q = 9 * s; out.push(`<path d="M${x - q},${y - q} L${x + q},${y + q} M${x - q},${y + q} L${x + q},${y - q}" stroke="#000" stroke-width="${3 * s}"/>`); }
    if (t && (r.n === t.init || r.n === t.goal || r.n === t.via || r.n === t.avoid)) {
      const tag = r.n === t.init ? "START" : r.n === t.goal ? "GOAL" : r.n === t.via ? "VIA" : "AVOID";
      out.push(`<text x="${x}" y="${y - 13 * s}" font-size="${10 * s}" font-weight="700" text-anchor="middle" fill="#000" stroke="#fff" stroke-width="${3 * s}" paint-order="stroke">${tag}</text>`);
    }
    if (st.labels === "all" || (st.labels === "auto" && g.regions.length <= 150) || lab.has(i) || (SC && (SC.endC[i] || SC.goalC[i])))
      out.push(`<text x="${x + 7 * s}" y="${y + 3.5 * s}" font-size="${10.5 * s}" fill="#222" stroke="#fff" stroke-width="${2.5 * s}" paint-order="stroke" pointer-events="none">${esc(r.n)}</text>`);
  });
  el.innerHTML = out.join("");
  el.querySelectorAll(".nd").forEach(n => {
    const i = +n.dataset.i;
    n.onmouseenter = ev => showTip(ev, i, SC); n.onmousemove = ev => moveTip(ev); n.onmouseleave = () => { $("tip").style.display = "none"; };
    n.onclick = () => { if (el.dataset.justDragged) return; st.pinned = st.pinned === i ? null : i; drawGraph(); showInfo(); };
  });
  drawLegend();
}
function regionHTML(i, SC) {
  const {g, adj} = G(); const r = g.regions[i];
  const props = Object.entries(r.props || {}).map(([k, v]) => v > 1 ? `${k} x${v}` : k).join(", ");
  let h = `<b>${esc(r.n)}</b>`;
  if (r.alt) h += `<br>${esc(r.altKind)}: <b>${esc(r.alt)}</b>`;
  h += `<br>zone: ${esc(r.zone || "n/a")}${r.area ? ` &middot; ${r.area} m&sup2;` : ""}<br>degree: ${adj[i].length}${adj[i].length === 1 ? " (dead end)" : ""}${G().peri.has(i) ? " &middot; periphery" : ""}`;
  h += `<br>objects in graph: ${r.objs.length ? esc(r.objs.join(", ")) : "none"}`;
  if (props) h += `<br>props seen in sim: ${esc(props)}`;
  if (SC) { const by = Object.entries(SC.endBy[i]).map(([k, v]) => `${esc(k)} ${v}`).join(", ");
    h += `<hr style="margin:3px 0">wrong routes ending here: <b>${SC.endC[i]}</b>${by ? ` (${by})` : ""}<br>failed rollouts with this goal: <b>${SC.goalC[i]}</b> over ${SC.goalTasks[i].size} task(s)`; }
  return h;
}
function showTip(ev, i, SC) { const tp = $("tip"); tp.innerHTML = regionHTML(i, SC); tp.style.display = "block"; moveTip(ev); }
function moveTip(ev) { const tp = $("tip"); tp.style.left = Math.min(window.innerWidth - tp.offsetWidth - 8, ev.clientX + 14) + "px"; tp.style.top = (ev.clientY + 12) + "px"; }
function showInfo() { const b = $("info"); if (st.pinned === null) { b.style.display = "none"; return; }
  b.innerHTML = regionHTML(st.pinned, st.summary ? summaryCounts() : null) + `<div class="muted" style="margin-top:3px">click the region again to unpin</div>`; b.style.display = "block"; }
function drawLegend() {
  const ms = shownModels();
  let h = st.summary
    ? `<b>Summary</b>: fill = wrong routes ending at the region (white 0 &rarr; red max); black ring width = failed rollouts whose goal is the region. Square = dead end (degree 1). <span style="color:#e6550d">&#9650;</span> = periphery region (eccentricity = diameter).`
    : `<span style="color:#2a9d3a">&#9679;</span> start &nbsp;<span style="color:#d4a800">&#9679;</span> goal &nbsp;<span style="color:#9b59b6">&#9711;</span> via &nbsp;&#10005; avoid &nbsp;<span style="color:#a0522d">&#9670;</span> goal object &nbsp;&#9633; dead end<br>
       <span style="display:inline-block;width:22px;height:6px;background:#222;opacity:.25;vertical-align:middle"></span> reference route &nbsp; <span style="color:#d62728">- - &rarr;</span> step that is not an edge<br>` +
      ms.map(m => `<span class="sw" style="background:${m.color}"></span>${esc(m.name)}`).join(" &nbsp;") + `<br>coloured ring = region where that model's route ends`;
  $("legend").innerHTML = h;
}

// ---------- task bar and right panel
function renderTaskbar() {
  const tb = $("taskbar");
  if (st.summary) { tb.innerHTML = `<span class="t">Summary: ${esc(E().label)}</span> <span class="muted">(${G().g.tasks.length} tasks, models shown: ${shownModels().map(m => esc(m.name)).join(", ") || "none"})</span>`; return; }
  if (st.task === null) { tb.innerHTML = `<span class="muted">Select a task on the left (up/down keys move through the list).</span>`; return; }
  const t = G().g.tasks[st.task];
  tb.innerHTML = `<span class="t">#${t.idx}</span> &middot; reference ${t.hops} hops${t.refNote ? ` (${esc(t.refNote)})` : ""} &middot; ${esc(t.text)}<br><span class="muted">start <b>${esc(t.init)}</b> &rarr; goal <b>${esc(t.goal)}</b>${t.gobj ? ` (object ${esc(t.gobj)})` : ""}${t.via ? ` &middot; via <b>${esc(t.via)}</b>` : ""}${t.avoid ? ` &middot; avoid <b>${esc(t.avoid)}</b>` : ""}</span>`;
}
function renderRight() {
  const R = $("right");
  if (st.summary) { R.innerHTML = summaryTables(); return; }
  if (st.task === null) { R.innerHTML = `<div class="muted">No task selected.</div>` + summaryTables(); return; }
  const {g, idx, eset} = G(); const t = g.tasks[st.task];
  const dGoal = t.goal in idx ? bfs(idx[t.goal]) : null;
  R.innerHTML = shownModels().map(m => {
    const smp = sample(m.key, t.idx);
    if (!smp) return `<div class="card" style="border-left-color:${m.color}"><h3><span>${esc(m.name)}</span></h3><div class="muted">no result for this file</div></div>`;
    const [ok, fm, nodes, raw] = smp;
    const inv = nodes.filter(n => !(n in idx));
    let chips = "";
    nodes.forEach((n, k) => {
      if (k) { const a = nodes[k - 1]; const bad = (a in idx) && (n in idx) && !eset.has(idx[a] + "," + idx[n]);
        chips += `<span class="arr${bad ? " bad" : ""}" title="${bad ? "not an edge" : ""}">${bad ? "&#8696;" : "&rarr;"}</span>`; }
      const cls = !(n in idx) ? "chip inv" : n === t.init && k === 0 ? "chip st" : n === t.goal ? "chip gl" : "chip";
      chips += `<span class="${cls}" data-n="${esc(n)}">${esc(n)}</span>`;
    });
    const ex = nodes.filter(n => n in idx); const end = ex.length ? ex[ex.length - 1] : null;
    const dist = end === null || !dGoal ? "n/a (no region in route)" : dGoal[idx[end]] === Infinity ? "unreachable" : `${dGoal[idx[end]]} hops (ends at ${esc(end)})`;
    const badSteps = []; for (let k = 1; k < nodes.length; k++) { const a = nodes[k - 1], b = nodes[k]; if (a in idx && b in idx && !eset.has(idx[a] + "," + idx[b])) badSteps.push(`${a} -> ${b}`); }
    const hl = esc(raw).replace(G().re, "<mark>$1</mark>");
    return `<div class="card" style="border-left-color:${m.color}">
      <h3><span><span class="sw" style="background:${m.color}"></span>${esc(m.name)}</span><span class="badge ${ok ? "p" : "f"}">${ok ? "PASS" : "FAIL"}</span></h3>
      <div class="kv"><b>failure mode:</b> ${esc(fm)}</div>
      <div class="kv"><b>route length:</b> ${Math.max(0, nodes.length - 1)} hops (${nodes.length} names) vs reference ${t.hops} hops</div>
      <div class="kv"><b>end to goal:</b> ${dist}</div>
      ${inv.length ? `<div class="kv" style="color:#d62728"><b>invalid names (not regions):</b> ${esc(inv.join(", "))}</div>` : ""}
      ${badSteps.length ? `<div class="kv" style="color:#d62728"><b>steps that are not edges:</b> ${esc(badSteps.join("; "))}</div>` : ""}
      <div class="chips">${chips || '<span class="muted">no route parsed</span>'}</div>
      <div class="kv muted">raw generated text (stored answer; region names highlighted):</div>
      <pre class="raw">${hl || '<span class="muted">(empty)</span>'}</pre></div>`;
  }).join("") || `<div class="muted">No model shown. Tick a model at the top.</div>`;
  R.querySelectorAll(".chip:not(.inv)").forEach(c => {
    c.onclick = () => { const i = idx[c.dataset.n]; st.pinned = i; drawGraph(); showInfo(); };
    c.onmouseenter = () => { st.hl = idx[c.dataset.n]; drawGraph(); };
    c.onmouseleave = () => { st.hl = null; drawGraph(); };
  });
}
function summaryTables() {
  const e = E(), ms = shownModels(), tasks = G().g.tasks;
  const rows = ms.map(m => { const r = e.res[m.key]; if (!r) return {m, none: true};
    const v = tasks.map(t => r.s[t.idx]).filter(Boolean); return {m, k: v.filter(s => s[0]).length, n: v.length}; });
  const ns = [...new Set(rows.filter(r => !r.none).map(r => r.n))];
  let h = `<h4>Accuracy: ${esc(e.label)}</h4><table class="acc"><tr><th>model</th><th>accuracy (n = ${ns.join(" / ") || "0"} tasks)</th><th>correct</th></tr>` +
    rows.map(r => `<tr><td><span class="sw" style="background:${r.m.color}"></span>${esc(r.m.name)}</td>${r.none ? `<td colspan="2" class="muted">no results</td>` : `<td>${pct(r.k, r.n)}</td><td>${r.k}/${r.n}</td>`}</tr>`).join("") + `</table>`;
  if (e.sweep) {
    const groups = [[1, 3], [4, 6], [7, 9], [10, 12]];
    const gn = groups.map(([a, b]) => tasks.filter(t => t.hops >= a && t.hops <= b).length);
    h += `<h4>Accuracy by reference hops</h4><table class="acc"><tr><th>model</th>${groups.map(([a, b], j) => `<th>${a}-${b} hops<br><span class="muted">n = ${gn[j]}</span></th>`).join("")}</tr>` +
      ms.map(m => { const r = e.res[m.key];
        return `<tr><td><span class="sw" style="background:${m.color}"></span>${esc(m.name)}</td>` + groups.map(([a, b]) => {
          if (!r) return `<td class="muted">-</td>`; const v = tasks.filter(t => t.hops >= a && t.hops <= b).map(t => r.s[t.idx]).filter(Boolean);
          const k = v.filter(s => s[0]).length; return `<td title="${k}/${v.length}">${pct(k, v.length)}</td>`; }).join("") + `</tr>`; }).join("") + `</table>`;
  }
  const fmc = {}; ms.forEach(m => { const r = e.res[m.key]; if (!r) return; tasks.forEach(t => { const s = r.s[t.idx]; if (s && !s[0]) { fmc[m.name] = fmc[m.name] || {}; fmc[m.name][s[1]] = (fmc[m.name][s[1]] || 0) + 1; } }); });
  const modes = [...new Set(Object.values(fmc).flatMap(o => Object.keys(o)))].sort();
  if (modes.length) h += `<h4>Failure modes (count of failed tasks)</h4><table class="acc"><tr><th>model</th>${modes.map(x => `<th>${esc(x)}</th>`).join("")}</tr>` +
    ms.filter(m => e.res[m.key]).map(m => `<tr><td>${esc(m.name)}</td>${modes.map(x => `<td>${(fmc[m.name] || {})[x] || 0}</td>`).join("")}</tr>`).join("") + `</table>`;
  h += `<div class="muted" style="font-size:11.5px">Source files:<br>${ms.filter(m => e.res[m.key]).map(m => `${esc(m.name)}: ${esc(e.res[m.key].src)}`).join("<br>")}</div>`;
  return h;
}
// ================= graph shapes: Shapes scatter, Compare view, most hospital-like list
const MEAS = [["regions", "regions"], ["diameter", "diameter (hops)"], ["diam_over_regions", "diameter ÷ regions"],
  ["nb3_mean", "mean nodes within 3 hops"], ["reg_deg_max", "largest region degree"], ["share_on_cycle", "share of regions on a cycle"],
  ["reg_deg1_share", "dead-end share"], ["cycles", "independent cycles"]];
const MLAB = Object.fromEntries(MEAS);
const SETC = {training: "#9db0c8", "thin training": "#f2a65a", "geo_v2 training": "#c5c5c5", "schemes training": "#b9a3d6",
  "held-out": "#2ca02c", geo_scale: "#17a2b8", "thin test": "#8e44ad", constraints: "#8c564b", sbm_a: "#e377c2", hospital: "#d62728"};
const SETN = {training: "training floor plans (geo_v2_mix)", "thin training": "thin training floor plans (geo_v2_thin)",
  "geo_v2 training": "training floor plans (geo_v2, e22_grep)", "schemes training": "training floor plans (geo_v2_schemes, renamed geo_v2_mix)",
  "held-out": "held-out floor plans (geo_test)", geo_scale: "geo_scale test graphs", "thin test": "thin test graphs (geo_thin_scale n0040)",
  constraints: "constraint test graphs (geo_scale_constraints)", sbm_a: "SBM set A (n60_v3 test graphs)", hospital: "hospital"};
const isTr = set => set.endsWith("training");
const SH = D.shapes || [];
const SHBY = Object.fromEntries(SH.map(s => [s.gid, s]));
const meas = gid => D.graphs[gid].meas;
const fmtM = (k, v) => v === undefined || v === null ? "n/a" : Number.isInteger(v) ? String(v) : (+v).toFixed(k === "nb3_mean" ? 2 : 3);
const median = xs => { const a = xs.slice().sort((p, q) => p - q), n = a.length; return n ? (n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2) : NaN; };
const TRAIN = SH.filter(s => s.set === "training");
const TSIZES = [...new Set(TRAIN.map(s => meas(s.gid).regions))].sort((a, b) => a - b);
const ENTRY_OF = {}; D.entries.forEach((e, i) => { if (!(e.graph in ENTRY_OF)) ENTRY_OF[e.graph] = i; });
const ZK = D.zkeys || [];
const ZS = (() => { const mu = {}, sd = {}; ZK.forEach(k => { const xs = TRAIN.map(s => meas(s.gid)[k]); const m = xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
  mu[k] = m; sd[k] = Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, xs.length)) || 1; }); return {mu, sd}; })();
function hospDist(gid) { const h = meas("data/hospital_v4"), m = meas(gid); return Math.sqrt(ZK.reduce((a, k) => a + ((m[k] - h[k]) / ZS.sd[k]) ** 2, 0)); }
const THIN = SH.filter(s => s.set === "thin training");
const POOL = {training: TRAIN, "thin training": THIN, "geo_v2 training": SH.filter(s => s.set === "geo_v2 training"), "schemes training": SH.filter(s => s.set === "schemes training")};
const RANKS = Object.fromEntries(Object.entries(POOL).map(([p, arr]) => [p, arr.map(s => ({gid: s.gid, label: s.label, d: hospDist(s.gid)})).sort((a, b) => a.d - b.d)]));
const RANK = RANKS.training;
const labelOf = gid => (SHBY[gid] || {}).label || gid;

function setView(v) {
  st.view = v; st.summary = v === "summary";
  document.querySelectorAll("input[name=view]").forEach(r => r.checked = r.value === v);
  const tv = v === "tasks" || v === "summary";
  $("tasksL").classList.toggle("hide", !tv); $("likeL").classList.toggle("hide", tv);
  $("tasksC").classList.toggle("hide", !tv); $("shapesC").classList.toggle("hide", v !== "shapes"); $("cmpC").classList.toggle("hide", v !== "compare");
  document.querySelectorAll(".tv").forEach(e => e.classList.toggle("hide", !tv));
  if (!st.sel && RANK.length) st.sel = RANK[0].gid;
  $("tip").style.display = "none"; $("info").style.display = "none";
  renderAll();
}
function selectGraph(gid, view) { if (st.sel !== gid) st.ctask = null; st.sel = gid; if (view && view !== st.view) setView(view); else renderAll(); }
function openRollouts(gid) { const i = ENTRY_OF[gid]; if (i === undefined) return; st.entry = i; $("fsel").value = i; st.task = null; st.vb = null; st.pinned = null; setView("tasks"); }

function initShapeControls() {
  const opts = MEAS.map(([k, l]) => `<option value="${k}">${esc(l)}</option>`).join("");
  $("sx").innerHTML = opts; $("sy").innerHTML = opts; $("sx").value = st.sx; $("sy").value = st.sy;
  $("sx").onchange = () => { st.sx = $("sx").value; drawShapes(); };
  $("sy").onchange = () => { st.sy = $("sy").value; drawShapes(); };
  $("slogx").onchange = () => { st.logx = $("slogx").checked; drawShapes(); };
  $("slogy").onchange = () => { st.logy = $("slogy").checked; drawShapes(); };
  $("ssets").innerHTML = Object.keys(SETC).map(k => `<label><input type="checkbox" data-s="${k}" checked> <span class="sw" style="background:${SETC[k]}"></span>${esc(SETN[k])} (nG = ${SH.filter(s => s.set === k).length})</label>`).join(" ");
  $("ssets").querySelectorAll("input").forEach(c => c.onchange = () => { c.checked ? st.sets.add(c.dataset.s) : st.sets.delete(c.dataset.s); drawShapes(); });
  $("cleft").onchange = () => { st.left = $("cleft").value; drawCompare(); };
  $("cobj").onchange = () => { st.cobj = $("cobj").checked; drawCompare(); };
  $("clab").onchange = () => { st.clab = $("clab").checked; drawCompare(); };
  const ss = $("ssvg");
  ss.onmouseover = ev => { const g = ev.target && ev.target.dataset ? ev.target.dataset.g : null; if (!g) return; const tp = $("tip"); tp.innerHTML = shapeTip(g); tp.style.display = "block"; moveTip(ev); };
  ss.onmousemove = ev => { if ($("tip").style.display === "block") moveTip(ev); };
  ss.onmouseout = ev => { if (ev.target && ev.target.dataset && ev.target.dataset.g) $("tip").style.display = "none"; };
  ss.onclick = ev => { const g = ev.target && ev.target.dataset ? ev.target.dataset.g : null; if (g) selectGraph(g); };
}
function shapeTip(gid) {
  const s = SHBY[gid], m = meas(gid);
  return `<b>${esc(s.label)}</b><br><span class="muted">${esc(SETN[s.set])}</span><br>` + MEAS.map(([k, l]) => `${esc(l)}: <b>${fmtM(k, m[k])}</b>`).join("<br>") +
    `<br>objects: ${m.objects}` + (ZK.length ? `<br>z-distance to hospital_v4: ${hospDist(gid).toFixed(2)}` : "");
}
function ticks(a, b, n) {
  if (!(b > a)) return [a];
  const raw = (b - a) / n, step = 10 ** Math.floor(Math.log10(raw)), e = raw / step;
  const s = (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1) * step; const out = [];
  for (let v = Math.ceil(a / s) * s; v <= b + 1e-9; v += s) out.push(+v.toPrecision(10));
  return out;
}
function drawShapes() {
  if (st.view !== "shapes") return;
  const el = $("ssvg"), W = el.clientWidth || 900, H = el.clientHeight || 600;
  el.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const tx = v => st.logx ? Math.log10(Math.max(v, 1e-3)) : v, ty = v => st.logy ? Math.log10(Math.max(v, 1e-3)) : v;
  const pts = SH.filter(s => st.sets.has(s.set));
  if (!pts.length) { el.innerHTML = `<text x="20" y="30" font-size="13">No set is ticked.</text>`; return; }
  const xs = pts.map(s => tx(meas(s.gid)[st.sx])), ys = pts.map(s => ty(meas(s.gid)[st.sy]));
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (x1 === x0) { x0 -= 1; x1 += 1; } if (y1 === y0) { y0 -= 1; y1 += 1; }
  const px = (x1 - x0) * 0.05, py = (y1 - y0) * 0.06; x0 -= px; x1 += px; y0 -= py; y1 += py;
  const L = 64, R = 24, T = 18, B = 48;
  const X = v => L + (tx(v) - x0) / (x1 - x0) * (W - L - R), Y = v => H - B - (ty(v) - y0) / (y1 - y0) * (H - T - B);
  const out = [];
  const fx = v => st.logx ? 10 ** v : v, fy = v => st.logy ? 10 ** v : v;
  for (const v of ticks(x0, x1, 8)) { const xx = L + (v - x0) / (x1 - x0) * (W - L - R);
    out.push(`<line x1="${xx}" y1="${T}" x2="${xx}" y2="${H - B}" stroke="#eee"/><text x="${xx}" y="${H - B + 15}" font-size="11" text-anchor="middle" fill="#555">${+fx(v).toPrecision(3)}</text>`); }
  for (const v of ticks(y0, y1, 7)) { const yy = H - B - (v - y0) / (y1 - y0) * (H - T - B);
    out.push(`<line x1="${L}" y1="${yy}" x2="${W - R}" y2="${yy}" stroke="#eee"/><text x="${L - 6}" y="${yy + 4}" font-size="11" text-anchor="end" fill="#555">${+fy(v).toPrecision(3)}</text>`); }
  out.push(`<rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="none" stroke="#bbb"/>`);
  out.push(`<text x="${(L + W - R) / 2}" y="${H - 10}" font-size="12.5" text-anchor="middle">${esc(MLAB[st.sx])}${st.logx ? " (log scale)" : ""}</text>`);
  out.push(`<text transform="translate(15,${(T + H - B) / 2}) rotate(-90)" font-size="12.5" text-anchor="middle">${esc(MLAB[st.sy])}${st.logy ? " (log scale)" : ""}</text>`);
  for (const set of ["geo_v2 training", "schemes training", "training", "thin training", "geo_scale", "constraints", "held-out", "thin test", "sbm_a", "hospital"]) {
    if (!st.sets.has(set)) continue;
    for (const s of SH.filter(q => q.set === set)) {
      const m = meas(s.gid), cx = X(m[st.sx]), cy = Y(m[st.sy]), sel = s.gid === st.sel;
      if (set === "hospital") {
        out.push(`<circle cx="${cx}" cy="${cy}" r="10" fill="${SETC[set]}" stroke="#000" stroke-width="${sel ? 3 : 1.5}" data-g="${s.gid}" style="cursor:pointer"/>`);
        out.push(`<text x="${cx + 13}" y="${cy + 4}" font-size="13" font-weight="700" fill="${SETC[set]}" stroke="#fff" stroke-width="3" paint-order="stroke" pointer-events="none">${esc(s.label)}</text>`);
      } else {
        out.push(`<circle cx="${cx}" cy="${cy}" r="${sel ? 7 : isTr(set) ? 3.6 : 5}" fill="${SETC[set]}" fill-opacity="${isTr(set) ? 0.75 : 0.9}" stroke="${sel ? "#000" : "#fff"}" stroke-width="${sel ? 2.5 : 0.8}" data-g="${s.gid}" style="cursor:pointer"/>`);
      }
    }
  }
  if (st.sel && st.sets.has((SHBY[st.sel] || {}).set)) { const m = meas(st.sel);
    out.push(`<text x="${X(m[st.sx]) + 9}" y="${Y(m[st.sy]) - 8}" font-size="11.5" stroke="#fff" stroke-width="3" paint-order="stroke" pointer-events="none">${esc(labelOf(st.sel))}</text>`); }
  el.innerHTML = out.join("");
}
function graphButtons(gid) {
  let h = "";
  if (st.view !== "compare") h += `<button class="lnk" data-act="cmp">Compare with hospital</button>`;
  if (ENTRY_OF[gid] !== undefined) h += `<button class="lnk" data-act="roll">Open rollouts (Tasks view)</button>`;
  return h;
}
function bindButtons(el, gid) {
  el.querySelectorAll("button.lnk").forEach(b => b.onclick = () => { if (b.dataset.act === "cmp") selectGraph(gid, "compare"); else openRollouts(gid); });
}
function measTableHTML(gid) {
  const m = meas(gid), h = meas("data/hospital_v4"), n = m.regions;
  const same = TRAIN.filter(s => meas(s.gid).regions === n);
  let t = `<table class="acc"><tr><th>measure</th><th>this graph</th><th>hospital_v4</th><th>geo_v2_mix median<br><span class="muted">nG = ${TRAIN.length}</span></th>${same.length ? `<th>geo_v2_mix median, ${n} regions<br><span class="muted">nG = ${same.length}</span></th>` : ""}${THIN.length ? `<th>geo_v2_thin median<br><span class="muted">nG = ${THIN.length}</span></th>` : ""}</tr>`;
  for (const [k, l] of MEAS) t += `<tr><td>${esc(l)}</td><td>${fmtM(k, m[k])}</td><td>${fmtM(k, h[k])}</td><td>${fmtM(k, median(TRAIN.map(s => meas(s.gid)[k])))}</td>${same.length ? `<td>${fmtM(k, median(same.map(s => meas(s.gid)[k])))}</td>` : ""}${THIN.length ? `<td>${fmtM(k, median(THIN.map(s => meas(s.gid)[k])))}</td>` : ""}</tr>`;
  return t + `</table>`;
}
function renderShapeRight() {
  const R = $("right"), gid = st.sel;
  if (!gid) { R.innerHTML = `<div class="muted">Click a dot to select a graph.</div>`; return; }
  const s = SHBY[gid];
  R.innerHTML = `<h4>${esc(s.label)}</h4><div class="muted">${esc(SETN[s.set])}${isTr(s.set) ? ` &middot; z-distance to hospital_v4 ${hospDist(gid).toFixed(2)}` : ""}</div>${graphButtons(gid)}${measTableHTML(gid)}
    <div class="muted" style="font-size:11.5px">Measures as in the graph-statistics study (partA.py): region-graph measures on the region graph; "mean nodes within 3 hops" on the full graph (objects + regions, both edge lists, unweighted). Click a dot to select a graph.</div>`;
  bindButtons(R, gid);
}
function renderLike() {
  const L = $("likeL"), h = meas("data/hospital_v4");
  const PA = POOL[st.likePool] || TRAIN, RK = RANKS[st.likePool] || RANK;
  const sizes = [...new Set(PA.map(s => meas(s.gid).regions))].sort((a, b) => a - b);
  if (st.likeSize !== "all" && !sizes.includes(+st.likeSize)) st.likeSize = "all";
  const pool = PA.filter(s => st.likeSize === "all" || meas(s.gid).regions === +st.likeSize);
  const list = RK.filter(r => st.likeSize === "all" || meas(r.gid).regions === +st.likeSize).slice(0, 20);
  const ext = ZK.map(k => { const med = median(PA.map(s => meas(s.gid)[k])); const up = h[k] >= med;
    const cnt = arr => arr.filter(s => up ? meas(s.gid)[k] >= h[k] : meas(s.gid)[k] <= h[k]).length;
    return `<li>${esc(MLAB[k])} ${up ? "&ge;" : "&le;"} ${fmtM(k, h[k])}: <b>${cnt(PA)}</b> of nG = ${PA.length}${st.likeSize !== "all" ? `; ${st.likeSize} regions: <b>${cnt(pool)}</b> of nG = ${pool.length}` : ""}</li>`; }).join("");
  L.innerHTML = `<h4>Most hospital-like training graphs</h4>
    <div style="margin:4px 0">Corpus <select id="lpool">${Object.keys(POOL).filter(p => POOL[p].length).map(p => `<option value="${p}" ${p === st.likePool ? "selected" : ""}>${esc(SETN[p])}</option>`).join("")}</select></div>
    <div class="muted" style="font-size:11.5px">Distance to hospital_v4 over ${ZK.map(k => esc(MLAB[k])).join(", ")}; each measure z-scored over the geo_v2_mix training graphs (nG = ${TRAIN.length}), for both corpora.</div>
    <div style="margin:4px 0">Size <select id="lsize">${["all", ...sizes].map(v => `<option value="${v}" ${String(v) === String(st.likeSize) ? "selected" : ""}>${v === "all" ? "all sizes" : v + " regions"}</option>`).join("")}</select> <span class="muted">nG = ${pool.length}</span></div>
    <div class="ext">Training graphs at least as extreme as hospital_v4 (direction away from the training median):<ul style="margin:2px 0;padding-left:18px">${ext}</ul></div>
    <table class="like"><tr><th>#</th><th>graph</th><th>dist</th><th>d&divide;r</th><th>nb3</th><th>cyc</th><th>maxdeg</th><th>dead</th></tr>
    <tr class="muted"><td></td><td>hospital_v4 (${h.regions} regions)</td><td>0</td><td>${fmtM("x", h.diam_over_regions)}</td><td>${fmtM("nb3_mean", h.nb3_mean)}</td><td>${fmtM("x", h.share_on_cycle)}</td><td>${h.reg_deg_max}</td><td>${fmtM("x", h.reg_deg1_share)}</td></tr>
    ${list.map((r, i) => { const m = meas(r.gid); return `<tr class="lrow${r.gid === st.sel ? " sel" : ""}" data-g="${r.gid}"><td>${RK.indexOf(r) + 1}</td><td>${esc(r.label)}</td><td>${r.d.toFixed(2)}</td><td>${fmtM("x", m.diam_over_regions)}</td><td>${fmtM("nb3_mean", m.nb3_mean)}</td><td>${fmtM("x", m.share_on_cycle)}</td><td>${m.reg_deg_max}</td><td>${fmtM("x", m.reg_deg1_share)}</td></tr>`; }).join("")}</table>
    <div class="muted" style="font-size:11px;margin-top:4px"># = rank over all sizes. d&divide;r = diameter &divide; regions; nb3 = mean nodes within 3 hops; cyc = share of regions on a cycle; maxdeg = largest region degree; dead = dead-end share. Click a row to compare.</div>`;
  $("lsize").onchange = () => { st.likeSize = $("lsize").value; renderLike(); };
  $("lpool").onchange = () => { st.likePool = $("lpool").value; st.likeSize = "all"; renderLike(); };
  L.querySelectorAll(".lrow").forEach(r => r.onclick = () => selectGraph(r.dataset.g, "compare"));
}
function drawStatic(el, gid, task) {
  const gc = GG(gid), g = gc.g, W = el.clientWidth || 500, H = el.clientHeight || 400, pad = 2;
  const bx = gc.box, w = bx.x1 - bx.x0 + 2 * pad, h = bx.y1 - bx.y0 + 2 * pad, s = Math.max(w / W, h / H);
  const cx = (bx.x0 + bx.x1) / 2, cy = -(bx.y0 + bx.y1) / 2;
  el.setAttribute("viewBox", [cx - W * s / 2, cy - H * s / 2, W * s, H * s].join(" "));
  const P = i => [g.regions[i].x, -g.regions[i].y], out = [], big = g.regions.length > 250;
  const onC = new Set();
  g.edges.forEach(([a, b], k) => { const c = (g.cyc || "")[k] === "1"; if (c) { onC.add(a); onC.add(b); }
    const [x1, y1] = P(a), [x2, y2] = P(b);
    out.push(c ? `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#2b6cb0" stroke-width="${2 * s}"/>`
               : `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#aaa" stroke-width="${1.5 * s}" stroke-dasharray="${4 * s},${2.5 * s}"/>`); });
  if (st.cobj) g.objects.forEach(o => out.push(`<circle cx="${o.x}" cy="${-o.y}" r="${1.8 * s}" fill="#a0522d" fill-opacity="0.7"><title>${esc(o.n)}${o.r ? " in " + esc(o.r) : ""}</title></circle>`));
  if (task) { const ex = task.ref.filter(n => n in gc.idx).map(n => gc.idx[n]);
    if (ex.length > 1) out.push(`<polyline points="${ex.map(i => P(i).join(",")).join(" ")}" fill="none" stroke="#222" stroke-opacity="0.35" stroke-width="${6 * s}" stroke-linejoin="round" stroke-linecap="round"/>`);
    [[task.init, "#2a9d3a"], [task.goal, "#ffd23f"]].forEach(([n, c]) => { if (n in gc.idx) { const [x, y] = P(gc.idx[n]); out.push(`<circle cx="${x}" cy="${y}" r="${9 * s}" fill="${c}" stroke="#000" stroke-width="${1.5 * s}"/>`); } }); }
  const rad = (big ? 2.8 : 4.5) * s;
  g.regions.forEach((r, i) => { const [x, y] = P(i), deg = gc.adj[i].length;
    if (gc.peri.has(i)) out.push(`<circle cx="${x}" cy="${y}" r="${rad + 3.2 * s}" fill="none" stroke="#e6550d" stroke-width="${2 * s}"/>`);
    out.push(deg === 1 ? `<rect x="${x - rad}" y="${y - rad}" width="${2 * rad}" height="${2 * rad}" fill="#fff" stroke="#4a6fa5" stroke-width="${1.8 * s}" data-i="${i}"/>`
                       : `<circle cx="${x}" cy="${y}" r="${rad}" fill="#4a6fa5" stroke="#fff" stroke-width="${0.8 * s}" data-i="${i}"/>`);
    if (st.clab && g.regions.length <= 60) out.push(`<text x="${x + 6 * s}" y="${y + 3 * s}" font-size="${9 * s}" fill="#333" stroke="#fff" stroke-width="${2 * s}" paint-order="stroke" pointer-events="none">${esc(r.n)}</text>`); });
  el.innerHTML = out.join("");
  el.onmouseover = ev => { const t = ev.target; if (!t || !t.dataset || t.dataset.i === undefined) return; const i = +t.dataset.i, r = g.regions[i], deg = gc.adj[i].length;
    const tp = $("tip"); tp.innerHTML = `<b>${esc(r.n)}</b><br>degree ${deg}${deg === 1 ? " (dead end)" : ""}<br>${gc.peri.has(i) ? "periphery (eccentricity = diameter)" : "not periphery"}<br>${onC.has(i) ? "on a cycle" : "not on a cycle"}<br>objects: ${r.objs.length ? esc(r.objs.join(", ")) : "none"}`;
    tp.style.display = "block"; moveTip(ev); };
  el.onmousemove = ev => { if ($("tip").style.display === "block") moveTip(ev); };
  el.onmouseout = () => { $("tip").style.display = "none"; };
}
function cmpTitle(gid) { const m = meas(gid), s = SHBY[gid]; return `<b>${esc(labelOf(gid))}</b> <span class="muted">${s ? esc(SETN[s.set]) : ""} &middot; ${m.regions} regions &middot; diameter ${m.diameter}</span>`; }
function drawCompare() {
  if (st.view !== "compare") return;
  const Lg = st.left, Rg = st.sel || (RANK[0] || {}).gid;
  if (!Rg) return;
  $("cLt").innerHTML = cmpTitle(Lg); $("cRt").innerHTML = cmpTitle(Rg) + (st.ctask !== null ? ` <span class="muted">&middot; showing task #${st.ctask}</span>` : "");
  drawStatic($("cL"), Lg, null);
  drawStatic($("cR"), Rg, st.ctask !== null ? D.graphs[Rg].tasks[st.ctask] : null);
  const a = meas(Lg), b = meas(Rg), n = b.regions, same = TRAIN.filter(s => meas(s.gid).regions === n);
  const rng = (arr, k) => { const v = arr.map(s => meas(s.gid)[k]); return v.length ? [Math.min(...v), median(v), Math.max(...v)].map(x => fmtM(k, x)) : ["-", "-", "-"]; };
  let t = `<table class="acc"><tr><th>measure</th><th>${esc(labelOf(Lg))}</th><th>${esc(labelOf(Rg))}</th><th colspan="3">geo_v2_mix, all sizes (nG = ${TRAIN.length})<br><span class="muted">min / median / max</span></th><th colspan="3">geo_v2_mix, ${n} regions (nG = ${same.length})<br><span class="muted">min / median / max</span></th>${THIN.length ? `<th colspan="3">geo_v2_thin, all sizes (nG = ${THIN.length})<br><span class="muted">min / median / max</span></th>` : ""}</tr>`;
  for (const [k, l] of MEAS.concat([["objects", "objects"]])) { const r1 = rng(TRAIN, k), r2 = rng(same, k), r3 = rng(THIN, k);
    t += `<tr><td>${esc(l)}</td><td>${fmtM(k, a[k])}</td><td>${fmtM(k, b[k])}</td><td>${r1.join("</td><td>")}</td><td>${r2.join("</td><td>")}</td>${THIN.length ? `<td>${r3.join("</td><td>")}</td>` : ""}</tr>`; }
  $("cmpTable").innerHTML = t + `</table>` + (same.length ? "" : `<div class="muted" style="font-size:11.5px">No training graph has ${n} regions.</div>`);
}
function renderCmpRight() {
  const R = $("right"), gid = st.sel || (RANK[0] || {}).gid;
  if (!gid) { R.innerHTML = ""; return; }
  const s = SHBY[gid], g = D.graphs[gid];
  const kind = s && isTr(s.set) ? "training conversations of this graph (start, goal, training answer route)" : "tasks of this graph file";
  R.innerHTML = `<h4>${esc(labelOf(gid))}</h4><div class="muted">${s ? esc(SETN[s.set]) : ""}${s && isTr(s.set) ? ` &middot; z-distance to hospital_v4 ${hospDist(gid).toFixed(2)}` : ""}</div>${graphButtons(gid)}
    <h4>${g.tasks.length} ${kind}</h4><div class="muted" style="font-size:11.5px">Click a row to draw its start, goal and route on the right panel; click again to clear.</div>` +
    g.tasks.map(t => `<div class="trrow${t.idx === st.ctask ? " sel" : ""}" data-t="${t.idx}"><b>#${t.idx}</b> &middot; ${t.hops} hops &middot; ${esc(t.text)}</div>`).join("");
  bindButtons(R, gid);
  R.querySelectorAll(".trrow").forEach(r => r.onclick = () => { const i = +r.dataset.t; st.ctask = st.ctask === i ? null : i; drawCompare(); renderCmpRight(); });
}

function renderAll() {
  if (st.view === "shapes") { renderLike(); drawShapes(); renderShapeRight(); return; }
  if (st.view === "compare") { renderLike(); drawCompare(); renderCmpRight(); return; }
  if (st.task === null || st.task >= G().g.tasks.length) { const v = filteredTasks(); st.task = v.length ? v[0].idx : (G().g.tasks.length ? 0 : null); }
  renderList(); drawGraph(); renderRight(); renderTaskbar(); showInfo(); }
initControls();
renderAll();
</script>
</body></html>
"""

if __name__ == "__main__":
    sys.exit(main())
