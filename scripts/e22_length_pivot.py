"""e22: accuracy and hop optimality by route length. Usage: python scripts/e22_length_pivot.py <eval_json_dir> <graphs_dir> "1-6,7-9,10-99"  (CPU only; run on the Mac or in a job, never on the betty login node)."""
import json, glob, os, sys, collections, statistics as st
import networkx as nx
def load_graphs(gdir):
    G, init = {}, {}
    for f in sorted(glob.glob(gdir + "/*.json")):
        g = os.path.basename(f)[:-5]; d = json.load(open(f))
        x = nx.Graph(); x.add_edges_from(map(tuple, d["graph"]["region_connections"])); G[g] = x
        for i, t in enumerate(d["tasks"]): init[(g, str(i))] = t.get("init_node")
    return G, init
def hops(s, G, init):
    g = s["graph_name"]; a = init.get((g, str(s["idx"]))); b = (s.get("path_metrics") or {}).get("goal")
    try: return int(nx.shortest_path_length(G[g], a, b))
    except Exception: return None
def pivot(rdir, gdir, bins):
    G, init = load_graphs(gdir); n = collections.Counter(); c = collections.Counter(); opt = collections.defaultdict(list)
    for f in sorted(glob.glob(rdir + "/*.json")):
        r = json.load(open(f))
        if "samples" not in r: continue
        for s in r["samples"]:
            h = hops(s, G, init); k = "?" if h is None else next(b for b, lo, hi in bins if lo <= h <= hi)
            for key in (k, "all"):
                n[key] += 1; ok = str(s.get("correct")) == "True" or s.get("correct") is True; c[key] += ok
                ho = (s.get("path_metrics") or {}).get("hop_optimality")
                if ok and isinstance(ho, (int, float)): opt[key].append(ho)
    cols = [b for b, _, _ in bins] + (["?"] if n["?"] else []) + ["all"]
    print("| | " + " | ".join(f"{k} hops" if k not in ("all","?") else k for k in cols) + " |")
    print("|---|" + "---|" * len(cols))
    print("| tasks | " + " | ".join(str(n[k]) for k in cols) + " |")
    print("| accuracy | " + " | ".join(f"{c[k]}/{n[k]} ({100*c[k]/n[k]:.0f}%)" if n[k] else "—" for k in cols) + " |")
    print("| hop optimality (correct, median) | " + " | ".join(f"{st.median(opt[k]):.2f}" if opt[k] else "—" for k in cols) + " |")
if __name__ == "__main__":
    rdir, gdir, spec = sys.argv[1], sys.argv[2], sys.argv[3]
    bins = []
    for part in spec.split(","):
        lo, hi = part.split("-"); bins.append((part.replace("-99", "+") if hi == "99" else (lo if lo == hi else part), int(lo), int(hi)))
    pivot(rdir, gdir, bins)
