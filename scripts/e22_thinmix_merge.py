"""Build the e22 thin-mix replay corpora (2026-11-30 overnight fleet).

control   (n_geo_v2_mixhalf): seeded half of geo_v2_mix train rows
treatment (n_geo_v2_thinmix): the same mix rows + all geo_v2_thin train rows
Both share one val file: seeded 64 mix val rows + all thin val rows.
Rows are written unchanged. A merge_manifest.json goes into each split dir.
"""
import argparse
import hashlib
import json
import os
import random

SEED = 20261130


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    with open(path) as f:
        rows = json.load(f)
    assert isinstance(rows, list) and all("conversations" in r for r in rows), path
    return rows


def write(rows, path):
    with open(path, "w") as f:
        json.dump(rows, f)


def main():
    ap = argparse.ArgumentParser()
    root = "outputs/e22_geometric_scale/geo_v2_local"
    ap.add_argument("--mix", default=f"{root}/n_geo_v2_mix/split")
    ap.add_argument("--thin", default=f"{root}/n_geo_v2_thin/split")
    ap.add_argument("--out-control", default=f"{root}/n_geo_v2_mixhalf/split")
    ap.add_argument("--out-treatment", default=f"{root}/n_geo_v2_thinmix/split")
    ap.add_argument("--n-mix-train", type=int, default=4378)
    ap.add_argument("--n-mix-val", type=int, default=64)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    src = {
        "mix_train": f"{a.mix}/formatted_all_new__train.json",
        "mix_val": f"{a.mix}/formatted_all_new__val.json",
        "thin_train": f"{a.thin}/formatted_all_new__train.json",
        "thin_val": f"{a.thin}/formatted_all_new__val.json",
    }
    data = {k: load(p) for k, p in src.items()}
    src_md5 = {k: md5(p) for k, p in src.items()}

    rng = random.Random(a.seed)
    mix_idx = sorted(rng.sample(range(len(data["mix_train"])), a.n_mix_train))
    control = [data["mix_train"][i] for i in mix_idx]
    rng.shuffle(control)

    rng_t = random.Random(a.seed + 1)
    treatment = [data["mix_train"][i] for i in mix_idx] + list(data["thin_train"])
    rng_t.shuffle(treatment)

    rng_v = random.Random(a.seed + 2)
    val_idx = sorted(rng_v.sample(range(len(data["mix_val"])), a.n_mix_val))
    val = [data["mix_val"][i] for i in val_idx] + list(data["thin_val"])
    rng_v.shuffle(val)

    for out, train, name in ((a.out_control, control, "control"), (a.out_treatment, treatment, "treatment")):
        os.makedirs(out, exist_ok=True)
        tp, vp = f"{out}/formatted_all_new__train.json", f"{out}/formatted_all_new__val.json"
        write(train, tp)
        write(val, vp)
        manifest = {
            "role": name,
            "seed": a.seed,
            "seeds_note": "mix train index sample + control shuffle: seed; treatment shuffle: seed+1; val sample+shuffle: seed+2",
            "sources": src,
            "source_md5": src_md5,
            "source_rows": {k: len(v) for k, v in data.items()},
            "mix_train_indices": mix_idx,
            "mix_val_indices": val_idx,
            "includes_thin_train": name == "treatment",
            "rows": {"train": len(train), "val": len(val)},
            "output_md5": {"train": md5(tp), "val": md5(vp)},
        }
        with open(f"{out}/merge_manifest.json", "w") as f:
            json.dump(manifest, f, indent=1)
        print(name, out, manifest["rows"], manifest["output_md5"])

    # checks: reload, counts, subset
    c = load(f"{a.out_control}/formatted_all_new__train.json")
    t = load(f"{a.out_treatment}/formatted_all_new__train.json")
    v1 = load(f"{a.out_control}/formatted_all_new__val.json")
    v2 = load(f"{a.out_treatment}/formatted_all_new__val.json")
    assert len(c) == a.n_mix_train and len(t) == a.n_mix_train + len(data["thin_train"])
    assert len(v1) == len(v2) == a.n_mix_val + len(data["thin_val"]) and v1 == v2
    key = lambda r: json.dumps(r, sort_keys=True)
    tk = {}
    for r in t:
        tk[key(r)] = tk.get(key(r), 0) + 1
    ck = {}
    for r in c:
        ck[key(r)] = ck.get(key(r), 0) + 1
    assert all(tk.get(k, 0) >= n for k, n in ck.items()), "control not subset of treatment"
    print("CHECKS OK control", len(c), "treatment", len(t), "val", len(v1))


if __name__ == "__main__":
    main()
