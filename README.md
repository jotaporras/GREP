# GREP-PRISM

Research code for **graph-augmented LLM planners** on scene-graph navigation
tasks. A Gemma-4 language model plans routes over a scene graph described in its
prompt; the graph's structure is additionally delivered through a *graph
channel* — either node-level positional encodings added into the token stream,
or a structural bias on the attention logits — and we study when that channel
lets the model plan without a textual edge list.

Architectures (select with `gnn.arch=...`):

| arch | graph channel |
|---|---|
| `llm` | none — text-only baseline |
| `rpearl_llm`, `rpearl_gt_llm`, `gt_llm` | additive: GNN/Graph-Transformer node encodings Ψ injected at node-name token positions |
| `graph_mask_llm` | parameter-free adjacency mask on attention logits |
| `learnable_graph_mask` | learnable relative-PE attention bias `α·A + (1−α)·sim(ΨΨᵀ)` |

Tasks and scene graphs follow the SPINE navigation setting; answers are graded
by a deterministic path-validity walk over the graph.

## Installation

```bash
git clone <this-repo> && cd GREP-PRISM
conda create -n GREP-PRISM python=3.10 uv pip -c conda-forge
conda activate GREP-PRISM
uv pip install -r requirements.txt
uv pip install -e .
```

Models are pulled from the HuggingFace Hub (Gemma-4 requires accepting the
license). Training data ships with the repo under
`data/revised/gen/nav100_n30_gemma_data/`.

## Running

### e22 robot simulations

For the `e22a_grep__lg` + `repeat` row, unpack `e22a_grep__lg.zip` from the
checkpoint handoff. Use the directory containing `train_config.json` and
`gnn_weights.pt`. The simulator uses `spine.models.InMemoryLLM` from the
[`feature/grep` branch of jotaporras/SPINE](https://github.com/jotaporras/SPINE/tree/2be8d59e5fa8562dce8425d52fe7613977134b4a).
Make that checkout's `src` directory available on `PYTHONPATH`.
With a SPINE test-graph JSON, run from the repository root:

```bash
PRISM_REPEAT_REGION_LIST=1 PRISM_DISABLE_SPINE_TOOLS=1 PRISM_EVAL_MAX_NEW_TOKENS=512 \
  python -m prism.eval.scalability_evaluation \
    --checkpoint /path/to/e22_geo_mix_greg_k54eyujs \
    --graphs /path/to/test_graph.json --output results/e22a-repeat \
    --backend hf --four-bit --text-edge-list none --use-icl false
```

Set `PRISM_REPEAT_REGION_LIST=0` and use a separate output directory for the
original prompt. Both modes use the same weights. The repeat setting appends
each region name once in a fixed shuffled order (seed 1203) on the existing
region-list line. Both copies receive graph injection. A simulator using
`GraphAugmentedInMemoryLLM` directly reads the same environment variable.
For `e22b_grep__lg_multilabel`, select the extracted
`e22_geo_schemes_greg_in1jrk2y` checkpoint directory.

The hospital prompt experiments and the paired floor-plan results are recorded
in the [hospital report](docs/2026-11-30%20e22_thin_graph_finetune_pilot.md#17-a-node-list-at-the-beginning-and-end-of-a-hospital-prompt)
and [floor-plan tables](docs/e22_floor_plan_results.md).

### Training

Runs are Hydra-driven; every parameter (with docs) lives in
`experiments/base_config.yaml`, experiment files override deltas, and any field
can be overridden on the CLI.

```bash
# Smoke test the stack (Gemma-4-12B, 4 optimizer steps, 1 eval graph, no wandb)
python -m prism.training.train_v3 --config-name=smoke/smoke_gemma12b

# Main result: adjacency-mask planner WITHOUT a textual edge list, trained with
# generation-consistent injection (prompt_only) — vs. the text-only baseline.
python -m prism.training.train_v3 --config-name=refactor_verify/rv_gmask_noedges \
    data.injection_scope=prompt_only eval.num_graphs=-1
python -m prism.training.train_v3 --config-name=e9_baseline_llm_no_edges eval.num_graphs=-1
```

Each run writes a checkpoint dir (`train_config.json`, adapter/PE weights) and
its generation-eval results under `<run_dir>/eval_logs/`. `eval/accuracy` in the
logs is the headline metric: fraction of held-out navigation tasks answered with
a valid route.

To re-evaluate a saved checkpoint on other graphs:

```bash
python -m prism.eval.scalability_evaluation --checkpoint <run_dir> \
    --graphs data/revised/gen/nav100_n30_gemma_data/split/test_graphs
```

## Layout

```
src/prism/        the installable package
  models/           architectures: LLM wrappers, graph encoders, injection
  data/             prompting, collators, dataset + generation plumbing
  training/         Hydra-driven training entrypoints and callbacks
  eval/             grading, metrics, checkpoint reload, diagnostics
experiments/      Hydra configs; the base config carries the documented
                  schema, experiment files override deltas, old/ is frozen
scripts/          runnable launchers (SLURM sbatch + CLI): data generation,
                  training arms, diagnostics, analysis; old/ is frozen
data/             navigation corpora and held-out eval graphs
docs/             prose documentation: per-experiment lab notes (dated,
                  named by experiment series) and reference material such as
                  the metrics catalog
notebooks/        exploratory + results analysis notebooks, prefixed with
                  their creation date
tests/            pytest suite
outputs/          local run artifacts (not tracked; cluster runs write
                  under $ALELAB_DRIVE instead)
```

Experiment series are numbered `eN`; a series' decision log and results live
in `docs/` and its launchers in `scripts/`, sharing the `eN` prefix.

Built on PRISM-style planner training and the SPINE task setting.
