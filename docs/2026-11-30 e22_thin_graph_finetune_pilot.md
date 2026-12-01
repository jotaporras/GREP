# e22 thin-graph fine-tune pilot (2026-11-30)

## 1. State

- Verdict: the pilot did not help. Hospital accuracy is flat, and accuracy on 400-region floor plans fell from 60% to 35% (section 11).
- All 17 betty jobs are COMPLETED (2026-11-30, 19:57 to 21:57 EST). Job IDs are in section 9.
- The code is in commit `b289644` on `feature/final_experiments`. origin and betty have it.
- The generator has two new door rules: "corridor tree" and "short-loop doors".
- The training corpus `geo_v2_thin` is on the Mac and on betty. It has 2,368 train and 32 validation conversations.
- The test set `geo_thin_scale/n0040` is on the Mac and on betty. It has 8 graphs x 6 tasks.
- The graph shape of the corpus matches the hospital (section 4).
- The task mix does NOT match `geo_v2_mix`. It is 75% direct, not thirds (section 4.3).
- The "after" results are on betty only. They are not yet copied to the Mac.

## 2. Why

The route-planning model `e22a_grep__lg` (W&B `k54eyujs`, code arm `ARM=greg`) loses accuracy on the real hospital graph (section 6.3). The hospital is "thin". The training floor plans are compact.

| measure | hospital (`hospital_v4_length_sweep`) | training floor plans |
|---|---|---|
| regions | 37 | 40-400 |
| diameter | 20 | — |
| diameter / regions | 0.541 | — |
| diameter / sqrt(regions) | 3.29 | median 2.1 at every size |
| mean nodes within 3 hops (regions + objects) | 9.62 | — |
| largest region degree | 4 | — |
| regions on a cycle | 24.3% | — |
| dead ends | 24.3% | — |
| independent cycles | 4, all short | — |

The pilot asks one question. Does a short fine-tune on thin floor plans fix the hospital failures without loss on the existing sets?

## 3. Generator change

File: `scripts/generate_eval_graphs.py`, `--layout floorplan` only.

### 3.1 Rules

- **Corridor tree** (`corridor_tree`). Start at a random region with an active list. Each step takes the newest active region with probability 1 - q. Otherwise it takes a random active region. It opens a door to a random unvisited candidate neighbour. That neighbour joins the list. A region with no unvisited neighbour leaves the list. q = 0 gives long corridors. q = 1 gives a bushy tree.
- **Short-loop doors** (`add_short_loop_doors`). Add round(rate x regions) extra doors. Candidates are the shuffled non-tree shared walls. A door is added only if its two regions are at tree distance <= max-dist. Each door closes a cycle of at most max-dist + 1 doors. In corridor mode these doors replace the `--door-extra-*` doors.
- The rules come from the verified Mac prototype `thin_probe.py` (functions `growing_tree`, `add_short`).

### 3.2 Flags

| flag | default | meaning |
|---|---|---|
| `--door-tree {mst,corridor}` | `mst` | `mst` = historical rule, byte-identical output |
| `--corridor-branch-min / -max` | 0.2 / 0.2 | q per graph ~ U[min, max] |
| `--short-loop-rate-min / -max` | 0.1 / 0.1 | short-loop doors per region ~ U[min, max] |
| `--short-loop-max-dist` | 3 | largest tree distance a short-loop door may join |

- Corridor mode draws q and the rate in place of `door_extra`. The plan, objects and robot location use the same draw order as before.
- Corridor skeletons record `door_tree`, `corridor_branch`, `short_loop_rate`, `short_loop_max_dist` and `short_loop_doors` in `_metadata`. Their `door_extra` is `null`.
- `mst` skeletons get no new keys.
- The generator never checks `TARGET_BAND_100`. Only `tests/test_floorplan_generator.py` and `scripts/e22_corpus_audit.py` read it. No change was needed.

### 3.3 Checks (Mac)

| check | result |
|---|---|
| 4 shard4 skeletons regenerated with the `skeletons` flags (seeds 6001, 7003, 8010, 9015; 40-130 regions) | 4 of 4 byte-identical (`cmp`) |
| `pytest tests/test_floorplan_generator.py` | 24 passed |

The new tests cover these points:

- the default and `--door-tree mst` output have the md5 of two files on disk;
- corridor graphs are connected, with n - 1 + k doors;
- every short-loop door closes a tree path of <= 3 doors;
- q = 0 gives a larger median diameter than `mst` over 20 seeds;
- the corridor metadata keys.

## 4. Corpus `geo_v2_thin` and test set `geo_thin_scale/n0040`

Built on the Mac with `scripts/e22_geo_v2_local.sh thin`. All names and tasks come from the templated scripts.

### 4.1 Recipe

| item | training corpus | test set |
|---|---|---|
| graphs | 150: 40 x 30, 40 x 40, 35 x 50, 35 x 60 regions | 8 x 40 regions |
| seeds | 20001+, 21001+, 22001+, 23001+ | 25001+ |
| door flags | `--door-tree corridor --corridor-branch-min 0.1 --corridor-branch-max 0.6 --short-loop-rate-min 0.05 --short-loop-rate-max 0.15 --short-loop-max-dist 3` | same |
| other generator flags | as the `skeletons` function (aspect 1.4) | same |
| names | templated `populate` | templated `populate` |
| tasks | `retask`, 16 per graph, role mix `direct:1,avoid:1.5,via:1.2`, `LARGE_HOP_WEIGHTS`, `--max-hops 40`, detour fraction 0.8 | 6 per graph, hop strata `1-6,7-15,16-30,31-999`, `ROLE_ARGS` (as `scale`) |
| routes | oracle rollouts, 2,400 of 2,400 passed | — |
| validation | last 2 graphs (60 regions) | — |

- Seeds 7001-7015 were already used (shard4 70-region graphs and `geo_scale/n0200`). The new ranges are unused by every skeleton under `outputs/e22_geometric_scale`.
- The role weights are the `mix` step's weights for shard4.

### 4.2 Graph shape

Cells are median [5%, 95%].

Training graphs:

| measure | 30 (nG=40) | 40 (nG=40) | 50 (nG=35) | 60 (nG=35) | all (nG=150) | hospital |
|---|---|---|---|---|---|---|
| diameter | 16 [12, 21] | 19 [14, 28] | 23 [17, 32] | 26 [21, 35] | 20 [13, 34] | 20 |
| diameter / regions | 0.517 [0.400, 0.700] | 0.475 [0.350, 0.702] | 0.460 [0.340, 0.646] | 0.433 [0.350, 0.588] | 0.479 [0.350, 0.667] | 0.541 |
| diameter / sqrt(regions) | 2.83 [2.19, 3.83] | 3.00 [2.21, 4.44] | 3.25 [2.40, 4.57] | 3.36 [2.71, 4.56] | 3.19 [2.21, 4.48] | 3.29 |
| nodes within 3 hops | 9.8 [8.1, 12.1] | 10.2 [9.0, 11.7] | 10.1 [9.1, 12.1] | 10.2 [8.7, 11.7] | 10.1 [8.5, 12.1] | 9.6 |
| largest region degree | 4 [3, 5] | 4 [4, 6] | 4 [4, 6] | 4 [4, 6] | 4 [3, 6] | 4 |
| regions on a cycle | 30% [17%, 43%] | 28% [17%, 40%] | 26% [18%, 41%] | 27% [18%, 40%] | 28% [17%, 43%] | 24% |
| dead ends | 20% [13%, 33%] | 22% [12%, 30%] | 22% [10%, 33%] | 18% [13%, 25%] | 20% [12%, 33%] | 24% |
| independent cycles | 3 [2, 4] | 4 [2, 6] | 5 [3, 7] | 5 [4, 9] | 4 [2, 8] | 4 |

Test graphs `geo_thin_scale/n0040`:

| measure | 40 (nG=8) | hospital |
|---|---|---|
| diameter | 20 [15, 23] | 20 |
| diameter / regions | 0.500 [0.367, 0.583] | 0.541 |
| diameter / sqrt(regions) | 3.16 [2.32, 3.68] | 3.29 |
| nodes within 3 hops | 9.8 [8.7, 11.5] | 9.6 |
| largest region degree | 4 [4, 6] | 4 |
| regions on a cycle | 25% [18%, 32%] | 24% |
| dead ends | 20% [16%, 29%] | 24% |
| independent cycles | 4 [2, 5] | 4 |

Drawn generator parameters over the 150 training graphs:

| parameter | min | median | max |
|---|---|---|---|
| q (`corridor_branch`) | 0.100 | 0.342 | 0.597 |
| short-loop rate | 0.052 | 0.095 | 0.150 |
| short-loop doors | 2 | 4 | 9 |

### 4.3 Tasks

Route types (nT = 2,400 training tasks):

| route type | thin corpus | `geo_v2_mix` shard4 (nT = 1,080) |
|---|---|---|
| direct | 74.5% | 41.7% |
| via | 16.5% | 28.7% |
| avoid | 9.0% | 29.6% |

- The thirds mix cannot be reached on thin graphs. Via needs a waypoint on a cycle with the route. Avoid needs a region whose removal keeps the goal reachable.
- Fallbacks: 355 via slots and 833 avoid slots fell back to direct.
- Only 21% of avoid slots and 53% of via slots found a candidate. With these rates, even all-avoid/via weights would give about 69% direct. This is an estimate from the rates, not a run.
- Avoid kinds: 39 detour, 178 no-detour.
- Named starts: 50.0%.

Route length (constrained oracle hops, nT = 2,400):

| hops | 1-5 | 6-10 | 11-15 | 16-20 | 21-30 | 31-40 |
|---|---|---|---|---|---|---|
| share | 29.3% | 48.6% | 11.5% | 6.4% | 3.8% | 0.4% |

| regions | tasks | median hops | 95% hops | max hops |
|---|---|---|---|---|
| 30 | 640 | 7 | 14 | 23 |
| 40 | 640 | 7 | 17 | 33 |
| 50 | 560 | 7 | 20 | 30 |
| 60 | 560 | 7 | 25 | 36 |

Test tasks (nT = 48): 17 at 1-6 hops, 17 at 7-15, 14 at 16-30, 0 at 31+. 3 via tasks, 24 named starts.

### 4.4 Files and size

| item | value |
|---|---|
| train conversations | 2,368 |
| validation conversations | 32 |
| max regions per graph | 60 |
| max regions + objects per graph | 94 |
| row JSON length (train) | median 9,020, max 14,005 characters |
| `formatted_all_new__train.json` md5 | `f1af15af196410ecdd1284022fa3dde7` |
| `formatted_all_new__val.json` md5 | `87d1dd774576bf94fa0755ddb2c4f13f` |
| Mac corpus dir | `outputs/e22_geometric_scale/geo_v2_local/n_geo_v2_thin/split/` |
| Mac test dir | `outputs/e22_geometric_scale/geo_v2_local/geo_thin_scale/n0040/test_graphs/` |

The prompts are smaller than the 40-400-region `geo_v2_mix` prompts. Token counts were not measured.

## 5. Fine-tune plan

### 5.1 Command (betty login node, submits a batch job)

- Warm start: `e22a_grep__lg`, run dir `$PROJ/outputs/e22_geometric_scale/e22_geo_mix_greg_k54eyujs`.
- `PROJ=/vast/projects/aribeiro/alelab/jporras/GREP-PRISM`.
- `INIT_FROM` loads the LoRA and `gnn_weights.pt` with a fresh optimizer and LR schedule.

```bash
WID=$(LC_ALL=C tr -dc a-z0-9 </dev/urandom | head -c 8)   # on the Mac; 8 characters
ssh betty "bash -lc 'cd ~/sourcecode/GREP && export WANDB_RUN_ID=$WID ARM=greg DATASET=geo_v2_thin \
  INIT_FROM=/vast/projects/aribeiro/alelab/jporras/GREP-PRISM/outputs/e22_geometric_scale/e22_geo_mix_greg_k54eyujs \
  EPOCHS=1 LR=0.000125 RUN_NAME=e22_geo_thin_greg_ws && sbatch --time=02:00:00 scripts/e22_geo_sft.sbatch'"
```

Run dir: `$PROJ/outputs/e22_geometric_scale/e22_geo_thin_greg_ws_<WID>`.

The submitted job has `--time=02:00:00`, `EPOCHS=1`, `LR=0.000125` and no `MAX_STEPS`. The LR is the value of the earlier warm-start pilot (job 11278898). It is half the from-scratch default.

### 5.2 Time cap (from the earlier warm-start pilot, job 11278898)

| quantity | value | source |
|---|---|---|
| pilot 11278898, total elapsed | 68 min | `sacct` |
| pilot 11278898, optimizer steps | 853 | job log |
| pilot 11278898, seconds per step | about 3.5 | job log (step 498 at 29 min 44 s) |
| pilot 11278898, load + evaluation + save | about 18 min | 68 min - 853 x 3.5 s |
| this job, optimizer steps | about 1,184 | 2,368 rows / 2 rows per step |
| this job, expected elapsed | at most about 87 min | 1,184 x 3.5 s + 18 min |

- The pilot trained on 40-400-region graphs. The thin graphs have 30-60 regions, so a step should not be slower.
- After the last step the job runs the per-epoch evaluation on set A (84 tasks). Then it saves and reloads the checkpoint. Then it runs the post-train evaluation on set A again (`src/prism/training/train_v3.py:465-479`).
- The model is saved before the post-train evaluation. A timeout there keeps the model but gives the state TIMEOUT. A TIMEOUT cancels every job chained with `afterok`. In that case, resubmit the evaluation jobs of section 6.2 without the dependency.

### 5.3 Queue wait (betty, 2026-11-30 19:52 EST)

| source | wait |
|---|---|
| `sbatch --test-only`, 1 GPU, 2 h | start on 2026-12-09 22:21 (worst case) |
| our `dgx-b200` jobs, 2026-11-26 to 2026-11-29 | 2 to 16 min, one job 1 h 46 min |

The partition had 153 running and 310 pending jobs. Most of the top pending jobs were held by the limits of other accounts.

## 6. Evaluation plan

All evaluation jobs use `scripts/e22_baseline_eval.sbatch` (`prism.eval.scalability_evaluation`, no ICL, 3 h limit). Each job writes per-graph JSONs to `OUT`.

### 6.1 Chain at submission time

- `train_v3` names the run dir `<save_name>_<wandb run id>` (`src/prism/training/train_v3.py:587`).
- `wandb.init` gets no `id` (`train_v3.py:571-576`). wandb then reads `WANDB_RUN_ID` from the environment (`WANDB_` prefix settings, `wandb/sdk/wandb_settings.py`, wandb 0.28.1 on the Mac).
- sbatch passes the submit environment to the job by default.
- So an exported fresh 8-character `WANDB_RUN_ID` fixes the run dir name before the job starts. The sbatch `ls` glob `_????????` (`scripts/e22_geo_sft.sbatch:200`) needs exactly 8 characters.
- The evaluation jobs can then use `--dependency=afterok:<train job> --kill-on-invalid-dep=yes` at once. No waiting for the log is needed.
- Not verified: the wandb version in the betty env, and the behaviour if the id already exists in the W&B project. Use a fresh random id.

### 6.2 Sets and commands (betty login node)

Template (one job per set):

```bash
cd ~/sourcecode/GREP
RUN=$PROJ/outputs/e22_geometric_scale/e22_geo_thin_greg_ws_<WID>
RUN_DIR=$RUN GRAPHS=<graphs dir> SET_NAME=<set> OUT=<out dir> \
  sbatch --dependency=afterok:<TRAIN> --kill-on-invalid-dep=yes --job-name=thin-<set> scripts/e22_baseline_eval.sbatch
```

| set | GRAPHS | OUT | tasks |
|---|---|---|---|
| hospital set C | `$PROJ/data/hospital_graphs/eval_c/test_graphs` | `$PROJ/results/e22_episode_fix/<run>/hospital_c` | 138 |
| `geo_scale` n0040 | `$PROJ/data/geo_scale/n0040/test_graphs` | `$PROJ/results/e22_episode_fix/<run>/geo_scale_n0040` | 48 |
| `geo_scale` n0130 | `$PROJ/data/geo_scale/n0130/test_graphs` | `.../geo_scale_n0130` | 48 |
| `geo_scale` n0400 | `$PROJ/data/geo_scale/n0400/test_graphs` | `.../geo_scale_n0400` | 48 |
| `geo_scale_constraints` n0040 | `$PROJ/data/geo_scale_constraints/n0040/test_graphs` | `.../geo_scale_constraints_n0040` | — |
| `geo_scale_constraints` n0130 | `$PROJ/data/geo_scale_constraints/n0130/test_graphs` | `.../geo_scale_constraints_n0130` | — |
| `geo_thin_scale` n0040 | `$PROJ/data/geo_thin_scale/n0040/test_graphs` | `.../geo_thin_scale_n0040` | 48 |
| 8 hospital name variants: `hosp_base`, `hosp_named_shuffled`, `hosp_named_goal`, `hosp_obj_hint`, `hosp_number`, `hosp_random`, `hosp_code`, `hosp_prefix_alt` | `$PROJ/data/e22_diag_names/<variant>/test_graphs` | `$PROJ/results/e22_diag_names/<run>/<variant>` | 60 or 120 each |

- `<run>` = the run dir basename, `e22_geo_thin_greg_ws_6xyxobox`.
- The two `geo_scale_constraints` sets were added at submission. They hold avoid and via tasks, so they measure the effect of the 75%-direct task mix.

"Before" job for the warm start on the new test set (no dependency):

```bash
RUN_DIR=$PROJ/outputs/e22_geometric_scale/e22_geo_mix_greg_k54eyujs \
GRAPHS=$PROJ/data/geo_thin_scale/n0040/test_graphs SET_NAME=geo_thin_scale_n0040 \
OUT=$PROJ/results/e22_episode_fix/e22_geo_mix_greg_k54eyujs/geo_thin_scale_n0040 \
  sbatch --job-name=thin-before scripts/e22_baseline_eval.sbatch
```

### 6.3 "Before" numbers of `e22a_grep__lg` (`k54eyujs`)

Existing results:

- betty: `$PROJ/results/e22_diag_names/e22_geo_mix_greg_k54eyujs/<variant>` and `$PROJ/results/e22_episode_fix/e22_geo_mix_greg_k54eyujs/<set>`.
- Mac copies: `outputs/e22_geometric_scale/diag_names/results/e22_geo_mix_greg_k54eyujs/` and `outputs/e22_geometric_scale/postfix_results/e22_geo_mix_greg_k54eyujs/`.

| set | n (tasks) | before, accuracy | after, accuracy | source of "before" |
|---|---|---|---|---|
| `hosp_base` | 120 | 88% | 84% | `diag_names/tally.py`, Mac, 2026-11-30 |
| `hosp_named_shuffled` | 60 | 95% | 100% | same |
| `hosp_named_goal` | 120 | 91% | 90% | same |
| `hosp_obj_hint` | 120 | 90% | 90% | same |
| `hosp_number` | 60 | 92% | 100% | same |
| `hosp_random` | 60 | 85% | 80% | same |
| `hosp_code` | 60 | 92% | 95% | same |
| `hosp_prefix_alt` | 60 | 92% | 93% | same |
| hospital set C | 138 | 87% | 86% | project notes, not re-tallied |
| `geo_scale` n0040 | 48 | 96% | 100% | `tally.py` paired table |
| `geo_scale` n0130 | 48 | 88% | 90% | `tally.py` paired table |
| `geo_scale` n0400 | 48 | 60% | 35% | Mac copy of the betty results, tallied 2026-11-30 |
| `geo_scale_constraints` n0040 | 69 | 97% | 94% | Mac copy of the betty results, tallied 2026-11-30 |
| `geo_scale_constraints` n0130 | 72 | 89% | 71% | Mac copy of the betty results, tallied 2026-11-30 |
| `geo_thin_scale` n0040 | 48 | 100% | 96% | job 11414127 |

The "after" column comes from the `TOTAL` line of each job log on betty (`$PROJ/slurm-thin-<set>-<job>.out`). A paired tally per task is not done yet. For it, rsync the results to the Mac and run `outputs/e22_geometric_scale/diag_names/tally.py thin=<run>`.

## 7. Where things run

| step | where |
|---|---|
| generator, tests, corpus, test set, audit | Mac (CPU) |
| fine-tune and evaluation | betty compute node (`dgx-b200`, batch jobs) |
| sbatch, squeue, sacct, git, ls/grep | betty login node only |
| generation and tallies (optional) | plaza or Mac |

- plaza has 2 x A6000 49 GB. It has no Gemma-4-31B weights and 11 GB free disk. It cannot run the fine-tune.
- The Mac needs `PYTHONPATH=/Users/jporras/sourcecode/SPINE/src` for the templated scripts (`spine` is not installed in `GREP-PRISM-v3`).

## 8. Reproduce and check

Rebuild on the Mac (skeletons that exist are reused):

```bash
cd ~/sourcecode/GREP
PYTHONPATH=/Users/jporras/sourcecode/SPINE/src PY=/Users/jporras/miniconda3/envs/GREP-PRISM-v3/bin/python \
  bash scripts/e22_geo_v2_local.sh thin
/Users/jporras/miniconda3/envs/GREP-PRISM-v3/bin/python -m pytest tests/test_floorplan_generator.py -q
```

Copy to betty (Mac):

```bash
P=/vast/projects/aribeiro/alelab/jporras/GREP-PRISM
rsync -av outputs/e22_geometric_scale/geo_v2_local/n_geo_v2_thin/split/ betty:$P/data/n_geo_v2_thin/split/
rsync -av outputs/e22_geometric_scale/geo_v2_local/geo_thin_scale/n0040/ betty:$P/data/geo_thin_scale/n0040/
```

Job state (Mac):

```bash
ssh betty 'bash -lc "squeue -u jporras; sacct -j <TRAIN> -X --format=JobID,JobName%25,State,Elapsed"'
ssh betty 'tail -5 /vast/projects/aribeiro/alelab/jporras/GREP-PRISM/slurm-e22-geo-sft-<TRAIN>.out'
```

## 9. Job IDs

Submitted 2026-11-30 19:57 EST from the betty login node, at commit `b289644`. Jobs 11414126 (node dgx008) and 11414127 (node dgx010) started at 19:57:51.

| job | ID | job name |
|---|---|---|
| training `e22_geo_thin_greg_ws` | 11414126 | `e22-geo-thin-ft` |
| W&B run id (`WANDB_RUN_ID`) | `6xyxobox` | — |
| "before" `geo_thin_scale` n0040 on `k54eyujs` | 11414127 | `thin-before` |
| "after" hospital set C | 11414128 | `thin-hospital_c` |
| "after" `geo_thin_scale` n0040 | 11414129 | `thin-geo_thin_scale_n0040` |
| "after" `geo_scale` n0040, n0130, n0400 | 11414130, 11414131, 11414132 | `thin-geo_scale_<size>` |
| "after" `geo_scale_constraints` n0040, n0130 | 11414133, 11414134 | `thin-geo_scale_constraints_<size>` |
| "after" `hosp_base`, `hosp_named_shuffled`, `hosp_named_goal`, `hosp_obj_hint` | 11414135, 11414136, 11414137, 11414138 | `thin-<variant>` |
| "after" `hosp_number`, `hosp_random`, `hosp_code`, `hosp_prefix_alt` | 11414139, 11414140, 11414141, 11414142 | `thin-<variant>` |

- Run dir: `$PROJ/outputs/e22_geometric_scale/e22_geo_thin_greg_ws_6xyxobox`.
- Training log: `$PROJ/slurm-e22-geo-thin-ft-11414126.out`.
- Final state: all 17 jobs COMPLETED. Training took 38 min 15 s (19:57:51 to 20:36:06). The "after" jobs ran from 21:38 to 21:57.
- The `WANDB_RUN_ID` mechanism worked: the run dir ends in `6xyxobox`.

## 10. Open questions

- The task mix is 75% direct (section 4.3). The fine-tune may shift the model toward direct routes. Avoid and via accuracy on the existing sets will show this.
- Loss on large graphs is unmeasured until the `geo_scale` n0400 evaluation finishes.
- The corpus uses one naming scheme (descriptive templated names).
- The target is one building. A match on its shape may not carry over to other buildings.
- Not done: a paired per-task tally, and a split of the constraint sets by route type (avoid, via).

## 11. Results (2026-11-30)

The fine-tuned model is `e22_geo_thin_greg_ws_6xyxobox`. "Before" is its warm start `e22a_grep__lg` (`k54eyujs`). The full table is in section 6.3.

| group | n (tasks) | before, accuracy | after, accuracy |
|---|---|---|---|
| 8 hospital name variants, pooled | 660 | 90.3% | 90.6% |
| hospital set C | 138 | 87.0% | 86.2% |
| `geo_thin_scale` n0040 | 48 | 100.0% | 95.8% |
| `geo_scale` n0040 | 48 | 95.8% | 100.0% |
| `geo_scale` n0130 | 48 | 87.5% | 89.6% |
| `geo_scale` n0400 | 48 | 60.4% | 35.4% |
| `geo_scale_constraints` n0040 | 69 | 97.1% | 94.2% |
| `geo_scale_constraints` n0130 | 72 | 88.9% | 70.8% |

- The hospital did not move. The pooled change is 2 tasks of 660. The single variants move by -5 to +8 points in both directions.
- The warm start already solved the thin test set (100%, n=48). Thin floor plans from this generator do not reproduce the hospital failures.
- Large graphs lost accuracy: 60.4% to 35.4% at 400 regions. The corpus has only 30-60 regions.
- Constraint tasks lost accuracy at 130 regions: 88.9% to 70.8%. The corpus is 75% direct, so this was the expected risk (section 4.3). The split by route type is not tallied.
- In-memory test metric at the end of the training run, set A: 96.4% (n=84).
- These are single runs. The eval noise of earlier grep runs was about 7% of tasks from run to run.
