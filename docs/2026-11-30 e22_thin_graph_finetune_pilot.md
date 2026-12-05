# e22 thin-graph fine-tune pilot (2026-11-30)

## 1. State

Updated 2026-12-03. Section 16 reports the paired plaza rollouts and controls for explicit region-to-region and object-to-region edges. Section 15 pairs the earlier saved hospital routes and describes the Pennovation export and exact-goal-ID control. Sections 13 and 14 record the earlier diagnosis and proposals.

Section 17 confirms an inference-only improvement for the edgeless model on this hospital. Appending a shuffled second copy of the region names to the existing list raised Set C from 114/138 to 130/138. On 96 new start–goal pairs, accuracy rose from 83/96 to 91/96, and from 83/96 to 90/96 on a second probe seed.

- Verdict: no fine-tune on thin floor plans improved the hospital. Three warm-start fine-tunes of `e22a_grep__lg` were run: thin only (pilot, section 11), thin + mix and mix only (overnight run, section 12).
- Pooled accuracy on the 8 hospital name variants (n=660 tasks per pass): 89.9% before, 90.6% thin only, 87.7% thin + mix, 87.9% mix only (section 12.4).
- All three fine-tunes lost accuracy on 400-region floor plans: 60.4% before, then 35.4%, 45.8% and 43.8% (n=48). The mix-only control lost it too, so the warm-start recipe is the cause, not the thin graphs.
- `e22a_grep__lg` scored 100% (n=48) on the thin test set before any fine-tune. A match on graph shape does not reproduce the hospital failures (section 13).
- All betty jobs are COMPLETED: 17 for the pilot (section 9) and 58 for the overnight run (section 12.2).
- The generator used for the pilot is in commit `b289644`. The replay-corpus merge script is [e22_thinmix_merge.py](../scripts/e22_thinmix_merge.py).
- The generator has two new door rules: "corridor tree" and "short-loop doors".
- The training corpus `geo_v2_thin` is on the Mac and on betty. It has 2,368 train and 32 validation conversations.
- The test set `geo_thin_scale/n0040` is on the Mac and on betty. It has 8 graphs x 6 tasks.
- The graph shape of the corpus matches the hospital on 8 measures (section 4.2).
- The task mix does NOT match `geo_v2_mix`. It is 75% direct, not thirds (section 4.3).
- The evaluation results of the three fine-tunes are on betty only. They are not copied to the Mac.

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

State on 2026-12-01:

- ANSWERED: the thin-only fine-tune lost accuracy on constraint tasks at 130 regions (88.9% to 70.8%, n=72). The corpus is 75% direct (section 4.3). The split by route type is still not tallied.
- ANSWERED: the thin-only fine-tune lost accuracy on large graphs (60.4% to 35.4% at 400 regions, n=48). The mix-only control lost it too (section 12.4).
- OPEN: the corpus uses one naming scheme (descriptive templated names).
- OPEN: the target is one building. A match on its shape may not carry over to other buildings.
- OPEN: which property of the hospital causes its failures (section 13).
- OPEN: why a warm-start fine-tune on `geo_v2_mix` rows loses accuracy at 400 regions (section 12.6).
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
- These are single runs. The eval noise of earlier grep runs was about 7% of tasks from run to run. Section 12.7 has repeat passes.

## 12. Overnight run (submitted 2026-11-30, 22:16 EST; all jobs COMPLETED 2026-12-01, 09:04 EST)

JP asked for an overnight run to check at 07:00 on 2026-12-01. The design below is Claude's choice. The run generated no new graphs. It reused the 150 thin floor plans of the pilot.

### 12.1 Design

The pilot trained only on small thin graphs and lost accuracy on large graphs. The overnight run adds replay data and a control.

| run | role | training data | rows | steps |
|---|---|---|---|---|
| `e22_geo_thinmix_greg_ws_aqxsdtxm` | treatment | a seeded half of `geo_v2_mix` + all of `geo_v2_thin` | 6,746 | 3,373 |
| `e22_geo_mixhalf_greg_ws_kxa7k4mb` | control | the same half of `geo_v2_mix` only | 4,378 | 2,189 |

- Both runs start from `e22a_grep__lg` (`k54eyujs`), with `EPOCHS=1`, `LR=0.000125`, `DATASET=geo_v2_mix` and an exported `DATA_SPLIT`. The time limit is 6 h.
- The half of `geo_v2_mix` is `random.Random(20261130).sample(range(8755), 4378)`.
- Both runs use the same validation file: 64 `geo_v2_mix` validation rows + the 32 thin validation rows.
- [The merge script](../scripts/e22_thinmix_merge.py) records seeds, row indices and MD5s in each split's `merge_manifest.json`.
- Data on betty: `$PROJ/data/n_geo_v2_thinmix/split/` and `$PROJ/data/n_geo_v2_mixhalf/split/`. Mac copies are under `outputs/e22_geometric_scale/geo_v2_local/`.
- Expectation: low for the hospital, because `e22a_grep__lg` already scores 100% on the thin test set. The control and the repeats are the main value.

### 12.2 Jobs (58 on betty, code at `b289644`)

| job | ID | job name |
|---|---|---|
| treatment training | 11417255 | `e22-thinmix-ft` |
| control training | 11417256 | `e22-mixhalf-ft` |
| treatment evaluations, 24 jobs, `afterok:11417255` | 11417257-11417280 | `tm-<set>` |
| control evaluations, 24 jobs, `afterok:11417256` | 11417281-11417290, 11417292-11417305 | `mh-<set>` |
| `e22a_grep__lg` repeats of the 8 hospital name variants | 11417306-11417313 | `k5-<variant>_rep2` |

- Each run gets the 15 sets of section 6.2. It also gets a second pass (`_rep2`) on the 8 hospital name variants and on hospital set C.
- The `_rep2` jobs measure the difference between two identical evaluations of one model.
- Results: `$PROJ/results/e22_episode_fix/<run>/<set>` and `$PROJ/results/e22_diag_names/<run>/<set>`.
- State at 22:53 EST: both training jobs RUNNING on dgx020. The control was at step 183 of 2,189 at 2.85 s per step.

### 12.3 State at 06:51 EST, 2026-12-01

Both training jobs COMPLETED. The 48 chained evaluations are PENDING with reason Priority since about 01:20 EST. The scheduler estimates their start between 2026-12-02 13:59 and 2026-12-03. Earlier estimates from this scheduler were too late by several hours.

| job | start | end | elapsed |
|---|---|---|---|
| 11417255 treatment training | 2026-11-30 22:16:53 | 2026-12-01 01:19:24 | 3 h 03 min |
| 11417256 control training | 2026-11-30 22:31:03 | 2026-12-01 01:03:57 | 2 h 33 min |

In-memory test metrics at the end of the training runs, set A (n=84 tasks):

| run | accuracy |
|---|---|
| treatment `e22_geo_thinmix_greg_ws_aqxsdtxm` | 97.6% |
| control `e22_geo_mixhalf_greg_ws_kxa7k4mb` | 95.2% |

Noise measurement for `e22a_grep__lg`: two identical evaluations of the 8 hospital name variants. Pass 1 is the "before" column of section 6.3. Pass 2 is jobs 11417306-11417313.

| set | n (tasks) | pass 1 | pass 2 | difference (points) |
|---|---|---|---|---|
| `hosp_base` | 120 | 88.3% | 86.7% | -1.7 |
| `hosp_named_shuffled` | 60 | 95.0% | 91.7% | -3.3 |
| `hosp_named_goal` | 120 | 90.8% | 91.7% | +0.8 |
| `hosp_obj_hint` | 120 | 90.0% | 89.2% | -0.8 |
| `hosp_number` | 60 | 91.7% | 88.3% | -3.3 |
| `hosp_random` | 60 | 85.0% | 83.3% | -1.7 |
| `hosp_code` | 60 | 91.7% | 96.7% | +5.0 |
| `hosp_prefix_alt` | 60 | 91.7% | 90.0% | -1.7 |
| 8 variants pooled | 660 | 90.3% | 89.5% | -0.8 |

One variant moves by up to 5 points between two identical evaluations. The pooled score moves by 0.8 points.

### 12.4 Results (2026-12-01, all 58 jobs COMPLETED at 09:04 EST)

Verdict: neither overnight run improves the hospital. Both runs lose accuracy on 400-region graphs, the control included.

The 48 evaluations ran between 07:36 and 08:59 EST. The longest took 28 min 42 s (`geo_scale` n0400). No log has a traceback.

Hospital sets. Each cell is the mean of two identical evaluation passes, except the pilot column and the set C "before" cell, which are single passes.

| set | n (tasks per pass) | before `e22a_grep__lg` | thin only (pilot) | thin + mix `aqxsdtxm` | mix only, control `kxa7k4mb` |
|---|---|---|---|---|---|
| `hosp_base` | 120 | 87.5% | 84.2% | 87.5% | 87.1% |
| `hosp_named_shuffled` | 60 | 93.3% | 100.0% | 99.2% | 97.5% |
| `hosp_named_goal` | 120 | 91.3% | 90.0% | 87.5% | 87.9% |
| `hosp_obj_hint` | 120 | 89.6% | 90.0% | 83.8% | 88.8% |
| `hosp_number` | 60 | 90.0% | 100.0% | 95.0% | 86.7% |
| `hosp_random` | 60 | 84.2% | 80.0% | 80.0% | 68.3% |
| `hosp_code` | 60 | 94.2% | 95.0% | 93.3% | 94.2% |
| `hosp_prefix_alt` | 60 | 90.8% | 93.3% | 79.2% | 92.5% |
| 8 variants pooled | 660 | 89.9% | 90.6% | 87.7% | 87.9% |
| hospital set C | 138 | 87.0% | 86.2% | 87.3% | 88.0% |

Other sets, single passes.

| set | n (tasks) | before `e22a_grep__lg` | thin only (pilot) | thin + mix `aqxsdtxm` | mix only, control `kxa7k4mb` |
|---|---|---|---|---|---|
| `geo_thin_scale` n0040 | 48 | 100.0% | 95.8% | 97.9% | 100.0% |
| `geo_scale` n0040 | 48 | 95.8% | 100.0% | 100.0% | 95.8% |
| `geo_scale` n0130 | 48 | 87.5% | 89.6% | 91.7% | 85.4% |
| `geo_scale` n0400 | 48 | 60.4% | 35.4% | 45.8% | 43.8% |
| `geo_scale_constraints` n0040 | 69 | 97.1% | 94.2% | 92.8% | 95.7% |
| `geo_scale_constraints` n0130 | 72 | 88.9% | 70.8% | 86.1% | 75.0% |

Repeat passes of the two new runs, pooled over the 8 hospital variants (n=660 tasks per pass).

| run | pass 1 | pass 2 |
|---|---|---|
| thin + mix `aqxsdtxm` | 88.0% | 87.3% |
| mix only, control `kxa7k4mb` | 88.0% | 87.7% |

Readings:

- Hospital: both new runs are about 2 points below `e22a_grep__lg` on the pooled variants. Set C is flat.
- The control trained only on `geo_v2_mix` rows, which include 400-region graphs. It still fell from 60.4% to 43.8% on `geo_scale` n0400. So the loss on large graphs comes from the fine-tune recipe, not from the thin graphs.
- Thin + mix against the control: equal on the pooled hospital variants. Single variants differ in both directions, up to 13 points.
- Two passes of one new run differ by 0 to 3.3 points per variant. Several variants give the same count twice (section 12.7).
- Untested candidate cause for the loss on large graphs: the learning rate of the fusion parameter group (section 12.6).
- Training curves of the three warm-start runs: section 12.5.

### 12.5 Training dynamics

W&B runs (entity `alelab`, project `GREP-PRISM`, tag `e22_geometric_scale`; all state "finished", checked 2026-12-03):

| run | W&B link | optimizer steps |
|---|---|---|
| thin only, pilot | https://forge.coreweave.com/wandb/alelab/GREP-PRISM/runs/6xyxobox | 1,184 |
| thin + mix | https://forge.coreweave.com/wandb/alelab/GREP-PRISM/runs/aqxsdtxm | 3,373 |
| mix only, control | https://forge.coreweave.com/wandb/alelab/GREP-PRISM/runs/kxa7k4mb | 2,189 |
| warm start `e22a_grep__lg` | https://forge.coreweave.com/wandb/alelab/GREP-PRISM/runs/k54eyujs | 13,134 |

![training dynamics of the three warm-start fine-tunes](e22_thin_ft_dynamics.png)

- Source: the `{'loss': ...}` and `{'eval_loss': ...}` lines of the three training logs on betty, one line per about 15 optimizer steps. Logs: `$PROJ/slurm-e22-thinmix-ft-11417255.out`, `$PROJ/slurm-e22-mixhalf-ft-11417256.out`, `$PROJ/slurm-e22-geo-thin-ft-11414126.out`.
- Mac copies of those lines, one file per run: `outputs/e22_geometric_scale/thin_ft_dynamics/dyn_<job name>-<job ID>.txt`. `outputs/` is not in git.
- To reproduce the figure and table from the archived loss lines, run `python scripts/e22_thin_ft_dynamics.py outputs/e22_geometric_scale/thin_ft_dynamics docs/e22_thin_ft_dynamics.png`.
- "start" and "end" are means over the first and the last 10% of the log lines.

| run | rows | steps | loss, start | loss, end | eval loss, end | `graph_acc/answer_nodes`, start | `graph_acc/answer_nodes`, end | gradient norm, median | gradient norm, max |
|---|---|---|---|---|---|---|---|---|---|
| thin + mix `aqxsdtxm` | 6,746 | 3,373 | 0.0128 | 0.0068 | 0.0119 | 99.3% | 99.5% | 0.27 | 10.7 |
| mix only, control `kxa7k4mb` | 4,378 | 2,189 | 0.0126 | 0.0100 | 0.0123 | 99.3% | 99.4% | 0.44 | 45.3 |
| thin only, pilot `6xyxobox` | 2,368 | 1,184 | 0.0071 | 0.0032 | 0.0143 | 99.7% | 99.9% | 0.06 | 9.7 |

Readings:

- No run diverges. The gradient norm has single spikes, and the loss does not react to them.
- All three runs start near loss 0.01 and stay there. `e22a_grep__lg` already fits these corpora at step 0.
- The lower training loss of the thin + mix run is probably composition. Thin rows have a loss near 0.003 to 0.007 in the pilot, and they are 35% of that corpus. This is not tested.
- The two overnight runs share one validation file and end at the same eval loss (0.0119 and 0.0123). The pilot's eval loss comes from another validation file and is not comparable.
- The entropy level differs between the runs from the first step. The cause is not checked.
- The training loss does not show the accuracy loss at 400 regions. Only the scalability evaluation shows it.

### 12.6 Warm start: what is loaded and how it trains

Both overnight training logs print this line:

`[init_from] .../e22_geo_mix_greg_k54eyujs: loaded 895 tensors (LoRA 820, graph modules 75); trainable tensors 895, not covered by the warm start: 0`

- The warm start loads the LoRA and the graph modules of `e22a_grep__lg`. No trainable tensor starts fresh.
- Nothing is frozen: the launcher sets `trainer.freeze_lora=false` and `trainer.freeze_pe=false`.
- Only the weights carry over. The optimizer and the learning-rate schedule start fresh. The schedule decays linearly to 0.
- The pilot used the same launcher and `INIT_FROM`. Its log line was not checked.

Learning rate per parameter group (`create_two_group_optimizer`, `src/prism/training/trainers.py`; multipliers from `train_config.json` of run `aqxsdtxm`):

| group | parameters | multiplier | peak learning rate |
|---|---|---|---|
| structural | graph transformer and positional encoder | `structural_lr_mult` = 0.012 | 1.5e-6 |
| fusion | fusion modules and mask levels | `fusion_lr_mult` = 5.0 | 6.25e-4 |
| base | LoRA | 1.0 | 1.25e-4 |

- The `learning_rate` value in the training log is the structural group. It is group 0 of the optimizer. Its peak in the log is 1.49e-6.
- The fusion multiplier was set for fresh fusion modules. In a warm start these modules are already trained, and they still get the highest rate of the run.
- Untested hypothesis: this rate is part of the accuracy loss at 400 regions in all three fine-tunes. A mix-only warm start with `fusion_lr_mult=1.0` would test it.

### 12.7 Repeat passes (evaluation noise)

Two identical evaluation passes on one night, same code (`b289644`), per run:

| set | n (tasks) | thin + mix, pass 1 | thin + mix, pass 2 | mix only, pass 1 | mix only, pass 2 |
|---|---|---|---|---|---|
| `hosp_base` | 120 | 89.2% | 85.8% | 87.5% | 86.7% |
| `hosp_named_shuffled` | 60 | 100.0% | 98.3% | 98.3% | 96.7% |
| `hosp_named_goal` | 120 | 87.5% | 87.5% | 87.5% | 88.3% |
| `hosp_obj_hint` | 120 | 83.3% | 84.2% | 89.2% | 88.3% |
| `hosp_number` | 60 | 95.0% | 95.0% | 86.7% | 86.7% |
| `hosp_random` | 60 | 80.0% | 80.0% | 68.3% | 68.3% |
| `hosp_code` | 60 | 93.3% | 93.3% | 95.0% | 93.3% |
| `hosp_prefix_alt` | 60 | 80.0% | 78.3% | 91.7% | 93.3% |
| 8 variants pooled | 660 | 88.0% | 87.3% | 88.0% | 87.7% |
| hospital set C | 138 | 86.2% | 88.4% | 87.7% | 88.4% |

- Same night, same code: one variant moves by 0 to 3.3 points, the pooled score by 0.3 to 0.7 points, and set C by 0.7 to 2.2 points.
- `e22a_grep__lg` (section 12.3): pass 1 and pass 2 differ by up to 5.0 points per variant and by 0.8 points pooled. Pass 1 ran on earlier days, so this difference can include code changes between the passes.
- Earlier set C repeats of `e22a_grep__lg` gave the same total three times (87.0%, n=138), with 8 to 10 single tasks that changed verdict between runs. Source: project notes of 2026-11-24.
- Working rule from these numbers: on the pooled hospital variants (n=660), a difference under about 1 point between two models is noise. A difference on one variant under about 5 points is noise.
- The task-level agreement between two passes is not tallied. The totals can agree while single tasks flip.

### 12.8 Queue behaviour on betty

| event | time (EST) |
|---|---|
| submission of the 58 jobs | 2026-11-30 22:16 |
| training jobs start | 22:16:53 and 22:31:03 |
| training jobs end | 2026-12-01 01:03:57 and 01:19:24 |
| chained evaluations become eligible | about 01:20 |
| first chained evaluation starts | 07:36:47 |
| last chained evaluation ends | 08:59:07 |

- The 48 chained evaluations waited about 6 h with reason Priority. The night before, the same kind of job waited about 1 h.
- At 06:51 the scheduler estimated starts between 2026-12-02 13:59 and 2026-12-03. The jobs started 45 minutes later. The estimate is a worst case.
- At 06:51 another account had 246 pending jobs in the partition.
- The longest evaluation took 28 min 42 s (`geo_scale` n0400). The evaluation jobs ask for 3 h. A shorter limit may help the scheduler to fit them in gaps. This is not tested.

## 13. What we know about the hospital gap (2026-12-01)

### 13.1 Facts from this note

- Three warm-start fine-tunes did not raise hospital accuracy (sections 11 and 12.4). Two of them are about 2 points below `e22a_grep__lg` on the pooled name variants.
- The thin floor plans match the hospital on 8 shape measures (section 4.2). `e22a_grep__lg` still scores 100% (n=48) on the thin test set and about 90% (n=660) on the hospital.
- So graph shape, as measured by these 8 numbers, does not cause the hospital failures.
- The pilot was launched before the "before" evaluation on the thin test set was read. A cheaper order: evaluate `e22a_grep__lg` on a candidate test set first, and train only if it fails there as on the hospital. That check is one evaluation job of about 5 minutes.

### 13.2 What the shape match did not cover

These properties of the thin sets were not matched to the hospital. None was compared with the hospital tasks:

- Tasks: the thin corpus is 74.5% direct. The thin test set has 3 via tasks in 48 and no route above 30 hops (section 4.3).
- Names: one naming scheme, the descriptive templated names.
- Starts: the thin test set has 24 named starts in 48 tasks (section 4.3). The hospital tasks use named starts that differ from the robot location.
- Goals: the position of the goals in the graph. The hospital failures end at the periphery (section 13.3).
- Sample: one building. A match on its 8 numbers is a weak test.

### 13.3 Facts from earlier e22 notes (not re-tallied here)

Sources: project notes of 2026-11-24 to 2026-11-30 and `docs/e22_nov_30_updates.md`.

Hospital set C, one pass (n=138 tasks):

| model | accuracy |
|---|---|
| `text_edges` (3 epochs) | 98.6% |
| `base` (untrained, edge list in the prompt) | 92.8% |
| `e22_grep` | 89.9% |
| `e22b_grep__lg_multilabel` | 87.7% |
| `e22a_grep__lg` | 87.0% |

- The hospital is easy when the edge list is in the prompt. `base` is above every grep model there.
- The grep models get no edge list as text. Object-to-region links reach them only through the graph channel.
- Failure type of `e22a_grep__lg` on set C: 17 of 18 failures have a correct start and valid edges, and a wrong end region.
- Wrong ends pile onto periphery regions: 56% against 14% by chance (n=147 failures over models and naming sets). The median wrong route has 6 hops while the goal is 9 hops away.
- Names matter: on the same hospital graph, descriptive names gave 95.0% and `region_N` names 80.0% (n=60).
- Ruled out earlier: the wrong end is not a structural look-alike of the goal on the hospital.
- Hospital properties outside the training range, besides shape: 37 regions (training minimum 40), and 100% of goal regions hold an object (training 44% to 88%).
- Prompt differences: the region list is alphabetical in the hospital files and never in training. Hospital prompts have 769 to 898 tokens against 1,147 to 1,603 in training.
- The graph encoder gets no geometry and cannot tell an object node from a region node.

Untested harness differences between training and evaluation (they apply to every test set):

- The evaluation draws the unseeded graph probes twice per task, once for the prompt and once for the generated text. Training draws them once.
- The generation prompt ends with an empty thinking block of 4 tokens that training sequences never contain. `answer_start` is 4 tokens late in training for the same reason.

## 14. Candidate follow-ups (proposals, nothing launched)

Order: cheapest and most informative first.

1. Paired per-task tally of the hospital results (Mac, no GPU). Copy the results of the 4 models from betty. Find the tasks that fail in every pass and model. Check their goal position, route length, task type and start type.
2. One-factor edits of the hospital files, evaluated on `e22a_grep__lg` (one 5-minute job each). Candidates: shuffled region list order, goals moved off the periphery, fewer goal regions with an object, 3 added filler regions to reach 40. An edit that restores accuracy names the cause.
3. The reverse edits on the thin test set (alphabetical region list, periphery goals, the hospital task template). An edit that breaks the 100% names the cause from the other side.
4. Harness controls on the hospital sets: seeded probes with one draw for prompt and generated text, and a generation prompt without the empty thinking block. Each needs a small code switch and about 9 evaluation jobs. A gain here needs no retraining.
5. Object-to-region lines as text in the grep prompt, without the full edge list. The failures are wrong ends, and the models with links in text do not end wrong. This needs a training run.
6. A node-type input for the graph encoder (region or object). This needs a training run from the base start.
7. Only if a fine-tune is used again: fix the warm-start recipe first. Test `fusion_lr_mult=1.0` on the mix-only control, with `geo_scale` n0400 as the gate (section 12.6).
8. A second real building for evaluation. One building cannot separate a hospital quirk from a general gap.

## 15. Paired hospital routes and the Pennovation export (2026-12-02)

### 15.1 A change of destination can leave the entire route unchanged

On the neutral hospital sweep, `e22a_grep__lg` sometimes takes the same route from the same start when the user explicitly requests different destination regions. This localises one failure beyond the object-to-region lookup. Both destination recognition and using a recognised destination to choose the route remain possible explanations.

These are all three pairs with byte-identical route answers among the 43 same-start, different-goal pairs in the 60-task neutral `hosp_named_goal` file. The prompts within each pair differ only in the requested destination. For readability the table drops the `region_` prefix from the returned paths. Task IDs are zero-based.

| Task IDs | Start | Requested regions | Identical returned route |
|---|---:|---|---|
| 28, 46 | 1 | 19, 10 | 1 → 2 → 25 → 12 → 26 → 13 → 19 |
| 37, 40 | 12 | 10, 18 | 12 → 26 → 13 → 19 |
| 41, 56 | 31 | 32, 18 | 31 → 1 → 2 → 25 → 12 → 26 → 13 → 19 |

All three pairs recur when the prompt gives both the object and its host region. The model reaches each of regions 10, 18 and 32 from other starts in the same named-goal file. Task 46 also ends in the physical west storage room in all three Mac set C passes under **both** naming schemes. Its first two moves are on a shortest route to reception. At the imaging-area exit, the predicted route takes `inner_west_hall_3 → inner_west_hall_1` toward storage. Continuing through `inner_west_hall_2` instead leads to the south corridor and reception. [Saved predictions](../outputs/e22_geometric_scale/diag_names/results/e22_geo_mix_greg_k54eyujs/hosp_named_goal/hospital_v4_length_sweep_neutral.json) · [Simulator reference paths](../data/hospital_graphs/hospital_v4_length_sweep.sim_meta.json)

Across the 120 paired descriptive and neutral tasks, replacing the object description with the region name rescued 5 failures and broke 2 successes. Nine tasks still failed under both phrasings, ten when the host was given as an additional hint. The pairs above directly demonstrate insensitivity to the destination on particular generations. The accuracy differences also include variation from the unseeded graph probes.

The audit independently graded 1,020 raw answers from the checkpoint. It reconciled region names by physical coordinates, checked the edge sets, and used simulator start/goal metadata. Its verdict agreed with the saved grader on every row. The 660 name-variant rows are eleven presentations of **60 physical tasks**. The other 360 rows are the two 60-task sweeps in each of three set C passes.

- In the first local name-variant pass there were 64 failures. Of these, 58 followed only region edges from the correct start to a wrong end. **None of the 58 was a truncated shortest route to the requested region**. On this direct-task sweep an answer is such a prefix exactly when its hop count plus the remaining shortest distance equals the oracle distance. A longer valid route could still reach the goal.
- Of the 58, **27 ended at the west storage room** across nine physical tasks. In the neutral named-goal condition alone, seven of the eight valid wrong-end routes finished there.
- Across the three set C sweep repeats, 99/120 task-and-naming combinations always passed, nine always failed, and twelve changed verdict. These repeats are all from the pre-fine-tune checkpoint. The three warm starts' raw predictions still require Betty access.
- One correction to section 13.2 affects comparisons with deployment. The sweep files used for these Mac name-variant results omit `keep_robot_location`. Under the standard evaluation path the simulator starts at the task's `init_node`, including when the text names it. The original graph file has `plaza_1` as the robot location. [Source tasks](../outputs/e22_geometric_scale/diag_names/hosp_base/test_graphs/hospital_v4_length_sweep_neutral.json) · [Evaluator](../src/prism/eval/evaluate.py)

### 15.2 Pennovation already supplies an independent test

The 71-region export is on this Mac in `~/Downloads/pennovation_site71/`. Both labelings contain the same 268 physical tasks, 88 region edges and **zero objects**. The task mix is 68 plain, 68 via, 64 avoid-detour and 68 avoid-offpath. All 536 simulator reference routes pass the current project grader, including the via and avoid requirements.

Arjun reports 30 wrong-region endings among 54 failures on the numbered graph with the **older** e22 checkpoint (`9ansnx0j`). With the same tasks, his GREP / untrained text-edge scores were 214/268 and 217/268 for numbered regions, and 194/268 and 178/268 for realistic names. Thus a wrong destination is already observed on a building without any object lookup, and the ordering of the two models depends on the naming scheme. A Pennovation rollout of `k54eyujs` is still needed. [Export and original scores](/Users/jporras/Downloads/pennovation_site71/README.md) · [Arjun's failure breakdown](2026-11-18%20e22_arjun_robot_sim_results.md)

### 15.3 A controlled evaluation ready on the Mac

GREP matches exact token sequences for node IDs when attaching graph information to token positions. On the 120 named-goal hospital prompts and 536 Pennovation prompts, **zero** user turns had a matched span for the goal region. The system graph lists the node IDs in both conditions. A human can recognise “region 10” as `region_10`; the LLM must make that connection between the user turn and the system list. An exact-ID replacement gives the task mention a direct graph association. The original thin test also lacks a goal-region span on 47/48 tasks and achieved 48/48, so absence of a span alone is insufficient to explain the hospital gap. [Matcher](../src/prism/models/gnn_llm.py) · [Control generator](../scripts/e22_literal_goal_control.py)

Prepared a pair of folders for each site in `outputs/e22_geometric_scale/hospital_diagnosis/goal_control/{hospital,pennovation}/{spoken,literal}/test_graphs`. The literal arm replaces just the destination phrase. The graph, start wording, via/avoid wording, answer and acceptance criterion are identical within pairs. The checkpoint tokenizer and production matcher find the requested goal in the user turn on all 656 literal rows. The grader accepts all 1,312 full oracle routes across arms and rejects all 1,312 routes cut one step before the goal.

Run the paired hospital conditions first on `k54eyujs` with the usual route-only evaluator. Check the full table of rescues and regressions and the repeated paths of tasks 28/46, 37/40 and 41/56. A repeatable improvement would implicate the language-to-graph interface. Changing the spelling also changes tokenisation, so separating the spelling effect from the graph-span effect would require an injection ablation with identical text. Persistent errors even with a literal goal would favour testing how the planner selects the onward branch using a known destination. On Pennovation, compare the same checkpoint under both namings and keep plain, via and avoid outcomes separate. No new rollout accuracy was measured on this Mac.

### 15.4 Two checks on alternative explanations

**Object-list order.** The synthetic generator emits objects while iterating over regions. In all 8,755 `geo_v2_mix` training rows, all 2,368 thin training rows and all eight thin test graphs, the listed objects' host-region positions are in nondecreasing order. The hospital violates this ordering. For example, the first five listed objects are hosted by regions in positions 9, 24, 6, 7 and 37. The ordering gives a synthetic planner a positional clue to containment. Whether the model uses it requires an object-order intervention. It could contribute to the hospital object-goal errors. The errors on named-goal pairs and the object-free Pennovation site persist as separate observations. [Generator](../scripts/generate_eval_graphs.py) · [Ordering and embedding audit](../scripts/e22_hospital_graph_probe.py)

**Separate random probes at prompt and decode time.** I loaded the saved checkpoint's graph encoder and fusion projection on CPU. For each region, I identified its closest region by cosine in an independently drawn set of projected vectors for the same graph. Across 16 disjoint pairs of draws, the correct identity was recovered on 558/592 hospital comparisons (94.3%), 4,766/5,120 thin comparisons (93.1%) and 932/1,136 Pennovation comparisons (82.0%). The same-draw control recovered every region on all three sets. For the 58 observed hospital wrong-end walks, the wrong end was closer than the true goal's own vector in only 1 of 928 comparisons. This checks a specific mechanism in which a second draw swaps the goal with the emitted endpoint under cosine lookup. The LLM uses learned attention and residuals, so only a rollout that reuses the draw can measure its impact on planning accuracy. Repeated draws on one building are technical replicates. [CPU probe output](../outputs/e22_geometric_scale/hospital_diagnosis/graph_probe.txt)

### 15.5 Reproduction

Run at the repository root with the project environment active. The output path below is ignored by git.

```bash
export PYTHONPATH="src:$HOME/sourcecode/SPINE/src"
out=outputs/e22_geometric_scale/hospital_diagnosis
python scripts/e22_hospital_route_audit.py --set-c hospital_c hospital_c_rep1 hospital_c_rep2 --out "$out/baseline"
python scripts/e22_literal_goal_control.py --penn "$HOME/Downloads/pennovation_site71" --out "$out/goal_control"
python scripts/e22_hospital_graph_probe.py --routes "$out/baseline/routes.tsv" --penn "$HOME/Downloads/pennovation_site71"
```

The first script writes one row per saved answer to `baseline/routes.tsv` and the matched same-answer pairs to `baseline/same_answer.tsv`. It also accepts a run basename and variant suffix for the warm-start files once copied into the same local layout.

## 16. Plaza destination and edge-list controls (2026-12-03)

On the 37-region hospital with neutral names, e22a reached all 60 explicitly named destinations when it received the standard text-edge prompt. Its graph encoder and trained weights stayed active in every e22a condition. Changing just the destination spelling from ordinary prose to its exact graph ID gave the same 51 successes and nine failures. These 60 cases name the destination region directly. The original object-goal hospital benchmark asks a different question.

| Checkpoint and prompt | Correct / 60 | Gains / losses against e22a spoken | Routes identical to e22a spoken |
|---|---:|---:|---:|
| e22a, graph input, spoken destination | 51 | — | 60 |
| e22a, graph input, exact destination ID | 51 | 0 / 0 | 59 |
| e22a, graph input plus standard text-edge prompt, spoken destination | 60 | 9 / 0 | 44 |
| Three-epoch text-edge checkpoint, native prompt, spoken destination | 59 | 9 / 1 | 41 |

The three previously identified same-start pairs (28/46, 37/40, 41/56) all reproduced. Each pair received the same graph-probe seed across destinations and prompt conditions. Under both destination spellings all six walks ended at `region_19`, the requested destination for task 28 only. Adding the standard text-edge prompt to e22a sent all six walks to their requested destinations. This intervention changes instructions, supplies both kinds of explicit edges, and repeats node IDs where graph information can be attached. The four controlled prompt variants use one checkpoint to separate the effect of the instructions from each list.

Plaza used two RTX A6000s, the original Gemma base revision, NF4 evaluation and greedy decoding. Each worker checked all 820 loaded LoRA tensors against its saved checkpoint. The independent checker reconstructed each verdict from the route, simulator metadata, and graph edges. All 240 verdicts in the table matched the project grader. These scores are matched within this plaza run. [Experiment configuration](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/run_manifest.json) · [Per-task audit](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/verified_tasks.tsv) · [Paired routes](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/paired_tasks.tsv)

On the descriptive-name rerender of the same 60 explicitly named hospital goals, e22a scored 56/60 with spoken names and 55/60 with exact IDs (zero gains, one loss, 52 identical routes). On the neutral file, all nine erroneous spoken-goal routes were valid walks. Eight ended in `region_19`.

On the original 60 **object-goal** tasks with neutral region names, e22a scored 44/60. The same checkpoint with both sets of explicit edges scored 51/60 (10 gains, three losses). The trained text-edge model scored 56/60 (14 gains, two losses against native e22a). All 16 native errors were valid walks ending in the wrong region. Giving e22a the spoken name of the target region instead of the object raised 44/60 to 51/60 on the same physical tasks, with seven gains and zero losses. With both sets of explicit edges, seven of the nine object-goal errors clustered on just two object hosts. All four X-ray viewer requests ended in `region_25` instead of its neighbor `region_2`, and three of five wheelchair requests ended in `region_32` instead of its neighbor `region_3`. Both wrong names extend the correct ID, and both wrong regions are physical neighbors. The observations alone do not distinguish those explanations. [Original routes and independent grading](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/verified_tasks.tsv)

On tasks 28, 46, 37, 40, 41 and 56 the standard edge-list instructions alone gave 3/6 on named goals. Keeping those instructions fixed and showing only object-to-region links also gave 3/6, with the same three errors. Showing only region-to-region adjacency gave 6/6. Keeping the original graph-model instructions and appending both lists also gave 6/6. These six tasks were selected from previous failures. A separate panel selects two task IDs per oracle hop count, 24 total, by a hash of the ID independent of the scores. [Panel selection](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/hospital_panel.json) · [Exact prompt interventions](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/edge_control.py)

Both Pennovation-71 spoken inputs match the original site exports on all 268 task records and on the complete graph. A separate size control appends 269 regions through a single bridge to the numbered site. The original 71 regions keep their order, IDs, edges and pairwise distances. All 268 original tasks keep the same minimum feasible distance under their via/avoid constraints. The project grader accepted all 268 reference walks on the padded graph and rejected each walk truncated one step before the destination. The 32-task matched panel contains two task IDs in each within-kind hop quartile. Arjun's independently partitioned 340-region site is a different graph. [Size-control construction](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/build_size_control.py) · [Panel and bridge placement](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/size_control/panel.json)

### 16.1 Which explicit edges help on matched hospital tasks

The hop-balanced neutral hospital panel contains two of five tasks at each length from 1 through 12, sampled independently of model outcomes. Four of the six previously identified cases also fell in this panel. Each column below uses the same 24 physical start–goal pairs and model weights. A named-goal task identifies the region in ordinary prose. An object-goal task names the object in that region.

| e22a system prompt | Named goal, correct / 24 | Object goal, correct / 24 |
|---|---:|---:|
| Native graph-model instructions, no explicit edges | 17 | 16 |
| Standard text-edge instructions, no explicit edges | 19 | 18 |
| Same text-edge instructions, object-to-region list only | 21 | 20 |
| Same text-edge instructions, region adjacency only | 24 | 21 |
| Native graph-model instructions, both sets of explicit edges | 24 | 22 |

With instructions held fixed, region adjacency rescued five named-goal cases, with zero regressions. On object goals it rescued four cases and broke one. The object-to-region list rescued two named-goal cases with zero regressions, and three object-goal cases with one regression. An explicit edge list changes the tokens the language model reads and the places where the graph encoder can attach node information. These comparisons establish an effect of showing the list. [Per-task paired outcomes](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/panel_results.tsv)

On the same 24 named goals, appending a shuffled second copy of the 37 region names to the existing node list raised the native score from 17/24 to 23/24 (six gains, zero losses). Appending a shuffled list of the 80 edge endpoints, with each region occurring once per incident edge, gave 24/24 (seven gains, zero losses). Both variants kept the native instructions and showed no edge pairs. Both scored 6/6 on the same-start cases, up from 1/6. The system prompt grew from 725 tokens to 900 and 1,100 respectively. The two interventions vary both mention count and frequency, so their one-task difference does not isolate an effect of node degree. [Prompt audit](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/followup_input_audit.json)

With the repeated-name text identical token for token, disabling graph injection only on the 37 additional mentions reduced accuracy from 23/24 to 14/24. Nine tasks regressed and none improved. On the six same-start cases, the score fell from 6/6 to 2/6. The input audit checked all 26 unique tasks from the two panels and verified that the 37 excluded assignments occurred inside the added portion of the region list. Graph information at the repeated positions accounts for the measured benefit of that prompt on this panel. [Checked inputs](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/followup_input_audit.json) · [Paired outcomes](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/panel_results.tsv)

### 16.2 Which topology does e22a follow?

The 24 hop-balanced neutral named-goal cases were reevaluated with conflicting inputs. Two deterministic rewirings change every one of the 40 region connections. Each preserves connectivity, every region's degree, the list of left endpoints in order, and the token histogram and length of the prompt. Each condition supplies only explicit region-to-region edges. A replay through the plaza generation boundary verified the actual text token IDs and the PyG edges. Swapping only the encoder graph left the language-model input byte-identical. [Input audit](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/prompt_input_audit.json)

| Region graph sent to encoder | Explicit adjacency | Reached goal on original graph / 24 | Reached goal on rewired graph / 24 | Original / rewired / other generated steps |
|---|---|---:|---:|---:|
| Original | Original | 24 | 0 | 182 / 0 / 0 |
| Original | Rewiring 71 | 23 | 0 | 155 / 0 / 1 |
| Original | Rewiring 89 | 22 | 0 | 152 / 0 / 1 |
| Rewiring 71 | Original | 0 | 24 | 0 / 144 / 0 |
| Rewiring 71 | Rewiring 71 | 0 | 24 | 0 / 144 / 0 |

On these tasks e22a follows the topology supplied to the graph encoder even when the explicit edges disagree. Showing additional region IDs helps it reach the requested goal even when the explicit edge pairs are incorrect. The experiment preserves the degree counts and the ordering of the left endpoints, so it leaves open which property of the additional mentions helps. The 24 tasks come from one building. [Routes scored against both graphs](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/rewiring_results.tsv)

### 16.3 Pennovation graph-size control

On the 32 numbered Pennovation tasks selected by simulator task kind and hop quartile, Arjun's old e22 scored 23/32 and e22a scored 25/32 on the original 71-region export. Six tasks improved and four regressed. With the same e22a, requests and grading rules, adding 269 regions through the single bridge lowered accuracy to 17/32, a drop of 25 percentage points. Nine previously correct tasks became incorrect, one previously incorrect task became correct, and 12 generated routes remained identical. By task kind, original → padded was 5→3 plain, 6→3 via, 6→4 avoid-detour, and 8→7 avoid-offpath, each out of eight. This manipulation increases both the graph encoded by GREP and the number of region IDs listed in the prompt. The simulator's minimum feasible hop count stays fixed for every task. [Paired size results](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/panel_results.tsv)

On the realistic-name rerender of those same 32 original Pennovation tasks, the old checkpoint scored 23/32 and e22a scored 29/32 (six gains, zero regressions). The numbered-name result was 23/32 versus 25/32. All four cells used the same plaza evaluator and precision. They are panel scores, distinct from Arjun's reported whole-site numbers.

Matching regions by coordinate recovered every edge and all 268 starts, goals, via nodes and avoid nodes across the two official naming schemes. Each old/new checkpoint comparison shared its random seed within the scheme. The official numbered and realistic runs derive seeds from different filenames and start labels, so a score difference across those schemes also includes a change in probe draw.

No reference route in the numbered 32-task panel touched the original node used to attach the extension. The seven original e22a failures comprised four invalid walks or starts, two valid walks ending in the wrong region, and one valid walk violating a task constraint. After padding, the 15 failures comprised 12 invalid walks or starts, two valid wrong ends, and one constraint violation. This differs from the neutral hospital named-goal sweep, where all nine native e22a failures were valid walks to the wrong region. [Row-level checks](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/verified_tasks.tsv)

### 16.4 Numbered node names and decode timing at 340 regions

| Regions in graph | Regions listed in prompt | Names recognized by graph injection during generation | Correct / 32 | Invalid walks or starts |
|---:|---:|---:|---:|---:|
| 71 | 71 | 71 | 25 | 4 |
| 340 | 340 | 340 | 17 | 12 |
| 340 | 71 | 340 | 9 | 23 |
| 340 | 71 | 71 | 24 | 4 |

The last two rows used the same 340-node graph, identical language-model input tokens, and the same graph-to-token assignment in the prompt. Restricting which node names the graph-injection code recognizes during generation rescued 16 tasks and broke one. The language model kept its full output vocabulary in both conditions. Neither condition generated any of the 269 added node IDs. The two short prompts gave the language model exactly the text it received for the original 71-node site. With the 71-name matcher, 24 of 32 complete routes also reproduced the original 71-node result byte for byte. [Prompt and graph audit](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/size_input_audit.json) · [Paired routes and verdicts](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/panel_results.tsv)

Adding the 269 numeric names makes 24 more of the original 71 names token prefixes of longer IDs. For example, after emitting `region_10`, the generation hook waits one more token because the model might be writing `region_100`. That changes when the current node receives graph attention and its structural representation. Eight original names had an extendable spelling with the 71-name matcher and 32 did with the 340-name matcher. A separate CUDA replay found the random probe values for all 71 original nodes were bit-identical at both sizes on both successive draws for all 26 distinct start seeds in this panel. These controls identify a decoder-side effect on the synthetic extension. The effect on Arjun's 340-region partition is unknown. [Name matcher audit](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/matcher_input_audit.json) · [CUDA probe audit](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/probe_draw_audit.json)

Keeping the full 340-name prompt, graph and matcher, we tested the opposite rule of attaching a recognized node immediately even when its name could still extend. Accuracy fell from 17/32 to 2/32 (one gain, 16 losses). The generation hook still recognized longer names once their digits arrived. A blanket early assignment can attach the graph signal for a short ID while the model is spelling a longer one. The observed gain from restricting the name inventory in the short prompt does not carry over to this timing change on the full prompt. [Token-by-token replay](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/prefix_timing_audit.json) · [Paired panel](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/panel_results.tsv)

Giving every one of the 340 regions a three-digit ID (for example, `region_010`) eliminated every token-prefix collision and kept all nodes visible and recognizable. It scored 8/32, with two gains and 11 losses against the usual numeric names. Sixteen routes included at least one otherwise recognizable ID without its leading zeros. Allowing those spelling variants at grading time still gave 8/32. The graph and seed stayed fixed, while the language model saw a different spelling in the prompt and had to generate it in its answer. All 268 simulator reference routes passed the strict grader after renaming, and their 268 endpoint-truncated versions failed. [Input audit](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/followup_input_audit.json) · [Strict and normalized grading](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/fixed_width_format.tsv)

On the original 71-node graph, the same three-digit naming convention scored 21/32, compared with 25/32 for the native labels (one gain, five losses). Normalizing leading zeros at grading time raised it to 22/32.

### 16.5 Full Pennovation-71 export

On all 268 original numbered tasks, native e22a scored **214/268 (79.9%)**. Arjun reported 214/268 for old e22 on these files. Equal totals leave open which individual tasks changed. The three-epoch trained text-edge checkpoint reached **248/268 (92.5%)** on plaza, 34 additional successes or 12.7 percentage points. On the matched tasks it gained 43 and lost nine relative to e22a. Arjun's numbered text-edge result of 217/268 used untrained Gemma. [Export and historical totals](</Users/jporras/Downloads/pennovation_site71/README.md>) · [Plaza grader results](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/site_summary.tsv)

| Checkpoint and prompt | Plain / 68 | Via / 68 | Avoid detour / 64 | Avoid off-path / 68 | Invalid walk or start | Valid walk, wrong endpoint | Valid walk, right endpoint, violated constraint |
|---|---:|---:|---:|---:|---:|---:|---:|
| e22a graph | 56 | 55 | 47 | 56 | 30 | 23 | 1 |
| Trained text-edge | 67 | 62 | 56 | 63 | 2 | 11 | 7 |

Every numbered e22a route began at the requested start. Of its 30 invalid walks, 19 ended at the requested destination anyway. The first invalid step jumped between distinct nonadjacent known regions in 16 cases, involved an unknown ID in nine, and repeated the current node in five. Both invalid text-edge walks included an unknown ID and reached the requested destination. This makes endpoint-only scoring especially misleading for e22a on this export. [Per-route audit](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/verified_tasks.tsv)

There were 34 pairs of tasks with the same start, identical via and avoid requirements, and different destinations. Native e22a returned the same complete route for one pair and the trained text-edge checkpoint for zero pairs. Both members of every pair had the same graph-probe seed. Of the 34 pairs, 27 came from plain tasks. The hospital's previously identified same-start errors recur much less often on this numbered 71-region site. [Route-reuse tally](../outputs/e22_geometric_scale/hospital_diagnosis/plaza_20261203/goal_swap_pairs.tsv)

At JP's return on December 3, the four plaza workers and all three follow-up schedulers stopped. All completed per-task outputs were synced to the Mac and checked against the simulator metadata. On the realistic-name export, native e22a completed 73/268 tasks and the trained text-edge checkpoint completed 149/268. These are completion counts. The same-harness old e22 checkpoint panels finished on 32 tasks per naming scheme; the full old-checkpoint rerun and the Pennovation repetition control did not launch. The authentic Pennovation partitions with 147, 254 and 340 regions were unavailable for this run.

## 17. A node list at the beginning and end of a hospital prompt

JP proposed presenting the node inventory before and after the planning request. The primary condition puts the original graph block first in the system message, followed by the original instructions. It appends the region and object lists, in their original order, after the user task. The graph encoder receives the original edges. The language model sees no edge pairs. All variants use e22a with the same weights, precision, task text and per-start probe seed.

For the first neutral hospital object-goal task the native prompt had 770 tokens and 52 graph-matched mentions covering 51 nodes. Repeating the whole inventory gave 1,036 tokens and 103 matched mentions, whether the first graph block was before or after the instructions. Repeating only regions gave 949 tokens and 89 matched mentions at all three tested positions. A generation-boundary audit checked all seven layouts on each of the eight input files. [Verified input layouts](../outputs/e22_geometric_scale/hospital_diagnosis/hospital_bookends/input_audit.json)

The discovery benchmark is the original hospital Set C (138 entries, including two renderings of 60 physical routes). A separate confirmation set has 96 new physical start–goal pairs on the v4 floor plan, eight at each distance from one to 12 hops. Each length has four descriptive-name and four neutral-name queries, all asking for an object. Resolving the natural-language start and object phrases back to coordinates verifies that no confirmation pair appears among the original v4 tasks. The selection and paired confirmation rules were fixed before inference. [Experiment design](../outputs/e22_geometric_scale/hospital_diagnosis/hospital_bookends/design.md) · [Frozen inputs and oracles](../outputs/e22_geometric_scale/hospital_diagnosis/hospital_bookends/oracle.json)

The primary beginning-and-end layout raised Set C from 114/138 to 124/138 (82.6% to 89.9%, 16 gains and six losses). The 60 neutral object-goal routes went from 44 to 53 (12 gains and three losses); their descriptive counterparts went from 55 to 57 (three gains and one loss). The smaller v3 and v4 files were 7/8 → 7/8 and 8/10 → 7/10. These are matched plaza results for stock and treatment. [Paired outcomes by file](../outputs/e22_geometric_scale/hospital_diagnosis/hospital_bookends/paired_results.tsv)

On the supplementary named-goal versions, stock scored 108/120 and the primary layout scored 111/120 (eight gains and five losses). For the 180 stock tasks that overlap the earlier plaza run and share its stored seed, 179 verdicts and 174 complete routes reproduced. The one verdict change was descriptive named-goal task 50. [Per-task records](../outputs/e22_geometric_scale/hospital_diagnosis/hospital_bookends/verified_tasks.tsv)

| First inventory and repeated list | Set C correct / 138 | Gains / losses vs stock |
|---|---:|---:|
| Native graph block, single inventory | 114 | — |
| Graph first, regions and objects after the task | 124 | 16 / 6 |
| Graph first, regions after the task | 121 | 15 / 8 |
| Native graph block, regions and objects after the task | 125 | 17 / 6 |
| Native graph block, regions after the task | 124 | 15 / 5 |
| Repeat the region list immediately, same order | 129 | 17 / 2 |
| Append one shuffled copy to the existing region list | 130 | 18 / 2 |

The shuffled adjacent copy scored 8/8 on v3, 9/10 on v4, 60/60 on the descriptive sweep and 53/60 on the neutral sweep. The fixed selection rule chose this layout for fresh confirmation. The same-order adjacent variant differs by only one correct task and also uses a second list heading. This comparison leaves the role of order unresolved. [Discovery pairs](../outputs/e22_geometric_scale/hospital_diagnosis/hospital_bookends/paired_results.tsv)

On the supplementary named-goal files, the shuffled adjacent copy reached 119/120, compared with 108/120 for stock (12 gains, one loss). On the first probe seed for the **96 new physical routes**, it reached 91/96 against 83/96 for stock (10 gains, two losses; two-sided exact paired p = 0.0386). The descriptive half went from 45/48 to 48/48 and the neutral half from 38/48 to 43/48. These new routes were absent from the prompt-selection data. [Confirmation pairs](../outputs/e22_geometric_scale/hospital_diagnosis/hospital_bookends/paired_results.tsv)

On the second matched probe seed, stock scored 83/96 and the adjacent copy scored 90/96 (nine gains, two losses; exact paired p = 0.0654). Descriptive names went from 44/48 to 48/48, and neutral names from 39/48 to 42/48. The intervention met all prespecified confirmation criteria. All 96 predictions in each arm on each seed were valid walks. The changes in correctness came entirely from reaching a different endpoint. Six of the rescued tasks and both regressions were the same across seeds. The primary estimate is an 8.3-percentage-point improvement on the first seed; the second gave 7.3 points on the same physical routes. Generalization beyond this hospital remains unmeasured. [Confirmation design](../outputs/e22_geometric_scale/hospital_diagnosis/hospital_bookends/design.md) · [Raw-route checks](../outputs/e22_geometric_scale/hospital_diagnosis/hospital_bookends/verified_tasks.tsv)

On the original neutral hospital sweep, suppressing graph injection at just the 37 repeated names, with identical text tokens, reduced accuracy from 53/60 to 37/60 on object goals and from 60/60 to 36/60 on named goals. All 40 changes in verdict were regressions. The independent prompt audit checked the removed token spans on every affected task. This establishes that graph injection at the extra mentions matters for this intervention. It does not separate the attention bias from the graph-vector addition at those positions. Across both phases the independent simulator-based scorer agreed with the project grader on all 1,950 predictions. [Graph-injection control](../outputs/e22_geometric_scale/hospital_diagnosis/hospital_bookends/binding_ablation.tsv) · [Span audit](../outputs/e22_geometric_scale/hospital_diagnosis/hospital_bookends/ablation_near_shuffled.json)

## 18. Transfer of the hospital prompt to Pennovation-71

After selecting the adjacent shuffled copy on the hospital, we applied the same prompt code and shuffle seed (1203) to both original Pennovation-71 exports. E22a used the same weights, greedy decoding, task text, and per-start probe seed in each paired comparison. The two naming schemes render the same 268 physical tasks. Of the 536 native predictions, 341 came from the earlier identical evaluation and 195 completed in this run. All 536 repeated-list predictions were newly generated. [Frozen inputs and run manifest](../outputs/e22_geometric_scale/hospital_diagnosis/pennovation_transfer/manifest.json)

| Region names | Native e22a | Repeated region list | Change | Paired gains / losses | Two-sided exact paired p |
|---|---:|---:|---:|---:|---:|
| Numbered | 214/268 (79.9%) | 238/268 (88.8%) | +9.0 points | 36 / 12 | 0.00072 |
| Realistic | 238/268 (88.8%) | 254/268 (94.8%) | +6.0 points | 17 / 1 | 0.00014 |

On the numbered export, invalid walks fell from 30 to 13 and valid walks ending in the wrong region fell from 23 to nine. On the realistic export, the same counts were 17 to two and eight to five. Routes with the correct endpoint that violated a constraint rose from one to eight for numbered names and five to seven for realistic names. The numbered detour-avoid subset changed from 47/64 to 48/64, while the realistic version improved from 48/64 to 55/64. [Paired task types and results](../outputs/e22_geometric_scale/hospital_diagnosis/pennovation_transfer/summary.tsv) · [Per-task verdicts](../outputs/e22_geometric_scale/hospital_diagnosis/pennovation_transfer/verified_tasks.tsv)

At the generation boundary each of the 71 regions received one additional graph-linked mention. In representative tasks from all four task types, the extra copy added 347 tokens with numbered names and 503 with realistic names. The independent route oracle accepted all 536 simulator reference walks and rejected their endpoint-truncated versions. It agreed with the project grader for all 1,072 model predictions. This transfer test covers the original 71-region site. The authentic 147-, 254- and 340-region partitions were unavailable. [Prompt audit](../outputs/e22_geometric_scale/hospital_diagnosis/pennovation_transfer/input_audit.json)
