# Synthetic floor-plan results

Each cell gives successful routes divided by tasks at that size. Bold marks the highest measured score in a column. A dash means there is no saved measurement. The paired rows use the same task and probe seed for both prompts. The repeated prompt adds a second, shuffled copy of the region list.

## Synthetic floor plans (Standard)

| Model and prompt | 40 regions | 130 regions | 200 regions | 400 regions | 550 regions | 700 regions | 1,000 regions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base Gemma + explicit edges | 39/48 (81.3%) | 17/48 (35.4%) | 11/48 (22.9%) | 6/48 (12.5%) | 6/48 (12.5%) | 7/48 (14.6%) | 4/48 (8.3%) |
| `text_edges`, 1 epoch | **48/48 (100.0%)** | 31/48 (64.6%) | 26/48 (54.2%) | 14/48 (29.2%) | 13/48 (27.1%) | 8/48 (16.7%) | 11/48 (22.9%) |
| `text_edges`, 3 epochs | 46/48 (95.8%) | 33/48 (68.8%) | 28/48 (58.3%) | 16/48 (33.3%) | 12/48 (25.0%) | 9/48 (18.8%) | 12/48 (25.0%) |
| Old `e22_grep` | **48/48 (100.0%)** | 35/48 (72.9%) | 32/48 (66.7%) | 13/48 (27.1%) | 13/48 (27.1%) | 9/48 (18.8%) | 9/48 (18.8%) |
| `e22a_grep__lg`, original, earlier run | 46/48 (95.8%) | 42/48 (87.5%) | **40/48 (83.3%)** | 29/48 (60.4%) | 20/48 (41.7%) | **19/48 (39.6%)** | 20/48 (41.7%) |
| `e22a_grep__lg`, original, paired run | 47/48 (97.9%) | **45/48 (93.8%)** | 36/48 (75.0%) | 25/48 (52.1%) | 20/48 (41.7%) | 16/48 (33.3%) | 15/48 (31.3%) |
| `e22a_grep__lg`, repeated region list, paired run | **48/48 (100.0%)** | **45/48 (93.8%)** | 37/48 (77.1%) | **31/48 (64.6%)** | **21/48 (43.8%)** | 18/48 (37.5%) | **22/48 (45.8%)** |
| `e22b_grep__lg_multilabel`, original, earlier run | 47/48 (97.9%) | 39/48 (81.3%) | 39/48 (81.3%) | 25/48 (52.1%) | 19/48 (39.6%) | 17/48 (35.4%) | 14/48 (29.2%) |
| `e22b_grep__lg_multilabel`, original, paired run | 47/48 (97.9%) | 40/48 (83.3%) | 36/48 (75.0%) | 21/48 (43.8%) | 17/48 (35.4%) | 17/48 (35.4%) | 12/48 (25.0%) |
| `e22b_grep__lg_multilabel`, repeated region list, paired run | 47/48 (97.9%) | 43/48 (89.6%) | 35/48 (72.9%) | 27/48 (56.3%) | 19/48 (39.6%) | 16/48 (33.3%) | 10/48 (20.8%) |

## Synthetic floor plans (Avoid/passthrough)

This suite pools direct, avoid, and passthrough tasks.

| Model and prompt | 40 regions | 130 regions | 200 regions | 400 regions | 1,000 regions |
|---|---:|---:|---:|---:|---:|
| Base Gemma + explicit edges | 49/69 (71.0%) | 15/72 (20.8%) | 12/72 (16.7%) | 4/72 (5.6%) | — |
| `text_edges`, 1 epoch | 63/69 (91.3%) | 43/72 (59.7%) | 33/72 (45.8%) | 13/72 (18.1%) | 6/72 (8.3%) |
| `text_edges`, 3 epochs | 66/69 (95.7%) | 45/72 (62.5%) | 29/72 (40.3%) | 21/72 (29.2%) | 5/72 (6.9%) |
| Old `e22_grep` | 54/69 (78.3%) | 42/72 (58.3%) | 27/72 (37.5%) | 12/72 (16.7%) | 0/72 (0.0%) |
| `e22a_grep__lg`, original, earlier run | 67/69 (97.1%) | **64/72 (88.9%)** | **54/72 (75.0%)** | **34/72 (47.2%)** | **14/72 (19.4%)** |
| `e22a_grep__lg`, original, paired run | **69/69 (100.0%)** | 63/72 (87.5%) | 48/72 (66.7%) | 26/72 (36.1%) | 4/72 (5.6%) |
| `e22a_grep__lg`, repeated region list, paired run | 67/69 (97.1%) | 63/72 (87.5%) | 51/72 (70.8%) | 26/72 (36.1%) | 12/72 (16.7%) |
| `e22b_grep__lg_multilabel`, original, earlier run | 68/69 (98.6%) | 54/72 (75.0%) | 43/72 (59.7%) | 26/72 (36.1%) | 6/72 (8.3%) |
| `e22b_grep__lg_multilabel`, original, paired run | 68/69 (98.6%) | 52/72 (72.2%) | 44/72 (61.1%) | 25/72 (34.7%) | 6/72 (8.3%) |
| `e22b_grep__lg_multilabel`, repeated region list, paired run | 66/69 (95.7%) | 56/72 (77.8%) | 48/72 (66.7%) | 23/72 (31.9%) | 8/72 (11.1%) |

The independent route grader agreed with the evaluation on all 1,386 predictions from the paired e22a run. [E22a paired scores](scores.tsv) · [E22b paired scores](../e22b_full_paired/final_scores.tsv) · [Earlier checkpoint results](../../postfix_results)
