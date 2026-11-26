# Compare on bank.json: Qwen/Qwen3-1.7B L14 128 PCs

200 random cue triples, 30 steps each, seed 0. Explore mode: descriptive only.

## 1. Movers (no tag)

travel = 1 − cos(final position, cues); smooth = mean cosine between consecutive positions; regions = k-means(64) regions of the nearest word along the path; still = share of steps whose lit set kept 60% of the previous one; distinct = distinct words lit in all (a chain lights one word per step, the player 12).

| mover | travel | smooth | regions | still | distinct |
|---|---|---|---|---|---|
| player | 0.797 | 0.943 | 5.3 | 2% | 253 |
| no fatigue | 0.546 | 0.980 | 1.6 | 94% | 37 |
| nn chain | 0.982 | 0.709 | 9.0 | 0% | 30 |
| rand chain | 0.987 | 0.610 | 8.6 | 0% | 30 |

## 2. Same cues, different tag

lean = mean over steps of cos(x, A) − cos(x, B).

| run | lean |
|---|---|
| tag A | +0.224 |
| no tag | -0.017 |
| tag B | -0.279 |

The A-tagged stream leaned further toward A than the B-tagged stream in 98% of triples. Overlap of everything lit (Jaccard): tag A vs tag B 0.15; two untagged runs that differ only in noise 0.46.

## 3. Tag swap at step 15

Second half, mean cos(x, B) − cos(x, A):

| run | second half |
|---|---|
| A only | -0.273 |
| A then B | +0.121 |
| B only | +0.309 |

Mean share of the way from A-only to B-only that the swapped run goes: 87% (over triples where B-only and A-only differ by more than 0.01).

## Examples (first five triples)

- cues typical, songs, resident; A = cell, B = create: lean under A +0.359, under B -0.717
- cues crash, debug, marker; A = users, B = carrot: lean under A +0.516, under B -0.688
- cues scenes, stability, invest; A = economy, B = unlock: lean under A +0.464, under B -0.147
- cues pret, predicted, concerns; A = slots, B = hands: lean under A +0.132, under B -0.006
- cues milit, writ, entr; A = seriously, B = connected: lean under A +0.175, under B -0.452
