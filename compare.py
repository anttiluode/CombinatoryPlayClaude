"""Compare: what the player does that a word chain does not, and whether its state steers it.

Random cue triples from the map's ordinary words (lowercase, alphabetic, 4+ letters).

1. Movers, no tag, same cues, 30 steps each. Every mover leaves a path of positions (the
   player's x; a chain's current word):
     player       play.py as is
     no fatigue   the player without adaptation (expected to sink and stay)
     nn chain     word to word: next = the nearest word not yet visited
     rand chain   word to word: next = a random one of the 10 nearest not yet visited
   Read off: how far it travels from the cues, how smooth each step is, how many map regions
   (k-means, 64) it passes, and how many steps it sits still (package or word unchanged).

2. The tag (Sol's test of state against contents): same cues, two different tag words A
   and B. If the player's state matters, the stream under A drifts toward A and the stream
   under B toward B, and the two streams differ more than two untagged runs that differ
   only in noise.

3. The swap (the causal version): tag A for 15 steps, then B for 15. Does the second half
   follow B as closely as a run that had B all along?

Explore mode: descriptive numbers only.

    python compare.py --bank ../SweepSol/bank.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from play import Map, Player, unit


def kmeans(X, k=64, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        lab = np.argmax(X @ C.T, axis=1)
        for j in range(k):
            m = X[lab == j]
            if len(m):
                C[j] = unit(m.mean(0))
    return lab


def chain(M, cues, steps, mode, rng):
    cur = int(np.argmax(M.full @ M.vec(cues)))
    seen = {M.index[w] for w in cues} | {cur}
    path = [M.full[cur]]
    words = [cur]
    for _ in range(steps - 1):
        s = M.full @ M.full[cur]
        order = [int(i) for i in np.argsort(-s)[:200] if int(i) not in seen]
        cur = order[0] if mode == "nn" else int(rng.choice(order[:10]))
        seen.add(cur)
        path.append(M.full[cur])
        words.append(cur)
    return np.array(path), words


def path_stats(M, lab, P, cue_vec, lit_sets):
    nearest = np.argmax(P @ M.full.T, axis=1)
    smooth = float(np.mean(np.sum(P[1:] * P[:-1], axis=1)))
    travel = float(1 - P[-1] @ cue_vec)
    regions = len(set(lab[nearest].tolist()))
    still = float(np.mean([len(a & b) / max(len(b), 1) >= 0.6 for a, b in zip(lit_sets[:-1], lit_sets[1:])]))
    distinct = len(set().union(*lit_sets))
    return {"travel": travel, "smooth": smooth, "regions": regions, "still": still, "distinct": distinct}


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", default="../SweepSol/bank.json")
    ap.add_argument("--layer", default=None)
    ap.add_argument("--triples", type=int, default=200)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    M = Map.load(a.bank, a.layer)
    lab = kmeans(M.full)
    rng = np.random.default_rng(a.seed)
    pool = [w for w in M.words if w.isalpha() and w.islower() and len(w) >= 4]
    S = a.steps
    res = {"movers": {k: [] for k in ["player", "no fatigue", "nn chain", "rand chain"]},
           "tag": [], "swap": []}
    for n in range(a.triples):
        cues = list(rng.choice(pool, 3, replace=False))
        A, B = rng.choice([w for w in pool if w not in cues], 2, replace=False)
        cv = M.vec(cues)
        # ---- 1. movers
        for name, kw in [("player", {}), ("no fatigue", {"fatigue": 0.0})]:
            P = Player(M, cues, seed=n, **kw)
            xs = []
            for _ in range(S):
                P.step()
                xs.append(P.x.copy())
            lit = [set(r["package"]) for r in P.log]
            res["movers"][name].append(path_stats(M, lab, np.array(xs), cv, lit))
        for name, mode in [("nn chain", "nn"), ("rand chain", "rand")]:
            Pth, ws = chain(M, cues, S, mode, rng)
            res["movers"][name].append(path_stats(M, lab, Pth, cv, [{M.words[w]} for w in ws]))
        # ---- 2. tag
        runs = {}
        for name, tag, seed in [("A", A, n), ("B", B, n), ("none", None, n), ("none2", None, n + 10 ** 6)]:
            P = Player(M, cues, tag=[tag] if tag else None, seed=seed)
            xs = []
            for _ in range(S):
                P.step()
                xs.append(P.x.copy())
            runs[name] = (np.array(xs), set().union(*[set(r["package"]) for r in P.log]))
        a_v, b_v = M.vec(A), M.vec(B)
        lean = {k: float(np.mean(v[0] @ a_v - v[0] @ b_v)) for k, v in runs.items()}
        res["tag"].append({"cues": cues, "A": A, "B": B, "lean": lean,
                           "jac_AB": jaccard(runs["A"][1], runs["B"][1]),
                           "jac_noise": jaccard(runs["none"][1], runs["none2"][1])})
        # ---- 3. swap
        sw = {}
        for name, first, second in [("A then B", A, B), ("A only", A, A), ("B only", B, B)]:
            P = Player(M, cues, tag=[first], seed=n)
            xs = []
            for t in range(S):
                if t == S // 2:
                    P.set_tag([second])
                P.step()
                xs.append(P.x.copy())
            X = np.array(xs)[S // 2:]
            sw[name] = float(np.mean(X @ b_v - X @ a_v))
        res["swap"].append(sw)

    # ---- report
    out = Path(a.out or Path("runs") / f"compare_{Path(a.bank).stem}")
    out.mkdir(parents=True, exist_ok=True)
    m = lambda rows, k: float(np.mean([r[k] for r in rows]))
    L = [f"# Compare on {M.label}", "",
         f"{a.triples} random cue triples, {S} steps each, seed {a.seed}. Explore mode: descriptive only.", "",
         "## 1. Movers (no tag)", "",
         "travel = 1 − cos(final position, cues); smooth = mean cosine between consecutive positions; "
         "regions = k-means(64) regions of the nearest word along the path; still = share of steps whose "
         "lit set kept 60% of the previous one; distinct = distinct words lit in all (a chain lights one "
         "word per step, the player 12).", "",
         "| mover | travel | smooth | regions | still | distinct |", "|---|---|---|---|---|---|"]
    for k, rows in res["movers"].items():
        L.append(f"| {k} | {m(rows, 'travel'):.3f} | {m(rows, 'smooth'):.3f} | {m(rows, 'regions'):.1f} | "
                 f"{m(rows, 'still'):.0%} | {m(rows, 'distinct'):.0f} |")
    T = res["tag"]
    lean = {k: float(np.mean([r["lean"][k] for r in T])) for k in ["A", "B", "none"]}
    toward = float(np.mean([r["lean"]["A"] > r["lean"]["B"] for r in T]))
    L += ["", "## 2. Same cues, different tag", "",
          "lean = mean over steps of cos(x, A) − cos(x, B).", "",
          f"| run | lean |", "|---|---|",
          f"| tag A | {lean['A']:+.3f} |", f"| no tag | {lean['none']:+.3f} |", f"| tag B | {lean['B']:+.3f} |", "",
          f"The A-tagged stream leaned further toward A than the B-tagged stream in {toward:.0%} of triples. "
          f"Overlap of everything lit (Jaccard): tag A vs tag B {np.mean([r['jac_AB'] for r in T]):.2f}; "
          f"two untagged runs that differ only in noise {np.mean([r['jac_noise'] for r in T]):.2f}.", ""]
    W = res["swap"]
    L += ["## 3. Tag swap at step 15", "",
          "Second half, mean cos(x, B) − cos(x, A):", "",
          "| run | second half |", "|---|---|"]
    for k in ["A only", "A then B", "B only"]:
        L.append(f"| {k} | {np.mean([r[k] for r in W]):+.3f} |")
    frac = float(np.mean([(r["A then B"] - r["A only"]) / max(r["B only"] - r["A only"], 1e-9) for r in W
                          if r["B only"] - r["A only"] > 0.01]))
    L += ["", f"Mean share of the way from A-only to B-only that the swapped run goes: {frac:.0%} "
          f"(over triples where B-only and A-only differ by more than 0.01).", ""]
    ex = T[:5]
    L += ["## Examples (first five triples)", ""] + [
        f"- cues {', '.join(r['cues'])}; A = {r['A']}, B = {r['B']}: lean under A {r['lean']['A']:+.3f}, "
        f"under B {r['lean']['B']:+.3f}" for r in ex]
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "compare.json").write_text(json.dumps(res, ensure_ascii=False))
    print("\n".join(L))


if __name__ == "__main__":
    main()
