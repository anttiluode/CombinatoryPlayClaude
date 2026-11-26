"""CombinatoryPlay: a thinker that is not a word, moving over a frozen model's word map.

"Words do not seem to play any role in my mechanism of thought ... combinatory play seems
to be the essential feature" (Einstein to Hadamard, 1945). Antti, Nov 26: a bird, a low
sun and a shadow open a whole package; the package opens the next one. Not words, not
images: something that surfs them and their parallel activation.

The map is frozen: word states of a language model (Sol's Qwen3-1.7B bank.json, or a bank
from Sweep's bank.py). The thinker has a state of its own:

  x        where it is: a direction in the map's space, usually between words
  package  what is lit up: the K words that best fit x (plus the tag), with weights.
           Like the J-space's ~25 concepts at a time, it is read in parallel, not said.
  tag      a slow state it brings: a direction that biases every reading (the "me and
           her" of the bird). Fixed from outside, or drifting slowly with x.
  fatigue  words that have been lit get tired and fade (adaptation). Without it the
           thinker sinks into one package and stays (rumination, step 512's country sink)
  T        temperature: soft or sharp package weights and how much x wanders. A
           homeostat heats it when the package stops changing and cools it when it churns
  grain    which PCA window the reading uses (Maatuska). A homeostat blurs when the
           package is more uniform than a typical K-word neighbourhood and sharpens when it
           is more scattered (Sweep's rule, measured in the full space)

One step: read the package from x; move x toward the package's weighted centre (plus a
little temperature noise); tire what was lit; adjust T and grain. Words that enter the
package are marked "unlocked" when they are in none of the previous package words' own 20
nearest: opened by the whole, not by any member. Case twins (Key, key) tire together.

Adaptation-driven hopping between attractors is a known mechanism ("latching", Treves
2005); what is new here is running it as a separate reader over a frozen LLM's map, with
grain, temperature and a tag as its own state.

    python play.py --bank ../SweepSol/bank.json --cues bird,shadow,winter
    python play.py --bank ../SweepSol/bank.json --cues bird,shadow,winter --tag love,home

Explore mode. NumPy only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

GRAINS = [("top8", 0, 8), ("top16", 0, 16), ("b4_32", 4, 32), ("top64", 0, 64),
          ("top256", 0, 256), ("full", None, None)]


def unit(v, axis=-1):
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-12)


class Map:
    """A frozen word map: centred states, PCA grains, unit directions per grain."""

    def __init__(self, words, X, centered=True, label=""):
        X = np.asarray(X, dtype=np.float64)
        if centered:
            X = X - X.mean(1, keepdims=True)
        self.Z = X - X.mean(0)
        self.words = [str(w) for w in words]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.label = label
        n, d = self.Z.shape
        _, evecs = np.linalg.eigh(self.Z.T @ self.Z)
        self.V = evecs[:, ::-1]
        self.grains, self.E = [], {}
        for name, k0, w in GRAINS:
            if k0 is not None and k0 + w > d:
                continue
            P = self.Z if k0 is None else self.Z @ self.V[:, k0:k0 + w]
            self.grains.append((name, k0, w))
            self.E[name] = unit(P)
        self.full = self.E["full"]
        rng = np.random.default_rng(0)
        sample = rng.choice(n, size=min(400, n), replace=False)
        srt = -np.sort(-(self.full[sample] @ self.full.T), axis=1)
        self.coh_ref = float(np.median(srt[:, min(20, n - 1)]))
        self.coh_near = float(np.median(srt[:, min(3, n - 1)]))
        # case twins (Key, key, KEY) tire together
        low = {}
        for i, w in enumerate(self.words):
            low.setdefault(w.lower(), []).append(i)
        self.twins = [low[w.lower()] for w in self.words]

    def pkg_coherence_ref(self, K, n_sample=300):
        """Typical mean pairwise cosine of a word and its K-1 nearest: a package-sized neighbourhood."""
        if not hasattr(self, "_pcr"):
            self._pcr = {}
        if K in self._pcr:
            return self._pcr[K]
        rng = np.random.default_rng(1)
        vals = []
        for i in rng.choice(len(self.words), size=n_sample, replace=False):
            s = self.full @ self.full[i]
            nb = np.argsort(-s)[:K]
            S = self.full[nb] @ self.full[nb].T
            vals.append(S[np.triu_indices(K, 1)].mean())
        self._pcr[K] = float(np.median(vals))
        return self._pcr[K]

    @classmethod
    def load(cls, path, layer=None):
        if str(path).endswith(".json"):
            b = json.loads(Path(path).read_text(encoding="utf-8"))
            m = b.get("meta", {})
            return cls(b["words"], np.array(b["vectors"], dtype=np.float64), False,
                       label=f"{Path(path).name}: {m.get('source', '?')} L{m.get('layer', '?')} {m.get('pcs', '?')} PCs")
        f = np.load(path, allow_pickle=False)
        layer = layer or str(f["default_layer"])
        return cls(f["words"], f[layer], bool(f["centered"]), label=f"{Path(path).stem}: {layer}")

    def vec(self, words):
        """Unit direction (full space) of a word or the sum of several unit word directions."""
        ws = [words] if isinstance(words, str) else list(words)
        missing = [w for w in ws if w not in self.index]
        if missing:
            raise KeyError(f"not in the map: {', '.join(missing)}")
        return unit(sum(self.full[self.index[w]] for w in ws))

    def in_grain(self, v, grain):
        name, k0, w = grain
        # full-space unit directions are rows of unit(Z); map a direction back through Z's scale
        q = v if k0 is None else v @ self.V[:, k0:k0 + w]
        return q / max(np.linalg.norm(q), 1e-12)

    def rank_behind(self, p, w):
        """How many words are closer to word p than word w is (0 = w is p's nearest)."""
        s = self.full @ self.full[p]
        return int((s > s[w]).sum()) - 1


class Player:
    def __init__(self, M, cues, tag=None, tag_w=0.35, tag_drift=0.0, K=12, alpha=0.5,
                 fatigue=1.0, recovery=0.85, T=0.05, T_min=0.01, T_max=0.3, noise=0.6,
                 grain=3, regulate=True, unlock_rank=20, seed=0):
        self.M = M
        self.rng = np.random.default_rng(seed)
        self.cues = [cues] if isinstance(cues, str) else list(cues)
        self.x = M.vec(self.cues)
        self.tag = None if tag is None else (M.vec(tag) if not isinstance(tag, np.ndarray) else unit(tag))
        self.tag_w, self.tag_drift = tag_w, tag_drift
        self.K, self.alpha = K, alpha
        self.phi, self.rho = fatigue, recovery
        self.T, self.T_min, self.T_max, self.noise = T, T_min, T_max, noise
        self.gi = min(grain, len(M.grains) - 1)
        self.regulate = regulate
        self.unlock_rank = unlock_rank
        self.coh_mid = M.pkg_coherence_ref(K)     # grain homeostat: keep packages near a neighbourhood's coherence
        self.f = np.zeros(len(M.words))
        for w in self.cues:                       # the cues are already seen
            self.f[M.index[w]] = 1.0
        self.pkg, self.wts = [], np.zeros(0)
        self.log = []

    def set_tag(self, tag):
        self.tag = None if tag is None else self.M.vec(tag)

    def read(self):
        M = self.M
        g = M.grains[self.gi]
        s = M.E[g[0]] @ M.in_grain(self.x, g)
        if self.tag is not None:
            s = s + self.tag_w * (M.full @ self.tag)
        s = s - self.phi * self.f
        top = np.argpartition(-s, self.K)[:self.K]
        top = top[np.argsort(-s[top])]
        z = (s[top] - s[top].max()) / max(self.T, 1e-6)
        w = np.exp(z)
        return top, w / w.sum()

    def step(self):
        M = self.M
        prev = list(self.pkg)
        pkg, wts = self.read()
        entered = [int(i) for i in pkg if i not in set(prev)]
        unlocked = []
        if prev and entered:
            Sp = M.full @ M.full[prev].T                      # every word against each previous member
            for i in entered:
                ranks = (Sp > Sp[i]).sum(0) - 1                # how deep i sits behind each member
                if ranks.min() >= self.unlock_rank:
                    unlocked.append(i)
        centre = unit((wts[:, None] * M.full[pkg]).sum(0))
        xi = unit(self.rng.standard_normal(self.x.shape))
        old = self.x
        self.x = unit((1 - self.alpha) * self.x + self.alpha * centre + self.noise * self.T * xi)
        self.f *= self.rho
        for i, w in zip(pkg, wts):
            self.f[M.twins[i]] += w * len(pkg) / 2
        if self.tag is not None and self.tag_drift > 0:
            self.tag = unit((1 - self.tag_drift) * self.tag + self.tag_drift * self.x)
        coh = float(np.mean((M.full[pkg] @ M.full[pkg].T)[np.triu_indices(len(pkg), 1)]))
        stay = len(set(prev) & set(pkg.tolist())) / len(pkg) if prev else 0.0
        if self.regulate:
            if stay > 0.6:
                self.T = min(self.T_max, self.T * 1.3)
            elif stay < 0.2:
                self.T = max(self.T_min, self.T * 0.85)
            if coh > 1.15 * self.coh_mid and self.gi > 0:            # too uniform: blur
                self.gi -= 1
            elif coh < 0.85 * self.coh_mid and self.gi < len(M.grains) - 1:   # scattered: sharpen
                self.gi += 1
        self.pkg, self.wts = pkg, wts
        rec = {"step": len(self.log), "grain": M.grains[self.gi][0], "T": round(self.T, 4),
               "package": [M.words[i] for i in pkg], "weights": [round(float(v), 3) for v in wts],
               "entered": [M.words[i] for i in entered], "unlocked": [M.words[i] for i in unlocked],
               "coherence": round(coh, 3), "stay": round(stay, 2),
               "move": round(float(1 - old @ self.x), 4),
               "to_cues": round(float(self.x @ M.vec(self.cues)), 3),
               "to_tag": None if self.tag is None else round(float(self.x @ self.tag), 3)}
        self.log.append(rec)
        return rec

    def run(self, steps):
        for _ in range(steps):
            self.step()
        return self.log


def show(log, top=6):
    out = []
    for r in log:
        lead = ", ".join(r["package"][:top])
        un = f"   unlocked: {', '.join(r['unlocked'])}" if r["unlocked"] else ""
        out.append(f"{r['step']:3d} [{r['grain']:>6s} T={r['T']:.3f}] {lead}{un}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", default="../SweepSol/bank.json")
    ap.add_argument("--layer", default=None)
    ap.add_argument("--cues", default="bird,shadow,winter")
    ap.add_argument("--tag", default=None, help="comma-separated words, summed into one tag direction")
    ap.add_argument("--swap-tag", default=None, help="a second tag put in at --swap-at")
    ap.add_argument("--swap-at", type=int, default=20)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--fatigue", type=float, default=1.0)
    ap.add_argument("--tag-w", type=float, default=0.35)
    ap.add_argument("--tag-drift", type=float, default=0.0)
    ap.add_argument("--no-regulate", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the stream as JSON here")
    a = ap.parse_args()

    M = Map.load(a.bank, a.layer)
    P = Player(M, a.cues.split(","), tag=a.tag.split(",") if a.tag else None, tag_w=a.tag_w,
               tag_drift=a.tag_drift, K=a.K, fatigue=a.fatigue, regulate=not a.no_regulate, seed=a.seed)
    for _ in range(a.steps):
        if a.swap_tag and len(P.log) == a.swap_at:
            P.set_tag(a.swap_tag.split(","))
        P.step()
    print(f"{M.label}\ncues: {a.cues}   tag: {a.tag}" + (f" -> {a.swap_tag} at {a.swap_at}" if a.swap_tag else ""))
    print(show(P.log))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"bank": M.label, "cues": a.cues, "tag": a.tag,
                                           "swap_tag": a.swap_tag, "log": P.log}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
