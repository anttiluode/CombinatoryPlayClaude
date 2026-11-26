"""Continue: does the player go where Qwen's own next-token chain goes?

The honest question from Nov 26: chaining one concept from others is what next-token
prediction does too. So give the same cues to both:

  Qwen     the model the map came from, asked to continue a comma list of associations
           ("bird, shadow, winter,"), greedy and sampled
  player   play.py on the frozen map of that model, same cues, no tag
  nn chain word-to-word nearest neighbour on the same map (the plainest association)

and read off:
  reach    what share of Qwen's words the player lit at any point in its stream (and the
           nn chain, for scale)
  first    at which step each of Qwen's words was first lit by the player
  apart    the player's words that Qwen never said, and Qwen's that the player never lit

If the player only re-traces Qwen's continuation, the reading machinery adds nothing that
the model's own prediction does not already do. Where they differ, the list of differences
is the interesting part. Explore mode: descriptive only.

    python continue.py --bank ../SweepSol/bank.json --model Qwen/Qwen3-1.7B --device cuda
    python continue.py --self-test           # no model: checks the parsing and scoring
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from play import Map, Player
from compare import chain

FRAME = ("Free association: each word brings the next one to mind.\n"
         "sea, salt, wind, sail, boat, harbour, rope, knot, tie, suit, office, desk, lamp, light\n"
         "apple, tree, leaf, autumn, rain, umbrella, black, night, owl, forest, moss, stone, wall\n")


def parse(text, M, cues):
    words = []
    for w in re.split(r"[,\s]+", text):
        w = w.strip().strip(".").lower()
        if not w or not w.isalpha():
            continue
        if w in M.index and w not in cues and w not in words:
            words.append(w)
    return words


def make_generator(model_name, device, n_new):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16 if device.startswith("cuda") else torch.float32)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32)
    model = model.to(device).eval()

    def gen(cues, sample, seed):
        prompt = FRAME + ", ".join(cues) + ","
        ids = tok(prompt, return_tensors="pt").to(device)
        torch.manual_seed(seed)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=n_new, do_sample=sample, temperature=0.8 if sample else None,
                                 top_p=0.95 if sample else None, pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return text.split("\n")[0]                      # the one list this cue set started
    return gen


def compare_one(M, cues, lm_words, steps, rng):
    P = Player(M, cues, seed=0)
    P.run(steps)
    first = {}
    for r in P.log:
        for w in r["package"]:
            first.setdefault(w.lower(), r["step"])
    _, nn = chain(M, cues, steps * 2, "nn", rng)
    nn_words = {M.words[i].lower() for i in nn}
    lit = set(first)
    return {"cues": cues, "qwen": lm_words,
            "reach_player": sum(w in lit for w in lm_words) / max(len(lm_words), 1),
            "reach_nn": sum(w in nn_words for w in lm_words) / max(len(lm_words), 1),
            "first_step": {w: first.get(w) for w in lm_words},
            "qwen_only": [w for w in lm_words if w not in lit],
            "player_first_words": [r["package"][0] for r in P.log],
            "lit": len(lit)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", default="../SweepSol/bank.json")
    ap.add_argument("--layer", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cues", default="bird,shadow,winter;oak,guitar;fire,water,home;shadow,memory")
    ap.add_argument("--random", type=int, default=50, help="random cue triples besides --cues")
    ap.add_argument("--samples", type=int, default=3, help="sampled continuations per cue set (plus greedy)")
    ap.add_argument("--new-tokens", type=int, default=60)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    M = Map.load(a.bank, a.layer)
    rng = np.random.default_rng(0)
    sets = [s.split(",") for s in a.cues.split(";") if s]
    sets = [s for s in sets if all(w in M.index for w in s)]
    pool = [w for w in M.words if w.isalpha() and w.islower() and len(w) >= 4]
    sets += [list(rng.choice(pool, 3, replace=False)) for _ in range(a.random)]

    if a.self_test:
        fake = "sky, snow, Cold, ice, wing, 42, feather, night, sky"
        w = parse(fake, M, ["bird", "shadow", "winter"])
        assert w[:3] == ["sky", "snow", "cold"] and "42" not in w and w.count("sky") == 1, w
        r = compare_one(M, ["bird", "shadow", "winter"], w, 10, rng)
        assert 0 <= r["reach_player"] <= 1 and set(r["first_step"]) == set(w)
        print("self-test ok:", w, f"reach {r['reach_player']:.2f}")
        return

    gen = make_generator(a.model, a.device, a.new_tokens)
    rows = []
    for n, cues in enumerate(sets):
        texts = [gen(cues, False, 0)] + [gen(cues, True, s + 1) for s in range(a.samples)]
        lm = []
        for t in texts:
            for w in parse(t, M, cues):
                if w not in lm:
                    lm.append(w)
        r = compare_one(M, cues, lm, a.steps, rng)
        r["texts"] = texts
        rows.append(r)
        print(f"{', '.join(cues)}: Qwen {len(lm)} words, player reached {r['reach_player']:.0%}, "
              f"nn chain {r['reach_nn']:.0%}")

    out = Path(a.out or Path("runs") / f"continue_{Path(a.bank).stem}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "continue.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    rp = np.mean([r["reach_player"] for r in rows])
    rn = np.mean([r["reach_nn"] for r in rows])
    steps = [s for r in rows for s in r["first_step"].values() if s is not None]
    L = [f"# Continue on {M.label}", "",
         f"Qwen: {a.model}, greedy plus {a.samples} samples of {a.new_tokens} tokens per cue set, in a "
         f"free-association frame. Player: {a.steps} steps, 12 words lit per step. nn chain: {a.steps * 2} words.", "",
         f"Share of Qwen's words the player lit at some step: {rp:.0%} (nn chain {rn:.0%}), over {len(rows)} cue sets. "
         f"Median step of first lighting: {np.median(steps) if steps else 'n/a'}.", "",
         "## Cue sets", ""]
    for r in rows[:len([s for s in a.cues.split(';') if s]) + 10]:
        L += [f"**{', '.join(r['cues'])}**", "",
              f"- Qwen said: {', '.join(r['qwen'][:30])}",
              f"- player's leading word per step: {', '.join(r['player_first_words'][:20])}",
              f"- Qwen's words the player never lit: {', '.join(r['qwen_only'][:20]) or '(none)'}", ""]
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out}/REPORT.md")


if __name__ == "__main__":
    main()
