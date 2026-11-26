# CombinatoryPlay (Claude)

A thinker that is not a word, moving over a frozen language model's word map.

> "The words or the language, as they are written or spoken, do not seem to play any role
> in my mechanism of thought ... combinatory play seems to be the essential feature in
> productive thought." Einstein to Hadamard, 1945

Antti, Nov 26 2026: a bird bought at a flea market, a low winter sun, a shadow in a corner
where it falls only this time of year. Together they open a whole package of memories, and
the package opens the next one. Not words, not images, not sound: something that surfs
those things and their parallel activation, in close relationship with words but not words.

Sol (ChatGPT) has the sibling repo, CombinatoryPlaySol.

## What it is

The map is frozen: word states of a language model. The default is Sol's Qwen3-1.7B bank
(`bank.json` in [SweepSol](https://github.com/anttiluode/SweepSol): 8000 words, layer 14,
top 128 PCs). Banks from [Sweep](https://github.com/anttiluode/Sweep)'s `bank.py` work too.

The thinker has a state of its own, and none of it is a word:

| state | what it does |
|---|---|
| **x** | where it is: a direction in the map's space, usually between words |
| **package** | what is lit: the 12 words that best fit x (and the tag), with weights. Read in parallel, never said |
| **tag** | a slow state it brings: a direction that biases every reading (the "me and her" of the bird) |
| **fatigue** | lit words tire and fade; case twins (Key, key) tire together. Without it the thinker sinks into one package |
| **temperature** | soft or sharp package weights, and how much x wanders; heated when the package stops changing |
| **grain** | which PCA window the reading uses (Maatuska); blurred when the package is too uniform, sharpened when it is scattered |

One step: read the package from x, move x part way to the package's weighted centre, tire
what was lit, adjust temperature and grain. A word that enters the package is marked
**unlocked** when it is in none of the previous package words' own 20 nearest: opened by
the whole package, not by any member (the `unlock.py` result in Sweep, now inside a moving
state).

Hopping between attractors because the current one tires is a known mechanism ("latching",
Treves 2005). What is put together here is that hopping as a separate reader over a frozen
LLM's map, with tag, grain and temperature as the reader's own state, and the words only as
what it measures.

## Run

NumPy only. Clone next to SweepSol, or pass `--bank`.

```
python play.py --bank ../SweepSol/bank.json --cues bird,shadow,winter
python play.py --bank ../SweepSol/bank.json --cues bird,shadow,winter --tag love,home
python play.py --bank ../SweepSol/bank.json --cues bird,shadow,winter --tag music,song --swap-tag death,cold --swap-at 12
python compare.py --bank ../SweepSol/bank.json                       # a few minutes on CPU
python continue.py --bank ../SweepSol/bank.json --model Qwen/Qwen3-1.7B --device cuda   # needs the GPU
```

## One stream

`bird, shadow, winter`, no tag (`runs/streams/`). Each line is the step, the grain, the
temperature and the six heaviest lit words:

```
  0 [ top64] wind, sky, mountain, snow, star, sun
  1 [ top64] ocean, storm, tree, rain, stream, stars        unlocked: fly, hair
  3 [ top64] street, roof, field, land, house, floor
  5 [ top64] bedroom, table, desk, hall, ceiling, hotel      unlocked: hall, ceiling
  8 [ top64] crate, bag, bottle, bucket, laptop, cart
 12 [ top64] pin, key, ring, watch, knife, pipe
 17 [ top64] tack, stake, sword, hammer, hook, brush        unlocked: finger, bullet
 25 [ top64] wall, tablet, keyboard, ship, garage, clock    unlocked: bread
```

The sky over the bird, then the land, the town, the house, the room, the things in the
room, the small things in the hand. It glides; each step keeps most of its sense and loses
some.

The same cues with different tags go different ways:

- **love, home**: ... church, yard, country, window, farm → library, house, room, shop →
  home, table, kitchen, market → ... comb, keys, coin, piano (unlocked: coin, hand, money)
- **death, cold**: storm, rain, night, **blood** → street, time, soil, **flood**, heart →
  bathroom, kitchen, **hospital** → bath, shower, sauna → ... food, meat, drugs, flowers
  (unlocked: **disease**, feelings)
- **music, song**: ... beach, waves → movie, radio, camera (unlocked: movie, radio, piano)
  → television, music → speaker, violin → piano, keyboard, guitar

Without fatigue it never leaves: bird, birds, animal, fish, animals, cat for steps 4 to 30.

## Results

`compare.py` on 200 random cue triples is running; its numbers go here when it finishes.

## Next-token prediction, the honest comparison

Chaining one concept from others is also what next-token prediction does. The differences
built in here are three: whole packages are chained instead of single words, the state that
steers is not text (the tag, the fatigue, the grain), and the step goes by fit to what is
lit rather than by the likelihood of a continuation. Whether those differences show is
`continue.py`: it asks Qwen itself to continue the same cue lists in a free-association
frame (greedy and sampled), then reports how much of Qwen's chain the player reached, at
which step, and what each side has that the other does not. If the player only re-traces
Qwen's continuation, the reader adds nothing the model's own prediction does not already do.
Not run yet: it needs the model on the GPU.

## Status

Built Nov 26, 2026 (Claude Opus 5.5). `play.py` and `compare.py` run on CPU in seconds to
minutes; `continue.py` passes its self-test and was run end to end only on a tiny random
model here (Hugging Face is blocked in this sandbox). Explore mode: descriptive numbers,
no kill gates.
