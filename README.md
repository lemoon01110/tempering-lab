# Tempering Lab

An interactive lab for simulated tempering — and for the two ways of proving how
fast it mixes, one of which throws away an exponential factor for no reason
other than the technique it uses.

Everything here is computed exactly and checked: the chain is an explicit
reversible kernel, the true mixing rate is an eigendecomposition, and
`--selftest` asserts all 41 claims the app makes, including that both bounds
really are lower bounds.

![the lab](docs/screenshot.png)

```bash
git clone https://github.com/lemoon01110/tempering-lab
cd tempering-lab
python3 tempering_lab.py              # the interactive lab
python3 tempering_lab.py --sweep      # headless -> sweep.png (the money shot)
python3 tempering_lab.py --selftest   # verify every number the app reports
python3 tempering_lab.py --bench      # profile the hot paths
```

Needs `numpy` + `matplotlib`. `scipy` is used if present (about 2× on the
eigensolves) but is not required.

**The one-paragraph version.** A random explorer on a landscape with three hills
gets stuck in one of them. Simulated tempering fixes that by letting it climb to
a hotter, flatter copy of the landscape, walk across the melted valley, and drop
back down somewhere new. It works. But *proving* how fast it works has, since
2009, gone through a step that squares a tiny number — and squaring a tiny
number is how you turn a good algorithm into a bad-looking guarantee. This app
runs both proofs side by side on the same chain and shows you the exact moment
they part ways.

![the squared-factor loss](docs/sweep.png)

## If you've never seen this before

Launch it and press **Next ▶** (or the → arrow key). A ten-step guided tour runs
across the top of the window. Each step explains one idea in plain English, sets
the controls to demonstrate it, and outlines the panel you should be looking at.
It goes: here is a landscape → a plain explorer gets stuck → add heat → watch it
escape → working is not the same as proven → cut the space up → two scores →
the one step that costs everything → why it gets worse → things worth trying.

The steps that carry the argument quote **the numbers currently on screen**, so
the explanation and the picture can never drift apart. Step 8 reads, live:

> Chopping space up cannot tell you the travel score directly. All a partition
> gives you is how much probability leaks across the boundary — the bottleneck,
> here 4.26e-3. Cheeger's inequality converts that into a speed, but it charges
> you a square: 4.26e-3² / 2 = 9.06e-6. […] The true travel score was 4.77e-3.
> That single step threw away a factor of 526.

Nothing in the interface needs prior vocabulary. In particular the headline
chart is **waiting time**, not spectral gap:

```
REALITY           724 steps        what the explorer actually does
THE NEW PROOF   7,981 steps        can promise
THE OLD PROOF   4,286,271 steps    can only promise  — 5,918× longer than needed
```

"You must wait 4.3 million steps" needs no background. "The gap is 4.2e-07"
needs a course. The Greek is still there for anyone who wants it, but it's the
footnote now, not the headline.

Captions and panel titles **wrap to the actual window**, the band grows to fit
the resulting lines, and the panels move down to clear it — so a narrow or
tiled window degrades gracefully instead of running text off the edge.
matplotlib has no text wrapping of its own worth using here: `wrap=True`
measures to the *figure* edge, which is wrong both for the caption band (the
Back/Next buttons sit at its right) and for a left-column panel title (which
must wrap at its own panel's width). So widths are measured against the
renderer and wrapped by hand, on every `resize_event`.

Two traps in that, if you ever do the same:
- A `loc="left"` title is not `ax.title` — it lives in `ax._left_title`.
  Measuring against the wrong artist silently uses the wrong font size.
- Wrapping normalises runs of whitespace, so titles that used padded spacing
  for visual separation need an explicit separator instead.

## The algorithm

Textbook Marinari–Parisi / Geyer–Thompson simulated tempering. State is `(x, k)`
— a position and a temperature level. Each step either moves `x` by random-walk
Metropolis at inverse temperature `β_k`, or proposes `k → k±1` and
Metropolis-accepts against the pseudo-priors `ρ_k`.

The hero panel is the ladder itself: cold target at the bottom, barriers melted
at the top, and the walker's trail climbing, crossing while hot, and dropping
back down into a different peak.

## The point: both proofs split the space the same way

This is what the app is really about, and it is easy to get wrong. **Both**
classical routes begin identically. You split the state space into subsets
`A_1..A_m` (one per peak, each spanning all temperatures), which gives you:

| object | what it is |
| --- | --- |
| local chains `P_i` | the algorithm confined to split `i` |
| projected chain `P̄` | the algorithm's motion *between* splits (`m` states) |

and the decomposition theorem glues them back:

```
γ  ≥  ½ · gap(P̄) · minᵢ gap(P_i)
```

Everything to this point is shared. The techniques diverge at **exactly one
step** — how you get a handle on `gap(P̄)`:

- **OLD** (state-space decomposition, Woodard et al. 2009 style). Having split
  the space into subsets, what you can measure is the geometric bottleneck
  between them: the conductance `Φ̄` of the projected chain. Converting that
  into a gap costs you Cheeger — `gap(P̄) ≥ Φ̄²/2`.
- **NEW** (Markov chain decomposition). Bound `gap(P̄)` directly, as the
  spectral gap of an actual chain. No conductance, no squaring.

So the squared-factor loss is isolated to one visible number:

```
loss = gap(P̄) / (Φ̄²/2)     ≤  2/Φ̄     (by Cheeger's other side)
```

It blows up precisely as the bottleneck tightens. The bottom panel of
`sweep.png` plots nothing but this ratio.

`Φ̄` is computed by **brute force over all 2^m − 2 subsets** of the projected
chain, so it is the exact minimum — the old technique is handed the best
conductance it could possibly have found, not a strawman.

## The result

```
log-slopes:  true −1.12    NEW −1.11    OLD −2.24
cost of squaring:  60×  ->  1,785×   (as Δ goes 2.0 -> 5.0)
```

NEW runs **parallel** to the truth (~11× slack, flat no matter how hard the
problem gets). OLD decays at **twice the rate** — and both used the same splits
and the same `minᵢ gap(P_i)`. At the default settings the verdict panel reads:

```
reality      450 steps
NEW proves   10,281      23x off
OLD proves   2,368,287   5,264x off
```

## The other complaint: partitioning is fragile

The splits are yours to place, via two sliders.

- Put **two peaks inside one split** and `minᵢ gap(P_i)` collapses — 0.0526 →
  0.0017, a 31× hit — because that local chain now has to cross a barrier it
  was supposed to be shielded from. The bound craters with it.
- **`optimise splits`** grid-searches for the best cut positions. It lands
  *away* from the mode midpoints `(−2.25, 2.25)` — the optimal partition is not
  the obvious one. The optimum is flat, so exactly where it lands shifts with
  search resolution; what is stable is that it beats the midpoints, and that
  even there OLD remains thousands of times off. Better splitting cannot rescue
  a technique that squares.

## Playing it

- **`β_min` is the slider that saves you.** Start at the default 0.25 and watch
  the walker grind; drag it to 0.06 and the chain comes alive.
- **`ρ_k: untuned`** is the classic failure mode — level occupancy collapses
  onto whichever level has the largest `Z_k` and the walker stops climbing.
- **Temperature levels**: too few and swap acceptance dies; too many and you pay
  a random walk over the ladder. There is an optimum.
- Score is peak-hops per 1000 steps, with a session best.

Keys: `space` run/pause · `r` reset · `a` analyze · `s` sweep · `o` optimise splits

## Performance

`--bench`, measured on the real backend (tkagg here). The linear algebra was
never the bottleneck — rendering was.

| | before | after |
| --- | --- | --- |
| **turning a knob** | **~370 ms per increment** | **18 ms** |
| Run / Reset / snap splits | 13–40 ms | **9–21 ms** |
| tour Next / Back | 177 ms | **87 ms** |
| animation frame | 48 ms | **8.8 ms** |
| frame rate | 21 fps | **113 fps** |
| frames needing a full redraw | 10% | **0%** |
| full canvas draw, when unavoidable | 177 ms | **84 ms** |
| `optimise splits` | 3.5 s | **0.21 s** + progress caption |
| simulation | 0.38 M steps/s | **1.39 M steps/s** |

A full `canvas.draw()` on this figure costs ~84 ms, so anything that triggers
one per click feels like a freeze. Every part that changes independently — the
ladder, the trace, the three right-hand panels, the caption band — now has its
own cached background and repaints alone. Marking a region dirty also marks
every region it overlaps, or restoring one would punch a hole through the
animated content of another.

Remaining: releasing a knob is ~320 ms, because a new landscape genuinely
invalidates the ladder's background and forces one full draw. That is a
deliberate trade for correctness — skipping it left the ladder showing the
*previous* landscape.

### The two that actually made it feel stuck

**Cap the BLAS threads.** OpenBLAS defaults to one thread per core (16 here). On
the 130–390 element matrices this app builds, that is almost pure
synchronisation overhead — and the *tail* is what you feel:

| threads | median `analyze()` | worst | spread |
| --- | --- | --- | --- |
| 16 (default) | 163 ms | **1495 ms** | 9.2× |
| 4 | **28 ms** | 31 ms | 1.1× |

Set before `numpy` imports its BLAS. This also sped up `optimise_splits` 1.8×
and the simulator 1.7× — it was never only about the tail.

**Never let a widget repaint the canvas.** `Slider.set_val` calls `draw_idle()`
and `Button._motion` calls `canvas.draw()` *synchronously* — ~140 ms each on a
figure with 19 axes and 265 text artists. Turning a knob cost two of those (one
from the slider, one to retake the blit background) plus a `rebuild()`. Now all
widgets get `drawon = False` and the blit loop repaints just the widget axes
that changed; each has an opaque patch covering its bbox, so redrawing
overwrites cleanly with no background capture needed. The expensive
`rebuild()` + `analyze()` is deferred to the moment the knob is *released*.

Rendering, in order of what actually mattered:

- **Do not call `flush_events()` per frame.** On tkagg it pumps the whole Tk
  event queue synchronously: **29 ms/frame, 61% of the total**. The timer
  already drives the event loop, so it was pure overhead.
- **Blit only the two panels that change**, not the whole canvas (5.8 → 1.7 ms).
- **Blitting** at all: animated artists are hidden once to cache a clean
  background, then only they are redrawn. A `draw_event` hook invalidates the
  cache when anything else repaints. Artists are *not* marked `animated=True`,
  so `savefig` still captures them.
- **Split labels join the animated set only while a split is being dragged** —
  two `Text` artists cost 0.8 ms each to redraw and are otherwise static.

Numerics:

- **Cache γ on the chain** — the true gap does not depend on where the splits
  go, so dragging one no longer triggers a 774×774 eigendecomposition.
- **Memoised local gaps** keyed by grid interval; the optimiser revisits the
  same intervals many times.
- **LAPACK driver by size** — `evr` for N ≤ 500, `evd` above. Worth ~2×, and the
  ranking *flips* with size. `subset_by_index` (asking for only the top
  eigenvalue) is the slowest option at every size here.
- **Banded projection** — `Q` is banded, so all cross-split flow lives in a
  narrow window around each cut; `blockQ` comes from those windows instead of an
  N×N triple product. The self-test pins it to the dense reference at 5.6e-17.
- **Batched RNG** and a fixed-size ring buffer instead of a growing list.

### Benchmarking traps, all of which caught me

1. **Benchmark the interaction, not the loop.** The frame rate was fine long
   before the app felt fine. Turning a knob was never measured, and that was
   the whole complaint. `--bench` now reports knob drag and release.
2. **Report the tail, not the median.** At 16 BLAS threads the median
   `analyze()` was 163 ms but the worst was 1.5 s. A median hides exactly the
   thing a user notices.
3. **Never profile a GUI under `Agg`.** `blit()` there is a memory copy and
   `flush_events()` is a no-op, so it reported ~5 ms frames while the real
   backend was doing 48 ms.
4. **Warm min-of-N microbenchmarks lie.** Measured that way the eigensolves
   looked 3–8× faster than they run in the real cold-cache, distinct-matrix
   loop — and they ranked the LAPACK drivers wrongly, which made an early
   "optimisation" pass 2× *slower*.

Also worth knowing: `matplotlib.use("qtagg")` succeeds even with no Qt bindings
installed — the backend is not validated until a figure is created. Check with
`matplotlib.get_backend()` after making one.

## Implementation notes

The chain is an explicit reversible kernel over 129 grid points × K levels
(~774 states). The true gap is an eigendecomposition; nothing is approximated.
Discretisation is used only to **measure**, never as part of a proof — which is
the thing the two techniques disagree about.

`S` is assembled in log space using `min(u,v) − (u+v)/2 = −|u−v|/2`, so it stays
exact even when `π̄` underflows float64 in the valleys. That matters: the
interesting regime *is* the one where the valleys are astronomically improbable.

## Caveat on the constant

The decomposition theorem is used in the standard Madras–Randall form
`γ ≥ ½·gap(P̄)·minᵢ gap(P_i)`. Constants differ between published versions.
Since that factor is *shared by both routes*, it cancels entirely from the
OLD-vs-NEW comparison — the `Φ̄²/2` vs `gap(P̄)` substitution is the whole story
and is independent of it. `--selftest` also asserts both bounds really are lower
bounds at every configuration it tries.

Not modelled: the "restricted spectral gap" (truncating to where probability
concentrates), which is a separate ingredient of the newer analyses.
