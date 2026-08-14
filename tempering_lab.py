#!/usr/bin/env python3
"""
TEMPERING LAB
=============
Simulated tempering, and the two ways to prove how fast it mixes.

The algorithm is textbook Marinari-Parisi / Geyer-Thompson simulated tempering:
the state is (x, k) -- a position and a temperature level -- and each step
either moves x by random-walk Metropolis at inverse temperature beta_k, or
proposes k -> k+-1 and Metropolis-accepts it against the pseudo-priors rho_k.
Watch it climb the ladder, cross a barrier while the landscape is melted flat,
and drop back down into a different peak.

Now: how do you *prove* it mixes that fast?

Both classical routes start the same way. You SPLIT the state space into
subsets A_1..A_m (one per peak), and you get two objects:

    local chains   P_i     the algorithm confined to split i (all temperatures)
    projected chain P_bar  the algorithm's motion between splits (m states)

and the decomposition theorem glues them back together:

    gamma  >=  (1/2) * gap(P_bar) * min_i gap(P_i)

Everything above is shared. The two techniques diverge at exactly ONE step --
how you get a handle on gap(P_bar):

  OLD (state-space decomposition, Woodard et al. 2009 style)
      You have split the space into subsets, so what you can actually measure
      is the geometric bottleneck between them: the conductance Phi_bar of the
      projected chain. Converting that to a gap costs you Cheeger:
                          gap(P_bar) >= Phi_bar^2 / 2

  NEW (Markov chain decomposition)
      Bound gap(P_bar) directly, as a spectral gap of an actual chain. No
      conductance, no Cheeger, no squaring.

So the squared-factor loss is isolated to a single visible quantity:

              gap(P_bar)                      2
    loss  =  ------------   which is at most  ------   by Cheeger's other side,
             Phi_bar^2 / 2                    Phi_bar

i.e. it blows up exactly as the bottleneck tightens.

The splits are yours to place. Drag them and watch the bound react -- put two
peaks inside one split and min_i gap(P_i) collapses, because that local chain
now has to cross a barrier it was supposed to be shielded from.

Run:
    python3 tempering_lab.py              # interactive lab (GUI)
    python3 tempering_lab.py --sweep      # headless: the money-shot figure
    python3 tempering_lab.py --selftest   # verify the math
    python3 tempering_lab.py --bench      # profile the hot paths

Keys:  [space] run/pause  [r] reset  [a] analyze  [s] sweep  [o] optimise splits
Deps: numpy, matplotlib.  scipy is used if present (faster), but not required.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys

# OpenBLAS/MKL default to one thread per core. On the 130-390 element matrices
# this app builds, that is almost pure synchronisation overhead. Measured here
# (16 cores), median / worst time for one analyze():
#     16 threads   163 ms / 1495 ms      <- the multi-second stalls
#      4 threads    28 ms /   31 ms
# The tail, not the median, is what makes a slider feel like it sticks. Must be
# set before numpy loads its BLAS; setdefault so an explicit env var still wins.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, str(min(4, os.cpu_count() or 4)))

import numpy as np

try:  # belt and braces: takes effect even if numpy was imported before us
    from threadpoolctl import threadpool_limits as _tpl

    _tpl(limits=min(4, os.cpu_count() or 4))
except ImportError:  # pragma: no cover
    pass

# --------------------------------------------------------------------------
# numerics
# --------------------------------------------------------------------------

try:
    from scipy.linalg import eigh as _sp_eigh

    # Driver choice is worth ~2x and flips with size. Measured on the actual
    # matrices this app builds (cold cache, distinct matrices -- a warm
    # min-of-N microbenchmark is badly misleading here):
    #     N ~ 300 :  evr 5.9ms   evd 7.6ms   numpy 8.8ms   ev 14.8ms
    #     N = 774 :  evd 42ms    ev 46ms     default 54ms  numpy/evr 94ms
    # Asking for only the top eigenvalue (subset_by_index) is the *slowest*
    # option at every size -- syevr's subset path does not pay off here.
    _EIG_SMALL = 500

    def _lambda2(S):
        return float(_sp_eigh(S, eigvals_only=True,
                              driver="evr" if S.shape[0] <= _EIG_SMALL else "evd")[-2])

    HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    def _lambda2(S):
        return float(np.linalg.eigvalsh(S)[-2])

    HAVE_SCIPY = False


def logsumexp(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis) if axis is not None else float(out.reshape(()))


def spectral_gap(S):
    """1 - lambda_2 of a symmetric matrix similar to a reversible kernel."""
    return 0.0 if S.shape[0] < 2 else 1.0 - _lambda2(S)


# --------------------------------------------------------------------------
# the target
# --------------------------------------------------------------------------


class Landscape:
    """pi(x) ~ sum_i w_i N(mu_i, sigma^2) on a fixed grid."""

    WEIGHTS = np.array([0.45, 0.30, 0.25])
    SIGMA = 0.55

    def __init__(self, sep: float, L: float = 12.0, n: int = 129):
        self.sep = float(sep)
        self.mu = np.array([-sep, 0.0, sep])
        self.w = self.WEIGHTS
        self.sigma = self.SIGMA
        self.x = np.linspace(-L, L, n)
        self.n = n
        self.n_modes = len(self.mu)
        comps = (np.log(self.w)[:, None]
                 - 0.5 * ((self.x[None, :] - self.mu[:, None]) / self.sigma) ** 2)
        self.logpi = logsumexp(comps, axis=0)

    def natural_cuts(self):
        """The splits a sane person would choose: midpoints between modes."""
        return 0.5 * (self.mu[1:] + self.mu[:-1])


def cut_indices(land, cuts):
    """Grid-index boundaries of the splits: [0, b1, b2, ..., n]."""
    b = np.searchsorted(land.x, np.sort(np.asarray(cuts, float)))
    return np.unique(np.concatenate(([0], b, [land.n])))


# --------------------------------------------------------------------------
# the algorithm: simulated tempering as an explicit reversible kernel
# --------------------------------------------------------------------------


class TemperingChain:
    """
    State (x_j, k). One step:
      w.p. 1/2  random-walk Metropolis in x at inverse temperature beta_k
      w.p. 1/2  propose k -> k+-1 uniformly, Metropolis-accept
    Reversible w.r.t.  pibar(j,k) = rho_k * pi_{beta_k}(x_j).
    """

    def __init__(self, land: Landscape, betas, radius=4, pseudo="ideal"):
        self.land = land
        self.betas = np.asarray(betas, float)
        self.K1 = len(self.betas)
        self.n = land.n
        self.N = self.n * self.K1
        self.radius = int(radius)
        self.pseudo = pseudo

        v = self.betas[:, None] * land.logpi[None, :]
        self.logZ = logsumexp(v, axis=1)
        self.lp = v - self.logZ[:, None]

        if pseudo == "ideal":
            self.lrho = np.full(self.K1, -np.log(self.K1))   # rho_k ~ 1/Z_k
        else:
            self.lrho = self.logZ - logsumexp(self.logZ)     # untuned

        self.lpibar = self.lrho[:, None] + self.lp
        self.pibar = np.exp(self.lpibar).ravel()
        self._gamma = None        # true gap: expensive, split-independent
        self._lg_cache = {}       # local gaps, keyed by grid interval
        self._build()

    def _build(self):
        """
        Q(a,b) = pibar(a) P(a,b) (symmetric), S(a,b) = Q/sqrt(pibar_a pibar_b).
        Built in log space via  min(u,v) - (u+v)/2 = -|u-v|/2,  so S is exact
        even when pibar underflows in the valleys.
        """
        n, K1, R, N = self.n, self.K1, self.radius, self.N
        lp, lrho = self.lp, self.lrho
        S = np.zeros((N, N))
        Q = np.zeros((N, N))
        off = np.zeros(N)

        jj = np.arange(n)
        dist = np.abs(jj[:, None] - jj[None, :])
        band = (dist <= R) & (dist > 0)
        c = 0.5 / (2 * R)

        for k in range(K1):
            d = lp[k][:, None] - lp[k][None, :]
            sl = slice(k * n, (k + 1) * n)
            off[sl] += np.where(band, c * np.exp(np.minimum(0.0, -d)), 0.0).sum(1)
            S[sl, sl] = np.where(band, c * np.exp(-0.5 * np.abs(d)), 0.0)
            Q[sl, sl] = np.where(band, c * np.exp(
                lrho[k] + np.minimum(lp[k][:, None], lp[k][None, :])), 0.0)

        for k in range(K1 - 1):
            a, b = jj + k * n, jj + (k + 1) * n
            u, v = lrho[k] + lp[k], lrho[k + 1] + lp[k + 1]
            dd = u - v
            off[a] += 0.25 * np.exp(np.minimum(0.0, -dd))
            off[b] += 0.25 * np.exp(np.minimum(0.0, dd))
            S[a, b] = S[b, a] = 0.25 * np.exp(-0.5 * np.abs(dd))
            Q[a, b] = Q[b, a] = 0.25 * np.exp(np.minimum(u, v))

        diag = np.clip(1.0 - off, 0.0, 1.0)
        idx = np.arange(N)
        S[idx, idx] = diag
        Q[idx, idx] = self.pibar * diag
        self.S, self.Q = S, Q

    # -- the shared decomposition scaffolding ------------------------------
    def local_gap(self, lo, hi):
        """gap of the local chain on grid interval [lo, hi), all temperatures.
        Memoised: the optimiser revisits the same intervals many times."""
        key = (int(lo), int(hi))
        hit = self._lg_cache.get(key)
        if hit is not None:
            return hit
        idx = (np.arange(lo, hi)[None, :] + self.n * np.arange(self.K1)[:, None]).ravel()
        Qi = self.Q[np.ix_(idx, idx)]
        Si = self.S[np.ix_(idx, idx)].copy()
        offP = Qi / np.maximum(self.pibar[idx][:, None], 1e-300)
        np.fill_diagonal(offP, 0.0)
        np.fill_diagonal(Si, np.clip(1.0 - offP.sum(1), 0.0, 1.0))
        self._lg_cache[key] = g = spectral_gap(Si)
        return g

    def block_flows(self, bounds):
        """
        blockQ (m x m) and w (m,) for the projected chain, without touching the
        full N x N matrix.

        Q is banded: a within-level move spans at most `radius` grid points and
        a level move never changes x. So if member[j] != member[l] and
        Q[(j,k),(l,k)] > 0, some cut b sits strictly between j and l, which
        forces both endpoints into [b-R, b+R). Collecting those windows over all
        cuts therefore captures every cross-split transition exactly -- and each
        pair exactly once, since the windows are unioned before use.

        The diagonal follows from the row sums: Q's rows sum to pibar, so
        blockQ[i,i] = w[i] - sum_{i' != i} blockQ[i,i'].
        """
        n, K1, R = self.n, self.K1, self.radius
        m = len(bounds) - 1
        member = np.zeros(n, dtype=np.intp)
        for i in range(m):
            member[bounds[i]:bounds[i + 1]] = i

        w = np.add.reduceat(self.pibar.reshape(K1, n), bounds[:-1], axis=1).sum(0)

        blockQ = np.zeros((m, m))
        if m > 1:
            J = np.unique(np.concatenate(
                [np.arange(max(b - R, 0), min(b + R, n)) for b in bounds[1:-1]]))
            mj = member[J]
            diff = mj[:, None] != mj[None, :]
            if diff.any():
                pair = (mj[:, None] * m + np.broadcast_to(mj, (len(J), len(J))))[diff]
                acc = np.zeros(m * m)
                for k in range(K1):
                    sub = self.Q[np.ix_(k * n + J, k * n + J)]
                    acc += np.bincount(pair, weights=sub[diff], minlength=m * m)
                blockQ = acc.reshape(m, m)
        blockQ[np.diag_indices(m)] = w - blockQ.sum(1)
        return blockQ, w, member

    def decompose(self, bounds):
        """
        Split the ALGORITHM, exactly as both classical techniques do.
        `bounds` are grid-index boundaries: [0, b1, ..., n].
        Nothing here involves Cheeger.
        """
        m = len(bounds) - 1
        local = np.array([self.local_gap(bounds[i], bounds[i + 1]) for i in range(m)])
        blockQ, w, member = self.block_flows(bounds)
        sw = np.sqrt(np.maximum(w, 1e-300))
        gbar = spectral_gap(blockQ / np.outer(sw, sw))
        Pbar = blockQ / np.maximum(w[:, None], 1e-300)
        return dict(local=local, gbar=gbar, w=w, Pbar=Pbar, blockQ=blockQ,
                    member=member, m=m)

    @staticmethod
    def projected_conductance(blockQ, w):
        """
        Phi_bar of the projected chain, by brute force over all 2^m - 2 subsets.
        m is tiny, so this is the EXACT minimum -- the old technique is handed
        the best conductance it could possibly have found.
        """
        m = len(w)
        if m < 2:
            return 0.0, None
        best, best_set = np.inf, None
        for r in range(1, m):
            for S in itertools.combinations(range(m), r):
                S = list(S)
                wS = w[S].sum()
                if wS > 0.5 or wS <= 0:
                    continue
                comp = [i for i in range(m) if i not in S]
                phi = blockQ[np.ix_(S, comp)].sum() / wS
                if phi < best:
                    best, best_set = phi, S
        return (0.0, None) if best_set is None else (best, best_set)

    def true_gap(self):
        if self._gamma is None:          # split-independent: compute once
            self._gamma = spectral_gap(self.S)
        return self._gamma

    def cold_gap(self):
        """Plain single-temperature Metropolis at beta = 1, for reference."""
        n, R = self.n, self.radius
        lp = self.lp[0]
        jj = np.arange(n)
        dist = np.abs(jj[:, None] - jj[None, :])
        band = (dist <= R) & (dist > 0)
        c = 1.0 / (2 * R)
        d = lp[:, None] - lp[None, :]
        S = np.where(band, c * np.exp(-0.5 * np.abs(d)), 0.0)
        P = np.where(band, c * np.exp(np.minimum(0.0, -d)), 0.0)
        np.fill_diagonal(S, np.clip(1.0 - P.sum(1), 0.0, 1.0))
        return spectral_gap(S)

    # -- forward simulation ------------------------------------------------
    def step(self, j, k, rng):
        """One step. Matches the kernel exactly."""
        if rng.random() < 0.5:
            d = int(rng.integers(1, self.radius + 1)) * (1 if rng.random() < 0.5 else -1)
            l = j + d
            if 0 <= l < self.n and np.log(rng.random()) < self.lp[k, l] - self.lp[k, j]:
                j = l
        else:
            kk = k + (1 if rng.random() < 0.5 else -1)
            if 0 <= kk < self.K1:
                dl = (self.lrho[kk] + self.lp[kk, j]) - (self.lrho[k] + self.lp[k, j])
                if np.log(rng.random()) < dl:
                    k = kk
        return j, k

    def run(self, j, k, steps, rng, out):
        """
        `steps` steps, writing (j, k) into out[:steps]. Identical in law to
        calling step() repeatedly, but draws the randomness in one batch --
        the per-call RNG overhead was ~70% of simulation time.
        """
        u = rng.random(steps)                      # move type
        mag = rng.integers(1, self.radius + 1, steps)
        sgn = np.where(rng.random(steps) < 0.5, 1, -1)
        la = np.log(rng.random(steps))             # log acceptance uniform
        lp, lrho, n, K1 = self.lp, self.lrho, self.n, self.K1
        for t in range(steps):
            if u[t] < 0.5:
                l = j + mag[t] * sgn[t]
                if 0 <= l < n and la[t] < lp[k, l] - lp[k, j]:
                    j = l
            else:
                kk = k + sgn[t]
                if 0 <= kk < K1 and la[t] < (lrho[kk] + lp[kk, j]) - (lrho[k] + lp[k, j]):
                    k = kk
            out[t, 0] = j
            out[t, 1] = k
        return j, k


def make_betas(n_levels, beta_min):
    return np.geomspace(1.0, beta_min, n_levels)


def analyze(chain, cuts):
    """
    Run BOTH classical routes through the same splits. They share `local` and
    diverge only in how gap(P_bar) is obtained.
    """
    bounds = cut_indices(chain.land, cuts)
    d = chain.decompose(bounds)
    phibar, cutset = chain.projected_conductance(d["blockQ"], d["w"])
    gloc = float(d["local"].min()) if d["m"] else 0.0
    cheeger_gbar = phibar * phibar / 2.0                     # <-- the ONLY difference
    return dict(
        m=d["m"], member=d["member"], local=d["local"], gloc=gloc,
        gbar=d["gbar"], phibar=phibar, cutset=cutset, w=d["w"], Pbar=d["Pbar"],
        bounds=bounds, cheeger_gbar=cheeger_gbar,
        new=0.5 * d["gbar"] * gloc,                          # decomposition
        old=0.5 * cheeger_gbar * gloc,                       # decomposition + Cheeger
        loss=d["gbar"] / cheeger_gbar if cheeger_gbar > 0 else np.inf,
        gamma=chain.true_gap(),
    )


def optimise_splits(chain, grid=11):
    """
    Search for the splits maximising the NEW bound. Dramatises the
    'partitioning nightmare': even the best split cannot rescue the old route.
    Cheap because local_gap is memoised across the grid.
    """
    land = chain.land
    g1 = np.linspace(land.mu[0] + 0.3, land.mu[1] - 0.3, grid)
    g2 = np.linspace(land.mu[1] + 0.3, land.mu[2] - 0.3, grid)
    best, best_cuts = -1.0, (float(g1[0]), float(g2[0]))
    for c1 in g1:
        for c2 in g2:
            a = analyze(chain, (c1, c2))
            if a["new"] > best:
                best, best_cuts = a["new"], (float(c1), float(c2))
    return best_cuts, best


# --------------------------------------------------------------------------
# look and feel
# --------------------------------------------------------------------------

INK, MUTED, FAINT = "#26231f", "#7d766d", "#c9c2b8"
PAPER, CARD, LINE = "#f6f3ef", "#fffdfa", "#e2dbd2"
C_TRUE, C_NEW, C_OLD, C_WALK = "#1a1a1a", "#0e7a52", "#c0392b", "#e8590c"
DEFAULTS = dict(sep=4.0, levels=6, beta_min=0.25, radius=4, speed=60)
BAND_L, BAND_R, BAND_TOP = 0.055, 0.982, 0.960
BAND_PAD = 0.013          # left inset for the caption text
BAND_TEXT_R = 0.852       # captions stop here: Back/Next live to the right


def apply_theme(plt):
    plt.rcParams.update({
        "figure.facecolor": PAPER, "axes.facecolor": CARD,
        "axes.edgecolor": LINE, "axes.linewidth": 0.9,
        "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlepad": 8, "grid.color": "#ece6de", "grid.linewidth": 0.8,
        "legend.frameon": False, "figure.dpi": 100,
        "savefig.facecolor": PAPER,
    })


def temp_colors(k1, plt):
    """Cold -> hot ramp for the temperature ladder."""
    from matplotlib.colors import LinearSegmentedColormap

    cm = LinearSegmentedColormap.from_list(
        "temp", ["#1f4b73", "#4a86ad", "#9dbdd2", "#e0a877", "#d4713f", "#b03a2e"])
    return [cm(i / max(k1 - 1, 1)) for i in range(k1)]


def fmt(v, sig=2):
    return "0" if v <= 0 else f"{v:.{sig}e}".replace("e-0", "e-").replace("e+0", "e")


# --------------------------------------------------------------------------
# the guided tour -- for someone meeting this cold
# --------------------------------------------------------------------------

GUIDE = [
    dict(focus=None, head="What am I looking at?",
         body="A landscape with three hills, drawn along the bottom row. Tall hill = "
              "somewhere a random explorer should spend a lot of its time; valley = "
              "somewhere it should rarely be.\n"
              "The job: wander around and visit each hill in proportion to its size. "
              "Press Next to see why that is hard.",
         setup=dict(sep=4.0, levels=6, beta_min=0.06, run=False)),
    dict(focus="trace", head="The problem: it gets stuck",
         body="With a single temperature the explorer only takes small steps, and a step "
              "into a valley is almost always rejected. So it circles one hill forever.\n"
              "Watch the dark line below — it sits on one hill and stays there.",
         setup=dict(sep=4.0, levels=1, run=True)),
    dict(focus="lad", head="The trick: add heat",
         body="Every row above the bottom is the SAME landscape, heated. Heat flattens "
              "it, and by the top row the valleys have almost melted away.\n"
              "The explorer may now move up and down between rows as well as sideways.",
         setup=dict(levels=6, beta_min=0.06, run=False)),
    dict(focus="lad", head="Now watch it escape",
         body="It climbs to a hot row, strolls across a valley that is barely there any "
              "more, and drops back down onto a different hill. The orange trail is its "
              "recent path.\n"
              "That is simulated tempering, and it plainly works. Everything from here "
              "on is about proving how well.",
         setup=dict(run=True)),
    dict(focus="bar", head="Working is not the same as proven",
         body=lambda lab, a: (
             "You can see it hopping between hills. But if you are going to trust an "
             "answer it produces, you need a number: after how many steps has it "
             "certainly seen the whole landscape?\n"
             f"The black bar is the truth — about {1/max(a['gamma'],1e-300):,.0f} steps. "
             "The two coloured bars are what two different proofs can actually promise. "
             "Neither knows the black bar."),
         setup=dict(run=True)),
    dict(focus="lad", head="Step 1 of a proof — chop the space up",
         body=lambda lab, a: (
             "Nobody can analyse the whole thing in one go, so both proofs begin the same "
             f"way: cut the space into {a['m']} pieces, one per hill. Those are the dashed "
             "red lines, and you can drag them with the split sliders.\n"
             "This part is identical for both proofs — so when one of them ends up looking "
             "terrible, the cutting is not what went wrong."),
         setup=dict(run=True)),
    dict(focus="proj", head="Step 2 — two scores, multiplied",
         body=lambda lab, a: (
             "How fast does it explore ONE piece, ignoring the others? The worst piece "
             f"scores {a['gloc']:.3f} — respectable. How fast does it get BETWEEN pieces? "
             f"That is the diagram above: {fmt(a['gbar'])}.\n"
             "Multiply the two and you have your guarantee. Travel is the small number, so "
             "travel is what decides the answer — and it is the number the two proofs "
             "disagree about."),
         setup=dict(run=True)),
    dict(focus="bar", head="Step 3 — the one step that costs everything",
         body=lambda lab, a: (
             "Chopping space up cannot tell you the travel score directly. All a partition "
             "gives you is how much probability leaks across the boundary — the bottleneck, "
             f"here {fmt(a['phibar'])}. Cheeger's inequality converts that into a speed, but "
             f"it charges you a square: {fmt(a['phibar'])}² / 2 = {fmt(a['cheeger_gbar'])}.\n"
             f"Squaring a number smaller than 1 makes it smaller still. The true travel "
             f"score was {fmt(a['gbar'])}. That single step threw away a factor of "
             f"{a['loss']:,.0f}, and it is the entire difference between the red bar and "
             "the green one."),
         setup=dict(run=True)),
    dict(focus="bar", head="And it gets worse the harder the problem",
         body=lambda lab, a: (
             "Push the hills apart and the bottleneck shrinks — so its square shrinks twice "
             "as fast. Drag the separation knob right and watch the red bar run away from "
             "the black one while the green one stays parallel to it.\n"
             f"As it stands the old proof demands {1/max(a['old'],1e-300):,.0f} steps of "
             f"waiting where {1/max(a['gamma'],1e-300):,.0f} would do. Press "
             "'sweep' to see both proofs across the whole range at once."),
         setup=dict(run=True)),
    dict(focus=None, head="Things worth trying",
         body="Drag a split so that two hills share one piece — the worst-piece score "
              "collapses, because that piece now has a barrier inside it, and the promise "
              "collapses with it. 'optimise splits' hunts for the best cut positions; note "
              "it does not pick the obvious midpoints, and even at its best the old proof "
              "is still thousands of times too cautious.\n"
              "Set 'levels' to 1 to take the heat away, or push the hottest β up towards 1 "
              "so the top row never melts — both break the algorithm rather than the proof, "
              "which is a useful contrast.",
         setup=dict(run=True)),
]

# --------------------------------------------------------------------------
# the interactive lab
# --------------------------------------------------------------------------


class Lab:
    HB = 8192      # history ring buffer
    TRACE_W = 1500  # steps shown in the trace panel (denser than this is a scribble)

    def __init__(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, Slider

        self.plt = plt
        apply_theme(plt)
        self.rng = np.random.default_rng(0)
        self.pseudo = "ideal"
        self.running = False
        self.pending = True
        self.cuts_manual = False
        self.best_hops = 0.0
        self._bg = {}
        self._boxes = {}
        self._dirty = set()
        self._wrap_cache = {}
        self._tw_cache = {}
        self._in_analysis = False
        self.need_rebuild = False

        self.step = 0

        self.fig = plt.figure(figsize=(16.4, 9.7))
        self.fig.canvas.manager.set_window_title("Tempering Lab")
        try:      # below this the panels genuinely cannot hold their content
            self.fig.canvas.manager.window.minsize(1180, 760)
        except Exception:
            pass
        self.h_title = self.fig.text(BAND_L, 0.972, "TEMPERING LAB", fontsize=13,
                                     weight="bold", color=INK, va="center")
        self.h_sub = self.fig.text(0.163, 0.972, "", fontsize=10, color=MUTED,
                                   va="center")
        self._h_sub_raw = ("an explorer that has to cross valleys — and the two "
                           "proofs of how quickly it can")

        # the caption band: what a newcomer reads first. Geometry is recomputed
        # in _relayout() from the wrapped line count, so it grows and shrinks
        # with the window instead of spilling over the panels below.
        # zorder -1: an Axes is zorder 0 and on a tie a figure patch paints over
        # it, which hid the Back/Next buttons sitting inside this band.
        self.band = plt.Rectangle((BAND_L, 0.864), BAND_R - BAND_L, 0.096,
                                  transform=self.fig.transFigure, fc="#fdf6e8",
                                  ec="#e6d9bd", lw=1.0, zorder=-1)
        self.fig.patches.append(self.band)
        self.g_head = self.fig.text(0.068, 0.948, "", fontsize=10.5, weight="bold",
                                    color=INK, va="top")
        self.g_body = self.fig.text(0.068, 0.929, "", fontsize=9, color="#4a453e",
                                    va="top", linespacing=1.45)
        self.g_num = self.fig.text(0.852, 0.948, "", fontsize=8.5, color=MUTED,
                                   va="top", ha="right")
        self.focus = {}
        # every one of these repaints on its own, so keep them out of the
        # background that canvas.draw() leaves behind
        for _a in (self.band, self.g_head, self.g_body, self.g_num):
            _a.set_animated(True)

        self.gs = gs = self.fig.add_gridspec(
            3, 2, width_ratios=[1.68, 1.0], height_ratios=[0.60, 1.00, 0.58],
            left=BAND_L, right=BAND_R, top=0.826, bottom=0.245,
            hspace=0.52, wspace=0.16)
        self.ax_lad = self.fig.add_subplot(gs[0:2, 0])
        self.ax_trace = self.fig.add_subplot(gs[2, 0])
        self.ax_proj = self.fig.add_subplot(gs[0, 1])
        self.ax_bar = self.fig.add_subplot(gs[1:3, 1])
        self.ax_txt = self.fig.add_axes([0.735, 0.022, 0.247, 0.196])
        for _ax in (self.ax_proj, self.ax_bar, self.ax_txt):
            _ax.set_animated(True)   # the three panels repaint as one region

        self._controls(Slider, Button)
        self.rebuild(reset=True)
        self._render_guide()

        # animated=True artists are skipped by a normal draw -- that is what
        # makes blitting cheap, but it would also drop the walker, trail and
        # splits from any saved PNG. Un-animate them for the duration of a save.
        _print = self.fig.canvas.print_figure

        def print_figure(*a, **k):
            arts = [x for n in self.REGIONS for x in self._region_artists(n)]
            for art in arts:
                art.set_animated(False)
            try:
                return _print(*a, **k)
            finally:
                for art in arts:
                    art.set_animated(True)
                self._bg = {}

        self.fig.canvas.print_figure = print_figure

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("draw_event", self._on_draw)
        self.fig.canvas.mpl_connect("resize_event", self._relayout)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.fig.canvas.mpl_connect("button_release_event", self._on_press)
        self.timer = self.fig.canvas.new_timer(interval=16)
        self.timer.add_callback(self._tick)
        self.timer.start()

    # -- controls ----------------------------------------------------------
    def _controls(self, Slider, Button):
        f = self.fig
        hdr = lambda x, y, s: f.text(x, y, s, fontsize=8, weight="bold",
                                     color=MUTED, va="center")
        sh = 0.019

        hdr(0.055, 0.200, "LANDSCAPE & ALGORITHM")
        mk = lambda y, lab, a, b, v, st: Slider(
            f.add_axes([0.148, y, 0.200, sh]), lab, a, b, valinit=v, valstep=st,
            color="#9aa8b5", track_color="#e8e3dc", handle_style=dict(size=9))
        self.s_sep = mk(0.168, "separation  $\\Delta$", 1.0, 5.5, DEFAULTS["sep"], 0.1)
        self.s_lev = mk(0.132, "levels", 1, 8, DEFAULTS["levels"], 1)
        self.s_bet = mk(0.096, "hottest  $\\beta_{min}$", 0.01, 1.0, DEFAULTS["beta_min"], 0.01)
        self.s_rad = mk(0.060, "proposal radius", 1, 12, DEFAULTS["radius"], 1)
        for s in (self.s_sep, self.s_lev, self.s_bet, self.s_rad):
            s.on_changed(self._on_slider)
            s.vline.set_visible(False)

        hdr(0.395, 0.200, "SPLITS")
        c = 0.5 * DEFAULTS["sep"]
        self.s_c1 = Slider(f.add_axes([0.437, 0.168, 0.108, sh]), "split 1", -9.0, 9.0,
                           valinit=-c, valstep=0.1, color=C_OLD,
                           track_color="#efe3e0", handle_style=dict(size=9))
        self.s_c2 = Slider(f.add_axes([0.437, 0.132, 0.108, sh]), "split 2", -9.0, 9.0,
                           valinit=c, valstep=0.1, color=C_OLD,
                           track_color="#efe3e0", handle_style=dict(size=9))
        for s in (self.s_c1, self.s_c2):
            s.on_changed(self._on_cut)
            s.vline.set_visible(False)

        btn = lambda x, y, w, h, s: Button(f.add_axes([x, y, w, h]), s,
                                           color="#efeae3", hovercolor="#e2dbd2")
        self.b_snap = btn(0.395, 0.092, 0.150, 0.030, "snap to mode midpoints")
        self.b_snap.on_clicked(lambda _e: self.snap_cuts())
        self.b_opt = btn(0.395, 0.056, 0.150, 0.030, "optimise splits   [o]")
        self.b_opt.on_clicked(lambda _e: self.optimise())

        hdr(0.585, 0.200, "RUN")
        self.b_run = btn(0.585, 0.163, 0.068, 0.030, "Run  ▶")
        self.b_run.on_clicked(lambda _e: self.toggle())
        self.b_rst = btn(0.660, 0.163, 0.068, 0.030, "Reset")
        self.b_rst.on_clicked(lambda _e: self.reset_run())
        self.b_swp = btn(0.585, 0.127, 0.143, 0.030, "sweep  $\\Delta$  →  slopes")
        self.b_swp.on_clicked(lambda _e: self.sweep())
        self.b_ps = btn(0.585, 0.091, 0.143, 0.030, "$\\rho_k$ :  ideal")
        self.b_ps.on_clicked(lambda _e: self.toggle_pseudo())
        self.s_spd = Slider(f.add_axes([0.620, 0.058, 0.108, 0.015]), "speed", 1, 400,
                            valinit=DEFAULTS["speed"], valstep=1, color="#c3b8a6",
                            track_color="#ece7df", handle_style=dict(size=8))
        self.s_spd.vline.set_visible(False)
        for b in (self.b_snap, self.b_opt, self.b_run, self.b_rst, self.b_swp, self.b_ps):
            b.label.set_fontsize(8.5)

        # Widgets repaint themselves with a FULL canvas draw: Slider.set_val
        # calls draw_idle(), and Button._motion calls canvas.draw() outright --
        # ~170 ms each on a figure with 19 axes and 265 text artists. Turning a
        # knob cost two of those (one from the slider, one to retake the blit
        # background) plus a rebuild, which is the "stuck for a second".
        # We take over: drawon=False, and the blit loop repaints just the
        # widget axes that changed. Each widget axes has an opaque patch
        # covering its whole bbox, so redrawing it overwrites cleanly with no
        # need to capture a background for it.
        self.b_back = btn(0.866, 0.896, 0.054, 0.030, "◀ Back")
        self.b_back.on_clicked(lambda _e: self.goto(self.step - 1))
        self.b_next = btn(0.928, 0.896, 0.054, 0.030, "Next ▶")
        self.b_next.on_clicked(lambda _e: self.goto(self.step + 1))
        for b in (self.b_back, self.b_next):
            b.label.set_fontsize(8.5)

        self.sliders = (self.s_sep, self.s_lev, self.s_bet, self.s_rad,
                        self.s_c1, self.s_c2, self.s_spd)
        self.buttons = (self.b_snap, self.b_opt, self.b_run, self.b_rst,
                        self.b_swp, self.b_ps, self.b_back, self.b_next)
        for wdg in self.sliders + self.buttons:
            wdg.drawon = False
        self.widget_axes = {w.ax for w in self.sliders + self.buttons}
        self._wdirty = set(self.widget_axes)
        self._hover_ax = None

        f.text(0.055, 0.028, "← → walk through the guide   ·   space run/pause   ·   "
               "r reset   ·   s sweep   ·   o optimise splits", fontsize=8, color=FAINT)

    # -- text wrapping -----------------------------------------------------
    # matplotlib does not wrap text. Its built-in wrap=True measures to the
    # FIGURE edge, which is wrong here twice over: the caption band stops short
    # of the Back/Next buttons, and a left-column panel title must wrap at that
    # panel's width, not the figure's. So measure properly and wrap by hand.

    def _renderer(self):
        try:
            return self.fig.canvas.get_renderer()
        except AttributeError:
            try:
                from matplotlib.backend_bases import _get_renderer

                return _get_renderer(self.fig)
            except Exception:
                return None

    def _wrap(self, text, artist, avail_px):
        """
        Greedy word wrap of `text` to `avail_px`, measured in `artist`'s font.

        get_text_width_height_descent costs ~0.6 ms a call, so measuring each
        candidate line was 108 measurements and ~200 ms per relayout -- which
        is what made Next/Back feel like a freeze despite drawing nothing.
        Measure each WORD once, cache it, and add up widths instead.
        """
        r = self._renderer()
        if r is None or avail_px <= 0 or not text:
            return text
        prop = artist.get_fontproperties()
        fkey = (prop.get_size_in_points(), prop.get_weight(), prop.get_style(),
                tuple(prop.get_family()))
        ckey = (text, fkey, int(avail_px))
        hit = self._wrap_cache.get(ckey)
        if hit is not None:
            return hit

        wc = self._tw_cache

        def w_of(word):
            k = (word, fkey)
            v = wc.get(k)
            if v is None:
                try:
                    v = r.get_text_width_height_descent(word, prop, False)[0]
                except Exception:
                    v = len(word) * fkey[0] * 0.6
                wc[k] = v
            return v

        space = w_of(" ") or w_of("n") * 0.5
        out = []
        for para in text.split("\n"):          # honour authored breaks
            words = para.split()
            if not words:
                out.append("")
                continue
            line, used = [words[0]], w_of(words[0])
            for word in words[1:]:
                ww = w_of(word)
                if used + space + ww <= avail_px:
                    line.append(word)
                    used += space + ww
                else:
                    out.append(" ".join(line))
                    line, used = [word], ww
            out.append(" ".join(line))
        wrapped = "\n".join(out)
        if len(self._wrap_cache) > 512:
            self._wrap_cache.clear()
        self._wrap_cache[ckey] = wrapped
        return wrapped

    def _text_width(self, string, artist):
        """Width in px of `string` in `artist`'s font, cached."""
        r = self._renderer()
        prop = artist.get_fontproperties()
        fkey = (prop.get_size_in_points(), prop.get_weight(), prop.get_style(),
                tuple(prop.get_family()))
        k = (string, fkey)
        v = self._tw_cache.get(k)
        if v is None:
            try:
                v = r.get_text_width_height_descent(string, prop, False)[0]
            except Exception:
                v = len(string) * fkey[0] * 0.6
            self._tw_cache[k] = v
        return v

    @staticmethod
    def _title_artist(ax, kw):
        """loc="left" titles live in ax._left_title, not ax.title -- measuring
        against the wrong one silently uses the wrong font size."""
        loc = (kw.get("loc") or "center").lower()
        return {"left": getattr(ax, "_left_title", ax.title),
                "right": getattr(ax, "_right_title", ax.title)}.get(loc, ax.title)

    def _set_title(self, ax, text, **kw):
        """Set an axes title that re-wraps to the panel width on resize."""
        ax._raw_title = text
        ax._title_kw = kw
        art = self._title_artist(ax, kw)
        ax.set_title(self._wrap(text, art, ax.bbox.width - 8), **kw)

    def _relayout(self, _ev=None):
        """
        Re-wrap every caption to the current window, then size the band to the
        resulting number of lines and push the panels down to clear it.
        """
        fig = self.fig
        fig_w, fig_h = fig.get_size_inches()
        px = lambda frac: frac * fig_w * fig.dpi
        line_h = lambda fs, sp=1.0: fs * sp / (fig_h * 72.0)

        # the strapline sits after the wordmark, whose width is fixed in points
        # but variable as a fraction of the window -- so place it by measurement
        r = self._renderer()
        if r is not None:
            w = r.get_text_width_height_descent(
                self.h_title.get_text(), self.h_title.get_fontproperties(), False)[0]
            x = BAND_L + w / (fig_w * fig.dpi) + 0.014
            room = px(BAND_R - x)
            self.h_sub.set_position((x, 0.972))
            self.h_sub.set_text(self._wrap(self._h_sub_raw, self.h_sub, room)
                                if room > 140 else "")

        head, body = getattr(self, "_g_raw", ("", ""))
        text_l = BAND_L + BAND_PAD
        self.g_head.set_text(self._wrap(head, self.g_head, px(BAND_TEXT_R - text_l)))
        wrapped = self._wrap(body, self.g_body, px(BAND_TEXT_R - text_l))
        self.g_body.set_text(wrapped)

        head_h = line_h(10.5, 1.35) * (self.g_head.get_text().count("\n") + 1)
        body_h = line_h(9, 1.45) * (wrapped.count("\n") + 1)
        bottom = BAND_TOP - (0.014 + head_h + body_h + 0.014)
        bottom = float(np.clip(bottom, 0.42, BAND_TOP - 0.05))

        self.band.set_bounds(BAND_L, bottom, BAND_R - BAND_L, BAND_TOP - bottom)
        self.g_head.set_position((text_l, BAND_TOP - 0.014))
        self.g_body.set_position((text_l, BAND_TOP - 0.014 - head_h))
        self.g_num.set_position((BAND_TEXT_R, BAND_TOP - 0.014))
        for b, x in ((self.b_back, 0.866), (self.b_next, 0.928)):
            b.ax.set_position([x, BAND_TOP - 0.048, 0.054, 0.030])

        top = float(np.clip(bottom - 0.048, 0.40, 0.90))
        if abs(self.gs.get_subplot_params(fig).top - top) > 1e-4:
            self.gs.update(top=top)

        for ax in (self.ax_lad, self.ax_trace, self.ax_proj, self.ax_bar):
            raw = getattr(ax, "_raw_title", None)
            if raw:
                kw = getattr(ax, "_title_kw", {})
                ax.set_title(self._wrap(raw, self._title_artist(ax, kw),
                                        ax.bbox.width - 8), **kw)
        self._place_highlight()
        geom = (round(bottom, 4), round(top, 4),
                tuple(getattr(ax, "_raw_title", "") and ax.get_title(
                    loc=(getattr(ax, "_title_kw", {}).get("loc") or "center"))
                    for ax in (self.ax_lad, self.ax_trace, self.ax_proj, self.ax_bar)))
        if geom != getattr(self, "_geom", None):
            self._geom = geom
            self._bg = {}          # panels moved: cached backgrounds are stale
            # Re-analyse so panel offsets are recomputed at the new size -- but
            # never from inside run_analysis. A live-number caption can change
            # its own wrapped height, which would re-trigger analysis and
            # ping-pong forever.
            if not getattr(self, "_in_analysis", False):
                self.pending = True
        else:
            self._mark("band", "panels")

    # -- the guided tour ---------------------------------------------------
    def goto(self, i):
        """Show tour step i, applying whatever settings it wants to demonstrate."""
        self.step = int(np.clip(i, 0, len(GUIDE) - 1))
        g = GUIDE[self.step]
        st = g.get("setup", {})
        changed = False
        for key, sl in (("sep", self.s_sep), ("levels", self.s_lev),
                        ("beta_min", self.s_bet), ("radius", self.s_rad)):
            if key in st and sl.val != st[key]:
                sl.set_val(st[key])
                changed = True
        if "run" in st and st["run"] != self.running:
            self.toggle()
        self._render_guide()
        # Most steps only change the words. Rebuilding and re-analysing on those
        # is what made Next/Back cost a full canvas draw apiece.
        if changed:
            self.pending = True
        else:
            self._mark("band", "panels")

    def _render_guide(self):
        g = GUIDE[self.step]
        body = g["body"]
        if callable(body):                       # steps that quote live numbers
            a = getattr(self, "last", None)
            if a is None:
                a = analyze(self.chain, self.cuts())
                self.last = a
            body = body(self, a)
        self._g_raw = (g["head"], body)
        self.g_num.set_text(f"step {self.step + 1} of {len(GUIDE)}")
        self._focus = g.get("focus")
        self._relayout()

    def _focus_frame(self, ax, key):
        """
        A "look here" frame drawn INSIDE the panel it marks, so it repaints with
        that panel's region. As a figure-level rectangle straddling two regions
        it forced a full canvas draw on every tour step.

        ax_lad/ax_trace live in the background, so their frame must be animated
        and drawn explicitly. ax_proj/ax_bar are themselves animated, and an
        Axes skips animated children when it draws -- so those frames must not
        be animated, or they would never appear.
        """
        anim = ax in (self.ax_lad, self.ax_trace)
        r = self.plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="none",
                               ec="#c8912a", lw=2.4, ls=(0, (6, 3)), zorder=50,
                               visible=False, animated=anim, clip_on=False)
        ax.add_patch(r)
        self.focus[key] = r
        return r

    def _place_highlight(self):
        want = getattr(self, "_focus", None)
        for key, rect in self.focus.items():
            rect.set_visible(key == want)

    def cuts(self):
        return sorted((self.s_c1.val, self.s_c2.val))

    # -- events ------------------------------------------------------------
    def _on_slider(self, _v):
        # Do NOT rebuild here. on_changed fires on every increment of a drag,
        # and rebuild() costs ~30 ms plus a panel redraw. Defer to release.
        if not self.cuts_manual:
            self._set_cuts(Landscape(self.s_sep.val).natural_cuts(), manual=False)
        self.need_rebuild = True
        self.pending = True

    def _on_cut(self, _v):
        self.cuts_manual = True
        self.pending = True
        self._sync_split_artists()

    def _set_cuts(self, cuts, manual=True):
        self.s_c1.eventson = self.s_c2.eventson = False
        self.s_c1.set_val(round(float(cuts[0]), 1))
        self.s_c2.set_val(round(float(cuts[1]), 1))
        self.s_c1.eventson = self.s_c2.eventson = True
        self._wdirty.update({self.s_c1.ax, self.s_c2.ax})
        self.cuts_manual = manual

    def snap_cuts(self):
        self._set_cuts(self.land.natural_cuts(), manual=False)
        self._sync_split_artists()
        self.pending = True

    def _say(self, msg):
        """Flash a status line in the caption band and paint it right now, so a
        slow operation never looks like a hang. Repaints one thin strip."""
        self.g_head.set_text(msg)
        self._mark("band")
        self._blit()

    def optimise(self):
        self._say("searching over split positions…")
        cuts, _ = optimise_splits(self.chain)
        self._set_cuts(cuts)
        self._sync_split_artists()
        self.run_analysis()
        self._render_guide()

    def sweep(self):
        self._say("building 12 landscapes and solving each one…")
        sweep_figure(self.plt, self)
        self._render_guide()

    def toggle_pseudo(self):
        self.pseudo = "untuned" if self.pseudo == "ideal" else "ideal"
        self.b_ps.label.set_text(f"$\\rho_k$ :  {self.pseudo}")
        self._wdirty.add(self.b_ps.ax)
        self.rebuild(reset=True)
        self.pending = True

    def toggle(self):
        self.running = not self.running
        self.b_run.label.set_text("Pause ❚❚" if self.running else "Run  ▶")
        self._wdirty.add(self.b_run.ax)

    def on_key(self, ev):
        {" ": self.toggle, "r": self.reset_run, "a": self.run_analysis,
         "o": self.optimise, "s": self.sweep,
         "right": lambda: self.goto(self.step + 1),
         "left": lambda: self.goto(self.step - 1)}.get(ev.key, lambda: None)()

    # -- model -------------------------------------------------------------
    def rebuild(self, reset=False):
        self.land = Landscape(self.s_sep.val)
        self.chain = TemperingChain(self.land, make_betas(int(self.s_lev.val),
                                    self.s_bet.val), int(self.s_rad.val), self.pseudo)
        self.colors = temp_colors(self.chain.K1, self.plt)
        if reset:
            self.reset_run(redraw=False)
        self.draw_ladder()
        self.draw_trace_axes()
        # Both of those redraw BACKGROUND content and build fresh focus frames,
        # so the cached backgrounds are stale and the highlight has to be
        # re-applied -- otherwise the ladder keeps showing the old landscape
        # and the "look here" frame silently vanishes.
        self._place_highlight()
        self._bg = {}
        self.pending = True

    def reset_run(self, redraw=True):
        self.j = int(np.argmax(self.chain.lp[0]))
        self.k = 0
        self.t = self.hops = 0
        self.buf = np.zeros((self.HB, 2), dtype=np.int32)   # ring buffer, no growth
        self.bn = 0
        self.scratch = np.zeros((512, 2), dtype=np.int32)
        self.cold_counts = np.zeros(self.land.n_modes)
        self.lvl_counts = np.zeros(self.chain.K1)
        self.prev_mode = self._mode(self.j)
        if redraw:
            self.pending = True

    def _mode(self, j):
        return int(np.searchsorted(self.land.natural_cuts(), self.land.x[j]))

    def _recent(self, m):
        m = int(min(m, self.bn, self.HB))
        if m == 0:
            return np.zeros((0, 2), dtype=np.int32)
        return self.buf[(self.bn - m + np.arange(m)) % self.HB]

    # -- the hero panel ----------------------------------------------------
    def draw_ladder(self):
        from matplotlib.collections import LineCollection

        ax = self.ax_lad
        ax.clear()
        land, ch = self.land, self.chain
        self.level_y = []
        for k in range(ch.K1):
            p = np.exp(ch.lp[k])
            p = p / p.max()
            y = k + 0.11 + 0.76 * p
            self.level_y.append(y)
            col = self.colors[k]
            ax.fill_between(land.x, k + 0.11, y, color=col, alpha=0.30, lw=0, zorder=1)
            ax.plot(land.x, y, color=col, lw=1.4, zorder=2)
            ax.plot([land.x[0], land.x[-1]], [k + 0.11] * 2, color=LINE, lw=0.7, zorder=0)
            ax.text(land.x[0] - 0.35, k + 0.30, f"{ch.betas[k]:.2f}", fontsize=7.5,
                    color=col, ha="right", va="center", weight="bold")
        ax.text(land.x[-1] - 0.2, 0.34, "cold — this is the target $\\pi$",
                fontsize=8.5, ha="right", color="#1f4b73")
        if ch.K1 > 1:
            ax.text(land.x[-1] - 0.2, ch.K1 - 1 + 0.34, "hot — barriers melted",
                    fontsize=8.5, ha="right", color="#b03a2e")

        self.split_lines, self.split_txt = [], []
        for i, c in enumerate(self.cuts()):
            ln = ax.axvline(c, color=C_OLD, ls=(0, (5, 3)), lw=1.6, zorder=5,
                            alpha=0.85, animated=True)
            tx = ax.text(c, ch.K1 - 0.03, f" split {i+1}", color=C_OLD, fontsize=8,
                         va="top", ha="left", weight="bold", zorder=5, animated=True)
            self.split_lines.append(ln)
            self.split_txt.append(tx)

        self.trail = LineCollection([], linewidths=1.2, zorder=6)
        ax.add_collection(self.trail)
        self.trail.set_animated(True)
        (self.glow,) = ax.plot([], [], "o", ms=22, mfc=C_WALK, mec="none",
                               alpha=0.18, zorder=6, animated=True)
        (self.walker,) = ax.plot([], [], "o", ms=11, mfc=C_WALK, mec="#ffffff",
                                 mew=1.6, zorder=7, animated=True)
        self._focus_frame(ax, "lad")
        ax.set_xlim(land.x[0], land.x[-1])
        ax.set_ylim(-0.03, ch.K1 + 0.03)
        ax.set_yticks([])
        ax.set_ylabel("$\\beta$", rotation=0, labelpad=26, fontsize=10)
        ax.set_xlabel("x")
        self._set_title(ax, "THE EXPLORER      bottom row = the real landscape, three hills"
                     "      ·      rows above = the same landscape, heated flatter",
                     fontsize=9.5, loc="left")
        for s in ("left",):
            ax.spines[s].set_visible(False)

    def draw_trace_axes(self):
        ax = self.ax_trace
        ax.clear()
        ax.set_xlim(0, self.TRACE_W)
        ax.set_ylim(-0.5, self.chain.K1 - 0.5)
        ax.set_xticks([])
        ax.set_ylabel("level", color=C_WALK)
        self._set_title(ax, "Its recent history.    orange = how hot it is   ·   "
                     "dark = which hill it is on            ← older      recent →",
                     fontsize=8.5, color=MUTED, loc="left")
        (self.tr_lvl,) = ax.plot([], [], lw=0.8, color=C_WALK, alpha=0.7,
                                 drawstyle="steps-post", animated=True)
        self.ax_sp = ax.twinx()
        self.ax_sp.set_xlim(0, self.TRACE_W)
        self.ax_sp.set_ylim(-0.35, 2.55)
        self.ax_sp.set_yticks([0, 1, 2])
        self.ax_sp.set_ylabel("split", color=INK)
        self.ax_sp.spines["right"].set_visible(True)
        self.ax_sp.spines["top"].set_visible(False)
        (self.tr_sp,) = self.ax_sp.plot([], [], lw=1.6, color=INK,
                                        drawstyle="steps-post", animated=True)
        self._focus_frame(ax, "trace")

    def _sync_split_artists(self):
        for ln, tx, c in zip(self.split_lines, self.split_txt, self.cuts()):
            ln.set_xdata([c, c])
            tx.set_x(c)

    def _regions(self):
        """The only regions that change: the ladder and the trace panel."""
        return (self.ax_lad.bbox, self.ax_trace.bbox)

    def update_dynamic(self):
        x, ch = self.land.x, self.chain
        self.walker.set_data([x[self.j]], [self.level_y[self.k][self.j]])
        self.glow.set_data([x[self.j]], [self.level_y[self.k][self.j]])
        self.glow.set_mfc(self.colors[self.k])

        h = self._recent(240)
        if len(h) > 1:
            pts = np.column_stack([x[h[:, 0]],
                                   [self.level_y[kk][jj] for jj, kk in h]])
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            a = np.linspace(0.02, 0.62, len(segs))
            self.trail.set_segments(segs)
            self.trail.set_color([(0.91, 0.35, 0.05, v) for v in a])

        h2 = self._recent(self.TRACE_W)
        if len(h2) > 1:
            xs = np.arange(self.TRACE_W - len(h2), self.TRACE_W)
            self.tr_lvl.set_data(xs, h2[:, 1])
            cuts = np.asarray(self.cuts())
            self.tr_sp.set_data(xs, np.searchsorted(cuts, x[h2[:, 0]]))

    # -- the projected chain ----------------------------------------------
    def draw_projected(self, a):
        ax = self.ax_proj
        ax.clear()
        m, w, Pbar = a["m"], a["w"], a["Pbar"]
        xg = self.land.x
        pos = [0.5 * (xg[a["bounds"][i]] + xg[min(a["bounds"][i + 1], self.land.n - 1)])
               for i in range(m)]
        inS = np.zeros(m, bool)
        if a["cutset"]:
            inS[a["cutset"]] = True

        for i in range(m):
            for jx in range(i + 1, m):
                p = max(Pbar[i, jx], Pbar[jx, i])
                if p <= 0:
                    continue
                cross = inS[i] != inS[jx]
                ax.plot([pos[i], pos[jx]], [0, 0], lw=1.2 + 6 * min(p / 0.05, 1.0),
                        color=C_OLD if cross else "#b9c4cd", alpha=0.9 if cross else 0.6,
                        zorder=1, solid_capstyle="round")
                ax.text(0.5 * (pos[i] + pos[jx]), 0.021, fmt(p, 1), fontsize=7.5,
                        ha="center", color=C_OLD if cross else MUTED,
                        weight="bold" if cross else "normal")
        for i in range(m):
            ax.scatter([pos[i]], [0], s=300 + 1600 * w[i], zorder=3,
                       color="#f7dedb" if inS[i] else "#e4ebf1",
                       ec=C_OLD if inS[i] else "#9fb0bf", lw=1.4)
            ax.text(pos[i], 0, str(i + 1), ha="center", va="center", fontsize=9.5,
                    weight="bold", zorder=4, color=INK)
            ax.text(pos[i], -0.030,
                    f"holds {w[i]*100:.0f}% of the\nprobability\n"
                    f"explores it at {a['local'][i]:.3f}",
                    ha="center", va="top", fontsize=7.6, color=MUTED)
        self._focus_frame(ax, "proj")
        ax.set_xlim(xg[0], xg[-1])
        ax.set_ylim(-0.105, 0.052)
        ax.axis("off")
        self._set_title(ax, f"TRAVEL BETWEEN THE {m} PIECES      thicker line = easier to cross"
                     f"      ·      red = the tightest bottleneck",
                     fontsize=9.5, loc="left")

    # -- the two routes ----------------------------------------------------
    def draw_bounds(self, a):
        """
        Shown as WAITING TIME, not spectral gap. "you must wait 2.4 million
        steps" needs no background; "the gap is 4.2e-07" needs a course.
        """
        ax = self.ax_bar
        ax.clear()
        steps = lambda g: 1.0 / max(g, 1e-300)
        vals = [steps(a["gamma"]), steps(a["new"]), steps(a["old"])]
        labs = [("REALITY", "what the explorer actually does"),
                ("THE NEW PROOF", "can promise"),
                ("THE OLD PROOF", "can only promise")]
        cols = [C_TRUE, C_NEW, C_OLD]
        y = np.array([2, 1, 0])
        ax.barh(y, vals, color=cols, ec="none", height=0.34, zorder=3, alpha=0.92)
        ax.set_yticks([])
        ax.set_ylim(-0.62, 2.82)
        ax.set_xscale("log")
        x0, x1 = min(vals) / 12, max(vals) * 22
        ax.set_xlim(x0, x1)
        from matplotlib.ticker import NullLocator

        ax.xaxis.set_minor_locator(NullLocator())   # a 4-decade log axis makes
        # dozens of minor tick artists that cost real time to draw
        tr = ax.get_yaxis_transform()               # x in axes fraction, y in data
        lx0, lx1 = np.log10(x0), np.log10(x1)
        axw = max(ax.bbox.width, 1.0)

        from matplotlib.transforms import offset_copy

        # Offsets here must be in POINTS, not axes fractions. A fraction derived
        # from a pixel width goes stale the moment _relayout resizes the axes,
        # which is exactly how the tag and its sub-label kept re-colliding.
        pt = 72.0 / self.fig.dpi
        for yy, v, (tag, sub), col in zip(y, vals, labs, cols):
            t = ax.text(0.015, yy + 0.24, tag, transform=tr, fontsize=9.5,
                        weight="bold", color=col, va="bottom")
            probe = ax.text(0, -9, "", fontsize=8.2)
            tag_pt = self._text_width(tag, t) * pt
            sub_pt = self._text_width(sub, probe) * pt
            probe.remove()
            if (0.015 * axw * pt) + tag_pt + 10 + sub_pt < axw * pt * 0.985:
                ax.text(0.015, yy + 0.245, sub, fontsize=8.2, color=MUTED,
                        va="bottom",
                        transform=offset_copy(tr, fig=self.fig,
                                              x=tag_pt + 10, units="points"))
            # value label: keep it inside the panel. Placed just past the bar
            # end normally, flipped to inside-the-bar when it would overflow.
            label = f"{v:,.0f} steps"
            frac = (np.log10(max(v, 1e-300)) - lx0) / max(lx1 - lx0, 1e-9)
            probe2 = ax.text(0, -9, "", fontsize=9, family="monospace", weight="bold")
            wfrac = self._text_width(label, probe2) / axw
            probe2.remove()
            if frac + 0.02 + wfrac < 0.99:
                ax.text(frac + 0.02, yy, label, transform=tr, va="center",
                        fontsize=9, family="monospace", color=col, weight="bold")
            else:
                ax.text(frac - 0.015, yy, label, transform=tr, va="center",
                        ha="right", fontsize=9, family="monospace",
                        color="#ffffff", weight="bold")
        if vals[2] > vals[0]:
            ax.annotate("", xy=(vals[2], 1.53), xytext=(vals[0], 1.53),
                        arrowprops=dict(arrowstyle="<|-|>", color=C_OLD, lw=1.3,
                                        shrinkA=0, shrinkB=0, mutation_scale=11))
            ax.text(np.sqrt(vals[0] * vals[2]), 1.60,
                    f"the old proof makes you wait {vals[2]/vals[0]:,.0f}× longer "
                    f"than you need to",
                    ha="center", va="bottom", fontsize=8.6, color=C_OLD, weight="bold")
        ax.set_xlabel("steps of waiting before every hill has been explored   "
                      "(log scale — each gridline is 10×)")
        self._set_title(ax, "How long must you wait?   Shorter is better.",
                     fontsize=10.5, loc="left", weight="bold")
        self._focus_frame(ax, "bar")
        ax.grid(axis="x", ls=":", alpha=0.6, zorder=0)
        ax.spines["left"].set_visible(False)

    # -- the readout -------------------------------------------------------
    def draw_verdict(self, a):
        """
        Plain words first, symbol second. Row pitch and font size are derived
        from the panel height so the content always fits -- with fixed
        decrements the last row ran off the bottom of the figure.

        One Text per cell, deliberately. Consolidating them into multi-line
        column blocks measured exactly the same (text cost scales with glyphs,
        not artists) while making the columns easy to misalign and impossible
        to check with a bounding-box overlap audit.
        """
        ax = self.ax_txt
        ax.clear()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(self.plt.Rectangle((0, 0), 1, 1, fc=CARD, ec=LINE, lw=0.9,
                                        transform=ax.transAxes, zorder=0))
        st = lambda v: f"{1.0/max(v,1e-300):,.0f}"
        hops = 1000.0 * self.hops / max(self.t, 1)
        self.best_hops = max(self.best_hops, hops)
        nc = int(self.cold_counts.sum())
        p0 = np.exp(self.chain.lp[0])
        cn = self.land.natural_cuts()
        truth = np.array([p0[np.searchsorted(cn, self.land.x) == i].sum()
                          for i in range(self.land.n_modes)])
        tv = f"{0.5*np.abs(truth - self.cold_counts/max(nc,1)).sum():.3f}" if nc else "—"

        rows = [
            ("H", "BOTH PROOFS AGREE THIS FAR", "", "", INK),
            ("R", "pieces the space is cut into", str(a["m"]), "", INK),
            ("R", "exploring one hill (worst)", f"{a['gloc']:.3f}", "", INK),
            ("H", "WHERE THEY PART WAYS — TRAVEL", "", "", INK),
            ("R", "measured directly", fmt(a["gbar"]), "new", C_NEW),
            ("R", "bottleneck, then squared", fmt(a["cheeger_gbar"]), "old", C_OLD),
            ("R", "lost to that squaring", f"{a['loss']:,.0f}×", "", C_OLD),
            ("H", "STEPS OF WAITING", "", "", INK),
            ("R", "really needed", st(a["gamma"]), "", C_TRUE),
            ("R", "the new proof promises", st(a["new"]),
             f"{a['gamma']/max(a['new'],1e-300):,.0f}× over", C_NEW),
            ("R", "the old proof promises", st(a["old"]),
             f"{a['gamma']/max(a['old'],1e-300):,.0f}× over", C_OLD),
            ("H", "THIS RUN", "", "", INK),
            ("R", "hill changes per 1000 steps", f"{hops:.1f}",
             f"best {self.best_hops:.1f}", MUTED),
            ("R", "sampling error so far", tv, "", MUTED),
        ]
        n = len(rows)
        top, pitch = 0.955, 0.92 / len(rows)
        h_pt = ax.bbox.height * 72.0 / self.fig.dpi
        fs = float(np.clip(pitch * h_pt * 0.72, 5.8, 8.4))
        for i, (kind, lab, val, note, col) in enumerate(rows):
            y = top - i * pitch
            if kind == "H":
                ax.text(0.045, y, lab, fontsize=fs * 0.92, weight="bold",
                        color=MUTED, va="top")
                continue
            ax.text(0.055, y, lab, fontsize=fs, color=INK, va="top")
            ax.text(0.70, y, val, fontsize=fs, color=col, va="top", ha="right",
                    family="monospace", weight="bold")
            if note:
                ax.text(0.965, y, note, fontsize=fs * 0.92, color=MUTED, va="top",
                        ha="right", family="monospace")

    def run_analysis(self):
        """Rebuild the three right-hand panels. Repaints by region -- no full draw."""
        self._in_analysis = True
        a = analyze(self.chain, self.cuts())
        self.last = a
        self.draw_projected(a)
        self.draw_bounds(a)
        self.draw_verdict(a)
        self._mark("panels")
        if callable(GUIDE[self.step]["body"]):
            self._render_guide()                 # its text quotes these numbers
        self._in_analysis = False

    # -- region-based repainting -------------------------------------------
    # Everything that changes independently gets its own region and its own
    # cached background. A full canvas.draw() costs ~177 ms on this figure (21
    # axes, 265 text artists) -- doing one per button click is what made every
    # control feel like it froze the app. Now a click repaints only its region.
    #
    # Region artists are animated=True, so canvas.draw() skips them and the
    # buffer it leaves behind is a clean plate for every region at once.

    REGIONS = ("lad", "trace", "panels", "band")

    def _mark(self, *names):
        """
        Mark regions dirty. Restoring a region wipes whatever animated content
        sits there, so any region it overlaps must be redrawn too -- otherwise
        the focus outline punches a hole through the panels underneath it.
        """
        for n in names:
            self._dirty.add(n)
            box = self._boxes.get(n)
            if box is None:
                continue
            for other, obox in self._boxes.items():
                if other != n and obox.overlaps(box):
                    self._dirty.add(other)

    def _region_artists(self, name):
        return {
            "lad": [self.trail, self.glow, self.walker, *self.split_lines,
                    *self.split_txt, self.focus["lad"]],
            "trace": [self.tr_lvl, self.tr_sp, self.focus["trace"]],
            "panels": [self.ax_proj, self.ax_bar, self.ax_txt],
            "band": [self.band, self.g_head, self.g_body, self.g_num],
        }[name]

    def _compute_boxes(self):
        from matplotlib.transforms import Bbox

        r = self._renderer()
        boxes = {"lad": self.ax_lad.bbox, "trace": self.ax_trace.bbox}
        bbs = [ax.get_tightbbox(r) for ax in (self.ax_proj, self.ax_bar, self.ax_txt)]
        bbs = [b for b in bbs if b is not None]
        if bbs:
            boxes["panels"] = Bbox.union(bbs).expanded(1.02, 1.04)
        boxes["band"] = self.band.get_window_extent(r).expanded(1.01, 1.06)
        self._boxes = boxes

    def _on_motion(self, ev):
        """Buttons change colour on hover; repaint just that widget axes."""
        ax = ev.inaxes if ev.inaxes in self.widget_axes else None
        if ax is not self._hover_ax:
            for a in (self._hover_ax, ax):
                if a is not None:
                    self._wdirty.add(a)
            self._hover_ax = ax

    def _on_press(self, ev):
        if ev.inaxes in self.widget_axes:
            self._wdirty.add(ev.inaxes)

    def _on_draw(self, _ev):
        # canvas.draw() skipped every animated artist, so what is in the buffer
        # right now is a clean background for all regions. Grab it without
        # forcing a second draw, and mark everything for repaint since none of
        # the animated content made it into that draw.
        self._compute_boxes()
        c = self.fig.canvas
        self._bg = {n: c.copy_from_bbox(b) for n, b in self._boxes.items()}
        self._dirty = set(self.REGIONS)

    def _capture(self):
        self.fig.canvas.draw()     # _on_draw stores every region background

    def _blit(self):
        # No flush_events(): on TkAgg it pumps the whole event queue
        # synchronously (~30 ms/frame) and the timer already drives the loop.
        c = self.fig.canvas
        dirty = [n for n in self._dirty if n in self._bg]
        for n in dirty:                       # restore all, THEN draw all, so
            c.restore_region(self._bg[n])     # overlapping regions are safe
        for n in dirty:
            for art in self._region_artists(n):
                self.fig.draw_artist(art)
        for wax in self._wdirty:
            self.fig.draw_artist(wax)
        for n in dirty:
            c.blit(self._boxes[n])
        for wax in self._wdirty:
            c.blit(wax.bbox)
        self._wdirty.clear()
        self._dirty = {"lad", "trace"}         # these change every frame

    # -- main loop ---------------------------------------------------------
    def _tick(self):
        dragging = False
        for s in self.sliders:
            if s.drag_active:
                dragging = True
                self._wdirty.add(s.ax)     # we own the handle's repaint now

        if not dragging:
            # the expensive work happens once, on release -- not per increment
            if self.need_rebuild:
                self.need_rebuild = False
                self.rebuild(reset=True)
            if self.pending:
                self.pending = False
                self.run_analysis()
                return True

        if self.running:
            ch, land = self.chain, self.land
            nsteps = int(self.s_spd.val)
            if len(self.scratch) < nsteps:
                self.scratch = np.zeros((nsteps, 2), dtype=np.int32)
            out = self.scratch[:nsteps]
            self.j, self.k = ch.run(self.j, self.k, nsteps, self.rng, out)
            self.t += nsteps

            idx = (self.bn + np.arange(nsteps)) % self.HB
            self.buf[idx] = out
            self.bn += nsteps

            modes = np.searchsorted(land.natural_cuts(), land.x[out[:, 0]])
            self.hops += int(np.count_nonzero(np.diff(
                np.concatenate(([self.prev_mode], modes)))))
            self.prev_mode = int(modes[-1])
            self.lvl_counts += np.bincount(out[:, 1], minlength=ch.K1)
            cold = modes[out[:, 1] == 0]
            if len(cold):
                self.cold_counts += np.bincount(cold, minlength=land.n_modes)
            self.update_dynamic()

        # a drag starting or ending moves the split artists between the
        # background and the animated set, so the background must be retaken
        if not self._bg:
            self._capture()
        self._blit()
        return True


# --------------------------------------------------------------------------
# the money shot
# --------------------------------------------------------------------------


def sweep(seps=None, levels=6, beta_min=0.25, radius=4, verbose=True):
    seps = np.linspace(1.4, 5.2, 12) if seps is None else np.asarray(seps)
    out = {k: [] for k in ("gamma", "new", "old", "gbar", "cheeger_gbar", "gloc", "loss")}
    for s in seps:
        land = Landscape(s)
        ch = TemperingChain(land, make_betas(levels, beta_min), radius)
        a = analyze(ch, land.natural_cuts())
        for k in out:
            out[k].append(a[k])
        if verbose:
            print(f"  sep={s:4.2f}  gamma={a['gamma']:.3e}  NEW={a['new']:.3e}  "
                  f"OLD={a['old']:.3e}  squaring costs {a['loss']:,.0f}x")
    return seps, {k: np.array(v) for k, v in out.items()}


def sweep_figure(plt, lab=None, save=None):
    apply_theme(plt)
    kw = dict(levels=6, beta_min=0.25, radius=4)
    if lab is not None:
        kw = dict(levels=int(lab.s_lev.val), beta_min=lab.s_bet.val,
                  radius=int(lab.s_rad.val))
    seps, r = sweep(verbose=save is not None, **kw)

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9.6, 8.0), sharex=True,
                                  height_ratios=[2.35, 1])
    ax.semilogy(seps, r["gamma"], "o-", color=C_TRUE, lw=2.3, ms=5.5,
                label="TRUE gap   $\\gamma$", zorder=5)
    ax.semilogy(seps, r["new"], "s-", color=C_NEW, lw=2.1, ms=5,
                label="NEW   splits, gap($\\bar P$) direct     $\\frac{1}{2}\\gamma_{loc}\\bar\\gamma$")
    ax.semilogy(seps, r["old"], "v-", color=C_OLD, lw=2.1, ms=5,
                label="OLD   splits + Cheeger                $\\frac{1}{2}\\gamma_{loc}\\Phi^2/2$")
    ax.fill_between(seps, r["old"], r["new"], color=C_OLD, alpha=0.09,
                    label="thrown away by the squaring step")

    slope = lambda y: np.polyfit(seps[y > 0], np.log(y[y > 0]), 1)[0]
    sg, sn, so = slope(r["gamma"]), slope(r["new"]), slope(r["old"])
    ax.set_ylabel("spectral gap   (log scale)")
    ax.set_title("Both routes split the space the same way.\n"
                 "Only one of them then squares a tiny number.", fontsize=12,
                 loc="left")
    ax.text(0.015, 0.035, f"decay rates      true {sg:.2f}      NEW {sn:.2f}  (parallel)"
            f"      OLD {so:.2f}  (≈2×)", transform=ax.transAxes, fontsize=9.5,
            color=MUTED)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(ls=":", alpha=0.6)

    ax2.semilogy(seps, r["loss"], "o-", color=C_OLD, lw=2.0, ms=5)
    ax2.set_xlabel("mode separation   $\\Delta$      (harder →)")
    ax2.set_ylabel("cost of squaring\n$\\bar\\gamma\\;/\\;(\\Phi^2/2)$", fontsize=9)
    ax2.set_title("the loss, isolated to that single step", fontsize=10, loc="left")
    ax2.grid(ls=":", alpha=0.6)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=140)
        print(f"\nwrote {save}")
        print(f"log-slopes: true={sg:.3f}  NEW={sn:.3f}  OLD={so:.3f}  "
              f"(OLD/true = {so/sg:.2f})")
        print(f"cost of squaring: {r['loss'][0]:,.0f}x  ->  {r['loss'][-1]:,.0f}x")
    else:
        fig.show()
    return fig


# --------------------------------------------------------------------------
# bench + selftest
# --------------------------------------------------------------------------


def bench():
    """
    Profile the hot paths on the REAL backend.

    Do not be tempted to benchmark the GUI under Agg: blit() there is a cheap
    memory copy and flush_events() is a no-op, so it reports frame times ~10x
    better than the interactive backend actually delivers. That mistake hid a
    30 ms/frame flush_events() call for an entire round of "optimisation".
    """
    import time

    import matplotlib
    import matplotlib.pyplot as plt

    def tm(f, n=15):
        b = 1e9
        for _ in range(n):
            t0 = time.perf_counter()
            f()
            b = min(b, time.perf_counter() - t0)
        return b * 1000

    print(f"scipy accelerated eigensolver: {HAVE_SCIPY}")
    land = Landscape(4.0)
    betas = make_betas(6, 0.25)
    ch = TemperingChain(land, betas, 4)
    ch.true_gap()
    print(f"  chain build          {tm(lambda: TemperingChain(land, betas, 4)):7.1f} ms")
    print(f"  true_gap (cold)      {tm(lambda: TemperingChain(land, betas, 4).true_gap()):7.1f} ms")
    print(f"  true_gap (cached)    {tm(ch.true_gap):7.1f} ms")
    print(f"  analyze (warm cache) {tm(lambda: analyze(ch, land.natural_cuts())):7.1f} ms")

    rng = np.random.default_rng(0)
    out = np.zeros((20000, 2), np.int32)
    t0 = time.perf_counter()
    ch.run(60, 0, 20000, rng, out)
    dt = time.perf_counter() - t0
    print(f"  simulation batched   {20000/dt/1e6:7.2f} M steps/s")
    j = k = 0
    t0 = time.perf_counter()
    for _ in range(20000):
        j, k = ch.step(j, k, rng)
    print(f"  simulation per-call  {20000/(time.perf_counter()-t0)/1e6:7.2f} M steps/s")

    t0 = time.perf_counter()
    optimise_splits(ch)
    print(f"  optimise_splits      {(time.perf_counter()-t0)*1000:7.0f} ms")

    lab = Lab()
    lab.running = True
    lab.fig.canvas.draw()
    plt.pause(0.4)
    w, h = lab.fig.canvas.get_width_height()
    for _ in range(10):
        lab._tick()

    ncap = [0]
    _cap = lab._capture
    lab._capture = lambda: (ncap.__setitem__(0, ncap[0] + 1), _cap())[1]

    N = 60
    t0 = time.perf_counter()
    for _ in range(N):
        lab._tick()
    per = (time.perf_counter() - t0) / N * 1000
    print(f"\n  backend {matplotlib.get_backend()}   canvas {w}x{h}")
    print(f"  full canvas draw     {tm(lab.fig.canvas.draw, 5):7.1f} ms   (avoided per frame)")
    print(f"  blitted frame        {per:7.1f} ms   <- every frame")
    print(f"  -> {1000/max(per, 0.01):.0f} fps   ({ncap[0]}/{N} frames needed a full redraw)")

    # The interaction a user actually feels, and the one this benchmark used to
    # miss entirely: turning a knob. Report the worst cycle, not the median --
    # a stall you hit one time in five is still a stall.
    drags, rels = [], []
    for lo, hi in ((2.0, 3.0), (3.0, 4.0), (4.0, 5.0), (5.0, 3.5)):
        vals = np.arange(lo, hi, 0.1 if hi > lo else -0.1)
        lab.s_sep.drag_active = True
        t0 = time.perf_counter()
        for v in vals:
            lab.s_sep.set_val(round(float(v), 1))
            lab._tick()
        drags.append((time.perf_counter() - t0) / len(vals) * 1000)
        lab.s_sep.drag_active = False
        t0 = time.perf_counter()
        for _ in range(3):
            lab._tick()
        rels.append((time.perf_counter() - t0) * 1000)
    print(f"  knob drag            {np.median(drags):7.1f} ms/increment "
          f"(worst {max(drags):.0f})")
    print(f"  knob release         {np.median(rels):7.1f} ms once        "
          f"(worst {max(rels):.0f})")
    return 0


def selftest():
    import time

    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    for sep, pseudo in ((2.0, "ideal"), (4.5, "ideal"), (4.5, "untuned")):
        print(f"\nsep={sep}  pseudo={pseudo}")
        land = Landscape(sep)
        ch = TemperingChain(land, make_betas(6, 0.25), 4, pseudo)
        chk("pibar normalised", abs(ch.pibar.sum() - 1) < 1e-12)
        chk("Q symmetric (detailed balance)", np.allclose(ch.Q, ch.Q.T, atol=1e-18))
        rows = (ch.Q / np.maximum(ch.pibar[:, None], 1e-300)).sum(1)
        chk("P rows stochastic", np.allclose(rows, 1.0, atol=1e-10))
        chk("lambda_max == 1", abs(np.linalg.eigvalsh(ch.S)[-1] - 1) < 1e-9)

        t0 = time.perf_counter()
        a = analyze(ch, land.natural_cuts())
        dt = (time.perf_counter() - t0) * 1000
        chk("projected chain stochastic", np.allclose(a["Pbar"].sum(1), 1.0, atol=1e-10))
        chk("projected weights sum to 1", abs(a["w"].sum() - 1) < 1e-12)
        chk("Cheeger on P_proj:  Phi^2/2 <= gap <= 2Phi",
            a["cheeger_gbar"] <= a["gbar"] * (1 + 1e-9) <= 2 * a["phibar"] * (1 + 1e-9),
            f"({a['cheeger_gbar']:.2e} <= {a['gbar']:.2e} <= {2*a['phibar']:.2e})")
        chk("OLD <= NEW (they differ only by the squaring)", a["old"] <= a["new"] * (1 + 1e-9))
        chk("NEW is a valid lower bound", a["new"] <= a["gamma"] * (1 + 1e-9),
            f"({a['new']:.3e} <= {a['gamma']:.3e})")
        print(f"         gamma={a['gamma']:.3e}  NEW off by {a['gamma']/a['new']:.1f}x  "
              f"OLD off by {a['gamma']/a['old']:,.0f}x  squaring costs "
              f"{a['loss']:,.0f}x   [{ch.N} states, {dt:.0f} ms]")

    print("\nthe banded fast path must equal the dense projection")
    for sep, cuts in ((4.5, (-2.25, 2.25)), (2.0, (-1.0, 1.0)), (5.0, (-4.5, 0.2)),
                      (3.0, (-0.3, 0.3))):
        land = Landscape(sep)
        ch = TemperingChain(land, make_betas(5, 0.2), 6)
        bounds = cut_indices(land, cuts)
        fastQ, fw, _ = ch.block_flows(bounds)
        m = len(bounds) - 1
        mem = np.zeros(ch.n, dtype=int)
        for i in range(m):
            mem[bounds[i]:bounds[i + 1]] = i
        G = np.zeros((ch.N, m))
        G[np.arange(ch.N), np.tile(mem, ch.K1)] = 1.0
        denseQ, dw = G.T @ ch.Q @ G, ch.pibar @ G          # the O(N^2) reference
        chk(f"blockQ matches dense  (sep={sep}, cuts={cuts})",
            np.allclose(fastQ, denseQ, rtol=1e-12, atol=1e-18)
            and np.allclose(fw, dw, rtol=1e-12),
            f"maxdiff {np.abs(fastQ-denseQ).max():.1e}")

    print("\ncaching must not change any answer")
    land = Landscape(3.6)
    c1 = TemperingChain(land, make_betas(6, 0.25), 4)
    c2 = TemperingChain(land, make_betas(6, 0.25), 4)
    a1 = analyze(c1, land.natural_cuts())
    for _ in range(3):
        analyze(c1, (-1.0, 2.0))           # pollute the memo with other splits
    a1b = analyze(c1, land.natural_cuts())
    a2 = analyze(c2, land.natural_cuts())
    chk("memoised local gaps are exact",
        all(abs(a1b[k] - a2[k]) < 1e-14 for k in ("gloc", "gbar", "new", "old")))
    chk("cached gamma is stable", abs(a1["gamma"] - a1b["gamma"]) < 1e-15)

    print("\nbatched simulation must match the per-step kernel exactly")
    ch = TemperingChain(Landscape(2.2), make_betas(4, 0.15), 4)
    out = np.zeros((60000, 2), np.int32)
    ch.run(ch.n // 2, 0, 60000, np.random.default_rng(7), out)
    emp = np.zeros((ch.K1, ch.n))
    np.add.at(emp, (out[:, 1], out[:, 0]), 1)
    tv = 0.5 * np.abs(emp / emp.sum() - np.exp(ch.lpibar)).sum()
    chk("batched run reproduces pibar (TV < 0.05)", tv < 0.05, f"TV={tv:.4f}")
    rng = np.random.default_rng(11)
    j = k = 0
    cnt = np.zeros((ch.K1, ch.n))
    for _ in range(60000):
        j, k = ch.step(j, k, rng)
        cnt[k, j] += 1
    tv2 = 0.5 * np.abs(cnt / cnt.sum() - np.exp(ch.lpibar)).sum()
    chk("per-step run reproduces pibar (TV < 0.05)", tv2 < 0.05, f"TV={tv2:.4f}")

    print("\nbad splits should hurt (the partitioning nightmare)")
    land = Landscape(4.5)
    ch = TemperingChain(land, make_betas(6, 0.25), 4)
    good = analyze(ch, land.natural_cuts())
    bad = analyze(ch, (-6.8, -2.25))
    print(f"  good splits {np.round(land.natural_cuts(),2)}: min local gap "
          f"{good['gloc']:.4f}, NEW {good['new']:.2e}")
    print(f"  bad  splits (-6.8, -2.25):  min local gap {bad['gloc']:.4f}, "
          f"NEW {bad['new']:.2e}")
    chk("a split holding two peaks collapses the local gap",
        bad["gloc"] < good["gloc"] / 5, f"({bad['gloc']:.4f} vs {good['gloc']:.4f})")

    print("\noptimised splits")
    t0 = time.perf_counter()
    cuts, best = optimise_splits(ch)
    print(f"  best cuts {np.round(cuts,2)} -> NEW {best:.3e} "
          f"(natural {good['new']:.3e})  [{(time.perf_counter()-t0):.2f} s]")
    chk("optimum is at least as good as the natural splits", best >= good["new"] * 0.999)
    a_opt = analyze(ch, cuts)
    chk("even optimal splits cannot rescue OLD", a_opt["old"] < a_opt["gamma"] / 100,
        f"(still {a_opt['gamma']/a_opt['old']:,.0f}x off)")

    print("\nscaling")
    seps, r = sweep(np.linspace(2.0, 5.0, 7), verbose=False)
    sl = lambda y: np.polyfit(seps, np.log(y), 1)[0]
    sg, sn, so = sl(r["gamma"]), sl(r["new"]), sl(r["old"])
    print(f"  log-slopes: true={sg:.3f}  NEW={sn:.3f}  OLD={so:.3f}")
    print(f"  cost of squaring: {r['loss'][0]:,.0f}x -> {r['loss'][-1]:,.0f}x")
    chk("NEW runs parallel to the truth", abs(sn / sg - 1) < 0.25, f"(ratio {sn/sg:.2f})")
    chk("OLD decays at ~2x the rate", 1.6 < so / sg < 2.4, f"(ratio {so/sg:.2f})")
    chk("the squaring cost grows with difficulty", r["loss"][-1] > 5 * r["loss"][0])

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="Simulated tempering: two proofs, one algorithm.")
    ap.add_argument("--sweep", action="store_true", help="headless: write sweep.png")
    ap.add_argument("--selftest", action="store_true", help="verify the math")
    ap.add_argument("--bench", action="store_true", help="profile the hot paths")
    ap.add_argument("--out", default="sweep.png")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.bench:
        return bench()
    if args.sweep:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sweep_figure(plt, save=args.out)
        return 0

    import matplotlib.pyplot as plt
    print(__doc__.split("Run:")[0].strip())
    print("\n[space] run/pause  [r] reset  [a] analyze  [s] sweep  [o] optimise splits\n")
    lab = Lab()
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
