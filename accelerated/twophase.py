"""
The two-phase method of the paper, plus the proposed accelerations.

Everything is counted in ORACLE CALLS: solves of F(alpha), P(eps), Q(eps).
That is what the accelerations change, and it is independent of the solver.

Phase I variants
    'bisect'  bisection on alpha, stop at gamma = 4/(Pmax+Qmax)^2   [the paper]
    'secant'  alpha at which the two current endpoints tie          [Algorithm 1, odd steps]
    'hybrid'  alternate secant and bisection                        [Algorithm 1, Theorem 5]

Phase II variants
    'bisect'  midpoint on the integer eps interval                  [the paper]
    'falsi'   linear interpolation of the Utopia-Nadir crossing     [Prop. 6]
    'hybrid'  alternate falsi and bisection                        [Theorem 6]
"""

import math
import time
import os
from fractions import Fraction

# A cycling bracket is a bug, not a slow instance: fail loudly instead of
# hanging an unattended campaign.
MAX_STEPS = 500

# The paper writes F(alpha) and alpha_s in the raw shifted coordinates. That
# formulation is not scale-invariant: when Pmax and Qmax differ by orders of
# magnitude the smaller objective is lost inside the solver's tolerances.
# Setting KS_SCALE_INVARIANT=0 reproduces the published formulation.
SCALE_INVARIANT = os.environ.get("KS_SCALE_INVARIANT", "1") != "0"


def rho(ora, P, Q):
    return P / ora.Pmax - Q / ora.Qmax


# =====================================================================
# Phase I
# =====================================================================

def phase1(ora, mode='bisect'):
    """
    Returns (kind, payload, calls).
      kind 'ks'  -> payload is the KS point found on the Utopia-Nadir line
      kind 'csn' -> payload is ((Ps_minus, Qs_minus), (Ps_plus, Qs_plus))
    """
    c0 = ora.calls
    Pi, Qi = ora.ext_plus        # (Pmax, 0)  in S+
    Pj, Qj = ora.ext_minus       # (0, Qmax)  in S-

    # The paper assumes the parameter comparisons are exact. They have to be:
    # alpha_s is a ratio of integers that is often not a binary fraction (1/3
    # on the instance that first exposed this), and in floating point the
    # bracket can invert by one ulp and never close. Fraction costs nothing
    # here -- a few hundred rationals against one MILP solve per iteration.
    ai, aj = Fraction(0), Fraction(1)
    gamma = Fraction(4, int(ora.Pmax + ora.Qmax) ** 2)

    def tie_alpha(Pi, Qi, Pj, Qj):
        dP, dQ = int(Pi - Pj), int(Qj - Qi)
        if SCALE_INVARIANT:
            # The two endpoints tie under the normalized weighted sum
            #   (1-a) P/Pmax + a Q/Qmax
            # at  a = (dP/Pmax) / (dP/Pmax + dQ/Qmax).  Clearing denominators
            # keeps it a ratio of integers, hence exact.
            num = int(ora.Qmax) * dP
            den = num + int(ora.Pmax) * dQ
            return Fraction(num, den)
        return Fraction(dP, dP + dQ)

    step = 0
    while True:
        want_secant = (mode == 'secant') or (mode == 'hybrid' and step % 2 == 0)
        if mode == 'bisect':
            if aj - ai < gamma:
                break
            am = (ai + aj) / 2
        elif want_secant:
            am = tie_alpha(Pi, Qi, Pj, Qj)
        else:
            am = (ai + aj) / 2

        # Theorem 2 places alpha_s in [alpha_i, alpha_j]. At the ends of that
        # interval the two endpoints already tie, so C_SN is settled and no
        # further solve can refine it.
        if am <= ai or am >= aj:
            return 'csn', ((Pj, Qj), (Pi, Qi)), ora.calls - c0

        step += 1
        if step > MAX_STEPS:
            raise RuntimeError(
                f"phase1({mode}) did not terminate in {MAX_STEPS} steps: "
                f"alpha=[{ai!r},{aj!r}], (Pi,Qi)={(Pi, Qi)}, (Pj,Qj)={(Pj, Qj)}, "
                f"Pmax={ora.Pmax}, Qmax={ora.Qmax}. Check that F(alpha) uses "
                f"the same coordinates as tie_alpha.")

        Pm, Qm = ora.F(float(am))
        r = rho(ora, Pm, Qm)
        if r == 0:
            return 'ks', (Pm, Qm), ora.calls - c0
        secant_step = want_secant
        if secant_step and ((Pm, Qm) == (Pi, Qi) or (Pm, Qm) == (Pj, Qj)):
            # the probe was at the tie parameter, so BOTH endpoints are optimal
            # there: C_SN then satisfies the conclusion of Theorem 2. A midpoint
            # probe gives no such guarantee, hence the guard.
            return 'csn', ((Pj, Qj), (Pi, Qi)), ora.calls - c0
        if r > 0:
            ai, (Pi, Qi) = am, (Pm, Qm)
        else:
            aj, (Pj, Qj) = am, (Pm, Qm)

    # bisection mode: the paper's final solve at alpha_s
    als = tie_alpha(Pi, Qi, Pj, Qj)
    Ps, Qs = ora.F(float(als))
    rs = rho(ora, Ps, Qs)
    if rs == 0:
        return 'ks', (Ps, Qs), ora.calls - c0
    if rs > 0:
        return 'csn', ((Pj, Qj), (Ps, Qs)), ora.calls - c0
    return 'csn', ((Ps, Qs), (Pi, Qi)), ora.calls - c0


# =====================================================================
# Phase II
# =====================================================================

def phase2_plus(ora, csn, mode='bisect', upper=None):
    """
    Find (P+,Q+): the point of S+ minimising P. Returns (pt, calls, hit_line).
    `upper` is the Proposition 7 tightening: Q+ < Q-, so upper = Q- from a
    finished S- search replaces the Phase I bound Qs-.
    """
    c0 = ora.calls
    (Psm, Qsm), (Psp, Qsp) = csn
    cur = (Psp, Qsp)
    ei, ej = Qsp, Qsm if upper is None else min(Qsm, upper)
    ri, rj = rho(ora, Psp, Qsp), rho(ora, Psm, Qsm)
    Qi, Qj = Qsp, Qsm          # Q of the optimizer at each bound
    step = 0
    while ej - ei > 1:
        if mode == 'bisect':
            em = (ei + ej) // 2
        else:
            use_falsi = (mode == 'falsi') or (step % 2 == 0)
            if use_falsi and ri > 0 > rj:
                # eps where the segment joining the two bracketing
                # nondominated points crosses the Utopia-Nadir line
                t = ri / (ri - rj)
                em = int(round(Qi + t * (Qj - Qi)))
                em = max(ei + 1, min(ej - 1, em))
            else:
                em = (ei + ej) // 2
        step += 1

        Pm, Qm = ora.P_eps(em)
        r = rho(ora, Pm, Qm)
        if r == 0:
            return (Pm, Qm), ora.calls - c0, True
        if r > 0:
            cur, ei, ri, Qi = (Pm, Qm), Qm, r, Qm
        else:
            ej, rj, Qj = em, r, Qm
    return cur, ora.calls - c0, False


def phase2_minus(ora, csn, mode='bisect', upper=None):
    """
    Find (P-,Q-): the point of S- minimising Q. Returns (pt, calls, hit_line).

    `upper` tightens the search interval. By Lemma 3, if (P+,Q+) and (P-,Q-)
    are distinct they are CONSECUTIVE on the front, so P- < P+. Passing
    upper = P+ (available once the S+ search has finished) replaces the
    Phase I bound Ps+ by a strictly tighter one.
    """
    c0 = ora.calls
    (Psm, Qsm), (Psp, Qsp) = csn
    cur = (Psm, Qsm)
    ei, ej = Psm, Psp if upper is None else min(Psp, upper)
    ri, rj = rho(ora, Psm, Qsm), rho(ora, Psp, Qsp)   # ri < 0 < rj
    Pi, Pj = Psm, Psp
    step = 0
    while ej - ei > 1:
        if mode == 'bisect':
            em = (ei + ej) // 2
        else:
            use_falsi = (mode == 'falsi') or (step % 2 == 0)
            if use_falsi and ri < 0 < rj:
                t = (-ri) / (rj - ri)
                em = int(round(Pi + t * (Pj - Pi)))
                em = max(ei + 1, min(ej - 1, em))
            else:
                em = (ei + ej) // 2
        step += 1

        Pm, Qm = ora.Q_eps(em)
        r = rho(ora, Pm, Qm)
        if r == 0:
            return (Pm, Qm), ora.calls - c0, True
        if r < 0:
            cur, ei, ri, Pi = (Pm, Qm), Pm, r, Pm
        else:
            ej, rj, Pj = em, r, Pm
    return cur, ora.calls - c0, False


# =====================================================================
# Driver
# =====================================================================

def solve(ora, p1='bisect', p2='bisect', skip_test=False, tighten=False,
          timed=False):
    """
    Run the whole method. Returns a dict with the KS point set and call counts.

    skip_test applies Proposition 8: it may skip the second Phase II search,
    in which case only the KS point is returned, not both candidates.

    timed=True adds wall-clock timings 'time_p1' and 'time_p2'.

    Keys always present
        ks            list of KS points (one, or two when the measures tie)
        calls_p1, calls_p2p, calls_p2m, calls_total
        skipped       True when Proposition 8 spared the second search
        side          'S+', 'S-' or 'S0' (on the line, or two KS points)
    Keys present when the information exists
        csn_measures  [|rho| at (Ps-,Qs-), |rho| at (Ps+,Qs+)]  -- Phase I
        p2_measures   [|rho| at (P-,Q-),   |rho| at (P+,Q+)]    -- Phase II
        time_p1, time_p2
    """
    ora.calls = 0
    out = {'calls_p1': 0, 'calls_p2p': 0, 'calls_p2m': 0, 'skipped': False}
    if timed:
        out['time_p1'] = out['time_p2'] = 0.0

    def meas(pt):
        """Absolute KS measure |rho_P - rho_Q| of a point."""
        return abs(pt[0] / ora.Pmax - pt[1] / ora.Qmax)

    def finish(ks, pplus=None, pminus=None):
        out['ks'] = ks
        out['calls_total'] = ora.calls
        if pplus is not None and pminus is not None:
            out['p2_measures'] = [meas(pminus), meas(pplus)]
        if len(ks) == 1:
            d = ks[0][0] / ora.Pmax - ks[0][1] / ora.Qmax
            out['side'] = 'S+' if d > 0 else ('S-' if d < 0 else 'S0')
        else:
            out['side'] = 'S0'
        return out

    # ---------------------------------------------------------- Phase I
    t0 = time.perf_counter()
    kind, payload, c1 = phase1(ora, p1)
    if timed:
        out['time_p1'] = time.perf_counter() - t0
    out['calls_p1'] = c1

    if kind == 'ks':
        # Phase I landed on the Utopia-Nadir line: no candidate pair exists.
        return finish([payload])

    csn = payload
    (Psm, Qsm), (Psp, Qsp) = csn
    out['csn_measures'] = [meas((Psm, Qsm)), meas((Psp, Qsp))]

    # --------------------------------------------------------- Phase II
    t0 = time.perf_counter()

    # order the two searches: start with the side whose Phase I value is larger.
    # Only useful together with the skip test, so it rides on that flag.
    plus_first = (Qsp / ora.Qmax) >= (Psm / ora.Pmax) if skip_test else True

    state = {}

    def run_plus():
        pt, c, hit = phase2_plus(ora, csn, p2, upper=state.get('Qm') if tighten else None)
        out['calls_p2p'] = c
        state['Pp'] = pt[0]
        state['pplus'] = pt
        return pt, hit

    def run_minus():
        pt, c, hit = phase2_minus(ora, csn, p2, upper=state.get('Pp') if tighten else None)
        out['calls_p2m'] = c
        state['Qm'] = pt[1]
        state['pminus'] = pt
        return pt, hit

    def done(ks):
        if timed:
            out['time_p2'] = time.perf_counter() - t0
        return finish(ks, state.get('pplus'), state.get('pminus'))

    first, second = (run_plus, run_minus) if plus_first else (run_minus, run_plus)
    pt1, hit1 = first()
    if hit1:
        return done([pt1])

    # ---- Proposition 8: can the second search be skipped? ----
    if skip_test:
        if plus_first:
            # pt1 = (P+,Q+); Lemma 3 gives P- < P+, so rho_{P-} <= (P+ -1)/Pmax
            if pt1[1] / ora.Qmax > (pt1[0] - 1) / ora.Pmax:
                out['skipped'] = True
                return done([pt1])
        else:
            # pt1 = (P-,Q-); Lemma 3 gives Q+ < Q-, so rho_{Q+} <= (Q- -1)/Qmax
            if pt1[0] / ora.Pmax > (pt1[1] - 1) / ora.Qmax:
                out['skipped'] = True
                return done([pt1])

    pt2, hit2 = second()
    if hit2:
        return done([pt2])

    pplus, pminus = (pt1, pt2) if plus_first else (pt2, pt1)
    rQp, rPm = pplus[1] / ora.Qmax, pminus[0] / ora.Pmax
    if rQp > rPm:
        return done([pplus])
    if rQp < rPm:
        return done([pminus])
    return done(sorted([pplus, pminus]))
