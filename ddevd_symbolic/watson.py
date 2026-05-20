"""Watson's lemma machinery used in the appendix.

Watson:
    int_0^T t^k g(t) exp(-c n t) dt
      ~ sum_{j>=0} g^{(j)}(0) Gamma(k+j+1) / (j! (c n)^{k+j+1}).

Modified Watson (Gaussian exponent):
    int_0^T t^k g(t) exp(-c n t^2) dt
      ~ sum_{j>=0} g^{(j)}(0) Gamma((k+j+1)/2) / (2 j! (c n)^{(k+j+1)/2}).
"""

import time

import sympy as sp
from tqdm import tqdm


def _derivatives_at_zero(expr, var, order):
    derivs = [expr]
    for _ in range(order):
        derivs.append(sp.diff(derivs[-1], var))
    return [d.subs(var, 0).simplify() for d in derivs]


def apply_watson(g, t_power, t, n, factor=1, order=3):
    """Watson's lemma for integrals against exp(-factor * n * t)."""
    result = sp.S.Zero
    for k, d0 in enumerate(_derivatives_at_zero(g, t, order)):
        result += d0 * sp.gamma(k + t_power + 1) / (
            sp.factorial(k) * (factor * n) ** (k + t_power + 1)
        )
    return result


def apply_modified_watson(g, t_power, t, n, factor=1, order=3):
    """Modified Watson's lemma for integrals against exp(-factor * n * t^2)."""
    result = sp.S.Zero
    for k, d0 in enumerate(_derivatives_at_zero(g, t, order)):
        result += d0 * sp.gamma((k + t_power + 1) / 2) / (
            2 * sp.factorial(k) * (factor * n) ** ((k + t_power + 1) / 2)
        )
    return result


def highest_n_power(expr, n, gamma=None, verbose=False, label=None):
    """Return (leading_term, exponent) of expr as a series in n -> infinity.

    Robust to gamma-dependent exponents like n^(-gamma/2) by treating the
    common gamma-dependent part of all exponents as a fixed offset.

    Set ``verbose=True`` for per-stage timing and a tqdm bar over terms.
    """
    if expr == 0:
        return 0, 0

    tag = f"[{label}] " if label else ""

    def _stage(name, fn):
        t0 = time.perf_counter()
        out = fn()
        if verbose:
            tqdm.write(f"{tag}{name}: {time.perf_counter() - t0:.2f}s")
        return out

    expr = _stage("expand_power_base",
                  lambda: sp.expand_power_base(expr, force=True))
    expr = _stage("powsimp",
                  lambda: sp.powsimp(expr, combine="exp", force=True))
    expanded = _stage("expand", lambda: expr.expand())

    terms = expanded.args if expanded.is_Add else [expanded]
    if verbose:
        tqdm.write(f"{tag}terms after expand: {len(terms)}")
    x = sp.Symbol("x_dummy", real=True, positive=True)

    data = []
    t0 = time.perf_counter()
    it = tqdm(terms, desc=f"{label or 'collect'} exponents",
              unit="term", leave=False) if verbose else terms
    for term in it:
        e = sp.S.Zero
        try:
            _, ex = term.as_coeff_exponent(n)
            if ex != 0:
                e = ex
            elif term.has(n):
                tx = term.subs(n, 1 / x)
                lead = tx.as_leading_term(x)
                _, ex_x = lead.as_coeff_exponent(x)
                e = -ex_x
        except Exception:
            pass
        data.append((term, e))
    if verbose:
        tqdm.write(f"{tag}exponent extraction: {time.perf_counter() - t0:.2f}s")

    common_g = sp.S.Zero
    if gamma is not None:
        for _, e in data:
            if e != 0 and hasattr(e, "has") and e.has(gamma):
                try:
                    common_g = e.coeff(gamma)
                    break
                except Exception:
                    pass

    def _norm(e):
        # Exponents are rationals in `gamma`; together+expand is much
        # cheaper than full simplify and sufficient for ordering.
        return sp.expand(sp.together(e))

    offset = common_g * gamma if gamma is not None else sp.S.Zero
    best, max_rel, real_max = [], None, -sp.oo
    t0 = time.perf_counter()
    n_norm = 0
    it = tqdm(data, desc=f"{label or 'collect'} compare",
              unit="term", leave=False) if verbose else data
    for term, e in it:
        rel = _norm(e - offset)
        n_norm += 1
        if max_rel is None:
            best, max_rel, real_max = [term], rel, e
            continue
        diff = _norm(rel - max_rel)
        n_norm += 1
        try:
            if diff.is_zero:
                best.append(term)
            elif diff.is_positive or (diff.is_number and diff > 0):
                best, max_rel, real_max = [term], rel, e
            elif diff.is_negative or (diff.is_number and diff < 0):
                pass
            else:
                val = diff.subs(gamma, 1).evalf() if gamma is not None else diff.evalf()
                if abs(val) < 1e-10:
                    best.append(term)
                elif val > 0:
                    best, max_rel, real_max = [term], rel, e
        except Exception:
            pass
    if verbose:
        tqdm.write(f"{tag}exponent compare: {time.perf_counter() - t0:.2f}s "
                   f"({n_norm} normalize calls, {len(best)} winners, "
                   f"max power={real_max})")

    total = sum(best)
    try:
        t0 = time.perf_counter()
        coeff = sp.limit(total / n ** real_max, n, sp.oo)
        if verbose:
            tqdm.write(f"{tag}limit: {time.perf_counter() - t0:.2f}s")
        if coeff not in (0, sp.oo, -sp.oo, sp.nan):
            return coeff * n ** real_max, real_max
    except Exception:
        pass
    return total, real_max
