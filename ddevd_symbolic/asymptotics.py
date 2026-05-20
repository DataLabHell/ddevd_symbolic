"""Driver that turns a symbolic integrand into its n -> infinity leading order.

For each additive term we
  1. factor out the leading power t^k near 0,
  2. read off the dominant n-dependent exponent (-a n t or -a n t^2),
  3. apply Watson's lemma (or modified Watson if quadratic),
  4. collect the term with the largest power of n.
"""

import sympy as sp
from sympy import Wild, exp, sqrt, symbols
from tqdm import tqdm

from .coefficients import b0_b2_integrand, V2_integrand
from .primitives import default_symbols
from .watson import apply_modified_watson, apply_watson, highest_n_power


def _expand_terms(expr):
    return expr.expand().as_ordered_terms()


def compute_asymptotic_expansion(integrand, n, t, gamma, verbose=False, label=None):
    """Return (full_sum, leading_term, leading_power_in_n).

    Progress bar shown unconditionally; ``verbose`` adds per-term diagnostic
    prints. ``label`` becomes the tqdm description (e.g. "b_0 b_2", "V_2").
    """
    sqrtn = symbols("sqrt_n", real=True, positive=True)
    a, b = Wild("a"), Wild("b")

    if verbose:
        print(f"[{label or 'expansion'}] expanding integrand into additive terms...")
    terms = _expand_terms(integrand)
    if verbose:
        print(f"[{label or 'expansion'}] {len(terms)} terms to integrate via Watson.")

    final = sp.S.Zero
    bar = tqdm(terms, desc=label or "asymptotic", unit="term", leave=True)
    gauss_count = lin_count = 0
    for idx, term in enumerate(bar):
        bar.set_postfix_str("simplify", refresh=False)
        term = term.simplify()

        bar.set_postfix_str("leadterm", refresh=False)
        leading, power = term.leadterm(t)
        match = term.match(a * exp(b))
        if match:
            g_func = (match[a] / t ** power).simplify()
            exponent = match[b].simplify()
        else:
            g_func = (term / t ** power).simplify()
            exponent = sp.S.Zero

        bar.set_postfix_str("series", refresh=False)
        lead_exp, _ = highest_n_power(exponent, n)
        series_exp = lead_exp.series(n, sp.oo, 2).removeO()

        gauss = False
        if series_exp.coeff(n * t) != 0:
            factor = -series_exp.coeff(n * t)
        elif series_exp.coeff(n * t ** 2) != 0:
            factor = -series_exp.series(t, 0, 5).removeO().coeff(n * t ** 2)
            gauss = True
        else:
            bar.close()
            raise RuntimeError(
                f"No n*t or n*t^2 factor in exponent {exponent}; cannot apply Watson."
            )

        if gauss:
            bar.set_postfix_str("watson (gauss)", refresh=False)
            w = apply_modified_watson(g_func, power, t, n, factor).expand().powsimp()
            gauss_count += 1
        else:
            bar.set_postfix_str("watson (lin)", refresh=False)
            w = apply_watson(g_func, power, t, n, factor).simplify()
            lin_count += 1
        final += w
        bar.set_postfix({"lin": lin_count, "gauss": gauss_count}, refresh=False)

        if verbose:
            tqdm.write(f"  [{label or '·'}] term {idx + 1}/{len(terms)} "
                       f"power t^{power}  factor={factor}  "
                       f"{'gauss' if gauss else 'lin'}")
    bar.close()

    if verbose:
        print(f"[{label or 'expansion'}] collecting highest n-power...")
    import time as _time
    t0 = _time.perf_counter()
    final_norm = (final * n ** gamma).subs(n, sqrtn ** 2)
    if verbose:
        print(f"[{label or 'expansion'}] sqrt subst: {_time.perf_counter() - t0:.2f}s")
    t0 = _time.perf_counter()
    # `simplify` is overkill here — we only need exponents combined so
    # n**(gamma/2) becomes sqrtn**gamma. `powsimp` is orders of magnitude
    # cheaper on large rational sums than full simplify.
    final_norm = sp.powsimp(final_norm, combine="exp", force=True)
    if verbose:
        print(f"[{label or 'expansion'}] powsimp: {_time.perf_counter() - t0:.2f}s")
    t0 = _time.perf_counter()
    final_norm = final_norm.subs(sqrtn, sqrt(n))
    if verbose:
        print(f"[{label or 'expansion'}] sqrt back-subst: {_time.perf_counter() - t0:.2f}s")
    leading, power = highest_n_power(final_norm, n, gamma,
                                     verbose=verbose, label=label)
    leading /= n ** gamma
    power -= gamma
    return final, leading, power


def compute_b_leading(verbose=False):
    """Return (integrand, leading_term, exponent) for int b_0 b_2 dy."""
    s = default_symbols()
    integrand = b0_b2_integrand(s["n"], s["t"], s["D"], s["gamma"],
                                 s["kappa"], s["mu_k"], s["mu_ksq"])
    return compute_asymptotic_expansion(integrand, s["n"], s["t"], s["gamma"],
                                        verbose, label="b_0 b_2")


def compute_V_leading(verbose=False):
    """Return (integrand, leading_term, exponent) for int V_2 dy."""
    s = default_symbols()
    integrand = V2_integrand(s["n"], s["t"], s["D"], s["gamma"],
                              s["kappa"], s["mu_k"], s["mu_ksq"])
    return compute_asymptotic_expansion(integrand, s["n"], s["t"], s["gamma"],
                                        verbose, label="V_2")


def stability_bound(verbose=False):
    """Return the m-bound as -V_leading / (2 * b_leading) and its exponent in n."""
    s = default_symbols()
    _, b_lead, b_pow = compute_b_leading(verbose)
    _, V_lead, V_pow = compute_V_leading(verbose)
    bound = (V_lead / b_lead).simplify() / 2
    bound = -bound
    return bound, V_pow - b_pow, b_lead, V_lead
