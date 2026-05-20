"""Entry point: reproduce every symbolic claim in appendix.tex.

Run from this directory:
    uv run python main.py
or:
    python -m ddevd_symbolic
"""

from __future__ import annotations

import argparse
import time
import sympy as sp

from ddevd_symbolic.asymptotics import (
    compute_asymptotic_expansion,
    compute_b_leading,
    compute_V_leading,
)
from ddevd_symbolic.coefficients import b0_b2_integrand, V2_integrand
from ddevd_symbolic.primitives import default_symbols


def _hr(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def _timed(label, fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    print(f"[{label}] done in {time.perf_counter() - t0:.2f}s")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true",
                        help="print per-term diagnostics during Watson application")
    args = parser.parse_args(argv)

    s = default_symbols()
    t_total = time.perf_counter()

    _hr("1) Leading order of int b_0 b_2 dy  (expected ~ -C_b n^{-gamma})")
    _, b_lead, b_pow = _timed("b_0 b_2", compute_b_leading, verbose=args.verbose)
    print(f"  leading term   : {sp.simplify(b_lead)}")
    print(f"  power of n     : {b_pow}")

    _hr("2) Leading order of int V_2 dy  (expected ~  C_V n^{1 - gamma/2})")
    _, V_lead, V_pow = _timed("V_2", compute_V_leading, verbose=args.verbose)
    print(f"  leading term   : {sp.simplify(V_lead)}")
    print(f"  power of n     : {V_pow}")

    _hr("3) Stability bound  m < -V/(2 b)  (expected ~ n^{1 + gamma/2})")
    print("[bound] simplifying -V/(2 b)...")
    t0 = time.perf_counter()
    bound = sp.simplify(-V_lead / (2 * b_lead))
    print(f"[bound] done in {time.perf_counter() - t0:.2f}s")
    print(f"  m-bound        : {bound}")
    print(f"  power of n     : {sp.simplify(V_pow - b_pow)}")

    _hr(f"Done.  total elapsed: {time.perf_counter() - t_total:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
