"""Symbolic computations supporting the DDEVD stability proof (Appendix C of the paper).

Reproduces the leading-order asymptotic behaviour of

    int b_0(y) b_2(y) dy  ~  -C_b * n^(-gamma),
    int V_2(y)        dy  ~  +C_V * n^(1 - gamma/2),

so that the stability bound m < n^(1 + gamma/2) of Theorem (Stability) follows.

Public API:
    from ddevd_symbolic import primitives, coefficients, asymptotics
    from ddevd_symbolic.asymptotics import compute_b_leading, compute_V_leading
"""

from . import primitives, coefficients, watson, asymptotics  # noqa: F401
