"""Bias and variance coefficient expressions in the variable t = 1 - F_X(y).

These mirror the appendix derivations (subsection "Final Bias and Variance Coefficients"
and "The b integral"/"The Variance Integral"). They are then divided by f_X(t) to
form the integrand in t after the change of variables dt = -dy/f_X.
"""

from sympy import exp, sqrt

from .primitives import (
    alpha_fun, beta_fun, c, f_X, f_prime, rho, z_1, z_2, Z_cal,
)


def b0_integrand(n, t):
    """b_0(t) = exp(-n t) (sqrt(1-t) exp(n t / 2) - 1)."""
    return exp(-n * t) * (sqrt(1 - t) * exp(n * t / 2) - 1)


def b2_integrand(n, t, D, gamma, kappa, mu_k, mu_ksq):
    """b_2(t) — three additive pieces from the appendix."""
    beta = beta_fun(D, mu_k, t, gamma, kappa)
    fp = f_prime(D, t, gamma)
    alpha = alpha_fun(D, mu_ksq, t, gamma)

    term_beta = (beta * sqrt(n) / 2 * exp(-n * t) / sqrt(t)
                 * (sqrt(n * t * (1 - t)) - 1) * exp(n * t / 2))
    term_fprime = (n / 2 * fp * mu_k * exp(-(n - 1) * t)
                   * sqrt(1 - t) * exp((n - 1) * t / 2))
    term_alpha = (alpha ** 2 / 8 * exp(-(n - 3) * t) / t
                  * ((n - 2) * z_2(n, n, t) * rho(n, n, t)
                     - z_1(n - 1, n, t) / c(n, t) * rho(n - 1, n, t)))
    return term_beta + term_fprime + term_alpha


def b0_b2_integrand(n, t, D, gamma, kappa, mu_k, mu_ksq):
    """Integrand of int b_0(y) b_2(y) dy after the substitution dt = -dy/f_X."""
    return (b0_integrand(n, t) * b2_integrand(n, t, D, gamma, kappa, mu_k, mu_ksq)
            / f_X(D, t, gamma))


def V2_integrand(n, t, D, gamma, kappa, mu_k, mu_ksq):
    """V_2(t) — four additive lines from the appendix."""
    beta = beta_fun(D, mu_k, t, gamma, kappa)
    fp = f_prime(D, t, gamma)
    alpha = alpha_fun(D, mu_ksq, t, gamma)

    V21 = (beta * sqrt(n) * exp(-(2 * n - 1) * t) / sqrt(t * (1 - t))
           * (z_1(2 * n, n, t) * rho(2 * n, n, t)
              - z_1(n, n, t) * rho(n, n, t) ** 2))
    V22 = (n * fp * mu_k * exp(-(2 * n - 1) * t)
           * (rho(2 * n - 1, n, t) - rho(n, n, t) * rho(n - 1, n, t)))
    V23 = (alpha ** 2 / 4 * exp(-(2 * n - 2) * t) / t / (1 - t)
           * (Z_cal(2 * n, n, t) - rho(n, n, t) * Z_cal(n, n, t)))
    V24 = (-alpha ** 2 * n * exp(-(2 * n - 2) * t) / t / (1 - t)
           * z_1(n, n, t) ** 2 * rho(n, n, t) ** 2)
    return (V21 + V22 + V23 + V24) / f_X(D, t, gamma)
