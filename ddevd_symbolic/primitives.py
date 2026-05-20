"""Symbolic primitives appearing in the appendix.

All expressions are written in the variable t = 1 - F_X(y), the change of variables
used in the appendix proof of Theorem (Stability).
"""

from sympy import exp, sqrt, symbols


def f_X(D, t, gamma):
    """Heavy-tail density approximation: f_X(t) ~ D t^(gamma + 1)."""
    return D * t ** (gamma + 1)


def alpha_fun(D, mu_ksq, t, gamma):
    """alpha(t) = mu_{K^2,1} f_X(t)  (under mu_{K,1} = 0)."""
    return mu_ksq * f_X(D, t, gamma)


def beta_fun(D, mu_k, t, gamma, kappa):
    """beta(t) ~ -mu_{K,2} (gamma+1)/t f_X^2(t) (kappa - 1 + t)."""
    return -mu_k * f_X(D, t, gamma) ** 2 * (gamma + 1) / t * (kappa - 1 + t)


def f_prime(D, t, gamma):
    """f'_X(t) ~ -(gamma+1)/t f_X^2(t)  (appendix Eq. asymptotic_f_prime)."""
    return -(gamma + 1) * f_X(D, t, gamma) ** 2 / t


def c(n, t):
    """c = sqrt(t / (n (1 - t)))."""
    return sqrt(t / (1 - t)) / sqrt(n)


def rho(N, n, t):
    """rho(c, N) = exp(N^2 c^2 / (2 (N c^2 + 1))) / sqrt(N c^2 + 1)."""
    cv = c(n, t)
    return (exp(N ** 2 * cv ** 2 / (2 * (N * cv ** 2 + 1)))
            / sqrt(N * cv ** 2 + 1)).simplify()


def z_1(N, n, t):
    """z_1(N, c) = c (N - N c^2 - 1) / (N c^2 + 1)^2."""
    cv = c(n, t)
    return (cv * (N - N * cv ** 2 - 1) / (N * cv ** 2 + 1) ** 2).simplify()


def z_2(N, n, t):
    """z_2(N, c) from the appendix (second derivative of rho in c)."""
    cv = c(n, t)
    num = (2 * N ** 3 * cv ** 6
           + (3 * N ** 2 - 5 * N ** 3) * cv ** 4
           + (N ** 3 - 4 * N ** 2) * cv ** 2
           + N - 1)
    den = (N - 1) * (N * cv ** 2 + 1) ** 4
    return (num / den).simplify()


def Z_cal(N, n, t):
    """Z(N, c) = (N - 2) z_2 rho - (1/c) z_1(N-1) rho(N-1).

    Sign matches the appendix definition used in V_{2b}.
    """
    return ((N - 2) * z_2(N, n, t) * rho(N, n, t)
            - z_1(N - 1, n, t) / c(n, t) * rho(N - 1, n, t)).simplify()


def default_symbols():
    """Return the standard symbol bundle used by the proof."""
    n = symbols("n", integer=True, positive=True)
    t = symbols("t", real=True, positive=True)
    gamma = symbols("gamma", real=True, finite=True, positive=True)
    kappa = symbols("kappa", real=True)
    D = symbols("D", real=True, positive=True)
    mu_k = symbols("mu_k", real=True, finite=True)
    mu_ksq = symbols("mu_ksq", real=True)
    return dict(n=n, t=t, gamma=gamma, kappa=kappa, D=D, mu_k=mu_k, mu_ksq=mu_ksq)
