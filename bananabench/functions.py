"""
Optimization Benchmark Functions

This module implements classical benchmark functions for testing optimization algorithms.
All implementations are original Python code based on mathematical formulations from
academic literature.

Mathematical formulations are based on:

References:
-----------
[1] Adorio, E. P. (2005). MVF - Multivariate Test Functions Library in C for
    Unconstrained Global Optimization. University of the Philippines Diliman.

[2] Surjanovic, S. & Bingham, D. (2013). Virtual Library of Simulation Experiments:
    Test Functions and Datasets. Simon Fraser University.
    Retrieved from: https://www.sfu.ca/~ssurjano/

[3] Jamil, M., & Yang, X. S. (2013). A literature survey of benchmark functions for
    global optimization problems. International Journal of Mathematical Modelling
    and Numerical Optimisation, 4(2), 150-194.

[4] Moré, J. J., Garbow, B. S., & Hillstrom, K. E. (1981). Testing Unconstrained
    Optimization Software. ACM Transactions on Mathematical Software, 7(1), 17-41.

Notes:
------
- Mathematical formulas are not subject to copyright as they represent established
  mathematical knowledge from academic literature.
- All Python implementations in this module are original code written for this package.
- Each function includes domain constraints and global minimum information in its docstring.

License: MIT
"""

import numpy as np


def _check_dim(x: "np.ndarray", expected: int, name: str) -> None:
    """Raise a clear ValueError if *x* does not have *expected* elements."""
    if x.size != expected:
        raise ValueError(f"{name} requires exactly {expected}-dimensional input, got {x.size}D.")


__all__ = [
    "ackley",
    "beale",
    "bohachevsky1",
    "bohachevsky2",
    "booth",
    "box_betts",
    "branin",
    "branin2",
    "camel3",
    "camel6",
    "chichinadze",
    "colville",
    "corana",
    "easom",
    "eggholder",
    "exp2",
    "fraudenstein_roth",
    "freudenstein_roth",
    "gear",
    "goldstein_price",
    "griewank",
    "hansen",
    "hartman3",
    "hartman6",
    "himmelblau",
    "holzman1",
    "holzman2",
    "hosaki",
    "hyperellipsoid",
    "katsuura",
    "kowalik",
    "langerman",
    "lennard_jones",
    "leon",
    "levy",
    "matyas",
    "maxmod",
    "mccormick",
    "michalewicz",
    "multimod",
    "neumaier_perm",
    "neumaier_perm0",
    "neumaier_powersum",
    "neumaier_trid",
    "paviani",
    "plateau",
    "powell",
    "rastrigin",
    "rastrigin2",
    "rosenbrock",
    "rosenbrock_ext1",
    "rosenbrock_ext2",
    "schaffer1",
    "schaffer2",
    "schwefel1_2",
    "schwefel2_21",
    "schwefel2_22",
    "schwefel2_26",
    "schwefel3_2",
    "shekel2",
    "shekel4_5",
    "shekel4_7",
    "shekel4_10",
    "shubert",
    "sphere",
    "sphere2",
    "step",
    "step2",
    "stretched_v",
    "sum_squares",
    "trecanni",
    "trefethen4",
    "watson",
    "xor",
    "zettl",
    "zimmerman",
]


def ackley(x: np.ndarray) -> float:
    """
    Ackley function.
    Domain: |x_i| ≤ 30.
    Dimension: n (arbitrary).
    Global minimum: f(0) = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    sum_sq = np.sum(x**2)
    sum_cos = np.sum(np.cos(2 * np.pi * x))
    return -20.0 * np.exp(-0.2 * np.sqrt(sum_sq / n)) - np.exp(sum_cos / n) + 20 + np.e


def beale(x: np.ndarray) -> float:
    """
    Beale function.
    Domain: -4.5 ≤ x_i ≤ 4.5.
    Dimension: 2.
    Global minimum: f(3,0.5) = 0 at x = (3, 0.5).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "beale")
    x0, x1 = x
    term1 = 1.5 - x0 + x0 * x1
    term2 = 2.25 - x0 + x0 * x1**2
    term3 = 2.625 - x0 + x0 * x1**3
    return term1**2 + term2**2 + term3**2


def bohachevsky1(x: np.ndarray) -> float:
    """
    Bohachevsky function #1.
    Domain: |x_i| ≤ 50.
    Dimension: 2.
    Global minimum: f(0,0) = 0 at x = (0, 0).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "bohachevsky1")
    x0, x1 = x
    return x0**2 + 2 * x1**2 - 0.3 * np.cos(3 * np.pi * x0) - 0.4 * np.cos(4 * np.pi * x1) + 0.7


def bohachevsky2(x: np.ndarray) -> float:
    """
    Bohachevsky function #2.
    Domain: |x_i| ≤ 50.
    Dimension: 2.
    Global minimum: f(0,0) = 0 at x = (0, 0).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "bohachevsky2")
    x0, x1 = x
    return x0**2 + 2 * x1**2 - 0.3 * np.cos(3 * np.pi * x0) * np.cos(4 * np.pi * x1) + 0.3


def booth(x: np.ndarray) -> float:
    """
    Booth function.
    Domain: -10 ≤ x_i ≤ 10.
    Dimension: 2.
    Global minimum: f(1,3) = 0 at x = (1, 3).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "booth")
    x0, x1 = x
    return (x0 + 2 * x1 - 7) ** 2 + (2 * x0 + x1 - 5) ** 2


def box_betts(x: np.ndarray) -> float:
    """
    Box-Betts exponential quadratic sum function.
    Domain: x0 ∈ [0.9,1.2], x1 ∈ [9,11.2], x2 ∈ [0.9,1.2].
    Dimension: 3.
    Global minimum: f(1,10,1) = 0 at x = (1, 10, 1).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 3, "box_betts")
    x0, x1, x2 = x
    total = 0.0
    for i in range(1, 11):
        g = (
            np.exp(-0.1 * i * x0)
            - np.exp(-0.1 * i * x1)
            - ((np.exp(-0.1 * i) - np.exp(-1.0 * i)) * x2)
        )
        total += g**2
    return total


def branin(x: np.ndarray) -> float:
    """
    Branin function.
    Domain: x0 ∈ [-5, 10], x1 ∈ [0, 15].
    Dimension: 2.
    Global minima: f = 5/(4π) ≈ 0.3978873577 at x = (-π, 12.275), (π, 2.275), (3π, 2.475).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "branin")
    x0, x1 = x
    a = 1.0
    b = 5.1 / (4 * np.pi**2)
    c = 5 / np.pi
    return (a * x1 - b * x0**2 + c * x0 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x0) + 10


def branin2(x: np.ndarray) -> float:
    """
    Modified Branin (Test function 2).
    Domain: |x_i| ≤ 10.
    Dimension: 2.
    Global minimum: f = 0 at x ≈ (0.40253696, 0.28740762).
    """
    x = np.asarray(x, dtype=float)
    return (1.0 - 2.0 * x[1] + np.sin(4.0 * np.pi * x[1]) / 20.0 - x[0]) ** 2 + (
        x[1] - np.sin(2.0 * np.pi * x[0]) / 2.0
    ) ** 2


def camel3(x: np.ndarray) -> float:
    """
    Three-hump camel function.
    Domain: |x_i| ≤ 5.
    Dimension: 2.
    Global minimum: f(0,0) = 0 at x = (0, 0).
    """
    x = np.asarray(x, dtype=float)
    x0 = x[0]
    _check_dim(x, 2, "camel3")
    term = 2 * x0**2 - 1.05 * x0**4 + x0**6 / 6.0 + x0 * x[1] + x[1] ** 2
    return term


def camel6(x: np.ndarray) -> float:
    """
    Six-hump camel function.
    Domain: |x_i| < 5.
    Dimension: 2.
    Global minimum: f ≈ -1.0316284535 at x ≈ (0.08984201, -0.71265640) and
    (-0.08984201, 0.71265640).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "camel6")
    x0, x1 = x
    return (4 - 2.1 * x0**2 + (x0**4) / 3) * x0**2 + x0 * x1 + (-4 + 4 * x1**2) * x1**2


def chichinadze(x: np.ndarray) -> float:
    """
    Chichinadze function.
    Domain: x0 ∈ [-30, 30], x1 ∈ [-10, 10].
    Dimension: 2.
    Global minimum: f ≈ -43.8686484766 at x ≈ (5.90132853, 0.5) for the formula above. Some
    sources quote -43.3159 for the same point, which this formula doesn't give.
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "chichinadze")
    x0, x1 = x
    return (
        x0**2
        - 12 * x0
        + 11
        + 10 * np.cos((np.pi / 2) * x0)
        + 8 * np.sin(5 * np.pi * x0)
        - np.exp(-((x1 - 0.5) ** 2) / 5.0)
    )


def colville(x: np.ndarray) -> float:
    """
    Colville function.
    Domain: -10 ≤ x_i ≤ 10.
    Dimension: 4.
    Global minimum: f(1,1,1,1) = 0 at x = (1, 1, 1, 1).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 4, "colville")
    x0, x1, x2, x3 = x
    return (
        100 * (x0 - x2**2) ** 2
        + (1 - x0) ** 2
        + 90 * (x3 - x2**2) ** 2
        + (1 - x2) ** 2
        + 10.1 * ((x1 - 1) ** 2 + (x3 - 1) ** 2)
        + 19.8 * (x1 - 1) * (x3 - 1)
    )


def corana(x: np.ndarray) -> float:
    """
    Corana function.
    Domain: |x_i| ≤ 100.
    Dimension: 4.
    Global minimum: f = 0 at x = (0,0,0,0).
    """
    x = np.asarray(x, dtype=float)
    d = np.array([1.0, 1000.0, 10.0, 100.0])
    total = 0.0
    for i in range(4):
        zi = np.floor(abs(x[i] / 0.2) + 0.49999) * np.sign(x[i]) * 0.2
        if abs(x[i] - zi) < 0.05:
            term = 0.15 * (zi - 0.05 * np.sign(zi)) ** 2 * d[i]
        else:
            term = (x[i] - zi) ** 2 * d[i]
        total += term
    return total


def easom(x: np.ndarray) -> float:
    """
    Easom function.
    Domain: |x_i| ≤ 100.
    Dimension: 2.
    Global minimum: f(π,π) = -1 at x = (π, π).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "easom")
    return -np.cos(x[0]) * np.cos(x[1]) * np.exp(-((x[0] - np.pi) ** 2 + (x[1] - np.pi) ** 2))


def eggholder(x: np.ndarray) -> float:
    """
    Egg holder function (chained n-dimensional form).
    Domain: |x_i| ≤ 512 (the 2-D minimum lies on the bound x_1 = 512).
    Dimension: n (usually 2).
    Global minimum (certified to 1e-6): -959.6406627 at x ≈ (512, 404.231805) for n = 2;
    -3719.7248363 for n = 5 and -8291.2400675 for n = 10.

    Reference: Vanaret, Gotteland, Durand & Alliot, "Certified Global Minima for a Benchmark of
    Difficult Optimization Problems", arXiv:2003.09867, Table 6.
    """
    x = np.asarray(x, dtype=float)
    total = 0.0
    for i in range(x.size - 1):
        total += -(x[i + 1] + 47) * np.sin(np.sqrt(abs(x[i + 1] + x[i] / 2 + 47))) - x[i] * np.sin(
            np.sqrt(abs(x[i] - (x[i + 1] + 47)))
        )
    return total


def exp2(x: np.ndarray) -> float:
    """
    Exp2 function.
    Domain: 0 ≤ x_i ≤ 20.
    Dimension: 2.
    Global minimum: f(1,10) = 0 at x = (1, 10).
    """
    x = np.asarray(x, dtype=float)
    x0, x1 = x
    total = 0.0
    for i in range(10):
        total += (
            np.exp(-i * x0 / 10) - 5 * np.exp(-i * x1 / 10) - np.exp(-i / 10) + 5 * np.exp(-i)
        ) ** 2
    return total


def fraudenstein_roth(x: np.ndarray) -> float:
    """
    Freudenstein-Roth function.
    Domain: (typically -10 ≤ x_i ≤ 10).
    Dimension: 2.
    """
    x = np.asarray(x, dtype=float)
    x0, x1 = x
    f1 = -13 + x0 + ((5 - x1) * x1 - 2) * x1
    f2 = -29 + x0 + ((x1 + 1) * x1 - 14) * x1
    return f1**2 + f2**2


def gear(x: np.ndarray) -> float:
    """
    Gear train function.
    Domain: 12 ≤ x0,x1,x2,x3 ≤ 60.
    Dimension: 4.
    Global minimum: ≈2.7e-12 at permutations of (16, 19, 43, 49).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 4, "gear")
    t = 1.0 / 6.931 - np.floor(x[0]) * np.floor(x[1]) / (np.floor(x[2]) * np.floor(x[3]))
    return t**2


def goldstein_price(x: np.ndarray) -> float:
    """
    Goldstein-Price function.
    Domain: |x_i| ≤ 2.
    Dimension: 2.
    Global minimum: f(0,-1) = 3 at x = (0, -1).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "goldstein_price")
    x0, x1 = x
    term1 = 1 + (x0 + x1 + 1) ** 2 * (19 - 14 * x0 + 3 * x0**2 - 14 * x1 + 6 * x0 * x1 + 3 * x1**2)
    term2 = 30 + (2 * x0 - 3 * x1) ** 2 * (
        18 - 32 * x0 + 12 * x0**2 + 48 * x1 - 36 * x0 * x1 + 27 * x1**2
    )
    return term1 * term2


def griewank(x: np.ndarray) -> float:
    """
    Griewank function.
    Domain: |x_i| ≤ 600.
    Dimension: n.
    Global minimum: f(0) = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    sum_sq = np.sum(x**2) / 4000.0
    prod_cos = np.prod(np.cos(x / np.sqrt(np.arange(1, x.size + 1))))
    return float(sum_sq - prod_cos + 1)


def hansen(x: np.ndarray) -> float:
    """
    Hansen function.
    Domain: |x_i| ≤ 10.
    Dimension: 2.
    Global minimum: ≈-176.541793 (several equivalent global optima exist).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "hansen")
    i = np.arange(5)
    f1 = np.sum((i + 1) * np.cos(i * x[0] + i + 1))
    f2 = np.sum((i + 1) * np.cos((i + 2) * x[1] + i + 1))
    return float(f1 * f2)


def hartman3(x: np.ndarray) -> float:
    """
    Hartman function (3-dimensional).
    Domain: 0 ≤ x_i ≤ 1.
    Dimension: 3 (fixed by the coefficient tables below).
    Global minimum: ≈ -3.8627821478 at x ≈ (0.114614, 0.555649, 0.852547).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 3, "hartman3")
    a = np.array([[3, 10, 30], [0.1, 10, 35], [3, 10, 30], [0.1, 10, 35]])
    c = np.array([1.0, 1.2, 3.0, 3.2])
    p = np.array(
        [
            [0.3689, 0.1170, 0.2673],
            [0.4699, 0.4387, 0.7470],
            [0.1091, 0.8732, 0.5547],
            [0.03815, 0.5743, 0.8828],
        ]
    )
    total = 0.0
    for i in range(4):
        total += c[i] * np.exp(-np.sum(a[i] * (x - p[i]) ** 2))
    return float(-total)


def hartman6(x: np.ndarray) -> float:
    """
    Hartman function (6-dimensional).
    Domain: 0 ≤ x_i ≤ 1.
    Dimension: 6 (fixed by the coefficient tables below).
    Global minimum: ≈ -3.3223680114 at x ≈ (0.20169, 0.150011, 0.476874, 0.275332, 0.311652,
    0.6573).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 6, "hartman6")
    a = np.array(
        [
            [10, 3, 17, 3.5, 1.7, 8.0],
            [0.05, 10, 17, 0.1, 8, 14],
            [3, 3.5, 1.7, 10, 17, 8],
            [17, 8, 0.05, 10, 0.1, 14],
        ]
    )
    c = np.array([1.0, 1.2, 3.0, 3.2])
    # p[2][1] = 0.1451 (not the 0.1415 that circulates in some transcriptions of this
    # table): 0.1451 is what both Adorio (2005)'s own prose description of this function
    # and independent literature (e.g. the Hartmann-6 entry at sfu.ca/~ssurjano) agree on,
    # and it's the value that actually reaches the documented -3.322368 optimum.
    p = np.array(
        [
            [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
            [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
            [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650],
            [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381],
        ]
    )
    total = 0.0
    for i in range(4):
        total += c[i] * np.exp(-np.sum(a[i] * (x - p[i]) ** 2))
    return float(-total)


def himmelblau(x: np.ndarray) -> float:
    """
    Himmelblau function.
    Domain: -6 ≤ x_i ≤ 6.
    Dimension: 2.
    Global minimum: f(3,2) = 0 at x = (3, 2).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "himmelblau")
    x0, x1 = x
    return (x0**2 + x1 - 11) ** 2 + (x0 + x1**2 - 7) ** 2


def hyperellipsoid(x: np.ndarray) -> float:
    """
    Hyperellipsoid (Weighted sphere) function.
    Domain: |x_i| ≤ 10 (often).
    Dimension: n.
    Global minimum: f(0) = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    return np.sum((np.arange(1, n + 1) * x**2))


def kowalik(x: np.ndarray) -> float:
    """
    Kowalik function.
    Domain: |x_i| < 5.
    Dimension: 4.
    Global minimum: ≈0.000307 at x ≈ (0.1928,0.1908,0.1231,0.1358).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 4, "kowalik")
    a = np.array(
        [0.1957, 0.1947, 0.1735, 0.1600, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246]
    )
    b = np.array([4.0, 2.0, 1.0, 0.5, 0.25, 1 / 6, 1 / 8, 0.1, 1 / 12, 1 / 14, 1 / 16])
    sum_val = 0.0
    for i in range(11):
        numerator = x[0] * (b[i] ** 2 + b[i] * x[1])
        denominator = b[i] ** 2 + b[i] * x[2] + x[3]
        yi = numerator / denominator
        sum_val += (a[i] - yi) ** 2
    return sum_val


def holzman1(x: np.ndarray) -> float:
    """
    Holzman function #1 (the Gulf Research and Development function).
    f(x) = sum_{i=1}^{m} [exp(-|y_i - x1|^x2 / x0) - t_i]^2, with t_i = i/100,
    y_i = 25 + (-50 ln t_i)^(2/3), and m = 99 residuals (the source allows 3 <= m <= 100;
    99 matches SciPy's global-optimization benchmark ``Gulf`` and Burkardt's TEST_OPT).
    Domain: 0.1 ≤ x0 ≤ 100, 0 ≤ x1 ≤ 25.6, 0 ≤ x2 ≤ 5.
    Dimension: 3.
    Global minimum: f(50,25,1.5) = 0 at x = (50, 25, 1.5). It is exact: at that point
    |y_i - 25|^1.5 / 50 = -ln t_i, so every residual is exp(ln t_i) - t_i = 0.

    Source: Moré, Garbow & Hillstrom (1981), "Testing Unconstrained Optimization
    Software", ACM Trans. Math. Softw. 7(1):17-41, problem 11 (variables x1..x3 there
    are x0..x2 here). Versions before 0.4.0 transcribed this from the MVF report [1]
    with four errors: the residuals weren't squared, the exponent's minus sign and
    absolute value were missing (a negative base with a fractional power returned NaN
    inside the documented domain), and the target term was 0.1*i instead of i/100.
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 3, "holzman1")
    x0, x1, x2 = x
    t = np.arange(1, 100, dtype=float) / 100.0
    y = 25.0 + (-50.0 * np.log(t)) ** (2.0 / 3.0)
    residuals = np.exp(-(np.abs(y - x1) ** x2) / x0) - t
    return float(np.sum(residuals**2))


def holzman2(x: np.ndarray) -> float:
    """
    Holzman function #2.
    Domain: |x_i| ≤ 10.
    Dimension: n.
    Global minimum: f(0) = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    return np.sum((np.arange(1, x.size + 1, dtype=float) * x**4))


def hosaki(x: np.ndarray) -> float:
    """
    Hosaki function.
    Domain: x0 ≥ 0, x1 ≥ 0 (often in [0,5]×[0,6]).
    Dimension: 2.
    Global minimum: f ≈ -2.3458115761 at x = (4, 2).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "hosaki")
    return (
        (1 - 8 * x[0] + 7 * x[0] ** 2 - (7 / 3) * x[0] ** 3 + 0.25 * x[0] ** 4)
        * x[1] ** 2
        * np.exp(-x[1])
    )


def katsuura(x: np.ndarray) -> float:
    """
    Katsuura function.
    Domain: |x_i| ≤ 1000.
    Dimension: n.
    Global minimum: f(0) = 1 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    prod = 1.0
    for i in range(n):
        sum_k = 0.0
        for k in range(1, 33):
            sum_k += abs(2**k * x[i] - np.round(2**k * x[i])) / (2**k)
        prod *= (1 + (i + 1) * sum_k) ** (10.0 / (n**1.2))
    return prod


def langerman(x: np.ndarray) -> float:
    """
    Langerman function.
    Domain: 0 ≤ x_i ≤ 10.
    Dimension: 10 (fixed by the coefficient table below).
    Global minimum: f ≈ -1.4.
    """
    x = np.asarray(x, dtype=float)
    # Coefficients c and points A defined for m=5 in MVF.
    afox = np.array(
        [
            [9.681, 0.667, 4.783, 9.095, 3.517, 9.325, 6.544, 0.211, 5.122, 2.020],
            [9.400, 2.041, 3.788, 7.931, 2.882, 2.672, 3.568, 1.284, 7.033, 7.374],
            [8.025, 9.152, 5.114, 7.621, 4.564, 4.711, 2.996, 6.126, 0.734, 4.982],
            [2.196, 0.415, 5.649, 6.979, 9.510, 9.166, 6.304, 6.054, 9.377, 1.426],
            [8.074, 8.777, 3.467, 1.863, 6.708, 6.349, 4.534, 0.276, 7.633, 1.567],
        ]
    )
    c = np.array([0.806, 0.517, 0.100, 0.908, 0.965])
    total = 0.0
    for i in range(5):
        dist = np.sum((x - afox[i]) ** 2)
        total -= c[i] * np.exp(-dist / np.pi) * np.cos(np.pi * dist)
    return total


def lennard_jones(x: np.ndarray) -> float:
    """
    Lennard-Jones potential function.
    Domain: (coordinates of n/3 atoms).
    Dimension: n = 3N.
    """
    x = np.asarray(x, dtype=float)
    N = x.size // 3
    energy = 0.0
    for i in range(N - 1):
        for j in range(i + 1, N):
            dist2 = np.sum((x[3 * i : 3 * i + 3] - x[3 * j : 3 * j + 3]) ** 2)
            inv6 = 1.0 / dist2**3
            energy += inv6 * (inv6 - 2.0)
    return energy


def leon(x: np.ndarray) -> float:
    """
    Leon function.
    Domain: |x_i| ≤ 10.
    Dimension: 2.
    Global minimum: f(1,1) = 0 at x = (1, 1).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "leon")
    return 100.0 * (x[1] - x[0] ** 3) ** 2 + (1.0 - x[0]) ** 2


def levy(x: np.ndarray) -> float:
    """
    Levy function (n-dimensional).
    Domain: |x_i| ≤ 10.
    Dimension: n.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    w = 1 + (x - 1) / 4.0
    term1 = np.sin(np.pi * w[0]) ** 2
    term3 = (w[-1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[-1]) ** 2)
    term2 = 0.0
    for i in range(n - 1):
        wi = w[i]
        term2 += (wi - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[i + 1]) ** 2)
    return term1 + term2 + term3


def matyas(x: np.ndarray) -> float:
    """
    Matyas function.
    Domain: |x_i| ≤ 10.
    Dimension: 2.
    Global minimum: f(0,0) = 0 at x = (0, 0).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "matyas")
    return 0.26 * (x[0] ** 2 + x[1] ** 2) - 0.48 * x[0] * x[1]


def maxmod(x: np.ndarray) -> float:
    """
    Maxmod function.
    Domain: |x_i| ≤ 10.
    Dimension: n.
    Global minimum: f = 0 at x = 0.
    """
    import warnings

    warnings.warn(
        "maxmod is deprecated and will be removed in a future version. "
        "Use schwefel2_21 instead (mathematically identical).",
        DeprecationWarning,
        stacklevel=2,
    )
    x = np.asarray(x, dtype=float)
    return np.max(np.abs(x))


def mccormick(x: np.ndarray) -> float:
    """
    McCormick function.
    Domain: -1.5 ≤ x0 ≤ 4, -3 ≤ x1 ≤ 4.
    Dimension: 2.
    Global minimum: f ≈ -1.9132229550 at x ≈ (-0.54719756, -1.54719756). (The often-quoted
    -1.9133 is a mis-rounding: the value rounds to -1.9132.)
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "mccormick")
    return np.sin(x[0] + x[1]) + (x[0] - x[1]) ** 2 - 1.5 * x[0] + 2.5 * x[1] + 1.0


def michalewicz(x: np.ndarray) -> float:
    """
    Michalewicz function (steepness m = 10).
    Domain: 0 ≤ x_i ≤ π.
    Dimension: n. Separable: a sum of one-variable terms.
    Global minimum (certified to 1e-6 by interval branch and bound): -1.8013034 for n = 2,
    -4.6876582 for n = 5, -9.6601517 for n = 10, at x ≈ (2.202906, 1.570796, 1.284992,
    1.923058, 1.720470, 1.570796, 1.454414, 1.756087, 1.655717, 1.570796) for n = 10.

    Reference: Vanaret, Gotteland, Durand & Alliot, "Certified Global Minima for a Benchmark of
    Difficult Optimization Problems", arXiv:2003.09867, Table 6.
    """
    x = np.asarray(x, dtype=float)
    i = np.arange(1, x.size + 1)
    return -np.sum(np.sin(x) * (np.sin(i * x**2 / np.pi)) ** 20)


def multimod(x: np.ndarray) -> float:
    """
    Multimodal function.
    Domain: |x_i| ≤ 10.
    Dimension: n.
    Global minimum: f = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    return float(np.sum(np.abs(x)) * np.prod(np.abs(x)))


def neumaier_perm(x: np.ndarray) -> float:
    """
    Neumaier's Perm function, PERM(n, beta) with beta=50.
    Domain: -n ≤ x_i ≤ n.
    Dimension: n.
    Global minimum: 0 at x_i = i+1 (1-indexed).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    beta = 50.0
    i = np.arange(1, n + 1, dtype=float)
    total = 0.0
    for k in range(1, n + 1):
        inner = np.sum((i**k + beta) * ((x / i) ** k - 1))
        total += inner**2
    return float(total)


def neumaier_perm0(x: np.ndarray) -> float:
    """
    Neumaier's Perm0 function, PERM0(n, beta) with beta=10.
    Domain: -1 ≤ x_i ≤ 1.
    Dimension: n.
    Global minimum: 0 at x_i = 1/(i+1) (1-indexed).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    beta = 10.0
    i = np.arange(1, n + 1, dtype=float)
    total = 0.0
    for k in range(1, n + 1):
        inner = np.sum((i + beta) * (x**k - (1.0 / i) ** k))
        total += inner**2
    return float(total)


def neumaier_powersum(x: np.ndarray) -> float:
    """
    Neumaier's Power sum function.
    Domain: 0 ≤ x_i ≤ 4.
    Dimension: 4 (fixed by the target power sums below).
    Global minimum: 0 at x = (1, 2, 2, 3).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 4, "neumaier_powersum")
    b = np.array([8.0, 18.0, 44.0, 114.0])
    total = 0.0
    for k in range(4):
        total += (np.sum(x ** (k + 1)) - b[k]) ** 2
    return float(total)


def neumaier_trid(x: np.ndarray) -> float:
    """
    Neumaier's Trid function.
    Domain: -n² ≤ x_i ≤ n².
    Dimension: n.
    Global minimum: -n(n+4)(n-1)/6 at x_i = i(n+1-i) (1-indexed).
    """
    x = np.asarray(x, dtype=float)
    return float(np.sum((x - 1) ** 2) - np.sum(x[1:] * x[:-1]))


def paviani(x: np.ndarray) -> float:
    """
    Paviani function.
    Domain: 2.0001 ≤ x_i ≤ 9.9999.
    Dimension: 10 (fixed).
    Global minimum: ≈ -45.7784697074 at x_i ≈ 9.35026583.
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 10, "paviani")
    a = np.log(x - 2.0)
    b = np.log(10.0 - x)
    return float(np.sum(a**2 + b**2) - np.prod(x) ** 0.2)


def plateau(x: np.ndarray) -> float:
    """
    Plateau function (De Jong's F3 step function).
    Domain: |x_i| ≤ 5.12.
    Dimension: 5 (fixed).
    Global minimum: 0, on the whole corner plateau x_i in [-5.12, -5), where every
    floor(x_i) = -6. (Not 30 at x = 0: floor goes negative across the domain.)

    References: De Jong (1975), function F3; Baeck's f_3.c reference implementation.
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 5, "plateau")
    return float(30.0 + np.sum(np.floor(x)))


def powell(x: np.ndarray) -> float:
    """
    Powell function.
    Domain: -4 ≤ x_i ≤ 5.
    Dimension: n, divisible by 4.
    Global minimum: 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    if x.size % 4 != 0:
        raise ValueError(f"powell requires a dimension divisible by 4, got {x.size}D.")
    total = 0.0
    for b in range(x.size // 4):
        y0, y1, y2, y3 = x[4 * b : 4 * b + 4]
        total += (y0 + 10 * y1) ** 2 + 5 * (y2 - y3) ** 2 + (y1 - 2 * y2) ** 4 + 10 * (y0 - y3) ** 4
    return float(total)


def rastrigin(x: np.ndarray) -> float:
    """
    Rastrigin function.
    Domain: |x_i| ≤ 5.12.
    Dimension: n.
    Global minimum: f = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10)


def rastrigin2(x: np.ndarray) -> float:
    """
    A variant of the Rastrigin function (2D).
    Domain: |x_i| ≤ 5.12.
    Dimension: 2.
    Global minimum: f = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "rastrigin2")
    return x[0] ** 2 + x[1] ** 2 - np.cos(12 * x[0]) - np.cos(18 * x[1])


def rosenbrock(x: np.ndarray) -> float:
    """
    Rosenbrock function (classic).
    Domain: |x_i| ≤ 10.
    Dimension: n.
    Global minimum: f = 0 at x = 1 (all xi = 1).
    """
    x = np.asarray(x, dtype=float)
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)


def rosenbrock_ext1(x: np.ndarray) -> float:
    """
    Extended Rosenbrock function #1.
    Domain: |x_i| ≤ 10.
    Dimension: n (n even).
    Global minimum: f = 0 at x = 1 (all xi = 1).
    """
    x = np.asarray(x, dtype=float)
    total = 0.0
    for i in range(0, x.size, 2):
        total += 100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
    return total


def rosenbrock_ext2(x: np.ndarray) -> float:
    """
    Extended Rosenbrock function #2 (circular / wrap-around variant).
    Domain: |x_i| ≤ 10.
    Dimension: n.
    Global minimum: f = 0 at x = 1 (all xi = 1).

    Differs from ``rosenbrock`` by adding a wrap-around term that connects
    the last variable back to the first, forming a cyclic chain.
    """
    x = np.asarray(x, dtype=float)
    chain = np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)
    wrap = 100.0 * (x[0] - x[-1] ** 2) ** 2 + (1 - x[-1]) ** 2
    return chain + wrap


def schaffer1(x: np.ndarray) -> float:
    """
    Schaffer function #1.
    Domain: |x_i| ≤ 100.
    Dimension: 2.
    Global minimum: f(0,0) = 0 at x = (0, 0).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "schaffer1")
    s = x[0] ** 2 + x[1] ** 2
    return 0.5 + (np.sin(np.sqrt(s)) ** 2 - 0.5) / (1 + 0.001 * s) ** 2


def schaffer2(x: np.ndarray) -> float:
    """
    Schaffer function #2.
    Domain: |x_i| ≤ 100.
    Dimension: 2.
    Global minimum: f(0,0) = 0 at x = (0, 0).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "schaffer2")
    s = x[0] ** 2 + x[1] ** 2
    return (s**0.25) * ((50 * s**0.1) + 1)


def schwefel1_2(x: np.ndarray) -> float:
    """
    Schwefel function 1.2.
    Domain: |x_i| < 10.
    Dimension: n.
    Global minimum: f = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    total = 0.0
    for i in range(x.size):
        total += np.sum(x[: i + 1]) ** 2
    return total


def schwefel2_21(x: np.ndarray) -> float:
    """
    Schwefel function 2.21.
    Domain: |x_i| < 10.
    Dimension: n.
    Global minimum: f = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    return np.max(np.abs(x))


def schwefel2_22(x: np.ndarray) -> float:
    """
    Schwefel function 2.22.
    Domain: |x_i| < 10.
    Dimension: n.
    Global minimum: f = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    return float(np.sum(np.abs(x)) + np.prod(np.abs(x)))


def schwefel2_26(x: np.ndarray) -> float:
    """
    Schwefel function 2.26.
    Domain: |x_i| < 500.
    Dimension: n.
    Global minimum: f = -418.9828872724·n at x_i = 420.968746 (-4189.8288727 for n = 10;
    the often-quoted -12569.5 is the n = 30 value).
    """
    x = np.asarray(x, dtype=float)
    return -np.sum(x * np.sin(np.sqrt(np.abs(x))))


def schwefel3_2(x: np.ndarray) -> float:
    """
    Schwefel (variant) function 3.2.
    Domain: |x_i| < 10.
    Dimension: n.
    Global minimum: f = 0 at x = (1,1,...,1).
    """
    x = np.asarray(x, dtype=float)
    return (x[0] - x[1]) ** 2 + (1 - x[1]) ** 2


def shekel2(x: np.ndarray) -> float:
    """
    Shekel's foxholes function (2-dimensional; also known as De Jong's function 5).
    Domain: |x_i| ≤ 65.536.
    Dimension: 2 (fixed).
    Global minimum: ≈ 0.9980038378 at x ≈ (-31.97833, -31.97833).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "shekel2")
    a0 = np.array([-32, -16, 0, 16, 32] * 5, dtype=float)
    a1 = np.repeat([-32.0, -16.0, 0.0, 16.0, 32.0], 5)
    j = np.arange(1, 26, dtype=float)
    s = np.sum(1.0 / (j + (x[0] - a0) ** 6 + (x[1] - a1) ** 6))
    return float(1.0 / (1.0 / 500.0 + s))


_SHEKEL4_A = np.array(
    [
        [4, 4, 4, 4],
        [1, 1, 1, 1],
        [8, 8, 8, 8],
        [6, 6, 6, 6],
        [3, 7, 3, 7],
        [2, 9, 2, 9],
        [5, 5, 3, 3],
        [8, 1, 8, 1],
        [6, 2, 6, 2],
        [7, 3.6, 7, 3.6],
    ]
)
_SHEKEL4_C = np.array([0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5])


def _shekel4(x: np.ndarray, m: int) -> float:
    total = 0.0
    for i in range(m):
        total -= 1.0 / (np.sum((x - _SHEKEL4_A[i]) ** 2) + _SHEKEL4_C[i])
    return float(total)


def shekel4_5(x: np.ndarray) -> float:
    """
    Shekel's 4-dimensional foxholes function (m=5 local optima).
    Domain: 0 ≤ x_i ≤ 10.
    Dimension: 4 (fixed).
    Global minimum: ≈ -10.1531996791 at x ≈ (4.00004, 4.00013, 4.00004, 4.00013).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 4, "shekel4_5")
    return _shekel4(x, 5)


def shekel4_7(x: np.ndarray) -> float:
    """
    Shekel's 4-dimensional foxholes function (m=7 local optima).
    Domain: 0 ≤ x_i ≤ 10.
    Dimension: 4 (fixed).
    Global minimum: ≈ -10.4029405668 at x ≈ (4.00057, 4.00069, 3.99949, 3.99961).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 4, "shekel4_7")
    return _shekel4(x, 7)


def shekel4_10(x: np.ndarray) -> float:
    """
    Shekel's 4-dimensional foxholes function (m=10 local optima).
    Domain: 0 ≤ x_i ≤ 10.
    Dimension: 4 (fixed).
    Global minimum: ≈ -10.5364098167 at x ≈ (4.00075, 4.00059, 3.99966, 3.99951).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 4, "shekel4_10")
    return _shekel4(x, 10)


def shubert(x: np.ndarray) -> float:
    """
    Shubert function.
    Domain: |x_i| ≤ 10.
    Dimension: n.
    Global minimum: ≈ -24.0624988843 at x ≈ (5.791794, 5.791794) for n=2 (many equivalent global
    optima exist -- 400 for n=2).
    """
    x = np.asarray(x, dtype=float)
    j = np.arange(5)
    total = 0.0
    for xi in x:
        total += np.sum((j + 1) * np.sin((j + 2) * xi + j + 1))
    return float(-total)


def sphere(x: np.ndarray) -> float:
    """
    Sphere (Harmonic) function.
    Domain: |x_i| ≤ 100.
    Dimension: n.
    Global minimum: f(0) = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    return np.sum(x**2)


def sphere2(x: np.ndarray) -> float:
    """
    Sphere function (cumulative sum variant).
    Domain: |x_i| ≤ 100.
    Dimension: n.
    Global minimum: f(0) = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    return np.sum(np.cumsum(x) ** 2)


def step(x: np.ndarray) -> float:
    """
    Step function.
    Domain: |x_i| ≤ 100.
    Dimension: n.
    Global minimum: f = 0.25*n at any x_i in [-1, 1) (e.g. x_i = 0), since
    (floor(x_i) + 0.5)**2 can never reach 0 for integer floor(x_i).
    """
    x = np.asarray(x, dtype=float)
    return np.sum((np.floor(x) + 0.5) ** 2)


def step2(x: np.ndarray) -> float:
    """
    Step function #2 (De Jong's F3 generalized to n dimensions).
    Domain: |x_i| ≤ 5.12.
    Dimension: n.
    Global minimum: f = 0 on the corner plateau x_i in [-5.12, -5), where every
    floor(x_i) = -6, for any n. (Not 6·n at x = 0: floor goes negative across the
    domain.)
    """
    x = np.asarray(x, dtype=float)
    return 6 * x.size + np.sum(np.floor(x))


def stretched_v(x: np.ndarray) -> float:
    """
    Stretched V function.
    Domain: |x_i| ≤ 10.
    Dimension: n.
    """
    x = np.asarray(x, dtype=float)
    total = 0.0
    for i in range(x.size - 1):
        t = x[i] ** 2 + x[i + 1] ** 2
        total += (t**0.25) * (np.sin(50 * t**0.1) ** 2 + 1)
    return total


def sum_squares(x: np.ndarray) -> float:
    """
    Sum of Squares function.
    Domain: -10 ≤ x_i ≤ 10.
    Dimension: n.
    Global minimum: f = 0 at x = 0.
    """
    x = np.asarray(x, dtype=float)
    return np.sum((np.arange(1, x.size + 1) * x**2))


def trecanni(x: np.ndarray) -> float:
    """
    Trecanni function.
    Domain: -5 ≤ x_i ≤ 5.
    Dimension: 2.
    Global minima: f(0,0) = 0 and f(-2,0) = 0.
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "trecanni")
    return x[0] ** 4 + 4 * x[0] ** 3 + 4 * x[0] ** 2 + x[1] ** 2


def trefethen4(x: np.ndarray) -> float:
    """
    Trefethen function #4.
    Domain: x0 ∈ (-6.5,6.5), x1 ∈ (-4.5,4.5).
    Dimension: 2.
    Global minimum: ≈ -3.30686865 at x ≈ (-0.0244031, 0.2106124).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "trefethen4")
    return (
        np.exp(np.sin(50.0 * x[0]))
        + np.sin(60.0 * np.exp(x[1]))
        + np.sin(70.0 * np.sin(x[0]))
        + np.sin(np.sin(80.0 * x[1]))
        - np.sin(10.0 * (x[0] + x[1]))
        + 0.25 * (x[0] ** 2 + x[1] ** 2)
    )


def watson(x: np.ndarray) -> float:
    """
    Watson function.
    Domain: |x_i| ≤ 10.
    Dimension: 6.
    Global minimum: ≈ 0.002288 at x ≈ (-0.0158, 1.012, -0.2329, 1.260, -1.514, 0.993).

    Reference: Moré, Garbow & Hillstrom (1981), ACM TOMS 7(1), function 20.
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 6, "watson")
    f = 0.0
    for i in range(29):
        a = i / 29.0
        sum1 = sum(j * (a ** (j - 1)) * x[j] for j in range(1, 6))
        sum2 = sum(a**j * x[j] for j in range(6))
        f += (sum1 - sum2**2 - 1.0) ** 2
    f += x[0] ** 2
    return f


def xor(x: np.ndarray) -> float:
    """
    XOR neural-network benchmark function.
    Domain: x_i ∈ [-1, 1] (weights and biases of a 2-2-1 MLP).
    Dimension: 9.
    Global minimum: f = 0 at weights that correctly solve XOR.

    Parameters encode a 2-input, 2-hidden-unit, 1-output network:
      x[0],x[1]: input→hidden1 weights; x[2],x[3]: input→hidden2 weights;
      x[4]: hidden1 bias; x[5]: hidden2 bias;
      x[6],x[7]: hidden→output weights; x[8]: output bias.

    Reference: Adorio, E. P. (2005). MVF, function XOR.
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 9, "xor")

    def sigma(z: float) -> float:
        return 1.0 / (1.0 + np.exp(-z))

    patterns = [(0.0, 0.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0)]
    total = 0.0
    for i1, i2, target in patterns:
        h1 = sigma(x[0] * i1 + x[1] * i2 + x[4])
        h2 = sigma(x[2] * i1 + x[3] * i2 + x[5])
        out = sigma(x[6] * h1 + x[7] * h2 + x[8])
        total += (out - target) ** 2
    return total


def zettl(x: np.ndarray) -> float:
    """
    Zettl function.
    Domain: |x_i| ≤ 10.
    Dimension: 2.
    Global minimum: f ≈ -0.0037912372 at x ≈ (-0.02989599, 0).
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "zettl")
    return (x[0] ** 2 + x[1] ** 2 - 2 * x[0]) ** 2 + 0.25 * x[0]


def zimmerman(x: np.ndarray) -> float:
    """
    Zimmerman function.
    Domain: 0 ≤ x_i ≤ 100.
    Dimension: 2.
    """
    x = np.asarray(x, dtype=float)
    _check_dim(x, 2, "zimmerman")
    zh1 = 9 - x[0] - x[1]
    zh2 = (x[0] - 3) ** 2 + (x[1] - 2) ** 2 - 16
    zh3 = x[0] * x[1] - 14
    zp = lambda t: 100 * (1 + t)
    f_vals = [
        zh1,
        zp(zh2) * np.sign(zh2),
        zp(zh3) * np.sign(zh3),
        zp(-x[0]) * np.sign(x[0]),
        zp(-x[1]) * np.sign(x[1]),
    ]
    return np.max(f_vals)


# ---------------------------------------------------------------------------
# Aliases — backward-compatible spelling corrections
# ---------------------------------------------------------------------------

#: Correct spelling of the historically mis-typed ``fraudenstein_roth``.
freudenstein_roth = fraudenstein_roth
