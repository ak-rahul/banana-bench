"""
Benchmark Function Metadata

Complete metadata for all optimization benchmark functions including bounds,
dimensions, known minima, and optimal points based on MVF documentation.

References
----------
[1] Adorio, E. P. (2005). MVF - Multivariate Test Functions Library in C for
    Unconstrained Global Optimization. University of the Philippines Diliman.
"""

from typing import Any

import numpy as np

from . import functions as _f
from .provenance import Provenance
from .utils import _format_value

# Complete metadata for all benchmark functions
BENCHMARK_SUITE: dict[str, Any] = {
    # High-dimensional multimodal functions
    "ackley": {
        "function": _f.ackley,
        "properties": ["continuous", "differentiable", "non-separable", "scalable", "multimodal"],
        "bounds": [(-30, 30)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "rastrigin": {
        "function": _f.rastrigin,
        "properties": ["continuous", "differentiable", "separable", "scalable", "multimodal"],
        "bounds": [(-5.12, 5.12)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "rastrigin2": {
        "function": _f.rastrigin2,
        "properties": ["continuous", "differentiable", "separable", "multimodal"],
        "bounds": [(-5.12, 5.12)],
        "default_dim": 2,
        "known_minimum": -2.0,
        "optimal_point": [0.0, 0.0],
    },
    "griewank": {
        "function": _f.griewank,
        "properties": ["continuous", "differentiable", "non-separable", "scalable", "multimodal"],
        "bounds": [(-600, 600)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "levy": {
        "function": _f.levy,
        "properties": ["continuous", "differentiable", "non-separable", "scalable", "multimodal"],
        "bounds": [(-10, 10)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [1.0],
    },
    "michalewicz": {
        "function": _f.michalewicz,
        "properties": ["continuous", "differentiable", "separable", "scalable", "multimodal"],
        "bounds": [(0, np.pi)],
        "default_dim": 10,
        "known_minimum": -9.66015171564,
        "optimal_point": [
            2.20290552,
            1.57079632,
            1.28499157,
            1.92305847,
            1.72046977,
            1.57079633,
            1.45441397,
            1.75608652,
            1.65571742,
            1.57079633,
        ],  # Vanaret et al., certified
    },
    "schwefel2_26": {
        "function": _f.schwefel2_26,
        "properties": ["continuous", "differentiable", "separable", "scalable", "multimodal"],
        "bounds": [(-500, 500)],
        "default_dim": 10,
        "known_minimum": -4189.82887272,
        "optimal_point": [420.968746],  # x_i = 420.968746 in every coordinate
    },
    # High-dimensional unimodal functions
    "sphere": {
        "function": _f.sphere,
        "properties": [
            "continuous",
            "differentiable",
            "separable",
            "scalable",
            "unimodal",
            "convex",
        ],
        "bounds": [(-100, 100)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "sphere2": {
        "function": _f.sphere2,
        "properties": [
            "continuous",
            "differentiable",
            "non-separable",
            "scalable",
            "unimodal",
            "convex",
        ],
        "bounds": [(-100, 100)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "rosenbrock": {
        "function": _f.rosenbrock,
        "properties": [
            "continuous",
            "differentiable",
            "non-separable",
            "scalable",
            "unimodal",
            "non-convex",
        ],
        "bounds": [(-10, 10)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [1.0],
    },
    "rosenbrock_ext1": {
        "function": _f.rosenbrock_ext1,
        "properties": [
            "continuous",
            "differentiable",
            "non-separable",
            "scalable",
            "unimodal",
            "non-convex",
        ],
        "bounds": [(-10, 10)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [1.0],
    },
    "rosenbrock_ext2": {
        "function": _f.rosenbrock_ext2,
        "properties": [
            "continuous",
            "differentiable",
            "non-separable",
            "scalable",
            "unimodal",
            "non-convex",
        ],
        "bounds": [(-10, 10)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [1.0],
    },
    "sum_squares": {
        "function": _f.sum_squares,
        "properties": [
            "continuous",
            "differentiable",
            "separable",
            "scalable",
            "unimodal",
            "convex",
        ],
        "bounds": [(-10, 10)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "hyperellipsoid": {
        "function": _f.hyperellipsoid,
        "properties": [
            "continuous",
            "differentiable",
            "separable",
            "scalable",
            "unimodal",
            "convex",
        ],
        "bounds": [(-10, 10)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "schwefel1_2": {
        "function": _f.schwefel1_2,
        "properties": [
            "continuous",
            "differentiable",
            "non-separable",
            "scalable",
            "unimodal",
            "convex",
        ],
        "bounds": [(-100, 100)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "schwefel2_21": {
        "function": _f.schwefel2_21,
        "properties": [
            "continuous",
            "non-differentiable",
            "separable",
            "scalable",
            "unimodal",
            "convex",
        ],
        "bounds": [(-100, 100)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "schwefel2_22": {
        "function": _f.schwefel2_22,
        "properties": ["continuous", "non-differentiable", "non-separable", "scalable", "unimodal"],
        "bounds": [(-10, 10)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "schwefel3_2": {
        "function": _f.schwefel3_2,
        "properties": ["continuous", "differentiable", "non-separable", "unimodal", "convex"],
        "bounds": [(-10, 10)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [1.0],
    },
    "step": {
        "function": _f.step,
        "properties": ["discontinuous", "non-differentiable", "separable", "scalable", "unimodal"],
        "bounds": [(-100, 100)],
        "default_dim": 10,
        "known_minimum": 2.5,  # 0.25 * n for n=10; (floor(x)+0.5)**2 bottoms out at 0.25 per dim
        "optimal_point": [0.0],
    },
    "step2": {
        "function": _f.step2,
        "properties": ["discontinuous", "non-differentiable", "separable", "scalable", "unimodal"],
        "bounds": [(-5.12, 5.12)],
        "default_dim": 5,
        # 6n + sum(floor(x_i)) with floor(x_i) = -6 for x_i in [-5.12, -5): 0 for every n.
        "known_minimum": 0.0,
        "optimal_point": [-5.06],
    },
    "maxmod": {
        "function": _f.maxmod,
        "properties": [
            "continuous",
            "non-differentiable",
            "separable",
            "scalable",
            "unimodal",
            "convex",
        ],
        "bounds": [(-10, 10)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "multimod": {
        "function": _f.multimod,
        "properties": ["continuous", "non-differentiable", "non-separable", "scalable"],
        "bounds": [(-10, 10)],
        "default_dim": 10,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "katsuura": {
        "function": _f.katsuura,
        "properties": [
            "continuous",
            "non-differentiable",
            "non-separable",
            "scalable",
            "multimodal",
        ],
        "bounds": [(-1000, 1000)],
        "default_dim": 10,
        "known_minimum": 1.0,
        "optimal_point": [0.0],
    },
    # 2D functions
    "beale": {
        "function": _f.beale,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-4.5, 4.5), (-4.5, 4.5)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [3.0, 0.5],
    },
    "booth": {
        "function": _f.booth,
        "properties": ["continuous", "differentiable", "non-separable", "unimodal", "convex"],
        "bounds": [(-10, 10), (-10, 10)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [1.0, 3.0],
    },
    "matyas": {
        "function": _f.matyas,
        "properties": ["continuous", "differentiable", "non-separable", "unimodal", "convex"],
        "bounds": [(-10, 10), (-10, 10)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [0.0, 0.0],
    },
    "himmelblau": {
        "function": _f.himmelblau,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-6, 6), (-6, 6)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [3.0, 2.0],
    },
    "easom": {
        "function": _f.easom,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-100, 100), (-100, 100)],
        "default_dim": 2,
        "known_minimum": -1.0,
        "optimal_point": [np.pi, np.pi],
    },
    "goldstein_price": {
        "function": _f.goldstein_price,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-2, 2), (-2, 2)],
        "default_dim": 2,
        "known_minimum": 3.0,
        "optimal_point": [0.0, -1.0],
    },
    "branin": {
        "function": _f.branin,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-5, 10), (0, 15)],
        "default_dim": 2,
        "known_minimum": 0.39788735773,
        "optimal_point": [(-np.pi, 12.275), (np.pi, 2.275), (3 * np.pi, 2.475)],  # Three minima
    },
    "branin2": {
        "function": _f.branin2,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-10, 10), (-10, 10)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [0.40253696, 0.28740762],
    },
    "camel3": {
        "function": _f.camel3,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-5, 5), (-5, 5)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [0.0, 0.0],
    },
    "camel6": {
        "function": _f.camel6,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-5, 5), (-5, 5)],
        "default_dim": 2,
        "known_minimum": -1.03162845349,
        "optimal_point": [(0.08984201, -0.71265640), (-0.08984201, 0.71265640)],  # Two minima
    },
    "bohachevsky1": {
        "function": _f.bohachevsky1,
        "properties": ["continuous", "differentiable", "separable", "multimodal"],
        "bounds": [(-50, 50), (-50, 50)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [0.0, 0.0],
    },
    "bohachevsky2": {
        "function": _f.bohachevsky2,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-50, 50), (-50, 50)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [0.0, 0.0],
    },
    "schaffer1": {
        "function": _f.schaffer1,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-100, 100), (-100, 100)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [0.0, 0.0],
    },
    "schaffer2": {
        "function": _f.schaffer2,
        "properties": ["continuous", "differentiable", "non-separable", "unimodal"],
        "bounds": [(-100, 100), (-100, 100)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [0.0, 0.0],
    },
    "leon": {
        "function": _f.leon,
        "properties": ["continuous", "differentiable", "non-separable", "unimodal", "non-convex"],
        "bounds": [(-10, 10), (-10, 10)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [1.0, 1.0],
    },
    "trecanni": {
        "function": _f.trecanni,
        "properties": ["continuous", "differentiable", "separable", "multimodal", "non-convex"],
        "bounds": [(-5, 5), (-5, 5)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [(0.0, 0.0), (-2.0, 0.0)],  # Two minima
    },
    "mccormick": {
        "function": _f.mccormick,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-1.5, 4), (-3, 4)],
        "default_dim": 2,
        "known_minimum": -1.91322295498,
        "optimal_point": [-0.54719756, -1.54719756],
    },
    "eggholder": {
        "function": _f.eggholder,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-512, 512), (-512, 512)],
        "default_dim": 2,
        "known_minimum": -959.640662711,
        "optimal_point": [512.0, 404.2319],  # Vanaret et al., certified
    },
    "chichinadze": {
        "function": _f.chichinadze,
        "properties": ["continuous", "differentiable", "separable", "multimodal"],
        "bounds": [(-30, 30), (-10, 10)],
        "default_dim": 2,
        "known_minimum": -43.8686484766,
        "optimal_point": [5.90132853, 0.49999994],
    },
    "hosaki": {
        "function": _f.hosaki,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(0, 5), (0, 6)],
        "default_dim": 2,
        "known_minimum": -2.3458115761,
        "optimal_point": [4.0, 2.0],
    },
    "zettl": {
        "function": _f.zettl,
        "properties": ["continuous", "differentiable", "non-separable", "unimodal", "non-convex"],
        "bounds": [(-10, 10), (-10, 10)],
        "default_dim": 2,
        "known_minimum": -0.00379123722047,
        "optimal_point": [-0.02989599, 0.0],
    },
    # 3D functions
    "holzman1": {
        "function": _f.holzman1,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(0.1, 100), (0, 25.6), (0, 5)],
        "default_dim": 3,
        "known_minimum": 0.0,
        "optimal_point": [50, 25, 1.5],
    },
    "holzman2": {
        "function": _f.holzman2,
        "properties": [
            "continuous",
            "differentiable",
            "separable",
            "scalable",
            "unimodal",
            "convex",
        ],
        "bounds": [(-10, 10)],
        "default_dim": 3,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "langerman": {
        "function": _f.langerman,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(0, 10)],
        "default_dim": 10,
        "known_minimum": -1.4,
        "optimal_point": None,  # Complex
    },
    "stretched_v": {
        "function": _f.stretched_v,
        "properties": ["continuous", "differentiable", "non-separable", "scalable", "multimodal"],
        "bounds": [(-10, 10)],
        "default_dim": 3,
        "known_minimum": 0.0,
        "optimal_point": None,
    },
    "trefethen4": {
        "function": _f.trefethen4,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-6.5, 6.5), (-4.5, 4.5)],
        "default_dim": 2,
        "known_minimum": -3.30686865,
        "optimal_point": [-0.0244031, 0.2106124],
    },
    "box_betts": {
        "function": _f.box_betts,
        "properties": ["continuous", "differentiable", "non-separable", "unimodal"],
        "bounds": [(0.9, 1.2), (9, 11.2), (0.9, 1.2)],
        "default_dim": 3,
        "known_minimum": 0.0,
        "optimal_point": [1.0, 10.0, 1.0],
    },
    # 4D functions
    "colville": {
        "function": _f.colville,
        "properties": ["continuous", "differentiable", "non-separable", "unimodal", "non-convex"],
        "bounds": [(-10, 10)],
        "default_dim": 4,
        "known_minimum": 0.0,
        "optimal_point": [1.0],
    },
    "corana": {
        "function": _f.corana,
        "properties": ["discontinuous", "non-differentiable", "separable", "multimodal"],
        "bounds": [(-100, 100)],
        "default_dim": 4,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "kowalik": {
        "function": _f.kowalik,
        "properties": ["continuous", "differentiable", "non-separable", "unimodal"],
        "bounds": [(-5, 5)],
        "default_dim": 4,
        "known_minimum": 0.00030748610,
        "optimal_point": [0.192833, 0.190836, 0.123117, 0.135766],
    },
    "exp2": {
        "function": _f.exp2,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(0, 20)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [1.0, 10.0],
    },
    "gear": {
        "function": _f.gear,
        "properties": ["discontinuous", "non-differentiable", "non-separable", "multimodal"],
        "bounds": [(12, 60)],
        "default_dim": 4,
        "known_minimum": 2.7008571488865134e-12,
        "optimal_point": [16, 19, 43, 49],
    },
    # Functions previously missing from BENCHMARK_SUITE
    "watson": {
        "function": _f.watson,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-10, 10)],
        "default_dim": 6,
        "known_minimum": 0.002288,
        "optimal_point": None,
    },
    "xor": {
        "function": _f.xor,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal"],
        "bounds": [(-1, 1)],
        "default_dim": 9,
        "known_minimum": 0.0,
        "optimal_point": None,
    },
    "zimmerman": {
        "function": _f.zimmerman,
        "properties": ["discontinuous", "non-differentiable", "non-separable", "multimodal"],
        "bounds": [(0, 100), (0, 100)],
        "default_dim": 2,
        "known_minimum": 0.0,
        "optimal_point": [7.0, 2.0],
    },
    "lennard_jones": {
        "function": _f.lennard_jones,
        "properties": ["continuous", "differentiable", "non-separable", "scalable", "multimodal"],
        "bounds": [(-2, 2)],
        "default_dim": 6,
        "known_minimum": -1.0,
        "optimal_point": None,
    },
    "hansen": {
        "function": _f.hansen,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal", "non-convex"],
        "bounds": [(-10, 10)],
        "default_dim": 2,
        "known_minimum": -176.541793,
        "optimal_point": [-7.589893, -7.708314],
    },
    "hartman3": {
        "function": _f.hartman3,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal", "non-convex"],
        "bounds": [(0, 1)],
        "default_dim": 3,
        "known_minimum": -3.86278214782,
        "optimal_point": [0.11461434, 0.55564885, 0.85254695],
    },
    "hartman6": {
        "function": _f.hartman6,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal", "non-convex"],
        "bounds": [(0, 1)],
        "default_dim": 6,
        "known_minimum": -3.32236801142,
        "optimal_point": [0.20168951, 0.15001069, 0.47687397, 0.27533243, 0.31165162, 0.65730053],
    },
    "neumaier_perm": {
        "function": _f.neumaier_perm,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal", "non-convex"],
        "bounds": [(-4, 4)],
        "default_dim": 4,
        "known_minimum": 0.0,
        "optimal_point": [1.0, 2.0, 3.0, 4.0],
    },
    "neumaier_perm0": {
        "function": _f.neumaier_perm0,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal", "non-convex"],
        "bounds": [(-1, 1)],
        "default_dim": 4,
        "known_minimum": 0.0,
        "optimal_point": [1.0, 0.5, 1.0 / 3.0, 0.25],
    },
    "neumaier_powersum": {
        "function": _f.neumaier_powersum,
        "properties": ["continuous", "differentiable", "non-separable"],
        "bounds": [(0, 4)],
        "default_dim": 4,
        "known_minimum": 0.0,
        "optimal_point": [1.0, 2.0, 2.0, 3.0],
    },
    "neumaier_trid": {
        "function": _f.neumaier_trid,
        "properties": ["continuous", "differentiable", "non-separable", "unimodal", "convex"],
        "bounds": [(-36, 36)],
        "default_dim": 6,
        "known_minimum": -50.0,
        "optimal_point": [6.0, 10.0, 12.0, 12.0, 10.0, 6.0],
    },
    "paviani": {
        "function": _f.paviani,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal", "non-convex"],
        "bounds": [(2.0001, 9.9999)],
        "default_dim": 10,
        "known_minimum": -45.7784697074,
        "optimal_point": [9.35026583] * 10,
    },
    "plateau": {
        "function": _f.plateau,
        "properties": ["discontinuous", "non-differentiable", "separable", "non-convex"],
        "bounds": [(-5.12, 5.12)],
        "default_dim": 5,
        # De Jong's F3: 30 + sum(floor(x_i)), floor(x_i) = -6 on [-5.12, -5).
        "known_minimum": 0.0,
        "optimal_point": [-5.06, -5.06, -5.06, -5.06, -5.06],
    },
    "powell": {
        "function": _f.powell,
        "properties": [
            "continuous",
            "differentiable",
            "non-separable",
            "scalable",
            "unimodal",
            "convex",
        ],
        "bounds": [(-4, 5)],
        "default_dim": 4,
        "known_minimum": 0.0,
        "optimal_point": [0.0],
    },
    "shekel2": {
        "function": _f.shekel2,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal", "non-convex"],
        "bounds": [(-65.536, 65.536)],
        "default_dim": 2,
        "known_minimum": 0.998003837794,
        "optimal_point": [-31.97833421, -31.97833393],
    },
    "shekel4_5": {
        "function": _f.shekel4_5,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal", "non-convex"],
        "bounds": [(0, 10)],
        "default_dim": 4,
        "known_minimum": -10.1531996791,
        "optimal_point": [4.00003715, 4.00013328, 4.00003715, 4.00013328],
    },
    "shekel4_7": {
        "function": _f.shekel4_7,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal", "non-convex"],
        "bounds": [(0, 10)],
        "default_dim": 4,
        "known_minimum": -10.4029405668,
        "optimal_point": [4.00057292, 4.00068937, 3.99948971, 3.99960616],
    },
    "shekel4_10": {
        "function": _f.shekel4_10,
        "properties": ["continuous", "differentiable", "non-separable", "multimodal", "non-convex"],
        "bounds": [(0, 10)],
        "default_dim": 4,
        "known_minimum": -10.5364098167,
        "optimal_point": [4.00074653, 4.00059293, 3.9996634, 3.9995098],
    },
    "shubert": {
        "function": _f.shubert,
        "properties": ["continuous", "differentiable", "separable", "multimodal", "non-convex"],
        "bounds": [(-10, 10)],
        "default_dim": 2,
        "known_minimum": -24.0624988843,
        "optimal_point": [5.79179447, 5.79179447],  # one of 18 global minima
    },
}


def get_function_info(name):
    """
    Get metadata for a specific function.

    Parameters
    ----------
    name : str
        Function name

    Returns
    -------
    dict
        Dictionary with function metadata including:
        - function: callable function
        - bounds: list of (min, max) tuples
        - default_dim: recommended dimension
        - known_minimum: known global minimum value
        - optimal_point: point(s) where minimum occurs

    Raises
    ------
    ValueError
        If function name not found in benchmark suite
    """
    if name not in BENCHMARK_SUITE:
        available = ", ".join(sorted(BENCHMARK_SUITE.keys()))
        raise ValueError(
            f"Function '{name}' not found in benchmark suite. Available functions: {available}"
        )
    return BENCHMARK_SUITE[name]


def get_all_functions():
    """
    Get list of all available function names.

    Returns
    -------
    list
        Sorted list of function names
    """
    return sorted(BENCHMARK_SUITE.keys())


def get_bounds(name, dim=None):
    """
    Get bounds for a function with specified dimension.

    Parameters
    ----------
    name : str
        Function name
    dim : int, optional
        Dimension (uses default_dim if None)

    Returns
    -------
    list
        List of (min, max) tuples for each dimension
    """
    info = get_function_info(name)
    if dim is None:
        dim = info["default_dim"]

    # If function has specific bounds per dimension, return them
    if len(info["bounds"]) > 1:
        return info["bounds"]

    # Otherwise replicate single bound for all dimensions
    return info["bounds"] * dim


def get_function_list():
    """
    Get formatted list of all functions with metadata.

    Returns
    -------
    str
        Formatted string listing all functions
    """
    lines = ["Available Benchmark Functions:", "=" * 70]
    for name in get_all_functions():
        info = BENCHMARK_SUITE[name]
        lines.append(
            f"{name:20s} | dim={info['default_dim']:2d} | min={_format_value(info['known_minimum']):>10s}"
        )
    lines.append("=" * 70)
    return "\n".join(lines)


# Each of these axes is a pair of mutually exclusive tags in BENCHMARK_SUITE's
# ``properties`` lists (a function carries at most one tag per axis, and may carry
# none at all if modality/convexity is genuinely undetermined -- those tags are
# only asserted when derivable from the formula or established in the cited
# literature). ``scalable`` has no opposite tag
# (its absence just means fixed-dimension), so it's handled separately below.
_QUERY_AXES: dict[str, tuple[str, str]] = {
    "continuous": ("continuous", "discontinuous"),
    "differentiable": ("differentiable", "non-differentiable"),
    "separable": ("separable", "non-separable"),
    "unimodal": ("unimodal", "multimodal"),
    "convex": ("convex", "non-convex"),
}


def query_functions(
    separable: bool | None = None,
    scalable: bool | None = None,
    differentiable: bool | None = None,
    continuous: bool | None = None,
    unimodal: bool | None = None,
    convex: bool | None = None,
) -> list[str]:
    """
    Find function names matching a combination of mathematical properties.

    Queries BENCHMARK_SUITE's ``properties`` tags declaratively, e.g.
    ``query_functions(separable=False, unimodal=False, scalable=True)`` answers
    "give me every non-separable multimodal scalable function" without hand-filtering
    BENCHMARK_SUITE yourself. Scoped to the scalar suite only -- g_suite/engineering/
    multiobjective functions don't carry this ``properties`` schema.

    Parameters
    ----------
    separable : bool, optional
        True for functions tagged 'separable', False for 'non-separable'.
        None (default) doesn't filter on this axis.
    scalable : bool, optional
        True requires the 'scalable' tag; False requires its *absence* (fixed-dimension) --
        there's no explicit 'non-scalable' tag in the schema, so absence is the signal.
        None (default) doesn't filter on this axis.
    differentiable : bool, optional
        True for 'differentiable', False for 'non-differentiable'. None doesn't filter.
    continuous : bool, optional
        True for 'continuous', False for 'discontinuous'. None doesn't filter.
    unimodal : bool, optional
        True for 'unimodal', False for 'multimodal'. None doesn't filter.
    convex : bool, optional
        True for 'convex', False for 'non-convex'. None doesn't filter.

    Returns
    -------
    list
        Sorted function names satisfying every specified criterion. A criterion left
        as None is ignored; a function with no tag at all on a *requested* axis (e.g.
        no unimodal/multimodal tag because modality wasn't derivable) doesn't match
        either True or False for that axis, since neither tag is actually asserted.

    Examples
    --------
    >>> query_functions(separable=False, unimodal=False, scalable=True)
    ['ackley', 'griewank', 'katsuura', 'lennard_jones', 'levy', 'michalewicz', 'stretched_v']
    """
    requested = {
        "continuous": continuous,
        "differentiable": differentiable,
        "separable": separable,
        "unimodal": unimodal,
        "convex": convex,
    }

    matches = []
    for name in get_all_functions():
        props = set(BENCHMARK_SUITE[name]["properties"])

        if scalable is not None and ("scalable" in props) != scalable:
            continue

        if all(
            want is None or _QUERY_AXES[axis][0 if want else 1] in props
            for axis, want in requested.items()
        ):
            matches.append(name)

    return matches


# ---------------------------------------------------------------------------
# Provenance (0.5.0): where each function comes from and how its minimum is known
# ---------------------------------------------------------------------------

_MVF = (
    "Adorio, E. P. (2005). MVF - Multivariate Test Functions Library in C for Unconstrained "
    "Global Optimization. University of the Philippines Diliman."
)
_SFU = (
    "Surjanovic, S. & Bingham, D. (2013). Virtual Library of Simulation Experiments: "
    "https://www.sfu.ca/~ssurjano/"
)
_MGH = (
    "Moré, J. J., Garbow, B. S. & Hillstrom, K. E. (1981). Testing Unconstrained Optimization "
    "Software. ACM TOMS 7(1), 17-41."
)
_VANARET = (
    "Vanaret, C., Gotteland, J.-B., Durand, N. & Alliot, J.-M. (2020). Certified Global Minima "
    "for a Benchmark of Difficult Optimization Problems. arXiv:2003.09867."
)
_POLISHED = "Minimum polished from the documented minimizer and pinned to 1e-9 relative (0.4.0)."

# Per-function departures from the default record (MVF as the source, minimum documented
# at the documented minimizer). Every entry restates something the repository already
# documents (docstrings, CHANGELOG); nothing here is a new claim.
_PROVENANCE_OVERRIDES: dict[str, dict[str, Any]] = {
    "michalewicz": {
        "cross_checks": (_VANARET,),
        "minimum_status": "certified",
        "notes": "Certified minimizer and value for n = 10 (Vanaret et al., Table 6).",
    },
    "eggholder": {
        "cross_checks": (_VANARET,),
        "minimum_status": "certified",
        "notes": "Certified for n = 2 (Vanaret et al., Table 6).",
    },
    "holzman1": {
        "sources": (_MGH + " Problem 11 (Gulf R&D).",),
        "cross_checks": (
            "SciPy global-optimization benchmark `Gulf`",
            "Burkardt, J. TEST_OPT",
        ),
        "notes": "The MVF transcription had four errors; ported from MGH since 0.4.0.",
    },
    "watson": {
        "sources": (_MVF, _MGH + " Function 20."),
        "minimum_status": "best-known",
        "notes": "No minimizer recorded; the value is the literature's, rounded.",
    },
    "step2": {
        "sources": ("De Jong, K. A. (1975). PhD thesis, University of Michigan. Function F3.",),
        "cross_checks": ("Baeck, T. reference implementation f_3.c",),
        "notes": "Minimum 0 on the corner plateau x_i in [-5.12, -5), not 30 at the origin.",
    },
    "plateau": {
        "sources": (_MVF, "De Jong, K. A. (1975). Function F3."),
        "cross_checks": ("Baeck, T. reference implementation f_3.c",),
        "notes": "Minimum 0 on the corner plateau x_i in [-5.12, -5), not 30 at the origin.",
    },
    "hartman6": {
        "cross_checks": (_SFU,),
        "notes": "MVF's C table has p[2][1] = 0.1415; its prose and sfu.ca give 0.1451. "
        + _POLISHED,
    },
    "powell": {
        "cross_checks": (_SFU,),
        "notes": "MVF's stated optimal point is wrong; the minimum is 0 at the origin.",
    },
    "neumaier_perm": {"notes": "Implemented from the squared outer sum; MVF's C code differs."},
    "neumaier_perm0": {"notes": "Implemented from the squared outer sum; MVF's C code differs."},
    "shekel2": {
        "notes": "De Jong's F5 in its standard symmetric form; MVF's C code differs. " + _POLISHED,
    },
    "langerman": {
        "minimum_status": "best-known",
        "notes": "No minimizer recorded; the value is the literature's.",
    },
    "xor": {
        "minimum_status": "best-known",
        "notes": "No minimizer recorded; the value is the literature's.",
    },
    "stretched_v": {"notes": "No minimizer recorded."},
    "lennard_jones": {
        "minimum_status": "proven",
        "notes": "At the default 6 coordinates (2 atoms) the minimum is the pair potential's "
        "-1 at distance 2^(1/6); no minimizer is recorded because it isn't unique.",
    },
}

# The 18 minima corrected to full precision in 0.4.0 (CHANGELOG [0.4.0], Fixed).
for _name in (
    "branin",
    "branin2",
    "camel6",
    "chichinadze",
    "hartman3",
    "hosaki",
    "mccormick",
    "paviani",
    "schwefel2_26",
    "shekel4_5",
    "shekel4_7",
    "shekel4_10",
    "shubert",
    "zettl",
):
    _PROVENANCE_OVERRIDES.setdefault(_name, {}).setdefault("notes", _POLISHED)


#: Functions whose documented minimum is the global minimum over all of R^n, not just over
#: the box, each with the one-line argument that proves it. Shifted and rotated instances
#: (``bananabench.instances``) evaluate a function outside its box, so only these are safe
#: to transform. Each also gets ``minimum_status="proven"``. tests/test_instances.py backs
#: every argument numerically by sampling far outside the box.
GLOBAL_MINIMUM_PROOFS: dict[str, str] = {
    "sphere": "A sum of squares, zero only at 0.",
    "sphere2": "A sum of squares of partial sums, zero only at 0.",
    "sum_squares": "A positively weighted sum of squares, zero only at 0.",
    "hyperellipsoid": "A positively weighted sum of squares, zero only at 0.",
    "schwefel1_2": "A sum of squares of partial sums, zero only at 0.",
    "schwefel2_21": "max |x_i| >= 0, zero only at 0.",
    "schwefel2_22": "sum |x_i| + prod |x_i| >= 0, zero only at 0.",
    "rosenbrock": "A sum of squares, zero only at x = 1.",
    "rosenbrock_ext1": "A sum of squares, zero only at x = 1.",
    "rosenbrock_ext2": "A sum of squares, zero only at x = 1.",
    "powell": "A sum of squares and fourth powers, zero at 0.",
    "rastrigin": "Each term x^2 + 10(1 - cos 2 pi x) is >= 0, zero only at x = 0.",
    "ackley": "-20 exp(-0.2 sqrt(mean x^2)) >= -20 and -exp(mean cos 2 pi x) >= -e, "
    "both tight only at 0, so f >= 0.",
    "griewank": "sum x^2 / 4000 >= 0 and prod cos(x_i / sqrt(i)) <= 1, so f >= 0, zero at 0.",
    "levy": "Every term is a product of non-negative factors or a squared sine, zero at x = 1.",
    "step": "Each (floor(x_i) + 0.5)^2 >= 0.25, tight on x_i in [-1, 1), so f >= 0.25 n.",
    "booth": "A sum of squares, zero only at (1, 3).",
    "beale": "A sum of squares, zero at (3, 0.5).",
    "leon": "A sum of squares, zero only at (1, 1).",
    "matyas": "A positive definite quadratic form (eigenvalues 0.02 and 0.5), zero only at 0.",
    "camel3": "Minimizing over x2 (x2 = -x1/2) leaves t(1.75 - 1.05 t + t^2/6) with t = x1^2, "
    "whose quadratic factor has negative discriminant, so f >= 0, zero only at 0.",
    "easom": "|cos x1 cos x2| <= 1 and the exponential is <= 1, so f >= -1, tight only at "
    "(pi, pi).",
    "bohachevsky1": "The cosine terms total at least -0.7, so f >= x1^2 + 2 x2^2 >= 0, zero at 0.",
    "bohachevsky2": "The cosine term is at least -0.3, so f >= x1^2 + 2 x2^2 >= 0, zero at 0.",
    "schaffer1": "sin^2 >= 0 and the denominator is >= 1, so f >= 0.5 - 0.5 = 0, zero only at 0.",
}


def get_provenance(name: str) -> Provenance:
    """
    Provenance record of a scalar benchmark function.

    The default is MVF (Adorio 2005) as the source, with the minimum documented at the
    documented minimizer. Functions with their own primary source, independent cross-checks,
    a certified minimum or a caveat override it.

    Raises
    ------
    ValueError
        If ``name`` isn't in ``BENCHMARK_SUITE``.
    """
    get_function_info(name)  # validates the name
    record: dict[str, Any] = {"sources": (_MVF,), "minimum_status": "documented"}
    record.update(_PROVENANCE_OVERRIDES.get(name, {}))
    if name in GLOBAL_MINIMUM_PROOFS:
        proof = "Global on R^n: " + GLOBAL_MINIMUM_PROOFS[name]
        record["minimum_status"] = "proven"
        record["notes"] = f"{record['notes']} {proof}" if record.get("notes") else proof
    return Provenance(**record)
