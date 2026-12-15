"""
banana-bench: Comprehensive Benchmark Functions for Optimization

A collection of 70+ standard mathematical benchmark functions for evaluating
optimization algorithms.

References
----------
.. [1] Adorio, E. P., & Diliman, U. (2005). MVF-multivariate test functions
       library in C for unconstrained global optimization.
.. [2] Surjanovic, S., & Bingham, D. (2013). Virtual Library of Simulation
       Experiments: Test Functions and Datasets.
       http://www.sfu.ca/~ssurjano
.. [3] Jamil, M., & Yang, X. S. (2013). A literature survey of benchmark
       functions for global optimization problems. International Journal of
       Mathematical Modelling and Numerical Optimisation, 4(2), 150-194.
       https://doi.org/10.1504/IJMMNO.2013.055204
.. [4] Moré, J. J., Garbow, B. S., & Hillstrom, K. E. (1981). Testing
       unconstrained optimization software. ACM Transactions on Mathematical
       Software, 7(1), 17-41. (holzman1 / the Gulf R&D function.)
.. [5] Deb, K., Thiele, L., Laumanns, M., & Zitzler, E. (2005). Scalable test
       problems for evolutionary multiobjective optimization. In Evolutionary
       Multiobjective Optimization (pp. 105-145). Springer. (DTLZ suite.)
.. [6] While, L., Bradstreet, L., & Barone, L. (2012). A fast way of calculating
       exact hypervolumes. IEEE Transactions on Evolutionary Computation, 16(1),
       86-95. (WFG hypervolume.)
.. [7] Dolan, E. D., & Moré, J. J. (2002). Benchmarking optimization software
       with performance profiles. Mathematical Programming, 91(2), 201-213.
.. [8] Moré, J. J., & Wild, S. M. (2009). Benchmarking derivative-free
       optimization algorithms. SIAM Journal on Optimization, 20(1), 172-191.
.. [9] Hansen, N., Auger, A., Ros, R., Mersmann, O., Tušar, T., & Brockhoff, D.
       (2021). COCO: A platform for comparing continuous optimizers in a
       black-box setting. Optimization Methods and Software, 36(1), 114-144.
.. [10] Demšar, J. (2006). Statistical comparisons of classifiers over multiple
        data sets. Journal of Machine Learning Research, 7, 1-30.
.. [11] Kudela, J. (2022). A critical problem in benchmarking and analysis of
        evolutionary computation methods. Nature Machine Intelligence, 4,
        1238-1245. (The center-bias test, ``analysis.center_bias_test``.)
.. [12] Liang, J. J., Runarsson, T. P., Mezura-Montes, E., Clerc, M., Suganthan,
        P. N., Coello Coello, C. A., & Deb, K. (2006). Problem definitions and
        evaluation criteria for the CEC 2006 special session on constrained
        real-parameter optimization. (G-suite.)
.. [13] Vanaret, C., Gotteland, J.-B., Durand, N., & Alliot, J.-M. (2020).
        Certified global minima for a benchmark of difficult optimization
        problems. arXiv:2003.09867. (Certified minima.)
.. [14] Hansen, N., Finck, S., Ros, R., & Auger, A. (2009). Real-parameter
        black-box optimization benchmarking 2009: Noiseless functions
        definitions. INRIA RR-6829. (Shifted, rotated, offset instances.)
.. [15] Mezzadri, F. (2007). How to generate random matrices from the classical
        compact groups. Notices of the AMS, 54(5), 592-604. (Random rotations.)
.. [16] Kern, S., Müller, S. D., Hansen, N., Büche, D., Ocenasek, J., &
        Koumoutsakos, P. (2004). Learning probability distributions in continuous
        evolutionary algorithms - a comparative review. Natural Computing, 3(1),
        77-112. (The (1+1)-ES baseline's 1/5th success rule.)
.. [17] Wang, H., Vermetten, D., Ye, F., Doerr, C., & Bäck, T. (2022).
        IOHanalyzer: Detailed performance analyses for iterative optimization
        heuristics. ACM Transactions on Evolutionary Learning and Optimization,
        2(1), 1-29. (Fixed-budget analysis.)
.. [18] Gandomi, A. H., Omidvar, M. N., Salgotra, R., & Deb, K. (2023). A
        generalized and configurable benchmark generator for continuous
        unconstrained numerical optimization. arXiv:2312.07083. (GNBG.)
.. [19] Gandomi, A. H., Yazdani, D., Omidvar, M. N., & Deb, K. (2023).
        GNBG-generated test suite for box-constrained numerical global
        optimization. arXiv:2312.07034. (The 24 GNBG instances.)
.. [20] Huband, S., Hingston, P., Barone, L., & While, L. (2006). A review of
        multiobjective test problems and a scalable test problem toolkit. IEEE
        Transactions on Evolutionary Computation, 10(5), 477-506. (WFG suite.)
.. [21] Ishibuchi, H., Masuda, H., & Nojima, Y. (2016). Pareto fronts of
        many-objective degenerate test problems. IEEE Transactions on
        Evolutionary Computation, 20(5), 807-813. (Non-degenerate parts of the
        DTLZ5/6 and WFG3 fronts.)

License: MIT
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("banana-bench")
except PackageNotFoundError:  # pragma: no cover - only hit when running from source, uninstalled
    __version__ = "0.0.0+unknown"

__author__ = "AK Rahul"
__license__ = "MIT"

import warnings

from . import (
    analysis,
    audit,
    baselines,
    cec,
    constraints,
    engineering,
    export,
    g_suite,
    generators,
    gradients,
    instances,
    multiobjective,
    plotly_viz,
    problems,
    provenance,
    tracking,
)
from .audit import audit_problem
from .benchmarking import (
    BenchmarkRunner,
    MOBenchmarkRunner,
    compare_algorithms,
    load_results,
    quick_benchmark,
)
from .constraints import constraint_violation, feasibility_compare, is_feasible
from .export import to_iohprofiler
from .functions import (
    ackley,
    beale,
    bohachevsky1,
    bohachevsky2,
    booth,
    box_betts,
    branin,
    branin2,
    camel3,
    camel6,
    chichinadze,
    colville,
    corana,
    easom,
    eggholder,
    exp2,
    fraudenstein_roth,
    freudenstein_roth,
    gear,
    goldstein_price,
    griewank,
    hansen,
    hartman3,
    hartman6,
    himmelblau,
    holzman1,
    holzman2,
    hosaki,
    hyperellipsoid,
    katsuura,
    kowalik,
    langerman,
    lennard_jones,
    leon,
    levy,
    matyas,
    maxmod,
    mccormick,
    michalewicz,
    multimod,
    neumaier_perm,
    neumaier_perm0,
    neumaier_powersum,
    neumaier_trid,
    paviani,
    plateau,
    powell,
    rastrigin,
    rastrigin2,
    rosenbrock,
    rosenbrock_ext1,
    rosenbrock_ext2,
    schaffer1,
    schaffer2,
    schwefel1_2,
    schwefel2_21,
    schwefel2_22,
    schwefel2_26,
    schwefel3_2,
    shekel2,
    shekel4_5,
    shekel4_7,
    shekel4_10,
    shubert,
    sphere,
    sphere2,
    step,
    step2,
    stretched_v,
    sum_squares,
    trecanni,
    trefethen4,
    watson,
    xor,
    zettl,
    zimmerman,
)
from .generators import GNBG, load_gnbg_mat, random_gnbg
from .instances import InstanceSpec, make_instance
from .metadata import (
    BENCHMARK_SUITE,
    get_all_functions,
    get_bounds,
    get_function_info,
    get_function_list,
    get_provenance,
    query_functions,
)
from .problems import (
    ConstrainedProblem,
    MultiObjectiveProblem,
    Problem,
    ScalarProblem,
    get_problem,
    list_problems,
)
from .provenance import Provenance
from .tracking import BudgetExhausted, TrackedFunction
from .utils import (
    calculate_distance_to_optimum,
    check_bounds,
    clip_to_bounds,
    generate_grid_points,
    generate_random_point,
    get_bounds_center,
    get_bounds_range,
    normalize_bounds,
    scale_from_unit,
    scale_to_unit,
)

# .visualization always imports successfully (it defers its plt.Figure-typed
# annotations via `from __future__ import annotations` precisely so this
# import can't fail just because matplotlib is missing) — so check its own
# MATPLOTLIB_AVAILABLE flag directly instead of an ImportError side effect.
from .visualization import (
    COLORMAPS,
    animate_trajectory_2d,
    batch_plot_functions,
    plot_algorithm_comparison,
    plot_benchmark_summary,
    plot_convergence,
    plot_data_profile,
    plot_fixed_budget,
    plot_function_2d,
    plot_function_3d,
    plot_performance_profile,
    plot_runtime_ecdf,
    plot_search_heatmap,
    plot_trajectory_2d,
    save_plot,
)
from .visualization import MATPLOTLIB_AVAILABLE as __visualization_available__
from .wrappers import BenchmarkWrapper, NoisyFunction, RotatedFunction, ShiftedFunction

if not __visualization_available__:
    warnings.warn(
        "matplotlib not installed. Install with: pip install 'banana-bench[viz]'",
        ImportWarning,
        stacklevel=2,
    )

__all__ = [
    "__version__",
    "ackley",
    "rastrigin",
    "rastrigin2",
    "griewank",
    "levy",
    "michalewicz",
    "schwefel2_26",
    "sphere",
    "sphere2",
    "rosenbrock",
    "rosenbrock_ext1",
    "rosenbrock_ext2",
    "sum_squares",
    "hyperellipsoid",
    "schwefel1_2",
    "schwefel2_21",
    "schwefel2_22",
    "schwefel3_2",
    "step",
    "step2",
    "maxmod",
    "multimod",
    "katsuura",
    "beale",
    "booth",
    "matyas",
    "himmelblau",
    "easom",
    "goldstein_price",
    "branin",
    "branin2",
    "camel3",
    "camel6",
    "bohachevsky1",
    "bohachevsky2",
    "schaffer1",
    "schaffer2",
    "leon",
    "trecanni",
    "mccormick",
    "eggholder",
    "chichinadze",
    "hosaki",
    "zettl",
    "holzman1",
    "holzman2",
    "langerman",
    "stretched_v",
    "trefethen4",
    "box_betts",
    "colville",
    "corana",
    "kowalik",
    "exp2",
    "gear",
    "watson",
    "xor",
    "zimmerman",
    "lennard_jones",
    "fraudenstein_roth",
    "freudenstein_roth",
    "hansen",
    "hartman3",
    "hartman6",
    "neumaier_perm",
    "neumaier_perm0",
    "neumaier_powersum",
    "neumaier_trid",
    "paviani",
    "plateau",
    "powell",
    "shekel2",
    "shekel4_5",
    "shekel4_7",
    "shekel4_10",
    "shubert",
    "BENCHMARK_SUITE",
    "get_all_functions",
    "get_function_info",
    "get_bounds",
    "get_function_list",
    "query_functions",
    "normalize_bounds",
    "generate_random_point",
    "check_bounds",
    "scale_to_unit",
    "scale_from_unit",
    "clip_to_bounds",
    "get_bounds_range",
    "get_bounds_center",
    "generate_grid_points",
    "calculate_distance_to_optimum",
    "BenchmarkRunner",
    "MOBenchmarkRunner",
    "quick_benchmark",
    "compare_algorithms",
    "BenchmarkWrapper",
    "NoisyFunction",
    "ShiftedFunction",
    "RotatedFunction",
    "gradients",
    "plotly_viz",
    "g_suite",
    "cec",
    "multiobjective",
    "engineering",
    "constraints",
    "constraint_violation",
    "is_feasible",
    "feasibility_compare",
    "tracking",
    "analysis",
    "TrackedFunction",
    "BudgetExhausted",
    # 0.5.0: one interface for every problem, provenance, audits, instances, baselines
    "problems",
    "provenance",
    "audit",
    "instances",
    "baselines",
    "Problem",
    "ScalarProblem",
    "ConstrainedProblem",
    "MultiObjectiveProblem",
    "get_problem",
    "list_problems",
    "Provenance",
    "get_provenance",
    "audit_problem",
    "InstanceSpec",
    "make_instance",
    "load_results",
    "generators",
    "GNBG",
    "random_gnbg",
    "load_gnbg_mat",
    "export",
    "to_iohprofiler",
]

if __visualization_available__:
    __all__.extend(
        [
            "plot_function_2d",
            "plot_function_3d",
            "plot_convergence",
            "plot_trajectory_2d",
            "plot_algorithm_comparison",
            "plot_benchmark_summary",
            "plot_search_heatmap",
            "save_plot",
            "batch_plot_functions",
            "animate_trajectory_2d",
            "plot_performance_profile",
            "plot_data_profile",
            "plot_runtime_ecdf",
            "plot_fixed_budget",
            "COLORMAPS",
        ]
    )


def get_version():
    """Get package version."""
    return __version__


def list_functions():
    """Get list of all available benchmark functions."""
    return get_function_list()


__all__.extend(["get_version", "list_functions"])
