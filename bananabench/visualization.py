"""
Visualization utilities for optimization benchmark functions.

This module provides tools for visualizing benchmark functions, optimization
trajectories, convergence plots, and algorithm comparisons.

Requires matplotlib for plotting functionality.

License: MIT
"""

# Defers evaluation of type annotations (PEP 563): several functions below are
# annotated `-> plt.Figure`, and without this, Python evaluates that at import
# time — which raises NameError (not the ImportError callers might expect),
# since `plt` is only bound once _check_matplotlib() has imported it.
# bananabench/__init__.py relies on this module being importable (with reduced
# functionality) even without matplotlib.
from __future__ import annotations

import importlib.util
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from .metadata import BENCHMARK_SUITE, get_function_info
from .utils import generate_grid_points, normalize_bounds

# matplotlib is found here but imported on first use, in _check_matplotlib():
# `import bananabench` loads this module, and importing pyplot eagerly added
# ~0.5 s to every import of the package, plotting or not.
MATPLOTLIB_AVAILABLE = importlib.util.find_spec("matplotlib") is not None
if not MATPLOTLIB_AVAILABLE:
    warnings.warn(
        "matplotlib not installed. Visualization features will not be available. "
        "Install with: pip install matplotlib",
        stacklevel=2,
    )

if TYPE_CHECKING:  # pragma: no cover
    import matplotlib.pyplot as plt
    from matplotlib import cm
else:
    plt = None
    cm = None

COLORMAPS = {
    "viridis": "viridis",
    "plasma": "plasma",
    "inferno": "inferno",
    "magma": "magma",
    "cividis": "cividis",
    "coolwarm": "coolwarm",
    "jet": "jet",
    "rainbow": "rainbow",
    "turbo": "turbo",
}


def _check_matplotlib():
    """Check that matplotlib is available, and import it on first use.

    Every plotting function calls this before touching ``plt`` or ``cm``.
    """
    global plt, cm
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError(
            "matplotlib is required for visualization. "
            "Install with: pip install 'banana-bench[viz]'"
        )
    if plt is None:
        import matplotlib.pyplot as _plt
        from matplotlib import cm as _cm

        plt, cm = _plt, _cm


def _parse_optimal_point(optimal_point):
    """
    Parse optimal_point to handle different formats.

    Returns list of 2D points or None.
    """
    if optimal_point is None:
        return None

    # Convert to numpy array for easier handling
    optimal = np.asarray(optimal_point)

    # Check dimensionality
    if optimal.ndim == 1:
        # Single point: [x, y]
        if len(optimal) == 2:
            return [optimal]
        else:
            return None
    elif optimal.ndim == 2:
        # Multiple points: [[x1, y1], [x2, y2], ...]
        return [pt for pt in optimal if len(pt) == 2]
    else:
        return None


def plot_function_2d(
    function_name: str,
    bounds: list[tuple[float, float]] | None = None,
    resolution: int = 100,
    show_optimum: bool = True,
    figsize: tuple[int, int] = (10, 8),
    cmap: str = "viridis",
    save_path: str | None = None,
) -> plt.Figure:
    """
    Create a 2D contour plot of a benchmark function.

    Parameters
    ----------
    function_name : str
        Name of the benchmark function
    bounds : list of tuples, optional
        Custom bounds as [(x_min, x_max), (y_min, y_max)]
        If None, uses metadata bounds
    resolution : int, default=100
        Number of points per dimension
    show_optimum : bool, default=True
        Whether to mark the global optimum
    figsize : tuple, default=(10, 8)
        Figure size (width, height)
    cmap : str, default='viridis'
        Colormap name
    save_path : str, optional
        Path to save figure

    Returns
    -------
    matplotlib.figure.Figure
        The created figure

    Raises
    ------
    ValueError
        If function requires dimension != 2
    ImportError
        If matplotlib is not installed

    Examples
    --------
    >>> fig = plot_function_2d('ackley', show_optimum=True)
    >>> plt.show()
    """
    _check_matplotlib()

    # Get function info
    info = get_function_info(function_name)
    func = info["function"]

    # Handle bounds
    if bounds is None:
        bounds = normalize_bounds(info["bounds"], 2)
    else:
        bounds = normalize_bounds(bounds, 2)

    if len(bounds) != 2:
        raise ValueError(f"plot_function_2d requires 2D bounds, got {len(bounds)}")

    # Create grid
    x = np.linspace(bounds[0][0], bounds[0][1], resolution)
    y = np.linspace(bounds[1][0], bounds[1][1], resolution)
    X, Y = np.meshgrid(x, y)

    # Evaluate function
    Z = np.zeros_like(X)
    for i in range(resolution):
        for j in range(resolution):
            try:
                Z[i, j] = func(np.array([X[i, j], Y[i, j]]))
            except:
                Z[i, j] = np.nan

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Contour plot
    contour = ax.contourf(X, Y, Z, levels=50, cmap=cmap, alpha=0.8)
    contour_lines = ax.contour(X, Y, Z, levels=20, colors="black", alpha=0.3, linewidths=0.5)

    # Colorbar
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label("Function Value", rotation=270, labelpad=20)

    # Mark optimum
    if show_optimum:
        optimal_points = _parse_optimal_point(info["optimal_point"])
        if optimal_points:
            for i, opt in enumerate(optimal_points):
                label = "Global Optimum" if i == 0 else None
                ax.plot(
                    opt[0],
                    opt[1],
                    "r*",
                    markersize=20,
                    label=label,
                    markeredgecolor="white",
                    markeredgewidth=1.5,
                )
            ax.legend()

    # Labels and title
    ax.set_xlabel("x₁", fontsize=12)
    ax.set_ylabel("x₂", fontsize=12)
    ax.set_title(
        f"{function_name.capitalize()} Function\nf_min = {info['known_minimum']:.4f}",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_function_3d(
    function_name: str,
    bounds: list[tuple[float, float]] | None = None,
    resolution: int = 50,
    show_optimum: bool = True,
    figsize: tuple[int, int] = (12, 9),
    cmap: str = "viridis",
    elevation: int = 30,
    azimuth: int = 45,
    save_path: str | None = None,
) -> plt.Figure:
    """
    Create a 3D surface plot of a benchmark function.

    Parameters
    ----------
    function_name : str
        Name of the benchmark function
    bounds : list of tuples, optional
        Custom bounds as [(x_min, x_max), (y_min, y_max)]
    resolution : int, default=50
        Number of points per dimension
    show_optimum : bool, default=True
        Whether to mark the global optimum
    figsize : tuple, default=(12, 9)
        Figure size
    cmap : str, default='viridis'
        Colormap name
    elevation : int, default=30
        View elevation angle
    azimuth : int, default=45
        View azimuth angle
    save_path : str, optional
        Path to save figure

    Returns
    -------
    matplotlib.figure.Figure
        The created figure

    Examples
    --------
    >>> fig = plot_function_3d('rastrigin', resolution=30)
    >>> plt.show()
    """
    _check_matplotlib()

    # Get function info
    info = get_function_info(function_name)
    func = info["function"]

    # Handle bounds
    if bounds is None:
        bounds = normalize_bounds(info["bounds"], 2)
    else:
        bounds = normalize_bounds(bounds, 2)

    if len(bounds) != 2:
        raise ValueError(f"plot_function_3d requires 2D bounds, got {len(bounds)}")

    # Create grid
    x = np.linspace(bounds[0][0], bounds[0][1], resolution)
    y = np.linspace(bounds[1][0], bounds[1][1], resolution)
    X, Y = np.meshgrid(x, y)

    # Evaluate function
    Z = np.zeros_like(X)
    for i in range(resolution):
        for j in range(resolution):
            try:
                Z[i, j] = func(np.array([X[i, j], Y[i, j]]))
            except:
                Z[i, j] = np.nan

    # Create figure
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    # Surface plot
    surf = ax.plot_surface(X, Y, Z, cmap=cmap, alpha=0.8, linewidth=0, antialiased=True)

    # Colorbar
    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    cbar.set_label("Function Value", rotation=270, labelpad=20)

    # Mark optimum
    if show_optimum:
        optimal_points = _parse_optimal_point(info["optimal_point"])
        if optimal_points:
            for i, opt in enumerate(optimal_points):
                try:
                    opt_val = func(np.array(opt))
                    label = "Global Optimum" if i == 0 else None
                    ax.scatter(
                        [opt[0]],
                        [opt[1]],
                        [opt_val],
                        color="red",
                        s=200,
                        marker="*",
                        edgecolors="white",
                        linewidths=2,
                        label=label,
                    )
                except:
                    pass  # Skip if evaluation fails
            if optimal_points:
                ax.legend()

    # Labels and title
    ax.set_xlabel("x₁", fontsize=11)
    ax.set_ylabel("x₂", fontsize=11)
    ax.set_zlabel("f(x)", fontsize=11)
    ax.set_title(
        f"{function_name.capitalize()} Function\nf_min = {info['known_minimum']:.4f}",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )

    # Set view angle
    ax.view_init(elev=elevation, azim=azimuth)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_convergence(
    history: list[float] | np.ndarray | dict[str, list],
    function_name: str | None = None,
    known_minimum: float | None = None,
    log_scale: bool = False,
    figsize: tuple[int, int] = (10, 6),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Plot convergence history of an optimization run.

    Parameters
    ----------
    history : list, ndarray, or dict
        Either list/array of best values at each iteration,
        or dict with keys like 'best', 'current', 'iterations'
    function_name : str, optional
        Name of the function being optimized
    known_minimum : float, optional
        Known global minimum for reference line
    log_scale : bool, default=False
        Use logarithmic scale for y-axis
    figsize : tuple, default=(10, 6)
        Figure size
    save_path : str, optional
        Path to save figure

    Returns
    -------
    matplotlib.figure.Figure
        The created figure

    Examples
    --------
    >>> history = [10, 5, 2, 1, 0.5, 0.1]
    >>> fig = plot_convergence(history, function_name='sphere', known_minimum=0.0)
    >>> plt.show()
    """
    _check_matplotlib()

    fig, ax = plt.subplots(figsize=figsize)

    # Handle different history formats
    if isinstance(history, dict):
        iterations = history.get("iterations", range(len(history.get("best", []))))
        best_values = history.get("best", history.get("values", []))

        # Plot best values
        ax.plot(iterations, best_values, "b-", linewidth=2, label="Best Value", alpha=0.8)

        # Plot current values if available
        if "current" in history:
            ax.plot(
                iterations, history["current"], "g--", linewidth=1, label="Current Value", alpha=0.5
            )
    else:
        iterations = range(len(history))
        ax.plot(iterations, history, "b-", linewidth=2, label="Best Value", alpha=0.8)

    # Reference line for known minimum
    if known_minimum is not None:
        ax.axhline(
            y=known_minimum,
            color="r",
            linestyle="--",
            linewidth=2,
            label=f"Known Minimum = {known_minimum:.4f}",
            alpha=0.7,
        )

    # Formatting
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Function Value", fontsize=12)

    title = "Convergence Plot"
    if function_name:
        title += f" - {function_name.capitalize()}"
    ax.set_title(title, fontsize=14, fontweight="bold")

    if log_scale:
        ax.set_yscale("log")
        ax.set_ylabel("Function Value (log scale)", fontsize=12)

    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_trajectory_2d(
    function_name: str,
    trajectory: np.ndarray,
    bounds: list[tuple[float, float]] | None = None,
    resolution: int = 50,
    figsize: tuple[int, int] = (10, 8),
    cmap: str = "viridis",
    save_path: str | None = None,
) -> plt.Figure:
    """
    Plot optimization trajectory on 2D function contour.

    Parameters
    ----------
    function_name : str
        Name of the benchmark function
    trajectory : ndarray
        Array of shape (n_points, 2) with optimization trajectory
    bounds : list of tuples, optional
        Custom bounds
    resolution : int, default=50
        Resolution for contour plot
    figsize : tuple, default=(10, 8)
        Figure size
    cmap : str, default='viridis'
        Colormap name
    save_path : str, optional
        Path to save figure

    Returns
    -------
    matplotlib.figure.Figure
        The created figure

    Examples
    --------
    >>> trajectory = np.array([[5, 5], [3, 3], [1, 1], [0, 0]])
    >>> fig = plot_trajectory_2d('sphere', trajectory)
    >>> plt.show()
    """
    _check_matplotlib()

    trajectory = np.asarray(trajectory)
    if trajectory.shape[1] != 2:
        raise ValueError(f"Trajectory must be 2D, got shape {trajectory.shape}")

    # First create the base contour plot
    fig = plot_function_2d(
        function_name, bounds, resolution, show_optimum=True, figsize=figsize, cmap=cmap
    )
    ax = fig.axes[0]

    # Plot trajectory
    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        "wo-",
        linewidth=2,
        markersize=6,
        label="Trajectory",
        markeredgecolor="black",
        markeredgewidth=1,
    )

    # Mark start and end
    ax.plot(
        trajectory[0, 0],
        trajectory[0, 1],
        "go",
        markersize=12,
        label="Start",
        markeredgecolor="white",
        markeredgewidth=1.5,
    )
    ax.plot(
        trajectory[-1, 0],
        trajectory[-1, 1],
        "bs",
        markersize=12,
        label="End",
        markeredgecolor="white",
        markeredgewidth=1.5,
    )

    ax.legend(loc="best")
    ax.set_title(
        f"{function_name.capitalize()} Function - Optimization Trajectory",
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_algorithm_comparison(
    results: dict[str, dict[str, Any]],
    metric: str = "error",
    figsize: tuple[int, int] = (12, 6),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Compare multiple algorithms across benchmark functions.

    Parameters
    ----------
    results : dict
        Nested dict: {algorithm_name: {function_name: {metrics}}}
    metric : str, default='error'
        Metric to plot ('error', 'time', 'iterations')
    figsize : tuple, default=(12, 6)
        Figure size
    save_path : str, optional
        Path to save figure

    Returns
    -------
    matplotlib.figure.Figure
        The created figure

    Examples
    --------
    >>> results = {
    ...     'SA': {'sphere': {'error': 0.01, 'time': 1.2}},
    ...     'GA': {'sphere': {'error': 0.05, 'time': 2.1}}
    ... }
    >>> fig = plot_algorithm_comparison(results, metric='error')
    >>> plt.show()
    """
    _check_matplotlib()

    # Extract data
    algorithms = list(results.keys())
    functions = set()
    for alg_results in results.values():
        functions.update(alg_results.keys())
    functions = sorted(functions)

    # Prepare data matrix
    data = []
    for alg in algorithms:
        alg_data = []
        for func in functions:
            if func in results[alg]:
                value = results[alg][func].get(metric, np.nan)
                alg_data.append(value)
            else:
                alg_data.append(np.nan)
        data.append(alg_data)

    data = np.array(data)

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Bar plot
    x = np.arange(len(functions))
    width = 0.8 / len(algorithms)

    for i, (alg, alg_data) in enumerate(zip(algorithms, data, strict=True)):
        offset = (i - len(algorithms) / 2 + 0.5) * width
        ax.bar(x + offset, alg_data, width, label=alg, alpha=0.8)

    # Formatting
    ax.set_xlabel("Function", fontsize=12)
    ax.set_ylabel(metric.capitalize(), fontsize=12)
    ax.set_title(f"Algorithm Comparison - {metric.capitalize()}", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(functions, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_benchmark_summary(
    results: list[dict[str, Any]],
    figsize: tuple[int, int] = (14, 10),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Create a comprehensive summary plot of benchmark results.

    Parameters
    ----------
    results : list of dict
        List of result dictionaries with keys: 'function', 'error', 'time'
    figsize : tuple, default=(14, 10)
        Figure size
    save_path : str, optional
        Path to save figure

    Returns
    -------
    matplotlib.figure.Figure
        The created figure with multiple subplots

    Examples
    --------
    >>> results = [
    ...     {'function': 'sphere', 'error': 0.01, 'time': 1.2},
    ...     {'function': 'ackley', 'error': 0.05, 'time': 1.5}
    ... ]
    >>> fig = plot_benchmark_summary(results)
    >>> plt.show()
    """
    _check_matplotlib()

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    functions = [r["function"] for r in results]
    errors = np.array([r.get("error", np.nan) for r in results])
    times = np.array([r.get("time", np.nan) for r in results])

    # 1. Error bar plot
    ax = axes[0, 0]
    valid_errors = errors[~np.isnan(errors)]
    if len(valid_errors) > 0:
        ax.bar(range(len(errors)), errors, alpha=0.7, color="steelblue")
        ax.set_xlabel("Function Index", fontsize=10)
        ax.set_ylabel("Error", fontsize=10)
        ax.set_title("Error per Function", fontsize=12, fontweight="bold")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    # 2. Time bar plot
    ax = axes[0, 1]
    valid_times = times[~np.isnan(times)]
    if len(valid_times) > 0:
        ax.bar(range(len(times)), times, alpha=0.7, color="coral")
        ax.set_xlabel("Function Index", fontsize=10)
        ax.set_ylabel("Time (seconds)", fontsize=10)
        ax.set_title("Computation Time per Function", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)

    # 3. Error distribution
    ax = axes[1, 0]
    if len(valid_errors) > 0:
        ax.hist(valid_errors, bins=20, alpha=0.7, color="green", edgecolor="black")
        ax.set_xlabel("Error", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title("Error Distribution", fontsize=12, fontweight="bold")
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)

    # 4. Success rate
    ax = axes[1, 1]
    if len(valid_errors) > 0:
        thresholds = [1.0, 0.1, 0.01, 0.001]
        success_rates = [(errors < t).sum() / len(errors) * 100 for t in thresholds]

        ax.bar(range(len(thresholds)), success_rates, alpha=0.7, color="purple")
        ax.set_xticks(range(len(thresholds)))
        ax.set_xticklabels([f"< {t}" for t in thresholds])
        ax.set_xlabel("Error Threshold", fontsize=10)
        ax.set_ylabel("Success Rate (%)", fontsize=10)
        ax.set_title("Success Rate by Threshold", fontsize=12, fontweight="bold")
        ax.set_ylim([0, 105])
        ax.grid(True, alpha=0.3)

        # Add values on bars
        for i, v in enumerate(success_rates):
            ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=9)

    plt.suptitle("Benchmark Results Summary", fontsize=16, fontweight="bold", y=0.995)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def save_plot(fig, filepath, formats=("png",), dpi=300):
    """
    Save plot in multiple formats.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save
    filepath : str
        Base file path (without extension)
    formats : sequence of str, default=('png',)
        File formats to save
    dpi : int, default=300
        DPI for raster formats
    """
    from pathlib import Path

    filepath = Path(filepath)
    stem = filepath.stem
    parent = filepath.parent

    for fmt in formats:
        output_file = parent / f"{stem}.{fmt}"
        if fmt in ["png", "jpg", "jpeg"]:
            fig.savefig(output_file, format=fmt, dpi=dpi, bbox_inches="tight")
        else:
            fig.savefig(output_file, format=fmt, bbox_inches="tight")


def plot_search_heatmap(
    function_name: str,
    points: np.ndarray,
    bounds: list[tuple[float, float]] | None = None,
    bins: int = 20,
    resolution: int = 50,
    figsize: tuple[int, int] = (10, 8),
    cmap: str = "viridis",
    save_path: str | None = None,
) -> plt.Figure:
    """
    Plot search heatmap showing where an algorithm searched.

    Parameters
    ----------
    function_name : str
        Name of the benchmark function
    points : ndarray
        Array of shape (n_points, 2) with visited points
    bounds : list of tuples, optional
        Custom bounds
    bins : int, default=20
        Number of bins for histogram
    resolution : int, default=50
        Resolution for contour plot
    figsize : tuple, default=(10, 8)
        Figure size
    cmap : str, default='viridis'
        Colormap name
    save_path : str, optional
        Path to save figure

    Returns
    -------
    matplotlib.figure.Figure
        The created figure
    """
    _check_matplotlib()

    points = np.asarray(points)
    if points.shape[1] != 2:
        raise ValueError(f"Points must be 2D, got shape {points.shape}")

    info = get_function_info(function_name)
    func = info["function"]

    if bounds is None:
        bounds = normalize_bounds(info["bounds"], 2)
    else:
        bounds = normalize_bounds(bounds, 2)

    x = np.linspace(bounds[0][0], bounds[0][1], resolution)
    y = np.linspace(bounds[1][0], bounds[1][1], resolution)
    X, Y = np.meshgrid(x, y)

    Z = np.zeros_like(X)
    for i in range(resolution):
        for j in range(resolution):
            try:
                Z[i, j] = func(np.array([X[i, j], Y[i, j]]))
            except:
                Z[i, j] = np.nan

    fig, ax = plt.subplots(figsize=figsize)

    contour = ax.contour(X, Y, Z, levels=20, colors="gray", alpha=0.3, linewidths=0.5)

    heatmap, xedges, yedges = np.histogram2d(
        points[:, 0],
        points[:, 1],
        bins=bins,
        range=[[bounds[0][0], bounds[0][1]], [bounds[1][0], bounds[1][1]]],
    )

    extent = (xedges[0], xedges[-1], yedges[0], yedges[-1])
    im = ax.imshow(heatmap.T, extent=extent, origin="lower", cmap=cmap, alpha=0.7)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Number of Evaluations", rotation=270, labelpad=20)

    # Reuse the same optimal-point parsing plot_function_2d/plot_function_3d rely on,
    # rather than duplicating (slightly differently, and less correctly) inline: it
    # already handles both the "list of 2D points" and "single [x, y] point" shapes,
    # and returns None for shapes that don't resolve to an explicit 2D coordinate
    # (e.g. sphere's optimal_point=[0.0], a "replicate across dims" shorthand rather
    # than a literal (x, y) pair) -- so there's nothing to plot and no legend to show.
    optimal_points = _parse_optimal_point(info.get("optimal_point"))
    if optimal_points:
        for i, opt in enumerate(optimal_points):
            ax.plot(
                opt[0],
                opt[1],
                "r*",
                markersize=20,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label="Global Optimum" if i == 0 else None,
            )

    ax.set_xlabel("x₁", fontsize=12)
    ax.set_ylabel("x₂", fontsize=12)
    ax.set_title(
        f"{function_name.capitalize()} Function - Search Heatmap\n{len(points)} evaluations",
        fontsize=14,
        fontweight="bold",
    )
    if optimal_points:
        ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        save_plot(fig, save_path)

    return fig


def batch_plot_functions(
    function_names: list[str],
    plot_types: Sequence[str] = ("2d", "3d"),
    output_dir: str = "plots",
    formats: Sequence[str] = ("png",),
    **plot_kwargs,
) -> dict[str, list[str]]:
    """
    Generate multiple plots at once.

    Parameters
    ----------
    function_names : list of str
        List of function names to plot
    plot_types : sequence of str, default=('2d', '3d')
        Types of plots to generate
    output_dir : str, default='plots'
        Output directory for plots
    formats : sequence of str, default=('png',)
        File formats to save
    **plot_kwargs
        Additional arguments passed to plotting functions

    Returns
    -------
    dict
        Dictionary mapping function names to lists of saved file paths
    """
    _check_matplotlib()
    from pathlib import Path

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    saved_files = {}

    print(f"Generating plots for {len(function_names)} functions...")
    print(f"Plot types: {list(plot_types)}")
    print(f"Formats: {list(formats)}")
    print(f"Output directory: {output_dir}")
    print("-" * 60)

    for func_name in function_names:
        func_files = []

        for plot_type in plot_types:
            if plot_type == "2d":
                fig = plot_function_2d(func_name, **plot_kwargs)
                base_name = output_path / f"{func_name}_2d"
            elif plot_type == "3d":
                fig = plot_function_3d(func_name, **plot_kwargs)
                base_name = output_path / f"{func_name}_3d"
            else:
                print(f"Unknown plot type: {plot_type}, skipping...")
                continue

            for fmt in formats:
                output_file = f"{base_name}.{fmt}"
                if fmt in ["png", "jpg", "jpeg"]:
                    plt.savefig(output_file, format=fmt, dpi=300, bbox_inches="tight")
                else:
                    plt.savefig(output_file, format=fmt, bbox_inches="tight")
                func_files.append(output_file)
                print(f"Saved: {output_file}")

            plt.close(fig)

        saved_files[func_name] = func_files

    print("-" * 60)
    print(f"Generated {sum(len(f) for f in saved_files.values())} plots total")

    return saved_files


def animate_trajectory_2d(
    function_name: str,
    trajectory: np.ndarray,
    bounds: list[tuple[float, float]] | None = None,
    resolution: int = 50,
    figsize: tuple[int, int] = (10, 8),
    cmap: str = "viridis",
    save_path: str | None = None,
    fps: int = 10,
    interval: int = 200,
):
    """
    Create an animated GIF of the optimization trajectory.

    Parameters
    ----------
    function_name : str
        Name of the benchmark function
    trajectory : ndarray
        Array of shape (n_points, 2) with optimization trajectory
    bounds : list of tuples, optional
        Custom bounds
    resolution : int, default=50
        Resolution for contour plot
    figsize : tuple, default=(10, 8)
        Figure size
    cmap : str, default='viridis'
        Colormap name
    save_path : str, optional
        Path to save animation (should end in .gif or .mp4)
    fps : int, default=10
        Frames per second
    interval : int, default=200
        Delay between frames in milliseconds

    Returns
    -------
    matplotlib.animation.FuncAnimation
        The animation object
    """
    _check_matplotlib()

    from matplotlib.animation import FuncAnimation, PillowWriter

    trajectory = np.asarray(trajectory)
    if trajectory.shape[1] != 2:
        raise ValueError(f"Trajectory must be 2D, got shape {trajectory.shape}")

    # Initialize plot with base contour
    fig = plot_function_2d(
        function_name, bounds, resolution, show_optimum=True, figsize=figsize, cmap=cmap
    )
    ax = fig.axes[0]
    ax.set_title(
        f"{function_name.capitalize()} Function - Optimization Animation",
        fontsize=14,
        fontweight="bold",
    )

    # Initialize empty trajectory line and point
    (line,) = ax.plot([], [], "wo-", linewidth=2, markersize=4, alpha=0.7)
    (point,) = ax.plot([], [], "ro", markersize=10, markeredgecolor="white", markeredgewidth=1.5)

    # Initialize text for iteration count
    iter_text = ax.text(
        0.02,
        0.95,
        "",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        bbox=dict(facecolor="white", alpha=0.7),
    )

    def init():
        line.set_data([], [])
        point.set_data([], [])
        iter_text.set_text("")
        return line, point, iter_text

    def update(frame):
        # Update path up to current frame
        current_path = trajectory[: frame + 1]
        line.set_data(current_path[:, 0], current_path[:, 1])

        # Update current point
        point.set_data([trajectory[frame, 0]], [trajectory[frame, 1]])

        # Update iteration count
        iter_text.set_text(f"Iteration: {frame}")

        return line, point, iter_text

    # Create animation
    anim = FuncAnimation(
        fig, update, frames=len(trajectory), init_func=init, blit=True, interval=interval
    )

    if save_path:
        if save_path.lower().endswith(".gif"):
            writer = PillowWriter(fps=fps)
            anim.save(save_path, writer=writer)
        elif save_path.lower().endswith(".mp4"):
            # Requires ffmpeg
            try:
                anim.save(save_path, fps=fps, extra_args=["-vcodec", "libx264"])
            except Exception as e:
                print(f"Failed to save MP4 (check ffmpeg installation): {e}")
        else:
            print(f"Warning: Unknown animation format for {save_path}. Saving as GIF.")
            writer = PillowWriter(fps=fps)
            anim.save(str(save_path) + ".gif", writer=writer)

    return anim


# ---------------------------------------------------------------------------
# Benchmark analysis plots (performance profiles, data profiles, runtime ECDFs)
# ---------------------------------------------------------------------------

# Okabe & Ito (2008) colorblind-safe categorical palette, paired with distinct
# line styles so curves stay distinguishable in grayscale print.
_SOLVER_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
_SOLVER_STYLES = ["-", "--", "-.", ":"]


def _plot_step_curves(
    x: np.ndarray,
    curves: dict[str, np.ndarray],
    xlabel: str,
    ylabel: str,
    title: str,
    log_x: bool,
    figsize: tuple[int, int],
    save_path: str | None,
) -> plt.Figure:
    _check_matplotlib()
    fig, ax = plt.subplots(figsize=figsize)
    x = np.asarray(x, dtype=float)
    for i, (name, y) in enumerate(curves.items()):
        ax.step(
            x,
            np.asarray(y, dtype=float),
            where="post",
            label=name,
            color=_SOLVER_COLORS[i % len(_SOLVER_COLORS)],
            linestyle=_SOLVER_STYLES[(i // len(_SOLVER_COLORS)) % len(_SOLVER_STYLES)],
            linewidth=2,
        )
    if log_x:
        ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    if curves:
        ax.legend(fontsize=10, loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_performance_profile(
    taus: np.ndarray,
    profiles: dict[str, np.ndarray],
    log_scale: bool = True,
    title: str = "Performance Profile",
    figsize: tuple[int, int] = (10, 6),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Plot Dolan–Moré performance profiles.

    Parameters
    ----------
    taus, profiles
        Output of :func:`bananabench.analysis.performance_profile` (or
        ``performance_profile_from_runners``).
    log_scale : bool, default=True
        Log-scale the ratio axis, the usual presentation (Dolan & Moré 2002).
    title, figsize, save_path
        As for the other plotting functions.

    Returns
    -------
    matplotlib.figure.Figure
    """
    return _plot_step_curves(
        taus,
        profiles,
        xlabel="Performance ratio τ (cost / best cost)",
        ylabel="Fraction of problems",
        title=title,
        log_x=log_scale,
        figsize=figsize,
        save_path=save_path,
    )


def plot_data_profile(
    alphas: np.ndarray,
    profiles: dict[str, np.ndarray],
    tau: float | None = None,
    title: str | None = None,
    figsize: tuple[int, int] = (10, 6),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Plot Moré–Wild data profiles.

    Parameters
    ----------
    alphas, profiles
        Output of :func:`bananabench.analysis.data_profile`.
    tau : float, optional
        Accuracy level used, shown in the default title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if title is None:
        title = "Data Profile" + (f" (τ = {tau:g})" if tau is not None else "")
    return _plot_step_curves(
        alphas,
        profiles,
        xlabel="Budget α (simplex gradients, n + 1 evaluations each)",
        ylabel="Fraction of problems solved",
        title=title,
        log_x=False,
        figsize=figsize,
        save_path=save_path,
    )


def plot_runtime_ecdf(
    budgets: np.ndarray,
    ecdfs: dict[str, np.ndarray],
    per_dimension: bool = True,
    title: str = "Runtime ECDF",
    figsize: tuple[int, int] = (10, 6),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Plot COCO-style runtime ECDFs on a log budget axis.

    Parameters
    ----------
    budgets, ecdfs
        Output of :func:`bananabench.analysis.runtime_ecdf`.
    per_dimension : bool, default=True
        Label the x-axis as evaluations per dimension (pass ``False`` when the
        ECDF was computed without ``dims``).

    Returns
    -------
    matplotlib.figure.Figure
    """
    xlabel = "Evaluations / dimension" if per_dimension else "Evaluations"
    return _plot_step_curves(
        budgets,
        ecdfs,
        xlabel=f"{xlabel} (log scale)",
        ylabel="Fraction of (problem, target) pairs",
        title=title,
        log_x=True,
        figsize=figsize,
        save_path=save_path,
    )


def plot_fixed_budget(
    table: dict[str, dict[str, Any]],
    quantile_band: tuple[float, float] | None = (0.25, 0.75),
    log_x: bool = True,
    log_y: bool = True,
    title: str = "Fixed-budget results",
    ylabel: str = "Error (best - known minimum)",
    figsize: tuple[int, int] = (10, 6),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Plot fixed-budget curves: the median best-so-far error per budget, one line per algorithm,
    with a shaded quantile band.

    Parameters
    ----------
    table : dict
        Output of :func:`bananabench.analysis.fixed_budget_from_runners`, or any
        ``{name: fixed_budget(...) result}`` dict.
    quantile_band : (float, float) or None, default=(0.25, 0.75)
        Quantiles to shade between. Both must be among the quantiles the table was computed
        with. ``None`` draws no band.
    log_x, log_y : bool, default=True
        Logarithmic axes. With ``log_y``, values ``<= 0`` (runs that hit the minimum exactly)
        are drawn at the smallest positive value present, so they stay visible.
    title, ylabel : str
    figsize : tuple, default=(10, 6)
    save_path : str, optional

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        If ``quantile_band`` asks for a quantile the table doesn't have.
    """
    _check_matplotlib()
    fig, ax = plt.subplots(figsize=figsize)
    curves: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]] = []
    for name, result in table.items():
        quantiles = result["quantiles"]
        median = quantiles.get(0.5)
        if median is None:
            median = result["mean"]
        band = None
        if quantile_band is not None:
            missing = [q for q in quantile_band if float(q) not in quantiles]
            if missing:
                raise ValueError(
                    f"{name!r} has no {missing} quantile; recompute with those quantiles or pass "
                    "quantile_band=None."
                )
            band = np.vstack([quantiles[float(q)] for q in quantile_band])
        curves.append((name, np.asarray(result["budgets"], float), np.asarray(median), band))

    floor = None
    if log_y:
        positive = [
            v[np.isfinite(v) & (v > 0)]
            for _, _, m, b in curves
            for v in ([m] if b is None else [m, b.ravel()])
        ]
        positive_values = np.concatenate(positive) if positive else np.array([])
        floor = float(positive_values.min()) if positive_values.size else 1.0

    for i, (name, budgets, median, band) in enumerate(curves):
        color = _SOLVER_COLORS[i % len(_SOLVER_COLORS)]
        linestyle = _SOLVER_STYLES[(i // len(_SOLVER_COLORS)) % len(_SOLVER_STYLES)]
        if floor is not None:
            # Lift only zeros and negatives onto the log axis. NaN (no run evaluated yet)
            # stays NaN, so it's left blank instead of drawn as the best error.
            median = np.where(np.isnan(median) | (median > 0), median, floor)
            band = None if band is None else np.where(np.isnan(band) | (band > 0), band, floor)
        ax.step(budgets, median, where="post", label=name, color=color, linestyle=linestyle, lw=2)
        if band is not None:
            ax.fill_between(budgets, band[0], band[1], step="post", color=color, alpha=0.15)
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("Evaluations" + (" (log scale)" if log_x else ""), fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    if curves:
        ax.legend(fontsize=10, loc="upper right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
