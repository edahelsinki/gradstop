"""Calculate statistics for the distribution of gradients."""

import scipy
import jax
import jax.numpy as jnp
from functools import partial
import seaborn as sns
from typing import Union, Tuple, Dict


@partial(jax.jit, static_argnums=(1, 2, 3))
def credible_value(jacobian: jnp.ndarray, n: int, p: int, eps = None) -> tuple[float, float]:
    if eps is not None and isinstance(eps, str) and eps.lower() == "oas":
        fp, p = credible_value_oas(jacobian, n, p)
    else:
        fp, p = credible_value_eps(jacobian, n, p, eps)

    return fp, p

@partial(jax.jit, static_argnums=(1, 2))
def credible_value_eps(jacobian: jnp.ndarray, n: int, p: int, eps: float = None) -> tuple[float, float]:
    """Calculate the z statistics (t2 in the code) and p-value using jax.

    - Updated to match the manuscript.
    - Slightly more numerically robust.

    Args:
        jacobian: Flattened (=not a jax tree) Jacobian matrix [n x p].

    Returns:
        z statistics and p-value.
    """
    muh = jnp.mean(jacobian, axis=0)
    L = jacobian - muh[None, :]
    sigma2 = jnp.mean(L**2) if eps is None else eps

    if n < p:
        Lm = L @ muh
        U = jnp.linalg.solve(jnp.identity(n) * sigma2 + L @ L.T, Lm)
        t2_0u = (jnp.dot(muh, muh) - jnp.dot(Lm, U)) / sigma2
    else:
        Sigma = L.T @ L
        sigma2 = jnp.trace(Sigma) / (n * p) if eps is None else eps
        U1 = Sigma + sigma2 * jnp.identity(p)
        t2_0u = jnp.dot(muh, jnp.linalg.solve(U1, muh))

    coeff = n * n
    fp = t2_0u * coeff
    cdf_value = jax.scipy.stats.chi2.cdf(fp, p)

    return fp, 1.0 - cdf_value


def compute_oas_params(L, n, p):
    trS = jnp.sum(L ** 2) / n  # jnp.trace(S_emp)
    if n < p:
        LL = L @ L.T
    else:
        LL = L.T @ L

    trS2 = jnp.sum(LL ** 2) / (n ** 2)  # jnp.sum(S_emp ** 2)

    denom = (n + 1 - 2/p) * (trS2 - (trS ** 2) / p)
    lambda_val = jnp.where(
        denom > 0,
        ((1 - 2/p) * trS2 + trS ** 2) / denom,
        0.0
    )
    lambda_val = jnp.clip(lambda_val, 0.0, 1.0)

    return lambda_val, LL, trS


@partial(jax.jit, static_argnums=(1, 2))
def credible_value_oas(jacobian: jnp.ndarray, n: int, p: int) -> tuple[float, float]:
    """Calculate the z statistics (t2 in the code) and p-value using jax and adding OAS parameter.

    - Updated to match the manuscript.
    - Slightly more numerically robust.

    Args:
        jacobian: Flattened (=not a jax tree) Jacobian matrix [n x p].

    Returns:
        z statistics and p-value.
    """
    muh = jnp.mean(jacobian, axis=0)
    L = jacobian - muh[None, :]

    lambda_val, LL, trS = compute_oas_params(L, n, p)

    if n < p:
        Lm = L @ muh
        a = lambda_val * (trS / p)  # scalar factor
        a_inv = jnp.where(a > 0, 1.0 / a, 0.0)  # safe inverse
        U = jnp.linalg.solve(jnp.identity(n) * a * n / (1 - lambda_val) + LL, Lm)
        t2_0u = jnp.dot(muh, muh) - jnp.dot(Lm, U)
        t2_0u = a_inv * t2_0u
    else:
        F = (trS / p) * jnp.eye(p)
        S_emp = LL / n
        S_oas = lambda_val * F + (1 - lambda_val) * S_emp
        t2_0u = jnp.dot(muh, jnp.linalg.solve(S_oas, muh))

    fp = n * t2_0u
    cdf_value = jax.scipy.stats.chi2.cdf(fp, p)

    return fp, 1.0 - cdf_value


def batched_average(batch_size, fn, *data):
    """Calculate batched mean."""
    n = len(data[0])
    if n <= batch_size:
        return jnp.mean(fn(*data))
    return sum(
        jnp.sum(fn(*tuple(x[b : b + batch_size] for x in data))) / n
        for b in range(0, n, batch_size)
    )


def split_final_dense_layer(params):
    """Split final dense layer from Flax Linen param tree."""
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    return [v for (p, v) in leaves if "Dense_1" in (k.key for k in p)]


def merge_final_dense_layer(transfer, params):
    """Merge transfer parameters (final dense layer) to params."""
    leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    it = iter(transfer)
    leaves = [next(it) if "Dense_1" in (k.key for k in p) else v for (p, v) in leaves]
    return jax.tree_util.tree_unflatten(treedef, leaves)


def flat_jacobian(fn, *args):
    """Calculate the Jacobian and return it as a jnp.array."""
    jacobian = jax.jacrev(fn)(*args)
    flat_jac = jax.tree_util.tree_map(
        lambda x: jnp.reshape(x, (x.shape[0], -1)), jacobian
    )
    flat_jac = jax.tree_util.tree_flatten(flat_jac)[0]
    return jnp.hstack(flat_jac)


def paper_theme(
    width: float = 1.0,
    aspect: float = 1.0,
    cols: int = 1,
    rows: int = 1,
    page_width: float = 347.0,
    figsize: bool = False,  # return figsize instead of dict
) -> Union[Dict[str, float], Tuple[float, float]]:
    """Set theme and sizes for plots added to papers.

    Usage:
        sns.relplot(..., **paper_theme(...))
        plt.subplots(..., figsize=paper_theme(..., figsize=True))

    Args:
        width: Fraction of page width. Defaults to 1.0.
        aspect: Aspect ratio of plots. Defaults to 1.0.
        cols: Number of columns in plot. Defaults to 1.
        rows: Number of rows in plot. Defaults to 1.
        page_width: Page width in points. Defaults to 347.0.
        figsize: Return figsize instead of dict (for use with bare pyplot figures). Defaults to False.

    Returns:
        The size.
    """
    if width == 1.0:
        width = 0.99
    scale = page_width / 72.27  # from points to inches
    size = (width * scale, width / cols * rows / aspect * scale)
    sns.set_theme(
        context={k: v *0.9 for k, v in sns.plotting_context("paper").items()},
        style=sns.axes_style("ticks"),
        palette="bright",
        rc={
            "figure.figsize": size,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 1e-8,
            "font.size": 11,  # Adjust this value as needed for the final text size
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.title_fontsize": 9,
            "xtick.major.size": 3,  # Shorter tick marks
            "xtick.major.pad": 2,  # Reduced padding for x-axis
            "ytick.major.size": 2,
            "ytick.major.pad": -1,  # Reduced padding for y-axis
        },
    )
    if figsize:
        return size
    else:
        return dict(height=width * scale / cols * aspect, aspect=aspect)
