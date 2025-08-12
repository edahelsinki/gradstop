import numpy as np
import jax.numpy as jnp


def get_grad_disparity(loss_values, jac, n_batch=5):
    """
    Calculate the gradient disparity statistic as described in
    paper: https://arxiv.org/pdf/2107.06665
    code: https://github.com/mahf93/disparity_early_stopping/blob/main/experiments.py
    :param loss_values: loss values for each sample, shape (n,)
    :param jac: jacobian of the loss function, shape (n, p)
    :param n_batch: number of batches to split the data into
    :return: statistics values
    """
    # loss values are used to normalize the gradients
    # jac is the jacobian of the loss function
    n = len(loss_values)
    batch_size = n // n_batch

    # get the gradients for each batch
    batch_grads = []
    for i in range(n_batch):
        start = i * batch_size
        end = (i + 1) * batch_size if i < n_batch - 1 else n

        # calculate loss std for normalization
        loss_std = jnp.std(loss_values[start:end])
        if loss_std == 0:
            loss_std = 1e-8

        # get the gradients for this batch
        grads = jnp.mean(jac[start:end, :] / loss_std, axis=0)
        batch_grads.append(grads)

    cnt = 0
    avg_grad_dis = 0
    batch_grads = jnp.array(batch_grads)

    # now compute the pairwise \ell_2 norm distance
    for i in range(n_batch):
        for j in range(n_batch):
            if i < j:
                grads1 = batch_grads[i]
                grads2 = batch_grads[j]
                gd = jnp.linalg.norm(grads1 - grads2)
                avg_grad_dis += gd
                cnt += 1

    avg_grad_dis /= cnt

    return avg_grad_dis


def get_eb_stats(jac: jnp.ndarray):
    """
    Calculate Evidence-Based stopping criteria as described in
    paper: https://arxiv.org/pdf/1703.09580
    :param jac: jacobian of the loss function, shape (n, p)
    :return: statistics values
    """
    # n and p = M and D (in EB paper notations)
    M, D = jac.shape

    squared_grad = jac.mean(axis=0)**2  # shape (D,)
    var = jac.var(axis=0)  # shape (D,)

    # add small jitter if var = 0
    var = jnp.where(var == 0, 1e-8, var)

    eb = 1. - M / D * jnp.sum(squared_grad / var)
    return eb


def get_gsnr_stats(jac: jnp.ndarray):
    """
    Calculate Gradient Signal-to-Noise Ratio (GSNR) as described in
    paper: https://arxiv.org/pdf/2001.07384
    :param jac: jacobian of the loss function, shape (n, p)
    :return: statistics values
    """
    grad_mean = jac.mean(axis=0)  # shape (p,)
    grad_var = jac.var(axis=0)
    grad_var = jnp.where(grad_var == 0, 1e-8, grad_var)  # avoid division by zero
    gsnr = jnp.mean(grad_mean**2 / grad_var)
    return gsnr


def get_sign_stats(jac: jnp.ndarray):
    """
    Calculate the sign statistics as described in
    paper: https://arxiv.org/pdf/1901.09491
    :param jac: jacobian of the loss function, shape (n, p)
    :return: statistics values
    """
    prod = jac @ jac.T
    signs = jnp.sign(prod)
    sign = jnp.mean(signs)  # (n, p)
    return sign


def get_cos_stats(jac: jnp.ndarray):
    """
    Calculate the cosine similarity of the gradients as described in
    paper https://arxiv.org/pdf/1901.09491
    :param jac: jacobian of the loss function, shape (n, p)
    :return: statistics values
    """
    norm_jac = jac / jnp.linalg.norm(jac, axis=1, keepdims=True)
    prod = norm_jac @ norm_jac.T
    cos = jnp.mean(prod)
    return cos


def find_decreasing_stopping(stats, patience=5):
    """
    Find the stopping point for gradient descent based on the statistics decrease.
    :param stats: statistics values
    :param patience: number of decreases in the statistics to wait for before stopping
    :return: the index for stopping
    """
    diff = np.diff(stats)
    increase_indices = np.where(diff < 0)[0]  # these are relative to diff, so +1 for arr
    if len(increase_indices) >= patience:
        return increase_indices[patience - 1] + 1  # +1 because diff is arr[1:] - arr[:-1]
    else:
        return -1


def find_eb_stopping(ebs):
    """
    Find the stopping point for gradient descent based on the Evidence-Based statistics, which is
    the last index where the value of the statistics is positive. If the value is negative, we stop.
    :param ebs: statistics values for Evidence-Based stopping
    :return: the index for stopping
    """
    eb_idx = np.where(ebs > 0)[0]

    if len(eb_idx) > 0:
        return eb_idx[0]
    else:
        return -1  # if there are no positive values, we stop at the end


def find_gd_stopping(gds, patience=5):
    """
    Find the stopping point for gradient descent based on the gradient disparity statistics.
    The stopping point is the index where the gradient disparity has increased with `patience` number of increases.
    :param gds:
    :param patience: number of increases in the statistics to wait for before stopping
    :return: the index for stopping
    """
    diff = np.diff(gds)
    increase_indices = np.where(diff > 0)[0]  # these are relative to diff, so +1 for arr
    if len(increase_indices) >= patience:
        return increase_indices[patience - 1] + 1  # +1 because diff is arr[1:] - arr[:-1]
    else:
        return -1
