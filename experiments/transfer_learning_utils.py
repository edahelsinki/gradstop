import sys
from glob import glob
from pathlib import Path
from timeit import default_timer as timer
import h5py

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import numpy as onp
import polars as pl
import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
import matplotlib.ticker as ticker

import data
import utils
import models
from functools import partial

from baselines_utils import get_grad_disparity, get_eb_stats, get_gsnr_stats, get_sign_stats, get_cos_stats
from baselines_utils import find_gd_stopping, find_eb_stopping, find_decreasing_stopping


try:
    from experiments.utils import credible_value
except:  # noqa: E722
    from utils import credible_value

RESULTS_ROOT = Path(__file__).parent / "results" / "transfer"


def get_data():
    return {
        "FashionMNIST": partial(
            data.get_fashion_mnist_transfer, transfer_classes=[8, 9]
        ),
        "CIFAR10": partial(data.get_cifar10, transfer_classes=[3, 8]),
        "MNIST": data.get_emnist_transfer,
    }


def get_model(dataset_name):
    match dataset_name:
        case "CIFAR10":
            return models.CNN32_10()
        case "FashionMNIST":
            return models.CNN28_10()
        case "MNIST":
            return models.CNN28_5()


def get_functions(model: nn.Module, optimizer: optax.GradientTransformation):
    @jax.jit
    def lossv(params, x, y):
        # use label smoothing
        logits = model.apply(params, x)
        labels = jnp.identity(logits.shape[1]) * 0.9 + 0.1 / logits.shape[1]
        labels = labels[y.ravel()]
        return optax.losses.softmax_cross_entropy(logits, labels)

    def loss(params, x, y):
        return jnp.mean(lossv(params, x, y))

    @jax.jit
    def accuracyv(params, x, y):
        logits = model.apply(params, x)
        yhat = jnp.argmax(logits, 1)
        return yhat == y

    @jax.jit
    def train_step(params, state, batch):
        grads = jax.grad(loss)(params, *batch)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state

    return train_step, lossv, accuracyv


def train_model(
    job,
    model,
    optim,
    train_base,
    test_base,
    path_train,
    rng,
    epochs=40,
    batch_size=256,
    eps=None,
):
    n_train = len(train_base[0])
    train_step, lossv, accv = get_functions(model, optim)
    (rng, seed, *epochs) = jax.random.split(rng, epochs + 2)
    params = model.init(seed, train_base[0][:10])
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    num_output_bias = [len(v) for (p, v) in leaves if "Dense_1" in (k.key for k in p)][0]

    state = optim.init(params)
    metrics = []
    time = timer()
    for e, seed in enumerate(epochs):
        shuffle = jax.random.permutation(seed, n_train)
        batches = jnp.reshape(
            shuffle[: n_train // batch_size * batch_size],
            (n_train // batch_size, batch_size),
        )
        for batch in batches:
            params, state = train_step(
                params, state, tuple(x[batch] for x in train_base)
            )
        # Calculate a partial z statistics (t2 in the code) and pvalue on a part of the data
        jac = utils.flat_jacobian(
            lambda transfer: lossv(
                utils.merge_final_dense_layer(transfer, params),
                *(x[::40] for x in train_base),
            ),
            utils.split_final_dense_layer(params),
        )
        (t2, pv) = credible_value(jac, jac.shape[0], jac.shape[1], eps)
        bias_jac = jac[:, :num_output_bias]
        (t2_bias, pv_bias) = credible_value(
            bias_jac, bias_jac.shape[0], bias_jac.shape[1], eps
        )
        weight_jac = jac[:, num_output_bias:]
        (t2_weight, pv_weight) = credible_value(
            weight_jac, weight_jac.shape[0], weight_jac.shape[1], eps
        )
        stats = {
            "job": job,
            "epoch": e + 1,
            "loss_train": metric(lossv, params, train_base, batch_size),
            "loss_test": metric(lossv, params, test_base, batch_size),
            "accuracy_train": metric(accv, params, train_base, batch_size),
            "accuracy_test": metric(accv, params, test_base, batch_size),
            "time": timer() - time,
            "t2": float(t2),
            "t2_bias": float(t2_bias),
            "t2_weight": float(t2_weight),
            "pvalue": float(pv),
            "pvalue_bias": float(pv_bias),
            "pvalue_weight": float(pv_weight),
        }
        print(" ", {k: round(v, 3) for k, v in stats.items()}, flush=True)
        metrics.append(stats)
        pl.DataFrame(metrics).with_columns(
            *(
                pl.col(k).cast(pl.Float32)
                for k, v in stats.items()
                if isinstance(v, float)
            )
        ).write_csv(path_train)
    return params


def transfer_learning(
    job,
    model,
    params,
    optim,
    train_base,
    train_transfer,
    test_transfer,
    path_transfer,
    rng,
    transfer_sizes,
    validation=False,
    validation_size=0.2,
    transfer_steps=200,
    transfer_metrics=20,
    eps=None,
    aux_path=None
):
    n_transfer = len(train_transfer[0])
    metrics = []
    train_step, lossv, accv = get_functions(model, optim)
    (rng, *seeds) = jax.random.split(rng, 1 + len(transfer_sizes))
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    num_output_bias = [len(v) for (p, v) in leaves if "Dense_1" in (k.key for k in p)][0]

    if aux_path is not None and not aux_path.exists():
        aux_path.mkdir(parents=True, exist_ok=True)

    for size, seed in zip(transfer_sizes, seeds):
        sel = onp.random.default_rng(42 + job + size).choice(n_transfer, size, False)
        if validation:
            n_validation = int(size * validation_size)
            train = tuple(x[sel[n_validation:]] for x in train_transfer)
            validation_set = tuple(x[sel[:n_validation]] for x in train_transfer)
        else:
            train = tuple(x[sel] for x in train_transfer)
        batch_size = size if validation else int(size * validation_size)
        params2 = utils.split_final_dense_layer(model.init(seed, train_base[0][:10]))
        params2 = utils.merge_final_dense_layer(params2, params)
        state2 = optim.init(params2)
        time = timer()
        for i in range(transfer_steps):
            params2, state2 = train_step(params2, state2, train)
            if (i + 1) % (transfer_steps // transfer_metrics) == 0:
                jac = utils.flat_jacobian(
                    lambda transfer: lossv(
                        utils.merge_final_dense_layer(transfer, params2), *train
                    ),
                    utils.split_final_dense_layer(params2),
                )
                (t2, pv) = credible_value(jac, jac.shape[0], jac.shape[1], eps)
                bias_jac = jac[:, :num_output_bias]
                (t2_bias, pv_bias) = credible_value(
                    bias_jac, bias_jac.shape[0], bias_jac.shape[1], eps
                )
                weight_jac = jac[:, num_output_bias:]
                (t2_weight, pv_weight) = credible_value(
                    weight_jac, weight_jac.shape[0], weight_jac.shape[1], eps
                )
                L = jac - jnp.mean(jac, axis=0, keepdims=True)
                sigma2 = jnp.mean(L**2)
                sigma2_bias = jnp.mean(L[:, :num_output_bias] ** 2)
                sigma2_weight = jnp.mean(L[:, num_output_bias:] ** 2)

                # save grad disparity
                loss_values = lossv(params2, *train)
                grad_disp = get_grad_disparity(loss_values, jac)

                # save EB stats
                eb_value = get_eb_stats(jac)

                # save gsnr stats
                gsnr_value = get_gsnr_stats(jac)

                # save sign stats
                sign_value = get_sign_stats(jac)

                # save cos stats
                cos_value = get_cos_stats(jac)

                stats = {
                    "job": job,
                    "n": size,
                    "step": i + 1,
                    "loss_train": metric(lossv, params2, train, batch_size=batch_size),
                    "loss_test": metric(
                        lossv, params2, test_transfer, batch_size=batch_size
                    ),
                    "accuracy_train": metric(
                        accv, params2, train, batch_size=batch_size
                    ),
                    "accuracy_test": metric(
                        accv, params2, test_transfer, batch_size=batch_size
                    ),
                    "t2": float(t2),
                    "t2_bias": float(t2_bias),
                    "t2_weight": float(t2_weight),
                    "pvalue": float(pv),
                    "pvalue_bias": float(pv_bias),
                    "pvalue_weight": float(pv_weight),
                    "sigma2": float(sigma2),
                    "sigma2_bias": float(sigma2_bias),
                    "sigma2_weight": float(sigma2_weight),
                    "time": timer() - time,
                    "grad_disp": float(grad_disp),
                    "eb_value": float(eb_value),
                    "gsnr_value": float(gsnr_value),
                    "sign_value": float(sign_value),
                    "cos_value": float(cos_value)
                }

                if validation:
                    stats["loss_validation"] = metric(
                        lossv, params2, validation_set, batch_size=batch_size
                    )
                    stats["accuracy_validation"] = metric(
                        accv, params2, validation_set, batch_size=batch_size
                    )

                metrics.append(stats)

                if aux_path is not None:
                    # save jacobian and loss values to separate files
                    jacobian_path = aux_path / f"jacobian_{job}_{size}.h5py"
                    loss_values_path = aux_path / f"loss_values_{job}_{size}.h5py"

                    with h5py.File(jacobian_path, 'a') as f:
                        f.create_dataset(f"jacobian_{i+1}", data=np.array(jac))
                    with h5py.File(loss_values_path, 'a') as f:
                        f.create_dataset(f"loss_{i+1}", data=np.array(loss_values))

        print(" ", {k: round(v, 3) for k, v in stats.items()}, flush=True)
        pl.DataFrame(metrics).with_columns(
            *(
                pl.col(k).cast(pl.Float32)
                for k, v in stats.items()
                if isinstance(v, float)
            )
        ).write_parquet(path_transfer)


def metric(fn, params, data, batch_size):
    return float(
        utils.batched_average(batch_size, lambda *data: fn(params, *data), *data)
    )


def get_noisy_labels(noise_prob, train_transfer, verbose=False):
    train_transfer_labels = train_transfer[1]

    if verbose:
        train_transfer_labels_cp = train_transfer_labels.copy()

    # select noisy indices at random
    num_noisy_labels = int(noise_prob * len(train_transfer_labels))
    key = jax.random.PRNGKey(0)
    shuffled_indices = jax.random.permutation(key, len(train_transfer_labels))
    noisy_indices = shuffled_indices[:num_noisy_labels]

    ## add noisy labels
    unique_classes = jnp.unique(train_transfer_labels)

    def get_different_label(original_label, subkey):
        valid_choices = unique_classes[unique_classes != original_label]
        rand_idx = jax.random.randint(subkey, (1,), 0, len(valid_choices))
        return valid_choices[rand_idx][0]

    rand_labels = []
    for label in train_transfer_labels[noisy_indices]:
        key, subkey = jax.random.split(key)
        rand_labels.append(get_different_label(label, subkey))

    rand_labels = jnp.array(rand_labels)
    noisy_transfer_labels = train_transfer_labels
    noisy_transfer_labels[noisy_indices] = rand_labels
    train_transfer = (train_transfer[0], noisy_transfer_labels)

    if verbose:
        # compute actual percentage of noisy labels
        actual_noise = jnp.mean(train_transfer_labels_cp != noisy_transfer_labels)
        print(f"Percentage of noisy labels: {actual_noise}")

        # check that the distribution of classes is roughly the same
        print("Original distribution of classes:")
        print(jnp.unique(train_transfer_labels_cp, return_counts=True))
        print("Noisy distribution of classes:")
        print(jnp.unique(noisy_transfer_labels, return_counts=True))

    return train_transfer


def get_ds_folder_name(dataset_name, noise_prob=None, epsilon=None):
    noise_id = ""
    eps_id = ""
    if noise_prob is not None:
        if isinstance(noise_prob, float):
            noise_id = f"_noise_{noise_prob}" if noise_prob > 0.0 else ""
        elif isinstance(noise_prob, list):
            noise_id = f"_noise_list"
        else:
            noise_id = ""

    if epsilon is not None:
        if isinstance(epsilon, float):
            eps_id = f"_eps_{epsilon}" if epsilon > 0.0 else ""
        elif isinstance(epsilon, list):
            eps_id = f"_eps_list"
        elif isinstance(epsilon, str):
            eps_id = f"_eps_{epsilon}"
        else:
            eps_id = ""

    dataset_name_folder = f'{dataset_name}{noise_id}{eps_id}'
    return dataset_name_folder


def get_df_total_eps_noise(df_transfer, df_validation, noise_prob=None, eps=None, df_total_current=None,
                           use_det=False, add_all_baselines=False):
    df_total = df_transfer.filter(df_transfer["step"] == 1000)
    df_total = df_total.with_columns(pl.lit("End of Training").alias("Method"))
    df_total = df_total[["dataset", "job", "n", "loss_test", "accuracy_test", "Method"]]
    df_val_tot = pd.DataFrame()
    for name, gdf in df_validation.group_by(["dataset", "job", "n"]):
        dataset, job_id, n = name
        min_test_loss = gdf["loss_test"][gdf["loss_validation"].arg_min()]
        min_test_acc = gdf["accuracy_test"][gdf["loss_validation"].arg_min()]
        res = dict(
            dataset=dataset,
            job=job_id,
            n=n,
            loss_test=min_test_loss,
            accuracy_test=min_test_acc,
            Method="Validation",
        )
        df_val_tot = pd.concat((df_val_tot, pd.DataFrame([res])), ignore_index=True)
    df_val_tot = pl.from_pandas(df_val_tot)
    df_total = pl.concat((df_total, df_val_tot), how="vertical_relaxed")
    df_p_tot = pd.DataFrame()
    for name, gdf in df_transfer.group_by(["dataset", "job", "n"]):
        dataset, job_id, n = name
        p_vals = gdf["pvalue"].to_numpy()
        test_losses = gdf["loss_test"].to_numpy()
        test_accs = gdf["accuracy_test"].to_numpy()

        if use_det:
            threshold = 0.9
            det_indices = np.where(p_vals > threshold)[0]
            idx = -1 if len(det_indices) == 0 else det_indices[0]

            res_det = dict(
                dataset=dataset,
                job=job_id,
                n=n,
                loss_test=test_losses[idx],
                accuracy_test=test_accs[idx],
                Method="Ours (det)",
            )
            df_p_tot = pd.concat((df_p_tot, pd.DataFrame([res_det])), ignore_index=True)
        else:
            # fix a random seed here
            np.random.seed(42)
            random_samples = np.random.uniform(size=p_vals.size)
            stopping_times = np.argmin(
                np.abs(np.subtract.outer(p_vals, random_samples)), axis=0
            )
            test_loss = np.median(test_losses[stopping_times])
            test_acc = np.median(test_accs[stopping_times])
            res = dict(
                dataset=dataset,
                job=job_id,
                n=n,
                loss_test=test_loss,
                accuracy_test=test_acc,
                Method="Ours",
            )
            df_p_tot = pd.concat((df_p_tot, pd.DataFrame([res])), ignore_index=True)

        ## add baselines
        gd = gdf['grad_disp'].to_numpy()
        idx = find_gd_stopping(gd)
        df_p_tot = add_dataset(dataset, job_id, n, test_losses, test_accs, idx, df_p_tot, "GD")

        eb = gdf["eb_value"].to_numpy()
        idx = find_eb_stopping(eb)
        df_p_tot = add_dataset(dataset, job_id, n, test_losses, test_accs, idx, df_p_tot, "EB")

        if add_all_baselines:
            gsnr = gdf["gsnr_value"].to_numpy()
            idx = find_decreasing_stopping(gsnr)
            df_p_tot = add_dataset(dataset, job_id, n, test_losses, test_accs, idx, df_p_tot, "GSNR")

            sign = gdf["sign_value"].to_numpy()
            idx = find_decreasing_stopping(sign)
            df_p_tot = add_dataset(dataset, job_id, n, test_losses, test_accs, idx, df_p_tot, "sign")

            cos = gdf["cos_value"].to_numpy()
            idx = find_decreasing_stopping(cos)
            df_p_tot = add_dataset(dataset, job_id, n, test_losses, test_accs, idx, df_p_tot, "cos")

    df_p_tot = pl.from_pandas(df_p_tot)
    df_total = pl.concat((df_total, df_p_tot), how="vertical_relaxed")

    if noise_prob is not None:
        # add current noise_prob to all extracted files
        df_total = df_total.with_columns(pl.lit(noise_prob).alias("noise_prob"))

        fields = ["dataset", "job", "n", "noise_prob", "accuracy_test", "Method"]
        index = ("dataset", "job", "n", "noise_prob", "Method")
    elif eps is not None:
        # add current eps to all extracted files
        df_total = df_total.with_columns(pl.lit(eps).alias("eps"))

        fields = ["dataset", "job", "n", "eps", "accuracy_test", "Method"]
        index = ("dataset", "job", "n", "eps", "Method")
    else:
        fields = ["dataset", "job", "n", "accuracy_test", "Method"]
        index = ("dataset", "job", "n", "Method")

    df_plot = df_total.select(*fields).unpivot(index=index)

    if df_total_current is not None:
        df_plot = pl.concat((df_total_current, df_plot), how="vertical_relaxed")

    return df_plot


def plot_transfer_vs_val_baselines(df_transfer, df_validation, noise_prob=0.0, eps=None, name_id="",
                                add_sampling=True, add_det=False, no_eot=False):
    df_plot = get_total_df(df_transfer, df_validation, add_det, add_sampling, no_eot,
                           add_all_baselines=True, log_scale=False)

    ## add filters
    df_plot = df_plot.filter(df_plot["n"] >= 25)
    df_plot = df_plot.filter(df_plot["n"] < 200)
    df_plot = df_plot.filter(df_plot["Method"] != "Validation")

    # Explicitly set the order for rows and columns
    row_order = ["loss_test", "accuracy_test"]
    col_order = sorted(df_plot["dataset"].unique())

    g = sns.relplot(
        df_plot,
        x="n",
        y="value",
        col="dataset",
        row="variable",
        hue="Method",
        style="Method",
        row_order=row_order,
        col_order=col_order,
        facet_kws={"sharex": True, "sharey": False},
        kind="line",
        **utils.paper_theme(cols=len(col_order), rows=len(row_order)),
    )

    for ax in g.axes.flat:
        # change for add collections
        for i in range(len(ax.collections)):
            ax.collections[i].set_alpha(0.01)

    for i, _ in enumerate(row_order):
        for j, dataset in enumerate(col_order):
            if i == 0:
                if j == 0:
                    g.axes[i, j].set_ylabel("Loss")
                g.axes[i, j].set_title(dataset)
            else:
                if j == 0:
                    g.axes[i, j].set_ylabel("Accuracy")
                g.axes[i, j].set_title("")
                if j == 1:
                    g.axes[i, j].set_xlabel("Transfer set size")
                else:
                    g.axes[i, j].set_xlabel("")
    curr_path = Path(__file__)
    noise_id = f"_noise_{noise_prob}" if noise_prob is not None and noise_prob > 0.0 else ""
    eps_id = ""
    if eps is not None:
        if (isinstance(eps, float) and eps > 0.0) or isinstance(eps, str):
            eps_id = f"_eps_{eps}"

    plot_name = f"figs/transfer_vs_val_base{name_id}{noise_id}{eps_id}.pdf"

    format_axes(g.axes)
    g.fig.subplots_adjust(wspace=0.16, hspace=0.16)

    plt.savefig(curr_path.parent.parent / plot_name, dpi=300)
    plt.show()
    return


def plot_transfer_vs_validation(df_transfer, df_validation, noise_prob=0.0, eps=None, name_id="",
                                add_sampling=True, add_det=False):
    df_plot = get_total_df(df_transfer, df_validation, add_det, add_sampling, no_eot=False)

    # Explicitly set the order for rows and columns
    row_order = ["loss_test", "accuracy_test"]
    col_order = sorted(df_plot["dataset"].unique())

    g = sns.relplot(
        df_plot,
        x="n",
        y="value",
        col="dataset",
        row="variable",
        hue="Method",
        style="Method",
        row_order=row_order,
        col_order=col_order,
        facet_kws={"sharex": True, "sharey": False},
        kind="line",
        **utils.paper_theme(cols=len(col_order), rows=len(row_order)),
    )
    for i, _ in enumerate(row_order):
        for j, dataset in enumerate(col_order):
            if i == 0:
                if j == 0:
                    g.axes[i, j].set_ylabel("Loss")
                g.axes[i, j].set_title(dataset)
            else:
                if j == 0:
                    g.axes[i, j].set_ylabel("Accuracy")
                g.axes[i, j].set_title("")
                if j == 1:
                    g.axes[i, j].set_xlabel("Transfer set size")
                else:
                    g.axes[i, j].set_xlabel("")
    curr_path = Path(__file__)
    noise_id = f"_noise_{noise_prob}" if noise_prob is not None and noise_prob > 0.0 else ""
    eps_id = ""
    if eps is not None:
        if (isinstance(eps, float) and eps > 0.0) or isinstance(eps, str):
            eps_id = f"_eps_{eps}"

    plot_name = f"figs/transfer_vs_validation{name_id}{noise_id}{eps_id}.pdf"

    format_axes(g.axes)
    g.fig.subplots_adjust(wspace=0.16, hspace=0.16)

    plt.savefig(curr_path.parent.parent / plot_name, dpi=300)
    plt.show()
    return


def get_total_df(df_transfer, df_validation, add_det, add_sampling, no_eot,
                 add_all_baselines=False, log_scale=False):
    df_total = df_transfer.filter(df_transfer["step"] == 1000)
    df_total = df_total.with_columns(pl.lit("End of Training").alias("Method"))
    df_total = df_total[["dataset", "job", "n", "loss_test", "accuracy_test", "Method"]]
    df_val_tot = pd.DataFrame()
    for name, gdf in df_validation.group_by(["dataset", "job", "n"]):
        dataset, job_id, n = name
        min_test_loss = gdf["loss_test"][gdf["loss_validation"].arg_min()]
        min_test_acc = gdf["accuracy_test"][gdf["loss_validation"].arg_min()]
        res = dict(
            dataset=dataset,
            job=job_id,
            n=n,
            loss_test=min_test_loss,
            accuracy_test=min_test_acc,
            Method="Validation",
        )
        df_val_tot = pd.concat((df_val_tot, pd.DataFrame([res])), ignore_index=True)
    df_val_tot = pl.from_pandas(df_val_tot)
    if no_eot:
        df_total = df_val_tot
    else:
        df_total = pl.concat((df_total, df_val_tot), how="vertical_relaxed")
    df_p_tot = pd.DataFrame()
    for name, gdf in df_transfer.group_by(["dataset", "job", "n"]):
        dataset, job_id, n = name
        p_vals = gdf["pvalue"].to_numpy()
        test_losses = gdf["loss_test"].to_numpy()
        test_accs = gdf["accuracy_test"].to_numpy()

        if add_sampling:
            # fix a random seed here
            np.random.seed(42)
            random_samples = np.random.uniform(size=p_vals.size)
            stopping_times = np.argmin(
                np.abs(np.subtract.outer(p_vals, random_samples)), axis=0
            )
            test_loss = np.median(test_losses[stopping_times])
            test_acc = np.median(test_accs[stopping_times])
            res = dict(
                dataset=dataset,
                job=job_id,
                n=n,
                loss_test=test_loss,
                accuracy_test=test_acc,
                Method="Ours",
            )
            df_p_tot = pd.concat((df_p_tot, pd.DataFrame([res])), ignore_index=True)

        if add_det:
            threshold = 0.9
            det_indices = np.where(p_vals > threshold)[0]
            idx = -1 if len(det_indices) == 0 else det_indices[0]

            res_det = dict(
                dataset=dataset,
                job=job_id,
                n=n,
                loss_test=test_losses[idx],
                accuracy_test=test_accs[idx],
                Method="Ours (det)",
            )
            df_p_tot = pd.concat((df_p_tot, pd.DataFrame([res_det])), ignore_index=True)

        # add baselines
        gd = gdf['grad_disp'].to_numpy()
        idx = find_gd_stopping(gd)
        df_p_tot = add_dataset(dataset, job_id, n, test_losses, test_accs, idx, df_p_tot, "GD")

        eb = gdf["eb_value"].to_numpy()
        idx = find_eb_stopping(eb)
        df_p_tot = add_dataset(dataset, job_id, n, test_losses, test_accs, idx, df_p_tot, "EB")

        if add_all_baselines:
            gsnr = gdf["gsnr_value"].to_numpy()
            idx = find_decreasing_stopping(gsnr)
            df_p_tot = add_dataset(dataset, job_id, n, test_losses, test_accs, idx, df_p_tot, "GSNR")

            sign = gdf["sign_value"].to_numpy()
            idx = find_decreasing_stopping(sign)
            df_p_tot = add_dataset(dataset, job_id, n, test_losses, test_accs, idx, df_p_tot, "sign")

            cos = gdf["cos_value"].to_numpy()
            idx = find_decreasing_stopping(cos)
            df_p_tot = add_dataset(dataset, job_id, n, test_losses, test_accs, idx, df_p_tot, "cos")

    df_p_tot = pl.from_pandas(df_p_tot)
    df_total = pl.concat((df_total, df_p_tot), how="vertical_relaxed")

    if log_scale:
        df_total = df_total.with_columns([
            pl.col("loss_test").log().alias("loss_test"),
            pl.col("accuracy_test").log().alias("accuracy_test")
        ])

    df_plot = df_total.select(
        "dataset", "job", "n", "loss_test", "accuracy_test", "Method"
    ).unpivot(index=("dataset", "job", "n", "Method"))

    return df_plot


def add_dataset(dataset, job_id, n, test_losses, test_accs, idx, df_p_tot, method_name):
    res_det = dict(
        dataset=dataset,
        job=job_id,
        n=n,
        loss_test=test_losses[idx],
        accuracy_test=test_accs[idx],
        Method=method_name,
    )
    df_p_tot = pd.concat((df_p_tot, pd.DataFrame([res_det])), ignore_index=True)
    return df_p_tot


def plot_thresholds(df_transfer, noise_prob=0.0, eps=None, name_id=""):
    df_p_tot = pd.DataFrame()
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    for name, gdf in df_transfer.group_by(["dataset", "job", "n"]):
        dataset, job_id, n = name

        if n > 100:
            continue

        p_vals = gdf["pvalue"].to_numpy()
        test_losses = gdf["loss_test"].to_numpy()
        test_accs = gdf["accuracy_test"].to_numpy()

        # add sampling
        np.random.seed(42)
        random_samples = np.random.uniform(size=p_vals.size)
        stopping_times = np.argmin(
            np.abs(np.subtract.outer(p_vals, random_samples)), axis=0
        )
        test_loss = np.median(test_losses[stopping_times])
        test_acc = np.median(test_accs[stopping_times])
        res = dict(
            dataset=dataset,
            job=job_id,
            n=n,
            loss_test=test_loss,
            accuracy_test=test_acc,
            Method="sampling",
        )
        df_p_tot = pd.concat((df_p_tot, pd.DataFrame([res])), ignore_index=True)

        for threshold in thresholds:
            det_indices = np.where(p_vals > threshold)[0]
            idx = -1 if len(det_indices) == 0 else det_indices[0]

            res_det = dict(
                dataset=dataset,
                job=job_id,
                n=n,
                loss_test=test_losses[idx],
                accuracy_test=test_accs[idx],
                Method=f"$u$={np.round(1. - threshold, 1)}" # to be aligned with the paper notations
            )
            df_p_tot = pd.concat((df_p_tot, pd.DataFrame([res_det])), ignore_index=True)

    df_total = pl.from_pandas(df_p_tot)
    df_plot = df_total.select(
        "dataset", "job", "n", "loss_test", "accuracy_test", "Method"
    ).unpivot(index=("dataset", "job", "n", "Method"))

    # Explicitly set the order for rows and columns
    row_order = ["loss_test", "accuracy_test"]
    col_order = sorted(df_plot["dataset"].unique())

    g = sns.relplot(
        df_plot,
        x="n",
        y="value",
        col="dataset",
        row="variable",
        hue="Method",
        style="Method",
        row_order=row_order,
        col_order=col_order,
        facet_kws={"sharex": True, "sharey": False},
        kind="line",
        **utils.paper_theme(cols=len(col_order), rows=len(row_order)),
    )
    for i, _ in enumerate(row_order):
        for j, dataset in enumerate(col_order):
            if i == 0:
                if j == 0:
                    g.axes[i, j].set_ylabel("Loss")
                g.axes[i, j].set_title(dataset)
            else:
                if j == 0:
                    g.axes[i, j].set_ylabel("Accuracy")
                g.axes[i, j].set_title("")
                if j == 1:
                    g.axes[i, j].set_xlabel("Transfer set size")
                else:
                    g.axes[i, j].set_xlabel("")
    curr_path = Path(__file__)
    noise_id = f"_noise_{noise_prob}" if noise_prob is not None and noise_prob > 0.0 else ""
    eps_id = ""
    if eps is not None:
        if (isinstance(eps, float) and eps > 0.0) or isinstance(eps, str):
            eps_id = f"_eps_{eps}"

    format_axes(g.axes)
    g.fig.subplots_adjust(wspace=0.16, hspace=0.16)

    plt.savefig(curr_path.parent.parent / f"figs/threshold{name_id}{noise_id}{eps_id}.pdf", dpi=300)
    plt.show()
    return


def plot_by_levels(df_plot, transfer_size=100, level_name="noise_prob", eps=None, use_det=False):
    # filter by n
    df_plot = df_plot.filter(df_plot["n"] == transfer_size)

    # check that df_plot is not empty after filtering
    if df_plot.shape[0] == 0:
        print(f"There are no results for transfer size {transfer_size}.")
        return

    # Explicitly set the order for rows and columns
    row_order = ["accuracy_test"]
    col_order = sorted(df_plot["dataset"].unique())

    plot_size = utils.paper_theme(cols=len(col_order), rows=len(row_order))
    g = sns.relplot(
        df_plot,
        x=level_name,
        y="value",
        col="dataset",
        row="variable",
        hue="Method",
        style="Method",
        row_order=row_order,
        col_order=col_order,
        facet_kws={"sharex": True, "sharey": False},
        kind="line",
        height=1.3 * plot_size['height'],
        aspect=0.8 * plot_size['aspect'],
    )

    for i, _ in enumerate(row_order):
        for j, dataset in enumerate(col_order):
            if j == 0:
                g.axes[i, j].set_ylabel("Accuracy")
            g.axes[i, j].set_title(dataset)
            if j == 1:
                g.axes[i, j].set_xlabel("Noise level")
            else:
                g.axes[i, j].set_xlabel("")
    curr_path = Path(__file__)

    eps_id = "" if eps is None else f"_eps_{eps}"
    det_id = "_det" if use_det else ""
    plot_name = f"figs/{level_name}_levels_n{transfer_size}{eps_id}{det_id}.pdf"

    format_axes(g.axes)
    g.fig.subplots_adjust(wspace=0.16, hspace=0.16)

    plt.savefig(curr_path.parent.parent / plot_name, dpi=300)
    plt.show()
    return


def format_axes(axes):
    """
    Applies a formatter, and rotates labels for all y-axes.
    """

    # Set the formatter to round to 2 decimal places.
    formatter = ticker.FuncFormatter(custom_formatter)

    # Iterate through all subplots and apply the formatting.
    for ax in axes.flat:
        # ax.yaxis.set_major_locator(y_locator)
        ax.yaxis.set_major_formatter(formatter)

    # Rotate labels after everything else is set.
    # This must be done after setting locators and formatters.
    for ax in axes.flat:
        for tick in ax.get_yticklabels():
            tick.set_rotation(60)


def custom_formatter(x, pos):
    """
    Formats a number intelligently:
    - Removes leading zero
    - Rounds to 2 decimal places, but doesn't show extra zeros
      if fewer are sufficient.
    """
    s = f'{x:.2f}'  # Start with two decimal places

    # Check if a shorter representation is sufficient
    # For example, 0.50 becomes 0.5
    if s.endswith('0'):
        s = s[:-1]

    # Remove leading zero
    if s.startswith('0.'):
        s = s[1:]
    elif s.startswith('-0.'):
        s = '-' + s[2:]

    # Handle cases where the number is an integer
    if s == '.':
        return '0'

    return s
