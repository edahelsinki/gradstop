from functools import partial
import h5py

import jax
import jax.numpy as jnp
import optax
import numpy as np
from flax import linen as nn

import polars as pl
import matplotlib.pyplot as plt

from utils import flat_jacobian, credible_value
from baselines_utils import get_grad_disparity, get_eb_stats, get_gsnr_stats, get_sign_stats, get_cos_stats


def get_functions(model: nn.Module, optimizer: optax.GradientTransformation,
                  reg_type: str = None, reg_strength: float = 0.0, smoothing: bool = False):
    """
    Get functions for loss calculation, prediction and accuracy evaluation.
    """
    # Prediction function
    def predict_lr(params, X):
        weights, bias = params
        logits = jnp.dot(X, weights.T) + bias
        return logits, None

    def predict_mlp(params, batch_stats, X, training : bool):
        if batch_stats is None:
            logits = model.apply({'params': params}, X, training=training)
        else:
            if training:
                logits, updates = model.apply({'params': params, 'batch_stats': batch_stats},
                                          X, training=training, mutable=['batch_stats'])
                # update batch_stats
                batch_stats = updates['batch_stats']
            else:
                logits = model.apply({'params': params, 'batch_stats': batch_stats},
                                    X, training=training)

        return logits, batch_stats

    def predict(params, batch_stats, X, training : bool):
        if model is not None:
            return predict_mlp(params, batch_stats, X, training)
        else:
            return predict_lr(params, X)

    def lossv(params, batch_stats, X, y, training : bool):
        logits, batch_stats = predict(params, batch_stats, X, training=training)

        if smoothing:
            labels = jnp.identity(logits.shape[1]) * 0.9 + 0.1 / logits.shape[1]
            labels = labels[y.ravel()]
            loss = optax.losses.softmax_cross_entropy(logits, labels)
        else:
            # Cross-entropy loss
            loss = optax.losses.softmax_cross_entropy_with_integer_labels(logits, y)

        # Add L1 or L2 regularization
        if reg_type == "l1":
            l1_loss = sum(jnp.sum(jnp.abs(p)) for p in jax.tree_util.tree_leaves(params))
            loss += reg_strength * l1_loss
        elif reg_type == "l2":
            l2_loss = sum(jnp.sum(jnp.square(p)) for p in jax.tree_util.tree_leaves(params))
            loss += reg_strength * l2_loss

        return loss, batch_stats

    @partial(jax.jit, static_argnums=4)
    def lossv_jit(params, batch_stats, X, y, training : bool):
        return lossv(params, batch_stats, X, y, training)

    def loss_fn(params, batch_stats, X, y, training : bool):
        loss, batch_stats = lossv(params, batch_stats, X, y, training)
        return jnp.mean(loss), batch_stats

    def compute_loss_and_grads(params, batch_stats, X, y):
        (loss, batch_stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch_stats, X, y, training=True)
        return loss, batch_stats, grads

    @jax.jit
    def train_step(params, batch_stats, opt_state, X, y):
        loss, batch_stats, grads = compute_loss_and_grads(params, batch_stats, X, y)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, batch_stats, opt_state, loss

    @jax.jit
    def get_accuracy(params, batch_stats, X, y):
        y_pred_probs, batch_stats = predict(params,batch_stats, X, training=False)
        y_pred = jnp.argmax(y_pred_probs, axis=1)  # Convert softmax probabilities to class labels
        acc = jnp.mean(y_pred == y)
        return acc

    return train_step, loss_fn, lossv_jit, get_accuracy


def run_train(splits, params, model, batch_stats, optimizer, epochs, reg_type, reg_strength, smoothing=False, verbose=False,
              return_grads=False, eps=None, path_metricsdf=None, log_every=10, aux_path=None, job=None):

    if aux_path is not None and not aux_path.exists():
        aux_path.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test = splits
    opt_state = optimizer.init(params)

    train_step, loss_fn, lossv, get_accuracy = get_functions(model, optimizer, reg_type, reg_strength, smoothing)
    _, loss_fn_no_reg, _, _ = get_functions(model, optimizer, reg_type=None, reg_strength=0.0, smoothing=smoothing)

    metrics = []
    grads = []
    for epoch in range(epochs):
        params, batch_stats, opt_state, train_loss = train_step(params, batch_stats, opt_state, X_train, y_train)

        if (epoch + 1) % log_every == 0:
            train_accuracy = get_accuracy(params, batch_stats, X_train, y_train)
            test_loss, _ = loss_fn(params, batch_stats, X_test, y_test, training=False)
            test_accuracy = get_accuracy(params, batch_stats, X_test, y_test)

            stats = {
                    "step": epoch + 1,
                    "loss_train": train_loss,
                    "loss_test": test_loss,
                    "accuracy_train": train_accuracy,
                    "accuracy_test": test_accuracy
            }

            if reg_type is not None:
                test_loss_no_reg, _ = loss_fn_no_reg(params, batch_stats, X_test, y_test, training=False)
                stats["loss_test_reg"] = stats["loss_test"]
                stats["loss_test"] = test_loss_no_reg

            ## calculate stats for early stopping
            def lossv_bn(params, X, y):
                loss, _ = lossv(params, batch_stats, X, y, training=False)
                return loss

            jac = flat_jacobian(lossv_bn, params, X_train, y_train)
            (t2, pv) = credible_value(jac, jac.shape[0], jac.shape[1], eps)

            L = jac - jnp.mean(jac, axis=0, keepdims=True)
            sigma2 = jnp.mean(L**2)

            stats["t2"] = float(t2)
            stats["pvalue"] = float(pv)
            stats["sigma2"] = float(sigma2)

            ## add stats for the baselines
            # save grad disparity
            loss_values = lossv_bn(params, X_train, y_train)
            grad_disp = get_grad_disparity(loss_values, jac)

            # save EB stats
            eb_value = get_eb_stats(jac)

            # save gsnr stats
            gsnr_value = get_gsnr_stats(jac)

            # save sign stats
            sign_value = get_sign_stats(jac)

            # save cos stats
            cos_value = get_cos_stats(jac)

            stats["grad_disp"] = float(grad_disp)
            stats["eb_value"] = float(eb_value)
            stats["gsnr_value"] = float(gsnr_value)
            stats["sign_value"] = float(sign_value)
            stats["cos_value"] = float(cos_value)

            if return_grads:
                grads.append(jac)

            if aux_path is not None:
                # save jacobian and loss values to separate files
                jacobian_path = aux_path / f"jacobian_{job}.h5py"
                loss_values_path = aux_path / f"loss_values_{job}.h5py"

                with h5py.File(jacobian_path, 'a') as f:
                    f.create_dataset(f"jacobian_{epoch + 1}", data=np.array(jac))
                with h5py.File(loss_values_path, 'a') as f:
                    f.create_dataset(f"loss_{epoch + 1}", data=np.array(loss_values))

            if X_val is not None:
                val_loss, _ = loss_fn(params, batch_stats, X_val, y_val, training=False)
                val_accuracy = get_accuracy(params, batch_stats, X_val, y_val)

                stats["loss_val"] = val_loss
                stats["accuracy_val"] = val_accuracy

                if reg_type is not None:
                    val_loss_no_reg, _ = loss_fn_no_reg(params, batch_stats, X_val, y_val, training=False)
                    stats["loss_val_reg"] = stats["loss_val"]
                    stats["loss_val"] = val_loss_no_reg

            metrics.append(stats)

    metrics_df = pl.DataFrame(metrics).with_columns(
            *(
                pl.col(k).cast(pl.Float32)
                for k, v in stats.items()
                if isinstance(v, float)
            )
    )

    if verbose:
        # Final Predictions and Accuracy
        accuracy_train = get_accuracy(params, batch_stats, X_train, y_train)
        accuracy = get_accuracy(params, batch_stats, X_test, y_test)
        print(f"Final Train Accuracy: {accuracy_train:.4f}")

        if X_val is not None:
            accuracy_val = get_accuracy(params, batch_stats, X_val, y_val)
            print(f"Final Val Accuracy: {accuracy_val:.4f}")

            # find index of the best validation accuracy
            min_loss_idx = metrics_df['loss_val'].to_numpy().argmin()
            print("smallest loss index", min_loss_idx)
            best_test_acc = metrics_df['accuracy_test'].to_numpy()[min_loss_idx]
            print(f"Best Test Accuracy: {best_test_acc:.4f}")

        print(f"Final Test Accuracy: {accuracy:.4f}")
        print(f"(Oracle): Best Test Accuracy: {max(metrics_df['accuracy_test']):.4f}")

        loss_val = metrics_df["loss_val"] if X_val is not None else None
        acc_val = metrics_df["accuracy_val"] if X_val is not None else None
        pvalue = metrics_df['pvalue'] if X_val is None else None
        plotting(metrics_df["loss_train"], metrics_df["accuracy_train"],
                 loss_val, acc_val,
                 metrics_df["loss_test"], metrics_df["accuracy_test"],
                 pvalue)

    if path_metricsdf is not None:
        # save the metrics to parquet
        metrics_df.write_parquet(path_metricsdf)

    if return_grads:
        return metrics_df, grads
    else:
        return metrics_df


def get_test_metrics_gs(p_vals, test_losses, test_accs, n_samples=10):
    np.random.seed(42)
    random_samples = np.random.uniform(size=n_samples)  #  p_vals.size
    stopping_times = np.argmin(
        np.abs(np.subtract.outer(p_vals, random_samples)), axis=0
    )
    test_loss = np.median(test_losses[stopping_times])
    test_acc = np.median(test_accs[stopping_times])
    return test_loss, test_acc


def plotting(train_losses, train_accuracies,
             val_losses=None, val_accuracies=None,
             test_losses=None, test_accuracies=None,
             pvalue=None):
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss", color='tab:blue')
    if val_losses is not None:
        plt.plot(val_losses, label="Val Loss", color='tab:orange')
    if test_losses is not None:
        plt.plot(test_losses, label="Test Loss", color='tab:green')

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label="Train Accuracy", color='tab:blue')
    if val_accuracies is not None:
        plt.plot(val_accuracies, label="Val Accuracy", color='tab:orange')
    if test_accuracies is not None:
        plt.plot(test_accuracies, label="Test Accuracy", color='tab:green')

    if pvalue is not None:
        plt.plot(pvalue, label="pvalue", color='tab:red')

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.show()
