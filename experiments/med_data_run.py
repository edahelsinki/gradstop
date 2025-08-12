import sys
import json
from collections import defaultdict
from glob import glob
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import optax

from models import MLPBN, MLP
from med_data import load_dataset, get_splits, preprocess_data, get_curr_splits
from ml_utils import run_train, get_test_metrics_gs
from baselines_utils import find_gd_stopping, find_eb_stopping, find_decreasing_stopping


RESULTS_ROOT = Path(__file__).parent / "results" / "meddata"


def get_dataset_names():
    names = ['heart_disease', 'diabetes', 'breast_cancer', 'hepatitis']
    return names


def init_log_reg(splits, num_classes, rng):
    X_train = splits[0]
    weights = jax.random.normal(rng, (X_train.shape[1], num_classes)). T  # Adjusted for multiclass
    bias = jnp.zeros(num_classes)  # One bias per class
    params = (weights, bias)
    return params, None, None


def init_mlp(splits, num_classes, rng, use_bn=False):
    X_train = splits[0]
    model = MLPBN(num_classes) if use_bn else MLP(num_classes)
    vars = model.init(rng, jnp.ones(X_train.shape[1]))
    params = vars['params']
    batch_stats = vars['batch_stats'] if use_bn else None
    return params, model, batch_stats


def init_model(splits, num_classes, rng, model_type, use_bn=False):
    if model_type == 'lr':
        return init_log_reg(splits, num_classes, rng)
    elif model_type == 'mlp':
        return init_mlp(splits, num_classes, rng, use_bn=use_bn)
    else:
        raise ValueError(f"Unknown model type {model_type}")


def run_model(splits, num_classes, epochs, use_val, reg_type, reg_strength, rng, model_type, use_bn=False,
              smoothing=False, eps=None, path_metricsdf=None, log_every=10, aux_path=None, job=0):
    """
    Run the model training and evaluation.
    :param splits: data splits for training and testing
    :param num_classes: number of classes for the classification task
    :param epochs: number of training epochs
    :param use_val: if a validation set is used
    :param reg_type: type of regularization to use, e.g., 'l2', 'l1', or None
    :param reg_strength: regularization coefficient, a float value
    :param rng: Jax random key for reproducibility
    :param model_type: mlp or logistic regression
    :param use_bn: if batch normalization is used in the model
    :param smoothing: if label smoothing is applied
    :param eps: epsilon for credibility value of GradStop method, can be a float or 'oas'
                (Oracle Approximating Shrinkage, see Sect. 5 of the paper)
    :param path_metricsdf: path to store the metrics DataFrame or None
    :param log_every: how often to log the metrics
    :param aux_path: path to store gradients during training or None
    :param job: random seed for the experiment
    :return:
    """
    # Initialize model parameters
    params, model, batch_stats = init_model(splits, num_classes, rng, model_type, use_bn)
    curr_splits = get_curr_splits(splits, use_val)

    # Run training
    optimizer = optax.nadam(learning_rate=0.01)
    metrics = run_train(curr_splits, params, model, batch_stats, optimizer, epochs, reg_type, reg_strength,
                        smoothing=smoothing, eps=eps, path_metricsdf=path_metricsdf, log_every=log_every,
                        aux_path=aux_path, job=job)
    return metrics


def save_results_jsonl(job, method, results, filename):
    data = {"seed": job, "method": method, "results": results}
    with open(filename, "a") as f:  # "a" mode appends to file
        f.write(json.dumps(data) + "\n")


def get_ds_folder_name(dataset_name, noise_prob, epsilon=None):
    if noise_prob > 0.0:
        ds_folder_name = f"{dataset_name}_noise_{int(noise_prob * 100)}"
    else:
        ds_folder_name = dataset_name
    if epsilon is not None:
        ds_folder_name += f"_eps_{epsilon}"
    return ds_folder_name


def save_final_metrics(job, metrics, path_result):
    p_vals = metrics["pvalue"].to_numpy()
    test_losses = metrics["loss_test"].to_numpy()
    test_accs = metrics["accuracy_test"].to_numpy()

    # training until the computational budget runs out
    res = {"test_loss": float(test_losses[-1]), "test_acc": float(test_accs[-1])}
    save_results_jsonl(job, "full", res, path_result)
    print(f"Full: {np.round(res['test_acc'], 4)}", flush=True)

    # oracle min loss
    min_loss_idx = test_losses.argmin()
    res = {"test_loss": float(test_losses[min_loss_idx]), "test_acc": float(test_accs[min_loss_idx])}
    save_results_jsonl(job, "oracle", res, path_result)
    print(f"Oracle: {np.round(res['test_acc'], 4)}", flush=True)

    test_loss, test_acc = get_test_metrics_gs(p_vals, test_losses, test_accs, n_samples=10)
    res = {"test_loss": float(test_loss), "test_acc": float(test_acc)}
    save_results_jsonl(job, "gradstop", res, path_result)
    print(f"Gradstop: {np.round(res['test_acc'], 4)}", flush=True)

    threshold = 0.9
    det_indices = np.where(p_vals > threshold)[0]
    idx = -1 if len(det_indices) == 0 else det_indices[0]
    res = {"test_loss": float(test_losses[idx]), "test_acc": float(test_accs[idx])}
    save_results_jsonl(job, "gradstop_det", res, path_result)
    print(f"Gradstop (det): {np.round(res['test_acc'], 4)}", flush=True)

    # add metrics for the baselines
    gd = metrics['grad_disp'].to_numpy()
    idx = find_gd_stopping(gd)
    res = {"test_loss": float(test_losses[idx]), "test_acc": float(test_accs[idx])}
    save_results_jsonl(job, "gd", res, path_result)
    print(f"GD: {np.round(res['test_acc'], 4)}", flush=True)

    eb = metrics["eb_value"].to_numpy()
    idx = find_eb_stopping(eb)
    res = {"test_loss": float(test_losses[idx]), "test_acc": float(test_accs[idx])}
    save_results_jsonl(job, "eb", res, path_result)
    print(f"EB: {np.round(res['test_acc'], 4)}", flush=True)

    gsnr = metrics["gsnr_value"].to_numpy()
    idx = find_decreasing_stopping(gsnr)
    res = {"test_loss": float(test_losses[idx]), "test_acc": float(test_accs[idx])}
    save_results_jsonl(job, "gsnr", res, path_result)
    print(f"GSNR: {np.round(res['test_acc'], 4)}", flush=True)

    sign = metrics["sign_value"].to_numpy()
    idx = find_decreasing_stopping(sign)
    res = {"test_loss": float(test_losses[idx]), "test_acc": float(test_accs[idx])}
    save_results_jsonl(job, "sign", res, path_result)
    print(f"sign: {np.round(res['test_acc'], 4)}", flush=True)

    cos = metrics["cos_value"].to_numpy()
    idx = find_decreasing_stopping(cos)
    res = {"test_loss": float(test_losses[idx]), "test_acc": float(test_accs[idx])}
    save_results_jsonl(job, "cos", res, path_result)
    print(f"cos: {np.round(res['test_acc'], 4)}", flush=True)


def evaluate(job: int, model_type: str, epochs: int = 6000,
             use_bn: bool = False, smoothing: bool = False,
             eps=None, run_baselines=True,
             log_every=10, store_grads=False):
    """
    Train the model on multiple datasets for GradStop and baselines.
    :param job: random seed for the experiment
    :param model_type: mlp or logistic regression
    :param epochs: the number of training epochs
    :param use_bn: if batch norm layer is used for an MLP
    :param smoothing: if label smoothing is applied
    :param eps: epsilon for credibility value of GradStop method, can be a float or 'oas'
                (Oracle Approximating Shrinkage, see Sect. 5 of the paper)
    :param run_baselines: if baseline method are run
    :param log_every: how often to log the metrics
    :param store_grads: if gradients are saved on disk during training
    :return:
    """
    for dataset_name in get_dataset_names():

        print(f"Starting {dataset_name}.", flush=True)
        ds_folder_name = get_ds_folder_name(dataset_name, 0.0, epsilon=eps)
        print(f"Folder is {ds_folder_name}")

        RESULTS_DIR = RESULTS_ROOT / ds_folder_name
        path_result = RESULTS_DIR / f"metrics_{model_type}_{job:02d}.json"
        path_gradstop = RESULTS_DIR / f"gradstop_{model_type}_{job:02d}.pq"
        path_valset = RESULTS_DIR / f"valset_{model_type}_{job:02d}.pq"
        if path_result.exists() and path_gradstop.exists() and path_valset.exists():
            print("Found results, skipping.", flush=True)
            continue

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        # load data and prepare splits
        X, y = load_dataset(dataset_name)
        num_classes, splits = get_splits(X, y)
        splits = preprocess_data(splits)

        rng = jax.random.key(42 + job)

        # our method
        aux_path_gradstop = RESULTS_DIR / f'aux_gradstop_{model_type}' if store_grads else None
        rng, subrng = jax.random.split(rng)
        metrics = run_model(splits, num_classes, epochs, use_val=False,
                            reg_type=None, reg_strength=0.0, rng=subrng,
                            model_type=model_type, use_bn=use_bn,
                            smoothing=smoothing, eps=eps,
                            path_metricsdf=path_gradstop,
                            log_every=log_every,
                            aux_path=aux_path_gradstop,
                            job=job)

        save_final_metrics(job, metrics, path_result)

        if not run_baselines:
            continue

        if path_result.exists() and path_valset.exists():
            print("Found results, skipping.", flush=True)
            continue

        # validation set
        aux_path_val = RESULTS_DIR / f'aux_val_{model_type}' if store_grads else None
        rng, subrng = jax.random.split(rng)
        metrics = run_model(splits, num_classes, epochs, use_val=True,
                            reg_type=None, reg_strength=0.0, rng=subrng,
                            model_type=model_type, use_bn=use_bn,
                            smoothing=smoothing,
                            path_metricsdf=path_valset,
                            log_every=log_every,
                            aux_path=aux_path_val,
                            job=job)

        min_loss_idx = metrics['loss_val'].to_numpy().argmin()
        test_loss = metrics['loss_test'].to_numpy()[min_loss_idx]
        test_acc = metrics['accuracy_test'].to_numpy()[min_loss_idx]
        res = {"test_loss": float(test_loss), "test_acc": float(test_acc)}
        save_results_jsonl(job, "val_set", res, path_result)
        print(f"Val set: {np.round(res['test_acc'], 4)}", flush=True)

    print("Done", flush=True)

    return


if __name__ == "__main__":
    if len(sys.argv) > 1:
        job = int(sys.argv[1])
        model_type = sys.argv[2]  # {'lr', 'mlp'}
        eps = 'oas'
        epochs = 4000 if model_type == 'lr' else 300
        log_every = 10 if model_type == 'lr' else 5
        store_grads = False
        evaluate(job, model_type, epochs=epochs, use_bn=True, smoothing=False, eps=eps, run_baselines=True,
                 log_every=log_every, store_grads=store_grads)
    else:
        print("Load result files and calculate stats")
        dataset_names = get_dataset_names()
        model_types = ["lr", "mlp"]
        eps = 'oas'  # None
        results = {}
        methods = ["full", "val_set", "gd", "eb", "gsnr", "sign", "cos", "gradstop_det"]
        for dataset_name in dataset_names:
            dataset_res = {}
            for model_type in model_types:
                ds_folder_name = get_ds_folder_name(dataset_name, 0.0, epsilon=eps)
                RESULTS_DIR = RESULTS_ROOT / ds_folder_name
                path_result = RESULTS_DIR / f"metrics_{model_type}_*.json"
                paths = glob(str(path_result))
                if not paths:
                    print(f"Missing results {path_result}")
                    continue
                if len(paths) < 10:
                    print(f"Less than 10 random seeds")

                method_results = defaultdict(list)
                for p in glob(str(path_result)):
                    with open(p, "r") as f:
                        for line in f:
                            data = json.loads(line)
                            # print(data)
                            method = data["method"]
                            if method in methods:
                                method_results[method].append(float(data["results"]["test_loss"]))

                dataset_res[model_type] = method_results

                print(f"Results for {dataset_name} using {model_type}")
                for method, res in method_results.items():
                    m = np.round(np.mean(res), 4)
                    s = np.round(np.std(res), 4)
                    print(f"{method}: {m} ({s})")

            results[dataset_name] = dataset_res
            print()
