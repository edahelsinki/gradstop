"""This experiment performs transfer learning on image datasets with various noise probability in class labels."""

import sys
from glob import glob
from pathlib import Path

import jax
import optax
import polars as pl
from flax.traverse_util import path_aware_map
from flax.training import checkpoints

from transfer_learning_utils import (get_data, get_model, train_model, transfer_learning, get_noisy_labels,
                                     get_ds_folder_name, get_df_total_eps_noise, plot_transfer_vs_validation, plot_by_levels)


try:
    from experiments.utils import credible_value
except:  # noqa: E722
    from utils import credible_value

RESULTS_ROOT = Path(__file__).parent / "results" / "transfer"


def evaluate(
    job: int,
    batch_size: int = 256,
    epochs: int = 40,
    transfer_sizes: list[int] = [50, 100, 200],
    validation_size=0.2,
    transfer_steps: int = 200,
    transfer_metrics: int = 20,
    learning_rate: float = 0.01,
    noise_probs: list[float] = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35],
    eps: str = "oas",
    store_grads: bool = True,
):

    for dataset_name, dataset_fn in get_data().items():

        print(f"Starting {dataset_name}.", flush=True)
        ds_folder_name = get_ds_folder_name(dataset_name, noise_probs, epsilon=eps)
        print(f"Folder is {ds_folder_name}")

        RESULTS_DIR = RESULTS_ROOT / ds_folder_name
        path_train = RESULTS_DIR / f"train_{job:02d}.csv"
        if path_train.exists():
            missing = False
            # check that the results for all noise levels are available
            for noise_prob in noise_probs:
                path_transfer = RESULTS_DIR / f"transfer_{job:02d}_noise_{noise_prob}.pq"
                path_validation = RESULTS_DIR / f"validation_{job:02d}_noise_{noise_prob}.pq"
                if not path_transfer.exists() or not path_validation.exists():
                    missing = True
                    break

            if not missing:
                print("Found results, skipping.", flush=True)
                continue

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ((train_base, test_base), (train_transfer, test_transfer)) = dataset_fn()

        rng = jax.random.key(42 + job)
        # Train CNN
        print("Training CNN", flush=True)
        model = get_model(dataset_name)
        # base training
        schedule = optax.piecewise_interpolate_schedule(
            "cosine", learning_rate * 0.25, {100: 10, 500: 0.5, 1000: 0.5}
        )
        optim = optax.nadam(schedule)
        rng, subrng = jax.random.split(rng)
        params = train_model(
            job,
            model,
            optim,
            train_base,
            test_base,
            path_train,
            subrng,
            epochs=epochs,
            batch_size=batch_size,
            eps=eps,
        )

        if store_grads:
            # save the model weights
            checkpoints.save_checkpoint(
                ckpt_dir=RESULTS_DIR / 'checkpoints',
                target=params,
                step=0,
                prefix=f'final_model_{job:02d}_',
                overwrite=True
            )

        for noise_prob in noise_probs:
            path_transfer = RESULTS_DIR / f"transfer_{job:02d}_noise_{noise_prob}.pq"
            path_validation = RESULTS_DIR / f"validation_{job:02d}_noise_{noise_prob}.pq"

            if path_transfer.exists() and path_validation.exists():
                print("Done", flush=True)
                return

            train_transfer_labels_cp = train_transfer[1].copy()
            train_transfer_orig = (train_transfer[0], train_transfer_labels_cp)
            train_transfer_curr_noise = get_noisy_labels(noise_prob, train_transfer_orig, verbose=False)

            # Train transfer
            print("Training transfer learning", flush=True)
            optim = optax.multi_transform(
                {"train": optax.nadam(learning_rate), "frozen": optax.set_to_zero()},
                path_aware_map(
                    lambda p, _: "train" if "Dense_1" in p else "frozen", params
                ),
            )

            aux_path_transfer = RESULTS_DIR / f'aux_transfer_{noise_prob}' if store_grads else None
            rng, subrng = jax.random.split(rng)
            transfer_learning(
                job,
                model,
                params,
                optim,
                train_base,
                train_transfer_curr_noise,
                test_transfer,
                path_transfer,
                subrng,
                transfer_sizes,
                validation=False,
                transfer_steps=transfer_steps,
                transfer_metrics=transfer_metrics,
                eps=eps,
                aux_path=aux_path_transfer,
            )

            # train validation
            if path_validation.exists():
                print("Done", flush=True)
                return
            print("Training transfer learning with validation", flush=True)
            optim = optax.multi_transform(
                {"train": optax.nadam(learning_rate), "frozen": optax.set_to_zero()},
                path_aware_map(
                    lambda p, _: "train" if "Dense_1" in p else "frozen", params
                ),
            )

            aux_path_val = RESULTS_DIR / f'aux_val_{noise_prob}' if store_grads else None
            rng, subrng = jax.random.split(rng)
            transfer_learning(
                job,
                model,
                params,
                optim,
                train_base,
                train_transfer_curr_noise,
                test_transfer,
                path_validation,
                subrng,
                transfer_sizes,
                validation=True,
                validation_size=validation_size,
                transfer_steps=transfer_steps,
                transfer_metrics=transfer_metrics,
                aux_path=aux_path_val,
            )
        print("Done", flush=True)


def get_results(dataset_name, kind="train", noise_prob=None):
    RESULTS_DIR = RESULTS_ROOT / dataset_name
    match kind:
        case "train":
            return pl.concat(
                [pl.read_csv(p) for p in glob(str(RESULTS_DIR / "train_*.csv"))]
            )
        case "transfer":
            if noise_prob is not None and abs(noise_prob) > 0.0:
                return pl.concat(
                    [
                        pl.read_parquet(p)
                        for p in glob(str(RESULTS_DIR / f"transfer_*.pq"))
                        if f"noise_{noise_prob}." in p
                    ]
                )
        case "validation":
            if noise_prob is not None and abs(noise_prob) > 0.0:
                return pl.concat(
                    [
                        pl.read_parquet(p)
                        for p in glob(str(RESULTS_DIR / f"validation_*.pq"))
                        if f"noise_{noise_prob}." in p
                    ]
                )
        case _:
            raise ValueError(
                f"kind needs to be one of ['train', 'transfer', 'validation'] (was {kind})"
            )


def plot_by_transfer_size(dataset_names, noise_probs, eps, use_det=False):
    for noise_prob in noise_probs:
        train_dfs = []
        transfer_dfs = []
        validation_dfs = []
        for dataset_name in dataset_names:
            with pl.Config(tbl_cols=20):
                print(dataset_name)
                ds_folder_name = get_ds_folder_name(dataset_name, noise_probs, epsilon=eps)
                print(f"Folder is {ds_folder_name}")

                df_train = get_results(ds_folder_name, "train", noise_prob)
                df_train = df_train.with_columns(pl.lit(dataset_name).alias("dataset"))
                train_dfs.append(df_train)

                df_transfer = get_results(ds_folder_name, "transfer", noise_prob=noise_prob)
                df_transfer = df_transfer.with_columns(pl.lit(dataset_name).alias("dataset"))
                transfer_dfs.append(df_transfer)

                df_validation = get_results(ds_folder_name, "validation", noise_prob=noise_prob)
                df_validation = df_validation.with_columns(pl.lit(dataset_name).alias("dataset"))
                validation_dfs.append(df_validation)

        df_train = pl.concat(train_dfs)
        df_transfer = pl.concat(transfer_dfs)
        df_validation = pl.concat(validation_dfs)
        plot_transfer_vs_validation(df_transfer, df_validation, noise_prob, name_id='list', eps=eps,
                                    add_sampling=not use_det, add_det=use_det)


def plot_by_noise_level(dataset_names, noise_probs, transfer_sizes, eps, use_det=False):
    df_plot = None
    for noise_prob in noise_probs:
        transfer_dfs = []
        validation_dfs = []

        for dataset_name in dataset_names:
            print(dataset_name)
            ds_folder_name = get_ds_folder_name(dataset_name, noise_probs, epsilon=eps)
            print(f"Folder is {ds_folder_name}")

            with pl.Config(tbl_cols=20):
                # get dataset for transfer data
                df_transfer = get_results(ds_folder_name, "transfer", noise_prob=noise_prob)
                df_transfer = df_transfer.with_columns(pl.lit(dataset_name).alias("dataset"))
                transfer_dfs.append(df_transfer)

                df_validation = get_results(ds_folder_name, "validation", noise_prob=noise_prob)
                df_validation = df_validation.with_columns(pl.lit(dataset_name).alias("dataset"))
                validation_dfs.append(df_validation)

        df_transfer = pl.concat(transfer_dfs)
        df_validation = pl.concat(validation_dfs)

        df_plot = get_df_total_eps_noise(df_transfer, df_validation, noise_prob=noise_prob,
                                         df_total_current=df_plot,
                                         use_det=use_det)

    for transfer_size in transfer_sizes:
        plot_by_levels(df_plot, transfer_size=transfer_size, level_name="noise_prob", eps=eps, use_det=use_det)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        job = int(sys.argv[1])
        eps = "oas"
        store_grads = False
        transfer_sizes = [100]
        evaluate(job, transfer_steps=1000, transfer_metrics=100, transfer_sizes=transfer_sizes,
                 eps=eps, store_grads=store_grads)
    else:
        dataset_names = list(get_data().keys())
        print(dataset_names)
        eps = "oas"
        use_det = True
        noise_probs = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
        transfer_sizes = [100]

        plot_by_noise_level(dataset_names, noise_probs, transfer_sizes, eps, use_det=use_det)
