"""This experiment performs transfer learning on various image classification datasets."""

import sys
from glob import glob
from pathlib import Path

import jax
import optax
import polars as pl
from flax.traverse_util import path_aware_map
from flax.training import checkpoints

from transfer_learning_utils import (get_data, get_model, train_model, transfer_learning, get_noisy_labels,
                                     get_ds_folder_name, plot_transfer_vs_validation, plot_thresholds,
                                     plot_transfer_vs_val_baselines)


RESULTS_ROOT = Path(__file__).parent / "results" / "transfer"


def evaluate(
    job: int,
    batch_size: int = 256,
    epochs: int = 40,
    transfer_sizes: list[int] = [25, 50, 100, 200, 400, 800],
    validation_size=0.2,
    transfer_steps: int = 200,
    transfer_metrics: int = 20,
    learning_rate: float = 0.01,
    noise_prob: float = 0.0,
    eps: str = "oas",
    store_grads: bool = False,
):

    for dataset_name, dataset_fn in get_data().items():

        print(f"Starting {dataset_name}.", flush=True)
        ds_folder_name = get_ds_folder_name(dataset_name, noise_prob, epsilon=eps)
        print(f"Folder is {ds_folder_name}")

        RESULTS_DIR = RESULTS_ROOT / ds_folder_name
        path_train = RESULTS_DIR / f"train_{job:02d}.csv"
        path_transfer = RESULTS_DIR / f"transfer_{job:02d}.pq"
        path_validation = RESULTS_DIR / f"validation_{job:02d}.pq"
        if all((path_train.exists(), path_transfer.exists(), path_validation.exists())):
            print("Found results, skipping.", flush=True)
            continue
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ((train_base, test_base), (train_transfer, test_transfer)) = dataset_fn()

        if noise_prob > 0.0:
            train_transfer = get_noisy_labels(noise_prob, train_transfer, verbose=False)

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

        if path_transfer.exists() and path_validation.exists():
            print("Done", flush=True)
            return
        # Train transfer
        print("Training transfer learning", flush=True)
        optim = optax.multi_transform(
            {"train": optax.nadam(learning_rate), "frozen": optax.set_to_zero()},
            path_aware_map(
                lambda p, _: "train" if "Dense_1" in p else "frozen", params
            ),
        )

        aux_path_transfer = RESULTS_DIR / 'aux_transfer' if store_grads else None
        rng, subrng = jax.random.split(rng)
        transfer_learning(
            job,
            model,
            params,
            optim,
            train_base,
            train_transfer,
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

        aux_path_val = RESULTS_DIR / 'aux_val' if store_grads else None
        rng, subrng = jax.random.split(rng)
        transfer_learning(
            job,
            model,
            params,
            optim,
            train_base,
            train_transfer,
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


def get_results(dataset_name, kind="train"):
    RESULTS_DIR = RESULTS_ROOT / dataset_name
    match kind:
        case "train":
            return pl.concat(
                [pl.read_csv(p) for p in glob(str(RESULTS_DIR / "train_*.csv"))]
            )
        case "transfer":
            return pl.concat(
                [pl.read_parquet(p) for p in glob(str(RESULTS_DIR / "transfer_*.pq"))]
            )
        case "validation":
            return pl.concat(
                [pl.read_parquet(p) for p in glob(str(RESULTS_DIR / "validation_*.pq"))]
            )
        case _:
            raise ValueError(
                f"kind needs to be one of ['train', 'transfer', 'validation'] (was {kind})"
            )


def load_metrics(dataset_names, noise_prob=0.0, eps="oas", load_train=False):
    train_dfs = []
    transfer_dfs = []
    validation_dfs = []

    for dataset_name in dataset_names:
        with pl.Config(tbl_cols=20):
            print(dataset_name)
            ds_folder_name = get_ds_folder_name(dataset_name, noise_prob, epsilon=eps)
            print(f"Folder is {ds_folder_name}")

            if load_train:
                df_train = get_results(ds_folder_name, "train")
                df_train = df_train.with_columns(pl.lit(dataset_name).alias("dataset"))
                train_dfs.append(df_train)

            df_transfer = get_results(ds_folder_name, "transfer")
            df_transfer = df_transfer.with_columns(pl.lit(dataset_name).alias("dataset"))
            transfer_dfs.append(df_transfer)

            df_validation = get_results(ds_folder_name, "validation")
            df_validation = df_validation.with_columns(pl.lit(dataset_name).alias("dataset"))
            validation_dfs.append(df_validation)

    df_transfer = pl.concat(transfer_dfs)
    df_validation = pl.concat(validation_dfs)

    if load_train:
        df_train = pl.concat(train_dfs)
        return df_train, df_transfer, df_validation
    else:
        return df_transfer, df_validation


if __name__ == "__main__":
    if len(sys.argv) > 1:
        job = int(sys.argv[1])
        noise_prob = 0.0
        eps = "oas"
        store_grads = False
        evaluate(job, transfer_steps=1000, transfer_metrics=100, noise_prob=noise_prob, eps=eps,
                 store_grads=store_grads)
    else:
        dataset_names = list(get_data().keys())
        noise_prob = 0.0
        eps = "oas"

        df_transfer, df_validation = load_metrics(dataset_names, noise_prob=noise_prob, eps=eps, load_train=False)

        plot_transfer_vs_validation(df_transfer, df_validation, noise_prob, eps=eps,
                                    add_sampling=False, add_det=True)

        plot_transfer_vs_val_baselines(df_transfer, df_validation, noise_prob, eps=eps,
                                       add_sampling=False, add_det=True, no_eot=True)

        plot_thresholds(df_transfer, noise_prob=noise_prob, eps=eps, name_id="")
