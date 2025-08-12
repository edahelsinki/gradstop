import jax
import jax.numpy as jnp

import data
from functools import partial


def get_data():
    return {
        "FashionMNIST": partial(
            data.get_fashion_mnist_transfer, transfer_classes=[8, 9]
        ),
        "CIFAR10": partial(data.get_cifar10, transfer_classes=[3, 8]),
        "MNIST": data.get_emnist_transfer,
    }


def evaluate(noise_prob):
    for dataset_name, dataset_fn in get_data().items():

        print(f"Starting {dataset_name}.", flush=True)
        ((train_base, test_base), (train_transfer, test_transfer)) = dataset_fn()
        train_transfer = get_noisy_labels(noise_prob, train_transfer, verbose=True)
        print()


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
        rand_idx = jax.random.randint(subkey, (1,), 0, len(valid_choices))  # Pick a new class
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


if __name__ == "__main__":
    noise_prob = 0.5
    evaluate(noise_prob)
