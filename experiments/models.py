from pathlib import Path
import os

os.environ["KERAS_BACKEND"] = "jax"

from flax import linen as nn
from jax import numpy as jnp

try:
    from experiments.data import get_emnist
except ModuleNotFoundError:
    from data import get_emnist


class CNN32_10(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = jnp.reshape(x, (-1, 32, 32, 3))
        x = nn.Conv(16, (3, 3), padding="VALID")(x)
        x = nn.max_pool(x, (2, 2), (2, 2))
        x = nn.relu(x)
        x = nn.Conv(32, (3, 3), padding="VALID")(x)
        x = nn.max_pool(x, (2, 2), (2, 2))
        x = nn.relu(x)
        x = nn.Conv(64, (3, 3), padding="VALID")(x)
        x = nn.max_pool(x, (2, 2), (2, 2))
        x = nn.relu(x)
        x = jnp.reshape(x, (x.shape[0], -1))
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        x = nn.Dense(10)(x)
        return x


class CNN28_5(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = jnp.reshape(x, (-1, 28, 28, 1))
        x = nn.Conv(16, (3, 3), padding="VALID")(x)
        x = nn.relu(x)
        x = nn.Conv(16, (3, 3), padding="VALID")(x)
        x = nn.max_pool(x, (2, 2), (2, 2))
        x = nn.relu(x)
        x = nn.Conv(16, (3, 3), padding="VALID")(x)
        x = nn.max_pool(x, (2, 2), (2, 2))
        x = nn.relu(x)
        x = jnp.reshape(x, (x.shape[0], -1))
        x = nn.Dense(64)(x)
        x = nn.relu(x)
        x = nn.Dense(5)(x)
        return x


class CNN28_10(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = jnp.reshape(x, (-1, 28, 28, 1))
        x = nn.Conv(16, (3, 3), padding="VALID")(x)
        x = nn.relu(x)
        x = nn.Conv(32, (3, 3), padding="VALID")(x)
        x = nn.max_pool(x, (2, 2), (2, 2))
        x = nn.relu(x)
        x = nn.Conv(64, (3, 3), padding="VALID")(x)
        x = nn.max_pool(x, (2, 2), (2, 2))
        x = nn.relu(x)
        x = jnp.reshape(x, (x.shape[0], -1))
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        x = nn.Dense(10)(x)
        return x


class MLP(nn.Module):
    n_classes: int

    @nn.compact
    def __call__(self, x, training=True):
        x = nn.Dense(64, kernel_init=nn.initializers.he_uniform())(x)
        x = nn.relu(x)

        x = nn.Dense(128, kernel_init=nn.initializers.he_uniform())(x)
        x = nn.relu(x)

        x = nn.Dense(32, kernel_init=nn.initializers.he_uniform())(x)
        x = nn.relu(x)

        x = nn.Dense(self.n_classes)(x)  # No softmax, since we use loss function that includes it
        return x


class MLPBN(nn.Module):
    n_classes: int

    @nn.compact
    def __call__(self, x, training=False):
        x = nn.Dense(64, kernel_init=nn.initializers.he_uniform())(x)
        x = nn.relu(x)
        x = nn.BatchNorm(use_running_average=not training, use_scale=False, use_bias=False)(x)

        x = nn.Dense(128, kernel_init=nn.initializers.he_uniform())(x)
        x = nn.relu(x)
        x = nn.BatchNorm(use_running_average=not training, use_scale=False, use_bias=False)(x)

        x = nn.Dense(32, kernel_init=nn.initializers.he_uniform())(x)
        x = nn.relu(x)
        x = nn.BatchNorm(use_running_average=not training, use_scale=False, use_bias=False)(x)

        x = nn.Dense(self.n_classes)(x)  # No softmax, since we use loss function that includes it
        return x
