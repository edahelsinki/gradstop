import os
import jax
from pathlib import Path
from urllib import request
from zipfile import ZipFile

from scipy.io import matlab
import numpy as np
import jax.numpy as jnp
from sklearn.model_selection import train_test_split
from keras.datasets import cifar10
from typing import Optional, Tuple, List, Union
import openml
import kagglehub
from PIL import Image
import shutil

DATA_DIR = Path(__file__).parent.parent / "data"


def download_file(url: str, name: str) -> Path:
    path = DATA_DIR / name
    if not path.exists():
        print("Dowloading", name)
        request.urlretrieve(url, path)
    return path


def get_emnist(train: bool = False) -> tuple[np.ndarray, np.ndarray]:
    # CITATION: Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). EMNIST: an extension of MNIST to handwritten letters. Retrieved from http://arxiv.org/abs/1702.05373
    np_path = DATA_DIR / "emnist_numpy.npz"
    if not np_path.exists():
        np_path.parent.mkdir(parents=True, exist_ok=True)
        mat_path = download_file(
            "https://rds.westernsydney.edu.au/Institutes/MARCS/BENS/EMNIST/emnist-matlab.zip",
            "emnist_matlab.zip",
        )
        with ZipFile(mat_path) as zip:
            with zip.open("matlab/emnist-digits.mat") as f:
                mat = matlab.loadmat(f)
        train_X = mat["dataset"][0, 0][0][0, 0][0]
        train_y = mat["dataset"][0, 0][0][0, 0][1]
        test_X = mat["dataset"][0, 0][1][0, 0][0]
        test_y = mat["dataset"][0, 0][1][0, 0][1]
        np.savez_compressed(
            np_path, train_X=train_X, train_y=train_y, test_X=test_X, test_y=test_y
        )
    with np.load(np_path) as f:
        X = f["train_X" if train else "test_X"]
        y = f["train_y" if train else "test_y"]
    return X.reshape((-1, 28, 28)).transpose((0, 2, 1)).astype(np.float32) / 255.0, y


def get_emnist_transfer():
    train = get_emnist(True)
    test = get_emnist(False)
    train_mask = train[1][:, 0] < 5
    test_mask = test[1][:, 0] < 5
    train2 = (train[0][~train_mask], train[1][~train_mask, 0] - 5)
    test2 = (test[0][~test_mask], test[1][~test_mask, 0] - 5)
    train = tuple((train[0][train_mask], train[1][train_mask, 0]))
    test = tuple((test[0][test_mask], test[1][test_mask, 0]))
    return (
        ((train[0], train[1]), (test[0], test[1])),
        (
            (train2[0], train2[1]),
            (test2[0], test2[1]),
        ),
    )


def get_cifar10(transfer_classes=None):
    # download cifar10 dataset locally because it creates problems on the cluster
    # cifar10.load_data() loads the dataset in the memory, thus it has to download it every time
    # (x_train, y_train), (x_test, y_test) = cifar10.load_data()

    np_path = DATA_DIR / "cifar-10.npz"
    if not np_path.exists():
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        np.savez_compressed(
            np_path,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
        )

    with np.load(np_path) as f:
        x_train, y_train, x_test, y_test = f["x_train"], f["y_train"], f["x_test"], f["y_test"]
        print("Load data from local file")

    x_train = (x_train / 255.0).astype(np.float32)
    x_test = (x_test / 255.0).astype(np.float32)
    if transfer_classes is None:
        return x_train, y_train[:, 0], x_test, y_test[:, 0]
    mask_train = np.sum([y_train[:, 0] == x for x in transfer_classes], axis=0).astype(bool)
    mask_test = np.sum([y_test[:, 0] == x for x in transfer_classes], axis=0).astype(bool)

    return (
        (
            (x_train[~mask_train], y_train[~mask_train, 0]),
            (x_test[~mask_test], y_test[~mask_test, 0]),
        ),
        (
            (x_train[mask_train], y_train[mask_train, 0]),
            (x_test[mask_test], y_test[mask_test, 0]),
        ),
    )


def get_circle(key: jax.random.PRNGKey, dataset_size: int, test_size: float):
    X = jax.random.uniform(key, shape=(dataset_size, 2), minval=-2, maxval=2)
    y = (jnp.sqrt(jnp.sum(jnp.square(X), axis=1)) <= 1.0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size)
    return X_train, X_test, y_train, y_test


def find_path(dir_name: str = "data") -> Path:
    path = Path(dir_name)
    if not path.is_absolute():
        # Use the path of this file to find the root directory of the project
        path = Path(__file__).parent.parent.parent / dir_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _get_dataset(id: int, cache_dir: Union[str, Path]) -> openml.OpenMLDataset:
    # cache dataset locally because it causes problems on clusters otherwise
    cache_path = DATA_DIR / "fmnist.npz"
    if not cache_path.exists():
        apikey_file = Path(__file__).parent.parent / "openml_apikey.txt"
        if os.path.exists(apikey_file):
            with open(apikey_file, "r") as f:
                key = f.readline().strip()
                if len(key) > 0 and key is not None and key[0] != "#":
                    openml.config.apikey = key
                else:
                    raise ValueError(
                        "OpenML API key is empty. Please provide a valid OpenML API key in 'openml_apikey.txt'."
                    )
        else:
            raise FileNotFoundError(
                "OpenML API key file not found. Please create a file named 'openml_apikey.txt' "
                "in the parent directory with your OpenML API key."
            )

        # OpenML can handle the caching of datasets
        openml.config.cache_directory = cache_dir
        dataset = openml.datasets.get_dataset(
            id,
            download_data=True,
            download_qualities=True,
            download_features_meta_data=True,
        )
        X, y, _, attribute_names = dataset.get_data(
            target=dataset.default_target_attribute, dataset_format="dataframe"
        )
        X, Y = X.to_numpy(), y.to_numpy().astype(int)
        X = X / 255.0
        # Y = np.eye(10, dtype=X.dtype)[Y]
        Y = Y[:, None]
        np.savez_compressed(cache_path, X=X, Y=Y, attribute_names=attribute_names)
    else:
        with np.load(cache_path) as f:
            print("Loaded from the file")
            X, Y, attribute_names = f["X"], f["Y"], f["attribute_names"]
    return X, Y, attribute_names


def get_fashion_mnist(
    names: bool = False, data_dir: str = "data"
) -> Tuple[np.ndarray, np.ndarray, Optional[List[str]]]:
    dir = find_path(data_dir)
    X, Y, attribute_names = _get_dataset(40996, dir)

    if names:
        return X, Y, attribute_names
    else:
        return X, Y


def get_fashion_mnist_transfer(transfer_classes, test_size: Union[float, int] = 20_000):
    X, Y = get_fashion_mnist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=test_size, random_state=42
    )
    train = (X_train, y_train)
    test = (X_test, y_test)
    train_mask = np.sum([train[1][:, 0] == x for x in transfer_classes], axis=0).astype(
        bool
    )
    test_mask = np.sum([test[1][:, 0] == x for x in transfer_classes], axis=0).astype(
        bool
    )
    train2 = (train[0][train_mask], train[1][train_mask, 0])
    test2 = (test[0][test_mask], test[1][test_mask, 0])
    train = tuple((train[0][~train_mask], train[1][~train_mask, 0]))
    test = tuple((test[0][~test_mask], test[1][~test_mask, 0]))
    return (
        (train, test),
        (train2, test2),
    )


def get_intel(train: bool = False):
    cache_path = DATA_DIR / "intel.npz"
    if not cache_path.exists():
        # redownload files
        path = kagglehub.dataset_download("puneet6060/intel-image-classification")
        path = Path(path)
        classes = {
            "buildings": 0,
            "forest": 1,
            "glacier": 2,
            "mountain": 3,
            "sea": 4,
            "street": 5,
        }
        X_train = []
        X_test = []
        y_train = []
        y_test = []
        for path_str in ["train", "test"]:
            for class_name, class_id in classes.items():
                image_path = path / f"seg_{path_str}/seg_{path_str}"
                train_images = list(Path(image_path / class_name).glob("*.jpg"))
                num_images = len(train_images)
                X_class = np.empty((num_images, 224, 224, 3), dtype=np.uint8)
                for i, img_path in enumerate(train_images):
                    with Image.open(img_path) as im:
                        if im.size != (150, 150):
                            continue
                        # resize to RESNET image size
                        im = im.resize((224, 224), Image.Resampling.LANCZOS)
                        im_array = np.array(im, dtype=np.uint8)
                        X_class[i, :, :, :] = im_array
                if path_str == "train":
                    X_train.append(X_class)
                    y_train.append(np.ones((num_images, 1)) * class_id)
                else:
                    X_test.append(X_class)
                    y_test.append(np.ones((num_images, 1)) * class_id)
        # normalise
        X_train = np.concatenate(X_train, axis=0).astype(np.uint8)
        X_test = np.concatenate(X_test, axis=0).astype(np.uint8)
        y_train = np.concatenate(y_train, axis=0)
        y_test = np.concatenate(y_test, axis=0)
        np.savez_compressed(
            cache_path, train_X=X_train, train_y=y_train, test_X=X_test, test_y=y_test
        )
        # remove kagglehub files
        shutil.rmtree(path)
    with np.load(cache_path) as f:
        X = f["train_X" if train else "test_X"]
        y = f["train_y" if train else "test_y"]
    return X, y


if __name__ == "__main__":
    print("Downloading all datasets...")

    if not os.path.exists(DATA_DIR):
        os.mkdir(DATA_DIR)

    get_cifar10()
    get_emnist()
    get_fashion_mnist()
    get_intel()
