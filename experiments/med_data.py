from ucimlrepo import fetch_ucirepo
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

import jax.numpy as jnp


def load_dataset(name):
    """
    Loads a dataset from UCI Machine Learning Repository.
    :param name: dataset name, one of ['heart_disease', 'diabetes', 'breast_cancer', 'hepatitis']
    :return: X, y (numpy arrays of input features and target labels)
    """
    if name == 'heart_disease':
        print("Loading heart disease dataset")
        heart_disease = fetch_ucirepo(id=45)
        X = heart_disease.data.features
        y = heart_disease.data.targets
        print("Total dataset ", X.shape, y.shape)

        # drop missing values
        X = X.dropna()
        y = y.loc[X.index]
        y = y.squeeze()
        print("After dropping missing values ", X.shape, y.shape)

    elif name == 'diabetes':
        print("Loading diabetes dataset")
        diabetes = fetch_openml(name="diabetes", version=1, as_frame=False)
        X, y = diabetes.data, diabetes.target
        print("Total dataset ", X.shape, y.shape)

    elif name == 'breast_cancer':
        print("Loading breast cancer dataset")
        data = load_breast_cancer()
        X, y = data['data'], data['target']
        print("Total dataset ", X.shape, y.shape)

    elif name == 'hepatitis':
        print("Loading hepatitis dataset")
        hepatitis = fetch_ucirepo(id=46)
        X = hepatitis.data.features
        y = hepatitis.data.targets
        print("Total dataset ", X.shape, y.shape)

        # fill missing values
        X = X.fillna(0)
        y = y.squeeze()

    else:
        raise ValueError("Invalid dataset name")

    return X, y


def get_splits(X, y):
    """
    Splits the dataset into training, validation (if it is used), and test sets.
    :param X: input features
    :param y: target labels
    :return: num classes and tuple of splits (X_train, X_train_val, X_val, X_test, y_train, y_train_val, y_val, y_test)
    """
    # Convert target labels to integer encoding automatically
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)  # Converts categorical labels to integer classes
    num_classes = len(label_encoder.classes_)  # Number of unique classes
    print("The number of classes is ", num_classes)

    ## Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("Train-test split ", X_train.shape, X_test.shape, y_train.shape, y_test.shape)

    # split train set into train and validation sets
    X_train_val, X_val, y_train_val, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42,
                                                              stratify=y_train)
    print("Train-validation split ", X_train_val.shape, X_val.shape, y_train_val.shape, y_val.shape)

    return num_classes, (X_train, X_train_val, X_val, X_test, y_train, y_train_val, y_val, y_test)


def get_curr_splits(splits, use_val):
    """
    Returns the dataset splits based on whether a validation set is used or not.
    :param splits: a tuple data splits provided by `get_splits` function
    :param use_val: boolean flag indicating whether to a validation set is used or not
    :return: tuple of splits (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    X_train, X_train_val, X_val, X_test, y_train, y_train_val, y_val, y_test = splits
    if use_val:
        curr_splits = (X_train_val, X_val, X_test, y_train_val, y_val, y_test)
    else:
        curr_splits = (X_train, None, X_test, y_train, None, y_test)
    return curr_splits


def preprocess_data(splits):
    """
    Preprocesses the dataset splits by standardizing the features and converting them to JAX arrays.
    :param splits: a tuple data splits provided by `get_splits` function
    :return: a tuple of preprocessed splits
    """
    X_train, X_train_val, X_val, X_test, y_train, y_train_val, y_val, y_test = splits

    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_train_val = scaler.transform(X_train_val)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Convert to JAX arrays
    X_train, X_train_val, X_val, X_test = jnp.array(X_train), jnp.array(X_train_val), jnp.array(X_val), jnp.array(X_test)
    y_train, y_train_val, y_val, y_test = jnp.array(y_train), jnp.array(y_train_val), jnp.array(y_val), jnp.array(y_test)

    return (X_train, X_train_val, X_val, X_test, y_train, y_train_val, y_val, y_test)
