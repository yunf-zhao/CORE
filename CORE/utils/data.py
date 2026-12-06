import os

import numpy as np
import torch
from scipy.io import loadmat
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler,
                                   QuantileTransformer, StandardScaler)

def split_data(seed, all_train_x, all_train_y, all_test_x, all_test_y):

    np.random.seed(seed)

    train_x = all_train_x
    train_y = all_train_y

    test_x = all_test_x
    test_y = all_test_y


    val_x = train_x
    val_y = train_y

    return (
        train_x.astype("float32"),
        train_y.astype("float32"),
        val_x.astype("float32"),
        val_y.astype("float32"),
        test_x.astype("float32"),
        test_y.astype("float32"),
    )

def _compute_knn_edges(X, k=10):

    n_samples = X.shape[0]
    k = min(k, n_samples - 1)

    if k < 1:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='auto').fit(X)
    _, indices = nbrs.kneighbors(X)

    edge_src = np.repeat(np.arange(n_samples), k)
    edge_dst = indices[:, 1:].flatten()

    return edge_src, edge_dst


def _compute_semantic_order(X_transformed, edges):

    edge_src, edge_dst = edges
    num_edges = len(edge_src)

    if num_edges == 0:
        return np.arange(X_transformed.shape[1])

    X_t = torch.FloatTensor(X_transformed)

    X_mean = torch.mean(X_t, dim=0)
    X_std = torch.std(X_t, dim=0) + 1e-8
    X_s = (X_t - X_mean) / X_std

    recon_scores = torch.zeros(X_t.shape[1])
    for k in range(X_t.shape[1]):
        global_var = torch.var(X_s[:, k])
        differences = X_s[edge_src, k] - X_s[edge_dst, k]
        local_smoothness = torch.mean(differences ** 2) + 1e-8
        recon_scores[k] = local_smoothness / (global_var + 1e-8)

    _, sorted_indices = torch.sort(recon_scores)

    return sorted_indices.numpy()


def load_dataset(dataset, seed, data_dir, knn_k=10,scaler_type="none"):

    np.random.seed(seed)

    npz_path = os.path.join(data_dir, f"{dataset}.npz")
    mat_path = os.path.join(data_dir, f"{dataset}.mat")

    if os.path.exists(mat_path) and dataset in {"arrhythmia", "glass", "ionosphere", "wbc"}:
        data = loadmat(mat_path)
    elif os.path.exists(npz_path):
        data = np.load(npz_path)
    elif os.path.exists(mat_path):
        data = loadmat(mat_path)
    else:
        raise FileNotFoundError(f"Dataset file not found for {dataset} under {data_dir}")

    label = data["y"].astype("float32").squeeze()
    x = data["X"].astype("float32")

    normal_data = x[label == 0]
    anom_data = x[label == 1]

    num_split = len(normal_data) // 2
    train_x = normal_data[:num_split]
    test_x = np.concatenate([normal_data[num_split:], anom_data], 0)

    train_y = np.zeros(len(train_x), dtype="float32")
    test_y = np.concatenate([np.zeros(len(normal_data[num_split:])), np.ones(len(anom_data))]).astype("float32")

    indices = np.random.permutation(len(test_x))
    test_x = test_x[indices]
    test_y = test_y[indices]

    if scaler_type == "minmax":
        scaler = MinMaxScaler()
    elif scaler_type == "std":
        scaler = StandardScaler()
    elif scaler_type == "quan":
        scaler = QuantileTransformer(output_distribution="normal")
    else:
        scaler = FunctionTransformer()

    scaler.fit(train_x)

    train_x = scaler.transform(train_x)
    test_x = scaler.transform(test_x)

    return (
        train_x.astype("float32"),
        train_y,
        test_x.astype("float32"),
        test_y,
    )