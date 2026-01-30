#!/usr/bin/env python3
"""
Module pour PCA (ACP) manuelle sur sklearn.datasets.load_digits
Refactorisé pour être importable depuis `src` et appelé via `main()`.
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from mpl_toolkits.mplot3d import Axes3D  # nécessaire pour la 3D

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def load_data():
    digits = load_digits()
    X = digits.data.astype(float)
    y = digits.target
    return X, y


def compute_pca(X):
    n_samples = X.shape[0]
    mean_vector = X.mean(axis=0)
    X_centered = X - mean_vector
    covariance_matrix = (X_centered.T @ X_centered) / (n_samples - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    explained_variance_ratio = eigenvalues / eigenvalues.sum()
    cumulative_variance = np.cumsum(explained_variance_ratio)
    return {
        "mean_vector": mean_vector,
        "X_centered": X_centered,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "explained_variance_ratio": explained_variance_ratio,
        "cumulative_variance": cumulative_variance,
    }


def project(X_centered, eigenvectors, k):
    W = eigenvectors[:, :k]
    Z = X_centered @ W
    return Z


def plot_2d(Z, y, save_figures=False):
    plt.figure(figsize=(6, 6))
    plt.scatter(Z[:, 0], Z[:, 1], c=y)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Projection PCA en 2D")
    plt.grid(True)
    if save_figures:
        ensure_results_dir()
        out = os.path.join(RESULTS_DIR, "pca_2d.png")
        plt.savefig(out, dpi=300)
        print(f"Figure sauvegardée: {out}")
    plt.show()


def plot_3d(Z, y, save_figures=False):
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(Z[:, 0], Z[:, 1], Z[:, 2], c=y)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title("Projection PCA en 3D")
    if save_figures:
        ensure_results_dir()
        out = os.path.join(RESULTS_DIR, "pca_3d.png")
        plt.savefig(out, dpi=300)
        print(f"Figure sauvegardée: {out}")
    plt.show()


def plot_explained_variance(explained_variance_ratio, save_figures=False):
    plt.figure(figsize=(6, 4))
    plt.plot(explained_variance_ratio * 100, marker='o')
    plt.xlabel("Indice des composantes principales")
    plt.ylabel("Variance expliquée (%)")
    plt.title("Variance expliquée par composante")
    plt.grid(True)
    if save_figures:
        ensure_results_dir()
        out = os.path.join(RESULTS_DIR, "variance_expliquee.png")
        plt.savefig(out, dpi=300)
        print(f"Figure sauvegardée: {out}")
    plt.show()


def main(argv=None):
    parser = argparse.ArgumentParser(description="ACP (PCA) manuelle sur digits")
    parser.add_argument("--k", type=int, default=2,
                        help="Nombre de composantes principales à conserver")
    parser.add_argument("--save_figures", action="store_true",
                        help="Sauvegarder les figures dans le dossier results/")
    args = parser.parse_args(argv)

    k = args.k

    X, y = load_data()
    n_samples, n_features = X.shape
    print(f"Dataset chargé : {n_samples} images, {n_features} pixels par image")

    pca = compute_pca(X)
    explained_variance_ratio = pca["explained_variance_ratio"]
    cumulative_variance = pca["cumulative_variance"]

    if k <= 0 or k > n_features:
        raise ValueError("k doit être entre 1 et le nombre de features")

    print(f"Variance expliquée cumulée pour k={k} : {cumulative_variance[k-1]*100:.2f}%")

    Z = project(pca["X_centered"], pca["eigenvectors"], k)

    if k == 2:
        plot_2d(Z, y, save_figures=args.save_figures)
    elif k == 3:
        plot_3d(Z, y, save_figures=args.save_figures)
    else:
        print(f"Projection calculée pour k={k}. Pas de visualisation 2D/3D disponible pour k>3")

    plot_explained_variance(explained_variance_ratio, save_figures=args.save_figures)


if __name__ == "__main__":
    main()
