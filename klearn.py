#!/usr/bin/env python 

import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs
import numpy as np

donnees, labels = make_blobs(
    n_samples=200,
    centers=3,
    cluster_std=3
)

scaler = StandardScaler()
uni_donnees = scaler.fit_transform(donnees)

class KMean:
    def __init__(self, k=3, max_iter=100):
        self.k = k
        self.max_iter = max_iter
        self.centroids = None
        self.labels = None

    def fit(self, X):
        indices_aleatoires = np.random.choice(len(X), self.k, replace=False)
        self.centroids = X[indices_aleatoires].copy()

        for _ in range(self.max_iter):
            self.labels = self._assigner_points(X)
            nouveaux_centroids = self._calculer_centroids(X)
            if np.allclose(self.centroids, nouveaux_centroids):
                break

            self.centroids = nouveaux_centroids

    def _assigner_points(self, X):
        labels = []
        for point in X:
            distances = [np.linalg.norm(point - c) for c in self.centroids]
            labels.append(np.argmin(distances))
        return np.array(labels)

    def _calculer_centroids(self, X):
        nouveaux_centroids = []
        for i in range(self.k):
            points_du_cluster = X[self.labels == i]
            if len(points_du_cluster) == 0:
                nouveaux_centroids.append(self.centroids[i])
            else:
                nouveaux_centroids.append(points_du_cluster.mean(axis=0))
        return np.array(nouveaux_centroids)

    def mse(self, X):
        erreurs = []
        for i in range(self.k):
            points_du_cluster = X[self.labels == i]
            if len(points_du_cluster) > 0:
                distances_carrees = np.sum((points_du_cluster - self.centroids[i]) ** 2, axis=1)
                erreurs.append(distances_carrees.mean())
        return np.mean(erreurs)

# npm.max(data,axis=0)