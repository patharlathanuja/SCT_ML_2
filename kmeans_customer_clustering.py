"""
kmeans_customer_clustering.py
Retail customer segmentation using a pure-Python K-means implementation.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

FeatureVector = List[float]
Customer = Dict[str, object]


def euclidean_distance(a: FeatureVector, b: FeatureVector) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class KMeans:
    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: Optional[int] = None,
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids: List[FeatureVector] = []
        self.labels: List[int] = []

    def _initialize_centroids(self, data: List[FeatureVector]) -> None:
        rng = random.Random(self.random_state)
        self.centroids = rng.sample(data, self.n_clusters)

    def _assign_clusters(self, data: List[FeatureVector]) -> List[int]:
        return [
            min(range(self.n_clusters), key=lambda idx: euclidean_distance(point, self.centroids[idx]))
            for point in data
        ]

    def _compute_centroids(self, data: List[FeatureVector], labels: List[int]) -> List[FeatureVector]:
        clusters: List[List[FeatureVector]] = [[] for _ in range(self.n_clusters)]
        for point, label in zip(data, labels):
            clusters[label].append(point)

        new_centroids: List[FeatureVector] = []
        for cluster in clusters:
            if cluster:
                size = len(cluster)
                centroid = [sum(features) / size for features in zip(*cluster)]
            else:
                centroid = self.centroids[len(new_centroids)]
            new_centroids.append(centroid)
        return new_centroids

    def fit(self, data: List[FeatureVector]) -> None:
        if len(data) < self.n_clusters:
            raise ValueError("Number of clusters must be smaller than number of data points.")

        self._initialize_centroids(data)
        self.labels = [0] * len(data)

        for iteration in range(self.max_iter):
            new_labels = self._assign_clusters(data)
            new_centroids = self._compute_centroids(data, new_labels)

            shift = sum(
                euclidean_distance(old, new)
                for old, new in zip(self.centroids, new_centroids)
            )
            self.centroids = new_centroids
            self.labels = new_labels

            if shift <= self.tol:
                break

    def predict(self, data: List[FeatureVector]) -> List[int]:
        if not self.centroids:
            raise ValueError("Model has not been fitted yet.")
        return self._assign_clusters(data)


def normalize_features(data: List[FeatureVector]) -> List[FeatureVector]:
    if not data:
        return []

    transposed = list(zip(*data))
    normalized: List[FeatureVector] = []
    ranges: List[Tuple[float, float]] = []

    for feature in transposed:
        minimum = min(feature)
        maximum = max(feature)
        ranges.append((minimum, maximum))

    for row in data:
        normalized_row = []
        for value, (minimum, maximum) in zip(row, ranges):
            if maximum == minimum:
                normalized_row.append(0.0)
            else:
                normalized_row.append((value - minimum) / (maximum - minimum))
        normalized.append(normalized_row)

    return normalized


def build_feature_matrix(customers: List[Customer]) -> List[FeatureVector]:
    return [
        [
            float(customer["total_spent"]),
            float(customer["purchase_count"]),
            float(customer["avg_basket_value"]),
            float(customer["days_since_last_purchase"]),
        ]
        for customer in customers
    ]


def sample_customers() -> List[Customer]:
    return [
        {"customer_id": "C001", "total_spent": 1200, "purchase_count": 15, "avg_basket_value": 80, "days_since_last_purchase": 12},
        {"customer_id": "C002", "total_spent": 320, "purchase_count": 8, "avg_basket_value": 40, "days_since_last_purchase": 45},
        {"customer_id": "C003", "total_spent": 5400, "purchase_count": 34, "avg_basket_value": 158.82, "days_since_last_purchase": 5},
        {"customer_id": "C004", "total_spent": 80, "purchase_count": 3, "avg_basket_value": 26.66, "days_since_last_purchase": 110},
        {"customer_id": "C005", "total_spent": 2500, "purchase_count": 22, "avg_basket_value": 113.64, "days_since_last_purchase": 10},
        {"customer_id": "C006", "total_spent": 680, "purchase_count": 11, "avg_basket_value": 61.82, "days_since_last_purchase": 28},
        {"customer_id": "C007", "total_spent": 410, "purchase_count": 6, "avg_basket_value": 68.33, "days_since_last_purchase": 72},
        {"customer_id": "C008", "total_spent": 1150, "purchase_count": 18, "avg_basket_value": 63.89, "days_since_last_purchase": 20},
        {"customer_id": "C009", "total_spent": 90, "purchase_count": 1, "avg_basket_value": 90, "days_since_last_purchase": 200},
        {"customer_id": "C010", "total_spent": 3750, "purchase_count": 27, "avg_basket_value": 138.89, "days_since_last_purchase": 8},
        {"customer_id": "C011", "total_spent": 990, "purchase_count": 14, "avg_basket_value": 70.71, "days_since_last_purchase": 30},
        {"customer_id": "C012", "total_spent": 210, "purchase_count": 5, "avg_basket_value": 42, "days_since_last_purchase": 65},
        {"customer_id": "C013", "total_spent": 3400, "purchase_count": 25, "avg_basket_value": 136, "days_since_last_purchase": 14},
        {"customer_id": "C014", "total_spent": 160, "purchase_count": 4, "avg_basket_value": 40, "days_since_last_purchase": 90},
        {"customer_id": "C015", "total_spent": 2850, "purchase_count": 19, "avg_basket_value": 150, "days_since_last_purchase": 7},
    ]


def summarize_clusters(customers: List[Customer], labels: List[int], centroids: List[FeatureVector]) -> None:
    cluster_map: Dict[int, List[Customer]] = {}
    for customer, label in zip(customers, labels):
        cluster_map.setdefault(label, []).append(customer)

    print("Customer segmentation results:")
    for cluster_id, members in sorted(cluster_map.items()):
        print(f"\nCluster {cluster_id} ({len(members)} customers):")
        for customer in members:
            print(
                f"  {customer['customer_id']}: total={customer['total_spent']}, "
                f"count={customer['purchase_count']}, avg={customer['avg_basket_value']}, "
                f"days_since_last={customer['days_since_last_purchase']}"
            )
        if cluster_id < len(centroids):
            centroid = centroids[cluster_id]
            print(
                f"  Centroid -> total_spent={centroid[0]:.2f}, purchase_count={centroid[1]:.2f}, "
                f"avg_basket_value={centroid[2]:.2f}, days_since_last={centroid[3]:.2f}"
            )


if __name__ == "__main__":
    customers = sample_customers()
    features = build_feature_matrix(customers)
    normalized_features = normalize_features(features)

    model = KMeans(n_clusters=3, max_iter=100, tol=1e-4, random_state=0)
    model.fit(normalized_features)
    labels = model.predict(normalized_features)

    summarize_clusters(customers, labels, model.centroids)
