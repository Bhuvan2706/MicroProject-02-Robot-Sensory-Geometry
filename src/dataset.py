import numpy as np

CLASS_NAMES = ["Person", "Machine"]
FEATURE_NAMES = ["Width (m)", "Reflected intensity"]


def generate_object_data(samples_per_class=200, seed=42):
    if samples_per_class <= 0:
        raise ValueError("Samples per class must be positive.")

    rng = np.random.default_rng(seed)

    people = rng.normal(
        loc=[0.5, 0.35],
        scale=[0.10, 0.10],
        size=(samples_per_class, 2)
    )
    machines = rng.normal(
        loc=[0.9, 0.65],
        scale=[0.20, 0.12],
        size=(samples_per_class, 2)
    )

    X = np.vstack([people, machines])
    X[:, 0] = np.clip(X[:, 0], 0.1, None)
    X[:, 1] = np.clip(X[:, 1], 0.0, 1.0)

    y = np.array([0] * samples_per_class + [1] * samples_per_class)

    return X, y


def split_data(X, y, test_ratio=0.2, seed=42):
    if not 0 < test_ratio < 1:
        raise ValueError("Test ratio must be between 0 and 1.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    test_size = int(len(X) * test_ratio)

    test = order[:test_size]
    train = order[test_size:]

    return X[train], X[test], y[train], y[test]


class FeatureScaler:
    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)

        if np.any(self.std == 0):
            raise ValueError("A feature with constant values cannot be scaled.")

        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean) / self.std