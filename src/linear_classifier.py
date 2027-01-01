import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class LinearClassifier:
    def __init__(self, learning_rate=0.1, epochs=100):
        if learning_rate <= 0 or epochs <= 0:
            raise ValueError("Learning rate and epochs must be positive.")

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0
        self.history = []

    def decision_function(self, X):
        if self.weights is None:
            raise RuntimeError("Train the classifier before using it.")

        return np.dot(X, self.weights) + self.bias

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, 0)


class Perceptron(LinearClassifier):
    def fit(self, X, y, seed=42):
        rng = np.random.default_rng(seed)
        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0
        self.history = []

        for _ in range(self.epochs):
            mistakes = 0

            for i in rng.permutation(len(X)):
                error = y[i] - self.predict(X[i])

                if error != 0:
                    self.weights += self.learning_rate * error * X[i]
                    self.bias += self.learning_rate * error
                    mistakes += 1

            self.history.append(mistakes)

            if mistakes == 0:
                break

        return self


class LogisticRegression(LinearClassifier):
    def predict_probability(self, X):
        return sigmoid(self.decision_function(X))

    def calculate_loss(self, X, y):
        p = np.clip(self.predict_probability(X), 1e-12, 1 - 1e-12)

        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def calculate_gradients(self, X, y):
        error = self.predict_probability(X) - y

        return X.T @ error / len(X), float(np.mean(error))

    def fit(self, X, y):
        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0
        self.history = []

        for _ in range(self.epochs):
            weight_gradient, bias_gradient = self.calculate_gradients(X, y)

            self.weights -= self.learning_rate * weight_gradient
            self.bias -= self.learning_rate * bias_gradient

            self.history.append(self.calculate_loss(X, y))

        return self
