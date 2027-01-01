import numpy as np
import pytest

from src.dataset import FeatureScaler, generate_object_data, split_data
from src.evaluation import calculate_accuracy, calculate_confusion_matrix
from src.linear_classifier import LogisticRegression, Perceptron, sigmoid

INPUTS = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
AND = np.array([0, 0, 0, 1])
XOR = np.array([0, 1, 1, 0])

both_models = pytest.mark.parametrize(
    "model",
    [
        Perceptron(learning_rate=0.1, epochs=100),
        LogisticRegression(learning_rate=1.0, epochs=2000)
    ],
    ids=["perceptron", "logistic"]
)


def test_sigmoid():
    assert sigmoid(0) == pytest.approx(0.5)
    assert sigmoid(1000) == pytest.approx(1.0)
    assert sigmoid(-1000) == pytest.approx(0.0)


@both_models
def test_learns_and(model):
    model.fit(INPUTS, AND)

    np.testing.assert_array_equal(model.predict(INPUTS), AND)


@both_models
def test_cannot_learn_xor(model):
    model.fit(INPUTS, XOR)

    assert calculate_accuracy(XOR, model.predict(INPUTS)) < 1


def test_perceptron_stops_without_mistakes():
    model = Perceptron(epochs=100).fit(INPUTS, AND)

    assert model.history[-1] == 0
    assert len(model.history) < 100


def test_logistic_loss_decreases():
    model = LogisticRegression(learning_rate=0.1, epochs=200)
    model.fit(INPUTS, AND)

    assert np.all(np.diff(model.history) < 0)


def test_logistic_gradient():
    model = LogisticRegression()
    model.weights = np.array([0.3, -0.2])
    step = np.array([1e-6, 0.0])

    gradient, _ = model.calculate_gradients(INPUTS, AND)

    model.weights = np.array([0.3, -0.2]) + step
    loss_above = model.calculate_loss(INPUTS, AND)
    model.weights = np.array([0.3, -0.2]) - step
    loss_below = model.calculate_loss(INPUTS, AND)

    expected = (loss_above - loss_below) / 2e-6
    assert gradient[0] == pytest.approx(expected, abs=1e-6)


@both_models
def test_classifies_objects(model):
    X_train, X_test, y_train, y_test = split_data(*generate_object_data())
    scaler = FeatureScaler().fit(X_train)

    model.fit(scaler.transform(X_train), y_train)
    predictions = model.predict(scaler.transform(X_test))

    assert calculate_accuracy(y_test, predictions) > 0.9


@pytest.mark.parametrize("model_class", [Perceptron, LogisticRegression])
def test_predict_before_training(model_class):
    with pytest.raises(RuntimeError):
        model_class().predict(INPUTS)


@pytest.mark.parametrize("settings", [{"learning_rate": 0}, {"epochs": 0}])
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        Perceptron(**settings)


def test_confusion_matrix():
    matrix = calculate_confusion_matrix([0, 0, 1, 1, 1], [0, 1, 1, 1, 0])

    np.testing.assert_array_equal(matrix, [[1, 1], [1, 2]])
