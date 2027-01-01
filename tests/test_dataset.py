import numpy as np
import pytest

from src.dataset import FeatureScaler, generate_object_data, split_data


def test_generated_data_shape():
    X, y = generate_object_data(samples_per_class=50)

    assert X.shape == (100, 2)
    assert np.sum(y == 0) == 50
    assert np.sum(y == 1) == 50


def test_same_seed_gives_same_data():
    first, _ = generate_object_data(seed=1)
    second, _ = generate_object_data(seed=1)

    np.testing.assert_array_equal(first, second)


def test_invalid_sample_count():
    with pytest.raises(ValueError):
        generate_object_data(samples_per_class=0)


def test_split_uses_every_sample_once():
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10)

    X_train, X_test, y_train, y_test = split_data(X, y, test_ratio=0.2)

    assert len(X_train) == 8
    assert len(X_test) == 2
    assert sorted([*y_train, *y_test]) == list(range(10))
    np.testing.assert_array_equal(X_train[:, 0], y_train * 2)


@pytest.mark.parametrize("test_ratio", [0, 1, -0.5])
def test_invalid_test_ratio(test_ratio):
    with pytest.raises(ValueError):
        split_data(np.zeros((4, 2)), np.zeros(4), test_ratio)


def test_scaler():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])

    scaled = FeatureScaler().fit(X).transform(X)

    np.testing.assert_allclose(scaled.mean(axis=0), [0, 0], atol=1e-12)
    np.testing.assert_allclose(scaled.std(axis=0), [1, 1])


def test_scaler_rejects_constant_feature():
    with pytest.raises(ValueError):
        FeatureScaler().fit(np.array([[1.0, 5.0], [2.0, 5.0]]))
