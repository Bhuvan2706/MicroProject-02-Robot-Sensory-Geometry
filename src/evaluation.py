import numpy as np


def calculate_accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def calculate_confusion_matrix(y_true, y_pred):
    matrix = np.zeros((2, 2), dtype=int)

    for actual, predicted in zip(y_true, y_pred):
        matrix[actual, predicted] += 1

    return matrix
