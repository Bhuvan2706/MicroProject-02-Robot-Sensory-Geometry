from src.classifier_plots import plot_decision_boundaries, plot_training_history
from src.dataset import (
    CLASS_NAMES,
    FeatureScaler,
    generate_object_data,
    split_data
)
from src.evaluation import calculate_accuracy, calculate_confusion_matrix
from src.linear_classifier import LogisticRegression, Perceptron
from src.sensor_geometry import detect_multiple_objects

ROBOT_POSITION = [0, 0]
HEADING_ANGLE = 0
SENSOR_RANGE = 10
FOV_ANGLE = 90

OBJECT_POSITIONS = [[4, 1], [6, -3], [8, 4], [0, 5], [12, 0]]
OBJECT_FEATURES = [
    [0.45, 0.30],
    [1.05, 0.70],
    [0.60, 0.42],
    [0.95, 0.60],
    [0.50, 0.33]
]


def print_evaluation(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    matrix = calculate_confusion_matrix(y_test, predictions)

    print(f"\n--- {name} ---")
    print(f"Weights: {model.weights.round(3)}, Bias: {model.bias:.3f}")
    print(f"Test accuracy: {calculate_accuracy(y_test, predictions):.1%}")
    print(f"People classified as machines: {matrix[0, 1]}")
    print(f"Machines classified as people: {matrix[1, 0]}")


def classify_scene(model, scaler):
    detections = detect_multiple_objects(
        ROBOT_POSITION,
        OBJECT_POSITIONS,
        HEADING_ANGLE,
        SENSOR_RANGE,
        FOV_ANGLE
    )

    print("\n--- Robot Scene ---")

    for detection, features in zip(detections, OBJECT_FEATURES):
        index = detection["object_index"]

        if not detection["detected"]:
            print(f"Object {index}: not detected")
            continue

        probability = model.predict_probability(scaler.transform(features))
        label = int(probability >= 0.5)
        confidence = probability if label == 1 else 1 - probability

        print(
            f"Object {index}: {CLASS_NAMES[label]} "
            f"({confidence:.1%} confidence, "
            f"distance {detection['distance']:.2f})"
        )


def main():
    print("=" * 55)
    print("        LINEAR CLASSIFIER FROM SCRATCH")
    print("=" * 55)

    X, y = generate_object_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    scaler = FeatureScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    perceptron = Perceptron(learning_rate=0.1, epochs=50)
    perceptron.fit(X_train_scaled, y_train)

    logistic = LogisticRegression(learning_rate=0.5, epochs=300)
    logistic.fit(X_train_scaled, y_train)

    models = {"Perceptron": perceptron, "Logistic Regression": logistic}

    for name, model in models.items():
        print_evaluation(name, model, X_test_scaled, y_test)

    classify_scene(logistic, scaler)

    print()
    plot_decision_boundaries(models, scaler, X_test, y_test)
    plot_training_history(perceptron, logistic)


if __name__ == "__main__":
    main()
