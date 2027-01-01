import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.dataset import CLASS_NAMES, FEATURE_NAMES

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
COLORS = ["royalblue", "darkorange"]
MARKERS = ["o", "^"]


def save_and_show(fig, filename):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = RESULTS_DIR / filename

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    print(f"Graph saved to: {save_path}")

    plt.show()
    plt.close(fig)


def plot_decision_boundaries(models, scaler, X, y):
    x_values = np.linspace(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1, 300)
    y_values = np.linspace(X[:, 1].min() - 0.1, X[:, 1].max() + 0.1, 300)
    grid_x, grid_y = np.meshgrid(x_values, y_values)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    fig, axes = plt.subplots(1, len(models), figsize=(12, 5), sharey=True)

    for ax, (name, model) in zip(axes, models.items()):
        regions = model.predict(scaler.transform(points))
        regions = regions.reshape(grid_x.shape)

        ax.contourf(
            grid_x, grid_y, regions,
            levels=[-0.5, 0.5, 1.5], colors=COLORS, alpha=0.15
        )

        for label, class_name in enumerate(CLASS_NAMES):
            ax.scatter(
                X[y == label, 0], X[y == label, 1],
                color=COLORS[label], marker=MARKERS[label],
                edgecolor="white", s=50, label=class_name
            )

        ax.set_title(name)
        ax.set_xlabel(FEATURE_NAMES[0])

    axes[0].set_ylabel(FEATURE_NAMES[1])
    axes[0].legend(loc="upper left")
    save_and_show(fig, "decision_boundaries.png")


def plot_training_history(perceptron, logistic):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))

    left.plot(perceptron.history, color="royalblue")
    left.set_title("Perceptron")
    left.set_xlabel("Epoch")
    left.set_ylabel("Mistakes")

    right.plot(logistic.history, color="royalblue")
    right.set_title("Logistic Regression")
    right.set_xlabel("Epoch")
    right.set_ylabel("Loss")

    for ax in (left, right):
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle="--", alpha=0.4)

    save_and_show(fig, "training_history.png")
