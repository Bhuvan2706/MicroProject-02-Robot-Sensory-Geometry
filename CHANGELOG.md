# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [2.0.0] - Unreleased

### Added

- Simulated training data for two object classes, person and machine (`src/dataset.py`)
- Training and test split and feature scaling
- Perceptron and logistic regression implemented with NumPy (`src/linear_classifier.py`)
- Accuracy and confusion matrix (`src/evaluation.py`)
- Plots of the decision boundaries and the training history (`src/classifier_plots.py`)
- Program that trains both classifiers and classifies the objects detected by the sensor (`classify_objects.py`)
- Unit tests for the dataset and the classifiers

## [1.0.0] - 2026-11-14

### Added

- 2D robot sensor with configurable heading, range and field of view
- Distance, direction, angle and projection calculations
- Detection of single and multiple objects
- Sensor plot saved to the `results` folder
- Unit tests for the sensor geometry
