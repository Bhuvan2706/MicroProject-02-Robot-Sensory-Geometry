# MicroProject-02-Robot-Sensory-Geometry

A Python-based 2D robot perception project. A simulated sensor uses vector mathematics to detect objects within a configurable sensing range and field of view (FOV). A linear classifier, implemented with NumPy only, then decides whether each detected object is a person or a machine.

The project demonstrates fundamental concepts used in robotics and machine learning, including vector geometry, geometric object detection, the perceptron, logistic regression, and gradient descent.

![Decision boundaries of the perceptron and logistic regression](results/decision_boundaries.png)

## Project Evolution

This project grows version by version from a basic idea. Each version is kept in its own branch, and `main` always has the newest one.

| Version | What it adds | Code |
|---|---|---|
| V1 | Object detection with sensor range and field of view | [feature/v1-sensor-geometry](https://github.com/Bhuvan2706/MicroProject-02-Robot-Sensory-Geometry/tree/feature/v1-sensor-geometry) |
| V2 | Classification of detected objects with a perceptron and logistic regression | [feature/v2-linear-classifier](https://github.com/Bhuvan2706/MicroProject-02-Robot-Sensory-Geometry/tree/feature/v2-linear-classifier) |
| V3 | Multisensor simulation with measurement noise | Planned |

## Project Overview

A robot equipped with a directional sensor must determine whether nearby objects fall within its sensing region.

This simulator models a robot in a two-dimensional environment and evaluates object visibility using two geometric conditions:

1. The object must be within the sensor's maximum detection range.
2. The object must lie within the sensor's field of view.

An object is detected only when both conditions are satisfied.

The simulator accepts user-defined inputs, calculates detection results, and generates a visualization using Matplotlib.

Version 2 adds a second question: what is the detected object? Each object is described by its width and its reflected intensity, and a trained linear classifier labels it as a person or a machine.

## Features

**Version 2: object classification**

- Simulated training data for two object classes
- Training and test split and feature scaling
- Perceptron trained on its mistakes
- Logistic regression trained with gradient descent
- Accuracy and confusion matrix
- Plots of the decision boundaries and the training history
- Classification of the objects detected by the sensor

**Version 1: sensor geometry**

- Interactive robot position configuration
- Configurable sensor heading angle
- Adjustable sensor detection range
- Adjustable field of view from 0° to 360°
- Support for multiple object coordinates
- Euclidean distance calculations
- Relative position and vector normalization
- Dot product and angular calculations
- Vector projection
- Object detection based on range and FOV
- Floating-point tolerance for boundary comparisons
- 2D sensor visualization using Matplotlib
- Automatic saving of simulation results
- Automated unit testing with pytest

## Mathematical Foundations

### 1. Relative Position

Given robot position $R=(x_r,y_r)$ and object position $O=(x_o,y_o)$, the relative position is:

```math
\vec{v}=O-R
```

### 2. Euclidean Distance

The distance between the robot and an object is:

```math
d=\sqrt{(x_o-x_r)^2+(y_o-y_r)^2}
```

An object is within sensor range when:

```math
d\leq r_{\max}
```

### 3. Sensor Direction

For sensor heading angle $\theta$, the sensor direction vector is:

```math
\vec{s}=
\begin{bmatrix}
\cos\theta\\
\sin\theta
\end{bmatrix}
```

Angles are converted from degrees to radians before evaluating trigonometric functions.

### 4. Angle Between Vectors

The angle between the sensor direction and the relative object position is calculated using the dot product:

```math
\alpha=\cos^{-1}\left(
\frac{\vec{s}\cdot\vec{v}}
{\|\vec{s}\|\|\vec{v}\|}
\right)
```

### 5. Field-of-View Detection

An object is inside the sensor's field of view when:

```math
\alpha\leq\frac{\mathrm{FOV}}{2}
```

### 6. Final Detection Condition

An object is detected when:

```math
\mathrm{Detected}=
(d\leq r_{\max})
\land
\left(\alpha\leq\frac{\mathrm{FOV}}{2}\right)
```

Small numerical tolerances are applied to boundary comparisons to account for floating-point precision.

### 7. Linear Classifier

Each feature is scaled with the mean $\mu$ and standard deviation $\sigma$ of the training data:

```math
x'=\frac{x-\mu}{\sigma}
```

Both classifiers compute a score from the scaled features:

```math
z=w_1x'_1+w_2x'_2+b
```

The object is classified as a machine when $z\geq 0$ and as a person otherwise. The line $z=0$ is the decision boundary.

### 8. Perceptron

The perceptron updates its weights only when a prediction $\hat{y}$ is wrong. With learning rate $\eta$:

```math
\vec{w}\leftarrow\vec{w}+\eta\,(y-\hat{y})\,\vec{x}
\qquad
b\leftarrow b+\eta\,(y-\hat{y})
```

It stops when it makes no mistakes, which is only possible when a straight line separates the two classes.

### 9. Logistic Regression

Logistic regression converts the score into the probability that the object is a machine:

```math
p=\frac{1}{1+e^{-z}}
```

Gradient descent minimizes the average cross-entropy loss over all $n$ training objects:

```math
L=-\frac{1}{n}\sum_{i=1}^{n}\left[y_i\ln p_i+(1-y_i)\ln(1-p_i)\right]
```

```math
\vec{w}\leftarrow\vec{w}-\eta\,\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)\,\vec{x}_i
\qquad
b\leftarrow b-\eta\,\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)
```

## Classification Results

Both classifiers are trained on 320 simulated objects and tested on 80 objects that they have not seen:

| | Perceptron | Logistic regression |
|---|---:|---:|
| Test accuracy | 93.8% | 96.2% |
| People classified as machines | 0 | 0 |
| Machines classified as people | 5 | 3 |

The two mistakes are counted separately because they are not equally serious. A robot that takes a person for a machine might not keep a safe distance.

The two classes overlap slightly, so no straight line separates them perfectly. The perceptron therefore never settles, while the loss of logistic regression decreases smoothly:

![Training history of the perceptron and logistic regression](results/training_history.png)

## Sensor Visualization

The sensor simulator generates a 2D plot displaying:

- **Blue marker:** Robot position
- **Blue arrow:** Sensor heading direction
- **Light-blue sector:** Sensor field of view
- **Dashed circle:** Maximum sensing range
- **Green markers:** Detected objects
- **Red markers:** Undetected objects

![Robot Sensor Detection Visualization](results/sensor_detection.png)

The generated image is saved to `results/sensor_detection.png`.

## Project Structure

```text
MicroProject-02-Robot-Sensory-Geometry/
├── main.py
├── classify_objects.py
├── README.md
├── CHANGELOG.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── sensor_geometry.py
│   ├── visualization.py
│   ├── dataset.py
│   ├── linear_classifier.py
│   ├── evaluation.py
│   └── classifier_plots.py
├── tests/
│   ├── test_sensor_geometry.py
│   ├── test_dataset.py
│   └── test_linear_classifier.py
└── results/
    ├── sensor_detection.png
    ├── decision_boundaries.png
    └── training_history.png
```

**main.py:** Collects user inputs, executes the sensor simulation, displays detection results, and calls the visualization function.

**classify_objects.py:** Trains and compares both classifiers, then classifies the objects detected by the sensor in an example scene.

**src/sensor_geometry.py:** Implements the vector mathematics, sensor geometry, and object detection algorithms.

**src/visualization.py:** Generates and saves the 2D sensor detection visualization.

**src/dataset.py:** Generates the training data, splits it, and scales the features.

**src/linear_classifier.py:** Implements the perceptron and logistic regression.

**src/evaluation.py:** Calculates the accuracy and the confusion matrix.

**src/classifier_plots.py:** Plots the decision boundaries and the training history.

**tests/:** Contains automated tests for the sensor geometry, the dataset, and the classifiers.

**results/:** Stores the generated images.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Bhuvan2706/MicroProject-02-Robot-Sensory-Geometry.git
cd MicroProject-02-Robot-Sensory-Geometry
```

Alternatively, download the repository as a ZIP file and extract it.

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Usage

Run both programs from the project root.

### Object Classification

```bash
python classify_objects.py
```

The program trains both classifiers, prints their results, classifies the objects in an example scene, and saves two graphs in the `results` folder.

### Sensor Simulation

```bash
python main.py
```

The program prompts for:

1. Robot X and Y coordinates
2. Sensor heading angle
3. Maximum detection range
4. Field-of-view angle
5. Number of objects
6. X and Y coordinates for each object

#### Example Configuration

| Parameter | Value |
|---|---|
| Robot position | (0, 0) |
| Sensor heading | 0° |
| Sensor range | 10 |
| Field of view | 90° |
| Object 1 | (5, 0) |
| Object 2 | (5, 5) |
| Object 3 | (0, 5) |
| Object 4 | (12, 0) |
| Object 5 | (-3, 0) |

#### Expected Results

| Object | Distance | Angle | Detected |
|---|---:|---:|---|
| 1 | 5.00 | 0° | Yes |
| 2 | 7.07 | 45° | Yes |
| 3 | 5.00 | 90° | No |
| 4 | 12.00 | 0° | No |
| 5 | 3.00 | 180° | No |

**Total objects:** 5  
**Detected objects:** 2  
**Undetected objects:** 3

## Automated Testing

The project uses pytest to validate mathematical calculations, sensor detection, and the classifiers.

Run the test suite using:

```bash
python -m pytest tests/ -v
```

The latest local test execution completed successfully:

**80 tests passed.**

The tests cover:

- Relative position calculations
- Euclidean distances
- Vector normalization
- Sensor direction vectors
- Dot products
- Angular calculations
- Vector projections
- Sensor range checks
- Field-of-view boundaries
- Single-object detection
- Multiple-object detection
- Data generation, splitting, and feature scaling
- Perceptron and logistic regression on AND and XOR
- Logistic regression gradient compared with a numerical gradient
- Accuracy and confusion matrix
- Invalid inputs and numerical edge cases

## Technologies Used

- Python
- NumPy
- Matplotlib
- pytest

## Limitations

This is a simplified geometric sensor simulator rather than a physical sensor model.

The classifiers are trained and tested on simulated data, so the accuracy does not show how they would perform with a real sensor. In the example scene, the width and reflected intensity of each object are given, not measured by the simulated sensor.

The current implementation does not account for obstacles blocking the sensor, measurement noise, object dimensions, sensor uncertainty, or moving objects.

## Future Improvements

- Obstacle occlusion and line-of-sight detection
- Sensor measurement noise
- Dynamic object movement
- Multiple sensors
- Animated sensor scanning
- Integration with robot navigation algorithms

## Learning Outcomes

This project strengthens practical understanding of:

- Vector mathematics for robotics
- Coordinate geometry
- Sensor modeling
- Geometric visibility calculations
- Numerical precision
- Modular Python development
- Linear classification and gradient descent
- Model evaluation with unseen data
- Scientific visualization
- Automated software testing

## Project Series

This repository is part of a series of Python-based microprojects exploring artificial intelligence, robotics, mathematics, and autonomous systems.

**MicroProject 01:** 2D Autonomous Robot Navigation

**MicroProject 02:** Robot Sensor Geometry and Object Classification

**MicroProject 03:** Two-Link Robotic Arm Simulator — Forward Kinematics

## License

This project is licensed under the [MIT License](LICENSE).
