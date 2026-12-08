"""
Module 3.3: ANN Priority Module.
Implements:
1. Binary Classifier (Perceptron): 7 fixed-order inputs + bias -> Urgent? {0, 1}.
2. Multiclass Classifier (MLP): Exact architecture from MTP Classifier diagram:
   Input Layer (7) -> Hidden Layer 1 (4) -> Hidden Layer 2 (3) -> Output Layer (4: Urgent, High, Normal, Low).
Note: ANN predicts priority ONLY; it never grants access or replaces Logic/KB checks.
"""

import math
import random
from typing import Any, Dict, List, Tuple


PRIORITY_CLASSES = ["Urgent", "High", "Normal", "Low"]


class PerceptronClassifier:
    """
    Single-layer Binary Perceptron baseline predicting Urgent (1) vs Non-Urgent (0).
    """

    def __init__(self, input_size: int = 7, learning_rate: float = 0.1, epochs: int = 120, seed: int = 42):
        """
        Initialize Perceptron weights and bias with deterministic random values.
        """
        rng = random.Random(seed)
        self.weights: List[float] = [rng.uniform(-0.3, 0.3) for _ in range(input_size)]
        self.bias: float = rng.uniform(-0.2, 0.2)
        self.learning_rate = learning_rate
        self.epochs = epochs

    def _step_activation(self, net_input: float) -> int:
        """
        Apply binary step activation function: returns 1 if net_input >= 0 else 0.
        """
        return 1 if net_input >= 0.0 else 0

    def predict_raw(self, features: List[float]) -> Tuple[int, float]:
        """
        Compute weighted sum z = sum(w_i * x_i) + b and return (binary_output, z).
        """
        z = sum(w * x for w, x in zip(self.weights, features)) + self.bias
        return self._step_activation(z), round(z, 4)

    def fit(self, X: List[List[float]], y_binary: List[int]) -> float:
        """
        Train the Perceptron using the standard Perceptron Learning Rule and return training accuracy.
        """
        for _ in range(self.epochs):
            errors = 0
            for features, target in zip(X, y_binary):
                pred, _ = self.predict_raw(features)
                update = self.learning_rate * (target - pred)
                if update != 0.0:
                    errors += 1
                    for i in range(len(self.weights)):
                        self.weights[i] += update * features[i]
                    self.bias += update
            if errors == 0:
                break

        correct = sum(1 for features, target in zip(X, y_binary) if self.predict_raw(features)[0] == target)
        return round(correct / len(X), 4)


class MLPClassifier:
    """
    Multi-Layer Perceptron (MLP) matching the MTP Classifier diagram:
    - Input Layer: 7 features (x1..x7) + bias_h1
    - Hidden Layer 1: 4 neurons (h1_1, h1_2, h1_3, h1_4) + bias_h2
    - Hidden Layer 2: 3 neurons (h2_1, h2_2, h2_3) + bias_out
    - Output Layer: 4 classes (Urgent, High, Normal, Low) with Softmax activation
    """

    def __init__(self, learning_rate: float = 0.08, epochs: int = 350, seed: int = 42):
        """
        Initialize weights and biases for the 7 -> 4 -> 3 -> 4 MLP network.
        """
        rng = random.Random(seed)
        self.learning_rate = learning_rate
        self.epochs = epochs

        # Layer 1: 7 -> 4
        self.W1: List[List[float]] = [[rng.uniform(-0.6, 0.6) for _ in range(7)] for _ in range(4)]
        self.b1: List[float] = [rng.uniform(-0.2, 0.2) for _ in range(4)]

        # Layer 2: 4 -> 3
        self.W2: List[List[float]] = [[rng.uniform(-0.6, 0.6) for _ in range(4)] for _ in range(3)]
        self.b2: List[float] = [rng.uniform(-0.2, 0.2) for _ in range(3)]

        # Output Layer: 3 -> 4
        self.W3: List[List[float]] = [[rng.uniform(-0.6, 0.6) for _ in range(3)] for _ in range(4)]
        self.b3: List[float] = [rng.uniform(-0.2, 0.2) for _ in range(4)]

    def _tanh(self, z: float) -> float:
        """
        Compute hyperbolic tangent activation for hidden layer neurons.
        """
        return math.tanh(max(-20.0, min(20.0, z)))

    def _tanh_derivative(self, activated_val: float) -> float:
        """
        Compute derivative of tanh given its activated output a = tanh(z).
        """
        return 1.0 - (activated_val * activated_val)

    def _softmax(self, logits: List[float]) -> List[float]:
        """
        Compute numerically stable Softmax probabilities across the 4 output classes.
        """
        max_logit = max(logits)
        exps = [math.exp(val - max_logit) for val in logits]
        total = sum(exps)
        return [e / total for e in exps]

    def forward(self, x: List[float]) -> Tuple[List[float], List[float], List[float]]:
        """
        Perform forward propagation through Hidden Layer 1 (4), Hidden Layer 2 (3),
        and Output Layer (4), returning (h1_activations, h2_activations, output_probs).
        """
        h1 = [
            self._tanh(sum(self.W1[j][i] * x[i] for i in range(7)) + self.b1[j])
            for j in range(4)
        ]
        h2 = [
            self._tanh(sum(self.W2[k][j] * h1[j] for j in range(4)) + self.b2[k])
            for k in range(3)
        ]
        logits = [
            sum(self.W3[c][k] * h2[k] for k in range(3)) + self.b3[c]
            for c in range(4)
        ]
        probs = self._softmax(logits)
        return h1, h2, probs

    def fit(self, X: List[List[float]], y_indices: List[int]) -> float:
        """
        Train the 7-4-3-4 MLP using Backpropagation and Cross-Entropy loss.
        Returns final training accuracy.
        """
        for _ in range(self.epochs):
            for x, target_idx in zip(X, y_indices):
                h1, h2, probs = self.forward(x)

                # Output layer gradient (Softmax + Cross-Entropy: dL/dz3 = probs - one_hot)
                dz3 = [probs[c] - (1.0 if c == target_idx else 0.0) for c in range(4)]

                # Hidden layer 2 gradient
                dz2 = [
                    sum(self.W3[c][k] * dz3[c] for c in range(4)) * self._tanh_derivative(h2[k])
                    for k in range(3)
                ]

                # Hidden layer 1 gradient
                dz1 = [
                    sum(self.W2[k][j] * dz2[k] for k in range(3)) * self._tanh_derivative(h1[j])
                    for j in range(4)
                ]

                # Update Output Layer weights & biases
                for c in range(4):
                    for k in range(3):
                        self.W3[c][k] -= self.learning_rate * dz3[c] * h2[k]
                    self.b3[c] -= self.learning_rate * dz3[c]

                # Update Hidden Layer 2 weights & biases
                for k in range(3):
                    for j in range(4):
                        self.W2[k][j] -= self.learning_rate * dz2[k] * h1[j]
                    self.b2[k] -= self.learning_rate * dz2[k]

                # Update Hidden Layer 1 weights & biases
                for j in range(4):
                    for i in range(7):
                        self.W1[j][i] -= self.learning_rate * dz1[j] * x[i]
                    self.b1[j] -= self.learning_rate * dz1[j]

        correct = 0
        for x, target_idx in zip(X, y_indices):
            _, _, probs = self.forward(x)
            pred_idx = max(range(4), key=lambda idx: probs[idx])
            if pred_idx == target_idx:
                correct += 1
        return round(correct / len(X), 4)

    def predict(self, x: List[float]) -> Dict[str, Any]:
        """
        Predict the multiclass priority label and class probabilities for a 7-feature vector.
        """
        _, _, probs = self.forward(x)
        best_idx = max(range(4), key=lambda idx: probs[idx])
        return {
            "predicted_priority": PRIORITY_CLASSES[best_idx],
            "confidence": round(probs[best_idx], 4),
            "probabilities": {
                PRIORITY_CLASSES[i]: round(probs[i], 4) for i in range(4)
            },
        }


class ANNPriorityModule:
    """
    Facade encapsulating both the Binary Perceptron baseline and the 7-4-3-4 Multiclass MLP.
    """

    def __init__(self, seed: int = 42):
        """
        Generate balanced campus priority training data and train both ANN models on startup.
        """
        self.seed = seed
        X_train, y_multi, y_bin = self._generate_training_data(num_samples=240)
        self.perceptron = PerceptronClassifier(input_size=7, seed=seed)
        self.mlp = MLPClassifier(seed=seed)

        self.perceptron_accuracy = self.perceptron.fit(X_train, y_bin)
        self.mlp_accuracy = self.mlp.fit(X_train, y_multi)

    def _generate_training_data(self, num_samples: int = 240) -> Tuple[List[List[float]], List[int], List[int]]:
        """
        Synthesize realistic campus request feature vectors labeled across
        Urgent (0), High (1), Normal (2), and Low (3) for model training.
        """
        rng = random.Random(self.seed)
        X: List[List[float]] = []
        y_multi: List[int] = []
        y_bin: List[int] = []

        for idx in range(num_samples):
            target_class = idx % 4  # 0: Urgent, 1: High, 2: Normal, 3: Low
            if target_class == 0:  # Urgent
                x1 = rng.choice([0.35, 0.75, 1.0])
                x2 = rng.choice([0.8, 1.0])
                x3 = rng.uniform(0.80, 1.00)
                x4 = rng.uniform(0.80, 1.00)
                x5 = rng.uniform(0.60, 1.00)
                x6 = rng.uniform(0.20, 0.90)
                x7 = rng.choice([0.0, 1.0])
            elif target_class == 1:  # High
                x1 = rng.choice([0.35, 0.75, 1.0])
                x2 = rng.choice([0.55, 0.80, 1.0])
                x3 = rng.uniform(0.58, 0.79)
                x4 = rng.uniform(0.58, 0.79)
                x5 = rng.uniform(0.45, 0.85)
                x6 = rng.uniform(0.20, 0.80)
                x7 = 1.0
            elif target_class == 2:  # Normal
                x1 = rng.choice([0.35, 0.75, 1.0])
                x2 = rng.choice([0.25, 0.55])
                x3 = rng.uniform(0.30, 0.57)
                x4 = rng.uniform(0.30, 0.57)
                x5 = rng.uniform(0.25, 0.65)
                x6 = rng.uniform(0.10, 0.70)
                x7 = 1.0
            else:  # Low
                x1 = rng.choice([0.35, 0.75])
                x2 = rng.choice([0.10, 0.25])
                x3 = rng.uniform(0.05, 0.29)
                x4 = rng.uniform(0.05, 0.29)
                x5 = rng.uniform(0.05, 0.45)
                x6 = rng.uniform(0.05, 0.50)
                x7 = rng.choice([0.0, 1.0])

            X.append([x1, x2, x3, x4, x5, x6, x7])
            y_multi.append(target_class)
            y_bin.append(1 if target_class == 0 else 0)

        return X, y_multi, y_bin

    def evaluate_priority(self, ann_features: List[float]) -> Dict[str, Any]:
        """
        Evaluate urgency using both the Binary Perceptron and the 7-4-3-4 Multiclass MLP.
        """
        binary_flag, perceptron_score = self.perceptron.predict_raw(ann_features)
        mlp_result = self.mlp.predict(ann_features)

        return {
            "perceptron_urgent_binary": binary_flag,
            "perceptron_label": "Urgent (1)" if binary_flag == 1 else "Not Urgent (0)",
            "perceptron_net_score": perceptron_score,
            "mlp_priority_level": mlp_result["predicted_priority"],
            "mlp_confidence": mlp_result["confidence"],
            "mlp_probabilities": mlp_result["probabilities"],
            "advisory_note": (
                "ANN Priority Module estimates urgency only; final access requires Logic/KB authorization."
            ),
        }