# Bank Customer Churn Prediction using Artificial Neural Network (ANN)

An end-to-end Deep Learning classification project built with **TensorFlow / Keras**, **Scikit-Learn**, and **Pandas** to predict whether a bank customer will leave (churn) based on demographic and account attributes (`Churn_Modelling.csv`).

## Project Workflow
1. **Data Preprocessing:** Handled categorical features using Label Encoding (`Gender`) and One-Hot Encoding (`Geography`), followed by feature scaling (`StandardScaler`).
2. **ANN Architecture:** Built a multi-layer perceptron (`Sequential` model) with `ReLU` hidden layers and a `Sigmoid` output neuron for binary classification.
3. **Training & Evaluation:** Compiled with `adam` optimizer and `binary_crossentropy` loss; evaluated accuracy, confusion matrix, and classification metrics.

## Tech Stack
- **Language:** Python
- **Deep Learning:** TensorFlow / Keras
- **Data & ML:** Pandas, NumPy, Scikit-Learn
