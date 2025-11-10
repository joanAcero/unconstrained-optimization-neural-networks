# Unconstrained Optimization for Neural Networks in Matlab

This project implements a Single Layer Neural Network (SLNN) from scratch using Matlab. It focuses on the theoretical application and practical comparison of unconstrained optimization algorithms (Gradient Method, BFGS, and Stochastic Gradient Method) for training a neural network.

The project is based on an assignment for the "Optimization Techniques for Data Mining" master's course at UPC Barcelonatech.

---

📘 **[Read the Description of the problem and the theoretical derivations](https://github.com/joanAcero/unconstrained-optimization-neural-networks/blob/main/Statement.pdf)** Includes a detailed description of the single-layer neural network, mathematical derivations for each algorithm, and additional project details.

📘 **[Read the Full Report](https://github.com/joanAcero/unconstrained-optimization-neural-networks/blob/main/Report.pdf)** Includes a detailed analysis of algorithm convergence, speed, and accuracy based on the experiments.

---

The SLNN is trained to perform digit recognition on a $7\times5$ pixel dataset. The core of the project is a comparative analysis of three first-order optimization methods, investigating their performance, convergence properties, and the impact of L2 regularization.

## Features

* **SLNN from Scratch:** The core network, Mean Squared Error (MSE) loss function, and its gradient are implemented from scratch in Matlab.
* **Detailed Report:** Comprehensive analysis of algorithm performance, convergence (global and local), and test/train accuracy.
* **Optimization Algorithm Comparison:** Implements and compares three distinct optimization strategies:
    * **Gradient Method (GM)**
    * **Quasi-Newton (BFGS)**
    * **Stochastic Gradient Method (SGM)** with minibatches and early stopping.
* **L2 Regularization:** Includes analysis of weight decay ($\lambda$) and its effect on the optimization path and model generalization.
* **Batch Experiments:** A batch script is provided to automate the execution of all 90 experiments (10 digits $\times$ 3 algorithms $\times$ 3 $\lambda$ values).

## Getting Started

### Prerequisites

* Matlab

## Usage / Core Implementation

The main functionality is implemented across three key files:

* **`uonn/uo_nn_batch.m`**: This is the main entry point for running the computational experiments. It automatically iterates through all target digits (0-9), optimization algorithms (GM, BFGS, SGM), and regularization parameters ($\lambda$), saving the consolidated results to a `.csv` file.

* **`uonn/uo_nn_solve.m`**: This script handles the core logic for a single training and evaluation run. Its responsibilities include generating the training/test datasets, calling the `uosol` solver to find the optimal weights ($w^*$), and calculating the final model accuracies.

* **`uolib/uosol.m`**: This is the core optimization solver. It contains the from-scratch implementations of the Gradient Method (GM), Quasi-Newton (BFGS), and Stochastic Gradient Method (SGM) used to train the neural network.

## License

The code implemented in this repository is licensed under the **MIT License**. See the [LICENSE](https://github.com/joanAcero/unconstrained-optimization-neural-networks/blob/main/LICENSE) file for details.

The original lab assignment description and materials are provided by the Universitat Politècnica de Catalunya (UPC) and are licensed under the **Creative Commons Attribution-NonCommercial-NoDerivs 3.0 Unported License**.
