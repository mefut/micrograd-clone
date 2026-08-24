# Micrograd Clone

A compact, scalar-valued automatic differentiation engine and neural network library built from scratch in Python. This project is based on [Andrej Karpathy's micrograd] (https://github.com/karpathy/micrograd).
His [micrograd video] (https://www.youtube.com/watch?v=VMj-3S1tku0&list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ&index=2) demonstrates the fundamental aspects of training a neural network. It strips away padding for efficiency and complex training methods, leaving only the core principles. This approach provides an excellent opportunity to grasp what's happening under the hood

## Overview

Micrograd implements the core mathematical operations required to build and train neural networks under the hood:

* **Scalar-valued Autograd Engine:** Dynamically builds computational Directed Acyclic Graphs (DAGs) over individual scalar operations (adds, multiplies, powers, `tanh`, etc.).
* **Backpropagation:** Computes partial derivatives by recursively applying the calculus chain rule backwards through the graph using a topographically sorted node order.
* **Neural Network Modules:** High-level `Neuron`, `Layer`, and `MLP` classes featuring a PyTorch-like API.
* **Graph Visualization:** Built-in integration with `Graphviz` to render computational graphs showing values and gradients at each node.

---

## Technical Breakdown

### 1. The Core `Value` Object
The foundational building block wraps a scalar number (`data`) and tracks its gradient (`grad`). Operations on `Value` instances remember their parent nodes (`_prev`) and construct backward closures (`_backward`) to compute gradients during backpropagation.

### 2. Backpropagation & Topological Sort
To calculate gradients in the correct order, `loss.backward()` orders nodes using a **Topological Sort**. This guarantees that for every dependency, a node's children process their gradients before the node itself.

### 3. Neural Network Architecture
* **`Neuron`**: Computes the dot product of inputs ($x$) and weights ($w$), adds a bias ($b$), and applies a non-linear activation function ($\tanh$).
* **`Layer`**: A collection of independent `Neuron` instances processing the same input in parallel.
* **`MLP`**: Chaining multiple `Layer` instances together to route inputs sequentially through hidden layers to an output.

---