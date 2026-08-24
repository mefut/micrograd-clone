# Micrograd Clone

A lightweight, scalar-valued automatic differentiation engine and neural network library built from scratch in Python. This project is an independent implementation based on [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd).

## Features

* **Autograd Engine**: Implements backpropagation over a dynamically built directed acyclic graph (DAG).
* **Operations**: Supports addition, subtraction, multiplication, division, power, exp, and tanh.
* **Neural Network API**: Includes `Neuron`, `Layer`, and `MLP` classes to build neural networks.
* **Visualization**: Generates visual representations of computational graphs using Graphviz.

## Example Usage

Train a 3-layer MLP on a simple classification dataset using gradient descent.

```python
from engine import Value
from nn import MLP

# Initialize a Neural Network (3 inputs, two hidden layers of 4, 1 output)
model = MLP(3, [4, 4, 1])

xs = [
    [2.0, 3.0, 1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]
ys = [1.0, -1.0, -1.0, 1.0]

for k in range(20):
    # Forward pass
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
    
    # zero_grad()
    for p in model.parameters():
        p.grad = 0.0
        
    # Backward pass
    loss.backward()
    
    # Gradient descent update
    for p in model.parameters():
        p.data -= 0.05 * p.grad
        
    print(f"Epoch {k} | Loss: {loss.data:.4f}")
    ```