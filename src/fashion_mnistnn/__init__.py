"""Provide a neural network for Fashion-MNIST clothing classification.

Architecture (input ``(N, 1, 28, 28)``):
- Conv 1 -> 32 + MaxPool
- Conv 32 -> 128 + MaxPool
- Flatten
- Dense 6272 -> 1024 with ReLU and dropout 0.2
- Dense 1024 -> 10 with Softmax
"""
