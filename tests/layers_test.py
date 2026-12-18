
import numpy as np
from src.autodiff import Tensor
from src.layers import Dense

layer = Dense(3, 2)

x = Tensor([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0],
    [2.0, 3.0, 4.0]
])

output = layer.forward(x)

print("Output shape:", output.data.shape)
print("Output:\n", output.data)

# Check dimensions
assert output.data.shape == (4, 2)

# Backpropagation test
loss = output.sum()
loss.backward()

print("\nWeight gradient shape:", layer.weights.grad.shape)
print("Bias gradient shape:", layer.bias.grad.shape)

assert layer.weights.grad.shape == (3, 2)
assert layer.bias.grad.shape == (1, 2)

# Check trainable parameters
assert len(layer.parameters()) == 2

print("\nDense layer test passed!")
