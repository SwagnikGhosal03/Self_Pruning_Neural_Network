
import numpy as np

from src.autodiff import Tensor
from src.layers import Dense
from src.optimizers import Adam


# ==========================================
# TEST 1: MASKED WEIGHT CONTRIBUTION
# ==========================================

print("\nTEST 1: Forward masking")

layer = Dense(2, 2)

# Set known weights.
layer.weights.data = np.array([
    [1.0, 2.0],
    [3.0, 4.0]
])

# Disable one connection.
layer.weight_mask = np.array([
    [1.0, 0.0],
    [1.0, 1.0]
])

x = Tensor([[1.0, 1.0]])

output = layer.forward(x)

expected = np.array([[4.0, 4.0]])

assert np.allclose(output.data, expected)

print("Forward masking: PASSED")


# ==========================================
# TEST 2: MASKED WEIGHT GRADIENT
# ==========================================

print("\nTEST 2: Masked gradient")

layer.weights.zero_grad()

loss = output.sum()
loss.backward()

assert layer.weights.grad[0, 1] == 0.0

print("Masked gradient: PASSED")


# ==========================================
# TEST 3: ADAM MUST NOT UPDATE MASKED WEIGHT
# ==========================================

print("\nTEST 3: Adam masking")

weight = Tensor([[2.0, 3.0]])

mask = np.array([[1.0, 0.0]])

optimizer = Adam(
    [weight],
    learning_rate=0.1,
    masks=[mask]
)

# First update: create momentum.
weight.grad = np.array([[1.0, 1.0]])
optimizer.step()

# Disable the second weight.
mask[0, 0] = 0.0

# Record the masked weight.
masked_value = weight.data[0, 0]

# Give it a nonzero gradient deliberately.
weight.grad = np.array([[1.0, 1.0]])

optimizer.step()

assert weight.data[0, 0] == masked_value
assert optimizer.m[0][0, 0] == 0.0
assert optimizer.v[0][0, 0] == 0.0

print("Adam masking: PASSED")


# ==========================================
# TEST 4: REVIVED WEIGHT
# ==========================================

print("\nTEST 4: Weight revival")

# Reactivate the previously masked connection.
mask[0, 0] = 1.0

# Give it a new gradient.
weight.grad = np.array([[1.0, 0.0]])

old_value = weight.data[0, 0]

optimizer.step()

assert weight.data[0, 0] != old_value

print("Weight revival: PASSED")


print("\nALL MASKING TESTS PASSED!")
