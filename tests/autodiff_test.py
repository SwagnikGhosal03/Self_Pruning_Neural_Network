import numpy as np
from src.autodiff import Tensor

# Create input tensors
x = Tensor(2.0)
y = Tensor(3.0)

# Forward calculation
z = (x * y) + (x ** 2)

print("Output:", z.data)

# Backward calculation
z.backward()

print("Gradient of x:", x.grad)
print("Gradient of y:", y.grad)

# Verify results
assert z.data == 10.0
assert x.grad == 7.0
assert y.grad == 2.0

print("All tests passed!")


# Test 2: Broadcasting

x = Tensor([[1, 2, 3],[4, 5, 6]])

b = Tensor([10, 20, 30])

z = x + b
loss = z.sum()

loss.backward()

print("\nTest 2: Broadcasting")
print("Output:\n", z.data)
print("Gradient of b:", b.grad)

assert np.array_equal(
    b.grad,
    np.array([2.0, 2.0, 2.0])
)

print("Test 2 passed!")

# Test 3: Matrix multiplication

A = Tensor([[1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0]])

B = Tensor([[1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0]])

C = A @ B
loss = C.sum()

loss.backward()

print("\nTest 3: Matrix multiplication")
print("Output:\n", C.data)
print("Gradient of A:\n", A.grad)
print("Gradient of B:\n", B.grad)

assert C.data.shape == (2, 2)
assert A.grad.shape == (2, 3)
assert B.grad.shape == (3, 2)

assert np.array_equal(
    A.grad,
    np.array([[3.0, 7.0, 11.0],
              [3.0, 7.0, 11.0]])
)

assert np.array_equal(
    B.grad,
    np.array([[5.0, 5.0],
              [7.0, 7.0],
              [9.0, 9.0]])
)

print("Test 3 passed!")

# Test 4: Numerical gradient checking

x = Tensor(2.0)
y = Tensor(3.0)

loss = (x * y) + (x ** 2)
loss.backward()

analytical_gradient = x.grad.item()

h = 1e-5

def calculate_function(x_value):
    return (x_value * 3.0) + (x_value ** 2)

numerical_gradient = (
    calculate_function(2.0 + h)
    - calculate_function(2.0 - h)
) / (2 * h)

print("\nTest 4: Numerical gradient checking")
print("Analytical gradient:", analytical_gradient)
print("Numerical gradient:", numerical_gradient)

assert np.isclose(
    analytical_gradient,
    numerical_gradient,
    atol=1e-5
)

print("Test 4 passed!")


# Test 5: ReLU activation

x = Tensor([-3.0, -1.0, 0.0, 2.0, 5.0])

output = x.relu()

print("\nTest 5: ReLU")
print("Input:", x.data)
print("Output:", output.data)

assert np.array_equal(
    output.data,
    np.array([0.0, 0.0, 0.0, 2.0, 5.0])
)



# Backpropagation
loss = output.sum()
loss.backward()

print("Gradient:", x.grad)

assert np.array_equal(
    x.grad,
    np.array([0.0, 0.0, 0.0, 1.0, 1.0])
)

print("Test 5 passed!")
