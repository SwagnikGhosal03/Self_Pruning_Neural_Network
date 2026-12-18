
import numpy as np
from src.autodiff import Tensor
from src.losses import cross_entropy


def numerical_gradient(function, inputs, epsilon=1e-5):
    """
    Calculate gradients numerically using central differences.
    """

    gradients = []

    for input_index, array in enumerate(inputs):

        gradient = np.zeros_like(array, dtype=np.float64)

        for index in np.ndindex(array.shape):

            original_value = array[index]

            # Calculate loss at x + epsilon
            array[index] = original_value + epsilon

            plus_inputs = [
                Tensor(a.copy()) for a in inputs
            ]

            loss_plus = function(*plus_inputs).data.item()

            # Calculate loss at x - epsilon
            array[index] = original_value - epsilon

            minus_inputs = [
                Tensor(a.copy()) for a in inputs
            ]

            loss_minus = function(*minus_inputs).data.item()

            # Central difference
            gradient[index] = (
                loss_plus - loss_minus
            ) / (2 * epsilon)

            # Restore original value
            array[index] = original_value

        gradients.append(gradient)

    return gradients


def check_gradient(name, function, inputs):

    # Analytical gradients from our autodiff engine
    tensors = [Tensor(a.copy()) for a in inputs]

    loss = function(*tensors)
    loss.backward()

    analytical = [
        tensor.grad.copy() for tensor in tensors
    ]

    # Numerical gradients
    numerical = numerical_gradient(function, inputs)

    # Compare both
    for i in range(len(inputs)):

        if not np.allclose(
            analytical[i],
            numerical[i],
            atol=1e-5,
            rtol=1e-4
        ):

            difference = np.max(
                np.abs(analytical[i] - numerical[i])
            )

            raise AssertionError(
                f"{name} failed for input {i}. "
                f"Maximum difference: {difference}"
            )

    print(f"{name}: PASSED")


# ----------------------------------
# TEST 1: ADDITION
# ----------------------------------

x = np.array([1.0, 2.0, 3.0])

check_gradient(
    "Addition",
    lambda a: (a + 2).sum(),
    [x]
)

# TEST : SUBSTRACTION

x = np.array([5.0, 7.0, 9.0])
y = np.array([2.0, 3.0, 4.0])

check_gradient(
    "Subtraction",
    lambda a, b: (a - b).sum(),
    [x, y]
)


# TEST:MULTIPLICATION

x = np.array([1.0, 2.0, 3.0])
y = np.array([4.0, 5.0, 6.0])

check_gradient(
    "Multiplication",
    lambda a, b: (a * b).sum(),
    [x, y]
)


# ----------------------------------
# TEST 3: DIVISION
# ----------------------------------

x = np.array([2.0, 4.0, 6.0])
y = np.array([1.0, 2.0, 3.0])

check_gradient(
    "Division",
    lambda a, b: (a / b).sum(),
    [x, y]
)


# ----------------------------------
# TEST 4: POWER
# ----------------------------------

x = np.array([1.5, 2.0, 3.0])

check_gradient(
    "Power",
    lambda a: (a ** 3).sum(),
    [x]
)


# ----------------------------------
# TEST 5: MATRIX MULTIPLICATION
# ----------------------------------

x = np.random.randn(2, 3)
y = np.random.randn(3, 2)

check_gradient(
    "Matrix multiplication",
    lambda a, b: (a @ b).sum(),
    [x, y]
)


# ----------------------------------
# TEST 6: BROADCASTING
# ----------------------------------

x = np.random.randn(3, 2)
y = np.random.randn(2)

check_gradient(
    "Broadcasting (N,D) + (D,)",
    lambda a, b: (a + b).sum(),
    [x, y]
)

# ----------------------------------
# TEST 7: MEAN
# ----------------------------------

x = np.random.randn(3, 2)

check_gradient(
    "Mean",
    lambda a: a.mean(),
    [x]
)


# ----------------------------------
# TEST 8: RELU
# ----------------------------------

x = np.array([-2.0, -0.5, 0.5, 2.0])

check_gradient(
    "ReLU",
    lambda a: a.relu().sum(),
    [x]
)

# ----------------------------------
# TEST 9: EXPONENTIAL
# ----------------------------------

x = np.array([0.2, 0.5, 1.0])

check_gradient(
    "Exponential",
    lambda a: a.exp().sum(),
    [x]
)


# ----------------------------------
# TEST 10: LOGARITHM
# ----------------------------------

x = np.array([0.5, 1.0, 2.0])

check_gradient(
    "Logarithm",
    lambda a: a.log().sum(),
    [x]
)


# ----------------------------------
# TEST 11: LOGSUMEXP
# ----------------------------------

x = np.random.randn(2, 3)

check_gradient(
    "LogSumExp",
    lambda a: a.logsumexp(axis=1).mean(),
    [x]
)
# ----------------------------------
# TEST 12: TANH
# ----------------------------------

x = np.array([-2.0, -0.5, 0.5, 2.0])

check_gradient(
    "Tanh",
    lambda a: a.tanh().sum(),
    [x]
)

# ----------------------------------
# TEST: CROSS-ENTROPY
# ----------------------------------

logits = np.array([
    [2.0, 1.0, 0.5],
    [0.5, 2.5, 1.0]
])

targets = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0]
])

check_gradient(
    "Cross-Entropy",
    lambda a: cross_entropy(a, targets),
    [logits]
)
print("\nAll numerical gradient checks passed!")
