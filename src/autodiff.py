
import numpy as np

# Helper function: Convert values into Tensors

def as_tensor(value):
    if isinstance(value, Tensor):
        return value
    return Tensor(value)

# Helper function: Handle broadcasting gradients

def unbroadcast(grad, original_shape):

    while grad.ndim > len(original_shape):
        grad = grad.sum(axis=0)

    for axis, size in enumerate(original_shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad.reshape(original_shape)


# Tensor Class

class Tensor:

    def __init__(self, data, _children=(), _op=""):

        self.data = np.array(data, dtype=float)

        self.grad = np.zeros_like(self.data)

        self._prev = set(_children)

        self._op = _op

        self._backward = lambda: None


    def __repr__(self):
        return f"Tensor(data={self.data}, grad={self.grad})"

    # Addition

    def __add__(self, other):

        other = as_tensor(other)

        out = Tensor(
            self.data + other.data,
            (self, other),
            "add"
        )

        def _backward():

            self.grad += unbroadcast(
                out.grad, self.data.shape
            )

            other.grad += unbroadcast(
                out.grad, other.data.shape
            )

        out._backward = _backward

        return out


    def __radd__(self, other):
        return self + other

    # Subtraction

    def __sub__(self, other):

        other = as_tensor(other)

        out = Tensor(
            self.data - other.data,
            (self, other),
            "sub"
        )

        def _backward():

            self.grad += unbroadcast(
                out.grad, self.data.shape
            )

            other.grad -= unbroadcast(
                out.grad, other.data.shape
            )

        out._backward = _backward

        return out


    def __rsub__(self, other):
        return as_tensor(other) - self


    # Multiplication

    def __mul__(self, other):

        other = as_tensor(other)

        out = Tensor(
            self.data * other.data,
            (self, other),
            "mul"
        )

        def _backward():

            self.grad += unbroadcast(
                other.data * out.grad,
                self.data.shape
            )

            other.grad += unbroadcast(
                self.data * out.grad,
                other.data.shape
            )

        out._backward = _backward

        return out


    def __rmul__(self, other):
        return self * other


    # Power

    def __pow__(self, power):

        if isinstance(power, Tensor):
            raise NotImplementedError(
                "Tensor exponents are not supported."
            )

        out = Tensor(
            self.data ** power,
            (self,),
            "pow"
        )

        def _backward():

            self.grad += (
                power * (self.data ** (power - 1))
                * out.grad
            )

        out._backward = _backward

        return out


    # Negation and Division

    def __neg__(self):
        return self * -1


    def __truediv__(self, other):
        other = as_tensor(other)
        return self * (other ** -1)


    def __rtruediv__(self, other):
        return as_tensor(other) / self

    # Matrix Multiplication

    def __matmul__(self, other):

        other = as_tensor(other)

        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError(
                "Matrix multiplication currently supports 2D tensors only."
            )

        out = Tensor(
            self.data @ other.data,
            (self, other),
            "matmul"
        )

        def _backward():

            self.grad += out.grad @ other.data.T

            other.grad += self.data.T @ out.grad

        out._backward = _backward

        return out

    # Sum

    def sum(self, axis=None, keepdims=False):

        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            (self,),
            "sum"
        )

        def _backward():

            grad = out.grad

            if axis is None:
                grad = np.broadcast_to(
                    grad, self.data.shape
                )

            elif not keepdims:
                grad = np.expand_dims(grad, axis=axis)

            self.grad += np.broadcast_to(
                grad, self.data.shape
            )

        out._backward = _backward

        return out

    # Mean

    def mean(self, axis=None, keepdims=False):

        if axis is None:
            count = self.data.size
        else:
            count = self.data.shape[axis]

        return self.sum(axis, keepdims) / count

    # ReLU Activation

    def relu(self):

        out = Tensor(
            np.maximum(0, self.data),
            (self,),
            "relu"
        )

        def _backward():

            self.grad += (
                (self.data > 0) * out.grad
            )

        out._backward = _backward
 
        return out
    
    def tanh(self):
        out = Tensor(
        np.tanh(self.data),
        (self,),
        "tanh"
    )
        def _backward():

         self.grad += (
            (1 - out.data ** 2) * out.grad
        )

        out._backward = _backward
        return out

    # Exponential

    def exp(self):

        out = Tensor(
            np.exp(self.data),
            (self,),
            "exp"
        )

        def _backward():

            self.grad += out.data * out.grad

        out._backward = _backward

        return out


    # Logarithm

    def log(self):

        if np.any(self.data <= 0):
            raise ValueError(
                "Logarithm requires positive values."
            )

        out = Tensor(
            np.log(self.data),
            (self,),
            "log"
        )

        def _backward():

            self.grad += out.grad / self.data

        out._backward = _backward

        return out


    # LogSumExp 

    def logsumexp(self, axis=-1, keepdims=False):

        maximum = np.max(
            self.data, axis=axis, keepdims=True
        )

        exp_values = np.exp(self.data - maximum)

        sum_exp = np.sum(
            exp_values, axis=axis, keepdims=True
        )

        result = maximum + np.log(sum_exp)

        if not keepdims:
            result = np.squeeze(result, axis=axis)

        out = Tensor(result, (self,), "logsumexp")

        def _backward():

            probabilities = exp_values / sum_exp

            grad = out.grad

            if not keepdims:
                grad = np.expand_dims(grad, axis=axis)

            self.grad += probabilities * grad

        out._backward = _backward

        return out

    # Zero gradients

    def zero_grad(self):
        self.grad.fill(0)

    # Backward propagation

    def backward(self):

        if self.data.size != 1:
            raise ValueError(
                "backward() requires a scalar output."
            )
        
        topo = []
        visited = set()

        def build_graph(tensor):

            if tensor not in visited:

                visited.add(tensor)

                for child in tensor._prev:
                    build_graph(child)

                topo.append(tensor)

        build_graph(self)

        self.grad += np.ones_like(self.data)

        for tensor in reversed(topo):
            tensor._backward()
