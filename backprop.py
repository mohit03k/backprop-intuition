# -*- coding: utf-8 -*-
import argparse
import math
import random


class Value:
    def __init__(self, data, _children=(), _op="", label=""):
        self.data = data
        self._backward = lambda: None
        self.grad = 0.0  # initially 0; later, derivative of final output with respect to this value/weight
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):  # function for pretty printing to actually see the value
        return f"Value(data={self.data})"

    def __radd__(self, other):  # other + self
        return self + other

    def __add__(self, other):
        # Before this, operations only worked between two Values.
        # To support Value + 1, wrap other in Value if needed.
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # Add contributions: a reused value can receive gradients along multiple paths.
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers"
        out = Value(self.data**other, (self,), f"**{other}")

        def _backward():
            # Power rule; x**0 is constant, so avoid evaluating 0**-1 at x = 0.
            if other != 0:
                self.grad += other * self.data**(other - 1) * out.grad

        out._backward = _backward
        return out

    def __truediv__(self, other):
        # Reuse multiplication and power instead of writing a division backward function.
        return self * other**-1  # equivalent to self / other

    def __neg__(self):  # -self
        # Return a new Value with negated data; leave the original unchanged.
        return self * -1

    def __sub__(self, other):  # self - other
        # If other is a Value, -other calls its __neg__ method.
        return self + (-other)

    def __rmul__(self, other):  # 2 * Value
        # With Value on the right, redirect to Value * 2 to call __mul__.
        return self * other

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():  # multiplication case
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        # Equivalent to (exp(2*x) - 1) / (exp(2*x) + 1), without overflow for large inputs.
        x = math.tanh(self.data)
        out = Value(x, (self,), "tanh")

        def _backward():
            self.grad += (1 - x**2) * out.grad

        out._backward = _backward
        return out

    def exp(self):
        # Helper for e**x; its derivative is also e**x.
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()  # visit each node once, even if it is reused

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                # Append after its inputs: this orders nodes from input to output.
                topo.append(v)

        build_topo(self)
        self.grad = 1.0  # derivative of the output with respect to itself
        # Reverse that order to propagate gradients from output to inputs.
        # Existing gradients are not cleared; use a fresh graph or reset all grads before rerunning.
        for node in reversed(topo):
            node._backward()


class Neuron:
    def __init__(self, nin):  # number of inputs
        # Generates a random floating point number between -1 and 1; one weight for each input.
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))  # bias for this neuron

    def __call__(self, x):  # x is an array of inputs
        # Σ(w * x) + b
        s = Value(0.0)
        # zip creates pairs: each weight with its input at the equivalent index.
        # Equivalent shorter code: s = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        for wi, xi in zip(self.w, x):
            s += wi * xi
        s += self.b

        # call activation function
        out = s.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]  # all weights and bias associated with this single neuron


class Layer:  # each layer can have multiple neurons, e.g. 4, stacked on top of each other
    def __init__(self, nin, nout):  # number of inputs to this layer and number of output neurons
        # For every neuron, generate a weight for each input.
        # So 4 neurons and 3 inputs means 12 weights total and 4 biases.
        self.neurons = [Neuron(nin) for _ in range(nout)]  # each with its own bias and nin weights

    def __call__(self, x):
        outs = []
        for n in self.neurons:  # call each neuron with inputs and perform the operation
            outs.append(n(x))  # outs contains the result of each neuron's operation
        # If the length of outs is one, that means the layer has only one neuron.
        # Return its Value without an array, so a final output can call backward() directly.
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):  # all parameters (weights + biases) of this layer in a single array
        params = []
        for n in self.neurons:  # for every neuron, get its params and append them all in one array
            params.extend(n.parameters())
        return params
        # or short equivalent code:
        # return [p for n in self.neurons for p in n.parameters()]


class MLP:  # an MLP is essentially multiple layers stacked horizontally
    def __init__(self, nin, nouts):  # nouts is an array giving the number of neurons in each layer
        a = [nin] + nouts
        self.layers = [Layer(a[i], a[i + 1]) for i in range(len(nouts))]

    def __call__(self, x):
        for n in self.layers:
            # A single-neuron layer returns a Value; the next layer needs an array of inputs.
            if isinstance(x, Value):
                x = [x]
            x = n(x)  # pass each layer's output to the next; return only the last layer's output
        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params


def trace(root):
    # builds a set of all nodes and edges in a graph
    nodes, edges = set(), set()

    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)

    build(root)
    return nodes, edges


def draw_dot(root):
    # Imported here so running without --graph does not need Graphviz.
    from graphviz import Digraph

    # TB = top to bottom, so the graph fits without scrolling sideways.
    dot = Digraph(
        format="svg",
        graph_attr={"rankdir": "TB", "bgcolor": "white", "dpi": "144"},
        node_attr={"fontname": "Helvetica", "fontsize": "12", "fontcolor": "black",
                   "color": "black", "style": "filled", "fillcolor": "white"},
        edge_attr={"color": "black"},
    )

    nodes, edges = trace(root)
    for n in nodes:
        uid = str(id(n))
        # for any value in the graph, create a rectangular ('record') node for it
        dot.node(
            name=uid,
            label="{ %s | data %.4f | grad %.4f }" % (n.label, n.data, n.grad),
            shape="record",
        )
        if n._op:
            # if this value is a result of some operation, create an op node for it
            operation_name = {"+": "add", "*": "multiply"}.get(n._op, n._op)
            dot.node(name=uid + n._op, label=operation_name, shape="circle")
            # and connect this node to its output value
            dot.edge(uid + n._op, uid)

    for n1, n2 in edges:
        # connect n1 to the op node of n2
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)

    return dot


def neuron_example(auto=False):
    # a = Value(2.0)
    # b = Value(4.0)
    # d = a + b  # so it's like a.__add__(b)
    # d.label = "D"
    #
    # # a simple example: one neuron, two inputs and two weights
    # each input is multiplied by its connection's weight (a synapse, in biological terms)

    # inputs
    x1 = Value(2.0, label="x1")
    x2 = Value(0.0, label="x2")
    # weights
    w1 = Value(-3.0, label="w1")
    w2 = Value(1.0, label="w2")
    b = Value(6.8, label="b")  # bias of neuron

    x1w1 = x1 * w1
    x1w1.label = "x1w1"
    x2w2 = x2 * w2
    x2w2.label = "x2w2"
    # add these
    x1w1x2w2 = x1w1 + x2w2
    x1w1x2w2.label = "x1w1x2w2"
    # add bias
    n = x1w1x2w2 + b
    n.label = "n"
    o = n.tanh()
    o.label = "o"
    # pass through an activation function to introduce a curve instead of a straight line
    # currently using tanh

    if auto:
        o.backward()
        return o

    # now calculate the gradient: derivative of final output o with respect to
    # previous values or weights, so do/dn, do/d(x1w1x2w2), and so on

    # do/do will be one, so
    o.grad = 1.0
    # do/dn: the derivative of tanh(n) is 1 - tanh(n)**2
    n.grad = 1 - o.data**2

    # do/db, using the chain rule = do/dn * dn/db
    # we already have do/dn; the next local derivative dn/db is one
    # so for addition, each input receives the same gradient as the output
    b.grad = n.grad * 1
    x1w1x2w2.grad = n.grad * 1

    # similarly for the next operation, as it's addition
    x1w1.grad = x1w1x2w2.grad * 1
    x2w2.grad = x1w1x2w2.grad * 1

    # next is multiplication, so use the chain rule:
    # incoming gradient * d(x1w1)/dw1, or incoming gradient * d(x1w1)/dx1
    w1.grad = x1w1.grad * x1.data
    x1.grad = x1w1.grad * w1.data

    x2.grad = x2w2.grad * w2.data
    w2.grad = x2w2.grad * x2.data

    # grad tells us how a small change in a value affects the final output
    # a small step in the gradient direction increases the output locally
    # if a value has multiple paths to the output, add their contributions with +=
    return o


def training_example():
    d = [[2.0, 3.0, -1.0],  # data set
         [1.0, -1.0, 0.0],
         [0.5, 1.0, 1.0]]

    e = [1.0, -1.0, 1.0]  # for the first array we want 1.0, the second -1.0, and the third 1.0

    # An MLP which takes 3 inputs, then two 4-neuron layers and one final output neuron.
    mlp = MLP(3, [4, 4, 1])

    for k in range(20):
        # FORWARD pass: a fresh computation graph on every iteration
        pred = [mlp(i) for i in d]

        # CALC LOSS using (output - expected)**2, summed over all examples.
        # This is sum of squared errors; divide by len(e) for mean squared error.
        lossum = 0
        for out, target in zip(pred, e):
            # **2 makes each error nonnegative and penalizes larger errors more.
            # This expects one final output neuron; multiple outputs are skipped for now.
            lossum += (out - target)**2
        # Low loss means that predictions are matching targets.

        # BACKWARD pass: lossum is a Value, so we can backpropagate through the whole sum.
        # Zero the parameter grads before backward, since our method accumulates gradients.
        # Old gradients would affect the next update's direction and step size.
        # Only parameters are reused here; intermediate nodes are fresh each iteration.
        for p in mlp.parameters():
            p.grad = 0.0
        lossum.backward()

        # UPDATE params: weights and biases
        for p in mlp.parameters():
            # 0.5 is the learning rate: step opposite the gradient to reduce loss locally.
            # A large learning rate can overshoot; loss need not decrease on every step.
            p.data += -0.5 * p.grad

        print(k, lossum.data)  # loss from the forward pass, before this iteration's update

    return mlp


def main():
    # In a notebook, draw_dot(o) displays inline. A script needs to print or save output.
    parser = argparse.ArgumentParser(
        description="Manual or automatic backpropagation, and a small MLP training example."
    )
    parser.add_argument(
        "--graph", action="store_true", help="also save neuron_graph.svg using Graphviz"
    )
    parser.add_argument(
        "--auto", action="store_true", help="calculate gradients using Value.backward()"
    )
    parser.add_argument(
        "--train", action="store_true", help="train a small MLP for 20 iterations"
    )
    args = parser.parse_args()
    if args.train:
        training_example()
        return
    o = neuron_example(auto=args.auto)

    nodes, _ = trace(o)
    print("Single neuron: o = tanh(x1*w1 + x2*w2 + b)\n")
    print(f"{'value':<12} {'data':>10} {'grad (do/dv)':>14}")
    for n in sorted(nodes, key=lambda n: n.label):
        print(f"{n.label:<12} {n.data:>10.6f} {n.grad:>14.6f}")

    if args.graph:
        path = draw_dot(o).render(filename="neuron_graph", cleanup=True)
        print(f"\nSaved graph to {path}")


if __name__ == "__main__":
    main()
