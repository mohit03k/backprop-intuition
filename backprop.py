# -*- coding: utf-8 -*-
import argparse
import math


class Value:
    def __init__(self, data, _children=(), _op="", label=""):
        self.data = data
        self.grad = 0.0  # initially 0; later, derivative of final output with respect to this value/weight
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):  # function for pretty printing to actually see the value
        return f"Value(data={self.data})"

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other), "+")
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other), "*")
        return out

    def tanh(self):
        # This formula works for this example; math.tanh(self.data) avoids overflow for large inputs.
        x = (math.exp(2 * self.data) - 1) / (math.exp(2 * self.data) + 1)
        out = Value(x, (self,), "tanh")
        return out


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

    dot = Digraph(format="svg", graph_attr={"rankdir": "LR"})  # LR = left to right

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
            operation_name = {"+": "add", "*": "multiply", "tanh": "tanh"}[n._op]
            dot.node(name=uid + n._op, label=operation_name, shape="circle")
            # and connect this node to its output value
            dot.edge(uid + n._op, uid)

    for n1, n2 in edges:
        # connect n1 to the op node of n2
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)

    return dot


def neuron_example():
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


def main():
    # In a notebook, draw_dot(o) displays inline. A script needs to print or save output.
    parser = argparse.ArgumentParser(
        description="One neuron with manual backpropagation."
    )
    parser.add_argument(
        "--graph", action="store_true", help="also save neuron_graph.svg using Graphviz"
    )
    args = parser.parse_args()
    o = neuron_example()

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
