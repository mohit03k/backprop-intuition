# Learning backpropagation, one neuron at a time

A learning exercise inspired by Andrej Karpathy's *micrograd* lesson. I started in Colab to build intuition for gradients and the chain rule. The script keeps the manual calculations and comments, and now also supports automatic backpropagation.

## Run it

With Python 3, no dependencies are needed to print the values and gradients:

```bash
python3 backprop.py
```

To calculate the same gradients automatically, run `python3 backprop.py --auto`.

To also save `neuron_graph.svg`, install the Graphviz system application (`dot`) and run:

```bash
python3 -m pip install -r requirements.txt
python3 backprop.py --graph
```

## The neuron

Two inputs are multiplied by their weights, summed with a bias, and passed through `tanh`. The activation adds a nonlinear curve, with outputs between -1 and 1.

```text
x1 = 2.0,  w1 = -3.0
x2 = 0.0,  w2 =  1.0
b  = 6.8

n = x1*w1 + x2*w2 + b = 0.8
o = tanh(n) ≈ 0.664037
```

`Value` stores a number, the inputs and operation that produced it, and a gradient initialized to zero. Those connections form the computation graph below.

## Final computation graph

Each box shows the value and its gradient after backpropagation, rounded to four decimal places. Arrows follow the forward calculation; gradients are calculated backward.

```mermaid
flowchart LR
    x1["x1<br/>data 2.0000<br/>grad -1.6772"] --> mul1(("multiply"))
    w1["w1<br/>data -3.0000<br/>grad 1.1181"] --> mul1
    mul1 --> x1w1["x1w1<br/>data -6.0000<br/>grad 0.5591"]

    x2["x2<br/>data 0.0000<br/>grad 0.5591"] --> mul2(("multiply"))
    w2["w2<br/>data 1.0000<br/>grad 0.0000"] --> mul2
    mul2 --> x2w2["x2w2<br/>data 0.0000<br/>grad 0.5591"]

    x1w1 --> add1(("add"))
    x2w2 --> add1
    add1 --> weighted_sum["x1w1x2w2<br/>data -6.0000<br/>grad 0.5591"]

    weighted_sum --> add2(("add"))
    b["b<br/>data 6.8000<br/>grad 0.5591"] --> add2
    add2 --> n["n<br/>data 0.8000<br/>grad 0.5591"]
    n --> activation(("tanh"))
    activation --> o["o<br/>data 0.6640<br/>grad 1.0000"]
```

## How the backward pass works

For a node `v`, `v.grad` is `do/dv`: how sensitive the final output is to a small change in that value. Start with `o.grad = 1`, then apply the chain rule:

```text
do/dv = do/du * du/dv
      = incoming gradient * local derivative
```

The three operations in this example give us all the rules we need:

- **tanh:** its local derivative is `1 - tanh(n)^2`, so `n.grad = 1 - o.data**2 ≈ 0.559055`.
- **Addition:** each input's local derivative is 1, so the incoming gradient passes unchanged to both inputs.
- **Multiplication:** the local derivative with respect to one input is the other input.

For example, at `x1w1 = x1*w1`:

```text
w1.grad = x1w1.grad * x1.data ≈ 0.559055 *  2 =  1.118110
x1.grad = x1w1.grad * w1.data ≈ 0.559055 * -3 = -1.677166
```

`w2.grad` is zero because `x2` is zero: changing that weight alone has no effect on this output.

## What a gradient means

With other independent inputs held fixed, `change in output ≈ v.grad * small change in v`. A positive gradient means increasing the value raises the output locally; a negative gradient means decreasing the value raises it.

Training usually aims to **minimize a loss**, so we calculate gradients of that loss and subtract a small multiple of each parameter's gradient: gradient descent.

## Automatic backpropagation and helpers

Each operation now attaches a `_backward` function containing its local derivative. Calling `.backward()` visits the graph in reverse topological order, so a node receives contributions from all its uses before passing gradients to its inputs. Contributions are added with `+=` to handle reused values.

`Value` supports addition and multiplication with numbers on either side, numeric powers, negation, subtraction, division, `tanh()`, and `exp()`. Subtraction and division reuse addition, multiplication, and powers:

```python
from backprop import Value

x = Value(2.0)
y = (3 * x + 1) / (x**2)
y.backward()
print(y.data, x.grad)  # 1.75, -1.0
```

Division and subtraction expect a `Value` on the left. Powers accept an `int` or `float` exponent. Gradients are not cleared automatically: use a fresh graph or reset every node's gradient before another backward pass. There is no loss or training loop yet.

Run the checks with `python3 -m unittest`.
