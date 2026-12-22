# Learning backpropagation, one neuron at a time

A exercise inspired by Karpathy's *micrograd* lesson. I started with a Colab notebook to build intuition for gradients and backpropagation. This version puts that example in a runnable Python file, with the derivatives still worked out by hand.

The goal is to understand what a gradient means and how the chain rule carries it backward through a computation.

## Run it

Use Python 3:

```bash
python3 backprop.py
```

The script prints each value's data and gradient. The calculation itself uses only Python's standard library.

To also save a diagram as `neuron_graph.svg`:

```bash
python3 -m pip install -r requirements.txt
python3 backprop.py --graph
```

The graph option also requires the Graphviz system application (`dot`) installed and available on your PATH. For example, on Ubuntu/Debian, install it with `sudo apt install graphviz`; on macOS with Homebrew, use `brew install graphviz`.

## What the neuron computes

There are two inputs, two weights, and a bias:

```text
x1 =  2.0       w1 = -3.0
x2 =  0.0       w2 =  1.0
b  =  6.8

n = x1*w1 + x2*w2 + b
  = -6 + 0 + 6.8
  = 0.8

o = tanh(n) ≈ 0.664037
```

Each input is multiplied by its connection's weight. The weighted inputs and bias are added, then passed through `tanh`. This activation introduces a nonlinear curve, with outputs between -1 and 1.

`Value` wraps a number and keeps track of the inputs (`_prev`) and operation (`_op`) that created it. That lets us draw a **computation graph**: the steps connecting the inputs to the output. Its `grad` field starts at zero; we fill it in during the backward pass. Addition and multiplication currently expect another `Value`.

## Final computation graph

This diagram shows the example after the manual backward pass. Each box contains a value's data and its gradient (`do/dv`), rounded to four decimal places. Arrows follow the forward calculation; gradients are calculated in the reverse direction.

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

## Working backward with the chain rule

For any node `v`, `v.grad` means `do/dv`: how sensitive the final output is to a small change in that node's value.

Start at the output:

```text
do/do = 1
```

For the activation, the derivative of `tanh(n)` is `1 - tanh(n)^2`:

```text
do/dn = 1 - o^2 ≈ 0.559055
```

At each earlier step, multiply the gradient arriving from the output by the operation's local derivative:

```text
do/dv = do/du * du/dv
```

For **addition**, each input's local derivative is 1. So the gradient at `n` passes unchanged to the bias and the weighted sum, then to both products.

For **multiplication**, the local derivative with respect to one input is the other input. For example:

```text
do/dw1 = do/d(x1*w1) * x1
       ≈ 0.559055 * 2
       ≈ 1.118110

do/dx1 = do/d(x1*w1) * w1
       ≈ 0.559055 * -3
       ≈ -1.677166
```

The resulting input and parameter gradients are:

| Value | Gradient of output |
| --- | ---: |
| x1 | -1.677166 |
| x2 | 0.559055 |
| w1 | 1.118110 |
| w2 | 0.000000 |
| b | 0.559055 |

`w2` has zero gradient because its input `x2` is zero. Changing that weight alone has no effect on this neuron's output for this example.

## What the gradient tells me

For a small change `delta` to a value `v`, with other independent inputs held fixed:

```text
change in output ≈ v.grad * delta
```

A positive gradient means increasing the value increases the output locally. A negative gradient means decreasing the value increases the output locally. Moving the inputs or parameters a small step in the gradient direction is **gradient ascent** on the output.

Training usually has a different objective: minimize a loss that measures prediction error. Then we calculate gradients of that loss and subtract a small multiple of each parameter's gradient (**gradient descent**).

## Scope of this exercise

This is one forward pass and one manual backward pass. It has no automatic `.backward()` method, training loop, or loss function yet. `draw_dot` only visualizes the graph; it does not calculate derivatives.

The direct gradient assignments work for this example because each value has just one path to the output. If a value is reused along multiple paths, its gradient contributions must be added together (`+=`). That is an important next step toward an automatic backpropagation engine.
