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

This is a static Graphviz image with a white background, arranged top to bottom. Each box shows the value and its gradient after backpropagation, rounded to four decimal places. Arrows follow the forward calculation; gradients are calculated backward.

![Neuron computation graph with values and gradients on a white background](docs/neuron_graph.png)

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

Division and subtraction expect a `Value` on the left. Powers accept an `int` or `float` exponent. Gradients are not cleared automatically: use a fresh graph or reset every node's gradient before another backward pass.

## Building a network

`Neuron` computes `tanh(Σ(w*x) + b)`. `Layer` groups neurons, and `MLP` connects layers. Weights and biases start randomly between -1 and 1; `parameters()` returns them as a flat list of `Value` objects.

```python
from backprop import MLP

network = MLP(3, [4, 4, 1])  # 3 inputs, two layers of 4 neurons, then 1 output neuron
output = network([2.0, 3.0, -1.0])
output.backward()
print(output.data)
print([p.grad for p in network.parameters()])
```

Every neuron uses `tanh`, including the output neurons. A layer with one neuron returns a single `Value`; otherwise it returns a list. Single-neuron hidden layers also work: `MLP` wraps their output in a list before passing it onward.

## Training the network

This example is a binary classifier with class labels `-1` and `1`. The final `tanh` bounds its output between -1 and 1; inputs do not have to be in that range.

Run `python3 backprop.py --train` for the three-example data set in `training_example()`, with targets `[1.0, -1.0, 1.0]`. It trains `MLP(3, [4, 4, 1])` for 20 iterations:

1. Run a forward pass for each example and sum `(prediction - target)**2`.
2. Clear parameter gradients, then call `lossum.backward()`.
3. Update each weight and bias with `p.data += -0.5 * p.grad`.

The loss is **sum of squared errors**; mean squared error would divide by the number of examples. Each iteration builds a fresh graph, so only the reused parameters need their gradients cleared. The printed loss is from before that iteration's update. Random initialization changes the results between runs, and a learning rate of `0.5` can overshoot. This example expects a single output neuron.

Run the checks with `python3 -m unittest`.
