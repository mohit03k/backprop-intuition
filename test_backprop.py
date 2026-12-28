"""Check the chain rule, reused nodes, and the manual learning example."""

import math
import unittest

from backprop import Layer, MLP, Neuron, Value, neuron_example, trace


class BackpropTests(unittest.TestCase):
    def test_helpers_match_finite_differences(self):
        cases = {
            "addition": lambda x: x + 3,
            "reverse addition": lambda x: 3 + x,
            "multiplication": lambda x: x * 3,
            "reverse multiplication": lambda x: 3 * x,
            "power": lambda x: x**2.5,
            "negative power": lambda x: x**-1,
            "negation": lambda x: -x,
            "subtraction": lambda x: x - 3,
            "value subtraction": lambda x: Value(3) - x,
            "division": lambda x: x / 3,
            "value division": lambda x: Value(3) / x,
            "exp": lambda x: x.exp(),
            "tanh": lambda x: x.tanh(),
            "combined helpers": lambda x: (3 * x + 1) / (x**2),
        }
        for name, expression in cases.items():
            with self.subTest(operation=name):
                x = Value(2.0)
                expression(x).backward()
                step = 1e-6
                numerical = (
                    expression(Value(2.0 + step)).data
                    - expression(Value(2.0 - step)).data
                ) / (2 * step)
                self.assertAlmostEqual(x.grad, numerical, places=6)

    def test_reused_leaf_and_intermediate(self):
        x = Value(2.0)
        shared = x * x
        output = shared * shared + shared
        output.backward()
        self.assertEqual(output.data, 20.0)
        self.assertEqual(shared.grad, 9.0)
        self.assertEqual(x.grad, 36.0)

    def test_automatic_matches_manual_neuron(self):
        manual, _ = trace(neuron_example())
        automatic, _ = trace(neuron_example(auto=True))
        expected = {node.label: (node.data, node.grad) for node in manual}
        actual = {node.label: (node.data, node.grad) for node in automatic}
        self.assertEqual(actual, expected)

    def test_zero_power_at_zero(self):
        x = Value(0.0)
        output = x**0
        output.backward()
        self.assertEqual(output.data, 1.0)
        self.assertEqual(x.grad, 0.0)

    def test_large_tanh_input(self):
        x = Value(1000.0)
        output = x.tanh()
        output.backward()
        self.assertEqual(output.data, math.tanh(1000.0))
        self.assertEqual(x.grad, 0.0)

    def test_neuron_matches_manual_example(self):
        neuron = Neuron(2)
        neuron.w[0].data = -3.0
        neuron.w[1].data = 1.0
        neuron.b.data = 6.8
        output = neuron([2.0, 0.0])
        output.backward()
        manual, _ = trace(neuron_example())
        expected = {node.label: node for node in manual}
        self.assertEqual(output.data, expected["o"].data)
        for parameter, label in zip(neuron.parameters(), ["w1", "w2", "b"]):
            self.assertEqual(parameter.grad, expected[label].grad)

    def test_layer_outputs_and_parameter_count(self):
        single = Layer(3, 1)
        multiple = Layer(3, 4)
        self.assertIsInstance(single([1.0, 2.0, 3.0]), Value)
        outputs = multiple([1.0, 2.0, 3.0])
        self.assertEqual(len(outputs), 4)
        self.assertTrue(all(isinstance(output, Value) for output in outputs))
        self.assertEqual(len(multiple.parameters()), 16)
        self.assertTrue(all(-1 <= p.data <= 1 for p in multiple.parameters()))

    def test_mlp_gradients_match_finite_differences(self):
        for widths in ([4, 4, 1], [1, 2, 1], [2]):
            with self.subTest(widths=widths):
                network = MLP(3, widths)
                parameters = network.parameters()
                expected_count = sum(
                    (nin + 1) * nout for nin, nout in zip([3] + widths, widths)
                )
                self.assertEqual(len(parameters), expected_count)
                self.assertEqual(len({id(p) for p in parameters}), expected_count)
                # Fixed small values keep tanh away from saturation and make this repeatable.
                for i, parameter in enumerate(parameters):
                    parameter.data = (i % 7 - 3) / 10

                def forward():
                    output = network([0.5, -0.2, 0.3])
                    return sum(output) if isinstance(output, list) else output

                forward().backward()
                for parameter in parameters:
                    original = parameter.data
                    step = 1e-6
                    parameter.data = original + step
                    above = forward().data
                    parameter.data = original - step
                    below = forward().data
                    parameter.data = original
                    self.assertAlmostEqual(parameter.grad, (above - below) / (2 * step), places=6)


if __name__ == "__main__":
    unittest.main()
