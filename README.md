# Neural Network Playground — Train an MLP Live in Your Browser

An **interactive neural network playground** built completely from scratch:
pick a dataset (XOR, circles, moons, spiral, blobs), adjust the hidden
layers, neurons, learning rate and activation function, and watch a
**multilayer perceptron (MLP)** learn its **decision boundary** in real time —
animated canvas, live loss curve, epoch / loss / accuracy readouts, and
click-to-add data points. No ML libraries, no build step, fully offline:
the browser app is one self-contained HTML file, and the same maths is
implemented again as a **pure-Python (stdlib-only)** package with
**gradient-checked backpropagation** and a deterministic demo.

## Features

- **Live training in the browser** — full-batch gradient descent with
  momentum on binary cross-entropy, re-rendered every animation frame.
- **Five classic datasets** — XOR, concentric circles, two moons, a
  two-arm spiral (the hard one), and Gaussian blobs; all generated
  deterministically from a seeded RNG.
- **Architecture controls** — 1–3 hidden layers, 2–16 neurons per layer,
  learning-rate slider, tanh / ReLU / sigmoid activations.
- **Draw your own data** — click the board to add points of either class
  and watch the boundary adapt.
- **Play / pause / step / reset**, a live loss curve, dark mode (default)
  with a light-mode toggle, and a responsive layout.
- **Matching Python implementation** — the identical MLP in
  `src/nnplayground/`, verified by a numerical gradient check, with a CLI
  and a demo that trains on every dataset.

## Quick start

### Browser app

Open `web/index.html` in any modern browser. That's it — no server, no
install, no network.

### Python package

```bash
pip install -e .            # optional; or just use PYTHONPATH=src
python examples/demo.py     # train on all five datasets
nnplayground train --dataset spiral --hidden 10,10 --epochs 800
```

## Example output

`python examples/demo.py` (hidden layers 8–6, tanh, momentum, 800 epochs,
240 points per dataset — deterministic, identical on every run):

```
Neural Network Playground - from-scratch MLP (hidden 8-6, tanh, momentum)
dataset    points epochs  loss start  loss end  accuracy
xor           240    800      0.7002    0.0003    1.0000
circles       240    800      0.7042    0.0006    1.0000
moons         240    800      0.7506    0.0120    0.9958
spiral        240    800      0.7090    0.1543    0.9542
blobs         240    800      0.8273    0.0001    1.0000
```

The spiral is honestly the hardest: with a small 8–6 network it reaches
95.4% where the other datasets are essentially solved. In the browser app,
try 2×12 neurons and let it run longer to see the boundary wrap the arms.

## How it works

- **Model** — 2 inputs → configurable hidden layers → 1 sigmoid output.
  Weights are plain nested lists (Python) / arrays (JavaScript), initialised
  with He-style scaling from a seeded RNG.
- **Training** — exact full-batch gradients of mean binary cross-entropy
  (the output delta simplifies to `p − y`), momentum updates, and a loss
  history for the curve. The Python gradients are verified against
  numerical gradients in the test suite.
- **Rendering** — the decision boundary is the model's predicted
  probability evaluated on a 56×56 grid, coloured orange (class 0) to
  blue (class 1) with intensity by confidence; data points are drawn on top.

## Project structure

```
web/index.html              # the whole browser app (HTML + CSS + JS)
src/nnplayground/
  datasets.py               # deterministic XOR/circles/moons/spiral/blobs
  mlp.py                    # from-scratch MLP: forward, backprop, momentum
  demo.py                   # train on every dataset, write outputs/
  cli.py                    # nnplayground train --dataset ...
examples/demo.py            # runnable demo entry point
tests/                      # dataset, gradient-check, learning, web, CLI tests
```

## Tests

```bash
pip install pytest==9.2.0
python -m pytest
```

The suite covers dataset determinism and label rules, a numerical
gradient check of every weight and bias, learning XOR and circles to
≥98% accuracy, all three activations, the decision grid, the web app's
controls and offline guarantee (no external URLs), and the CLI.

## Tech stack

Python 3.10+ standard library only · vanilla HTML/CSS/JavaScript ·
Canvas 2D · pytest for tests. No runtime dependencies.

## License

MIT — see [LICENSE](LICENSE).
