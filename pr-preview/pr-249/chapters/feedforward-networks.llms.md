# Feedforward Networks

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-29

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers the layered networks of his module on [machine learning](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-machine-learning) fundamentals. The exercises are new. The output units and universal approximation follow *Deep Learning*, Chapter 6 [\[1\]](#ref-goodfellow2016deep).

# 1 Welcome

## 1.1 Plan for this lecture

[The PyTorch chapter](../chapters/pytorch-basics.llms.md) fit the [soft 0-or-1 rule](../chapters/pytorch-basics.llms.md#sol-soft-rule-module), a model with one [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter). These notes build models that learn their own [features](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature) of the digits:

1.  what a stack of linear layers can and cannot compute, and what a function applied between the layers changes;
2.  which [functions](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) with one layer of learned [features](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature) can represent, and what more layers add;
3.  how a network turns its last layer’s numbers into [class](https://morrison-lab.github.io/sds/classification.html#def-class) [probabilities](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) and a [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function), and how PyTorch computes that loss without overflowing;
4.  whether [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) finds the functions that a network can represent.

## 1.2 The digits as tensors

Show code

``` python
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

_ = torch.manual_seed(481)
digits = pd.read_csv("data/optdigits-test.csv", header=None)
x = torch.tensor(digits.iloc[:, :64].to_numpy(), dtype=torch.float32) / 16
y = torch.tensor(digits[64].to_numpy())
n_train = 1200
order = torch.randperm(len(x))
x_train, y_train = x[order[:n_train]], y[order[:n_train]]
x_test, y_test = x[order[n_train:]], y[order[n_train:]]
n_test = len(x_test)
print(x_train.shape, x_test.shape)
```

    torch.Size([1200, 64]) torch.Size([597, 64])

The exercises use the 1,797 handwritten digits from the [course overview](../chapters/course-overview.llms.md), from the same local copy, [`data/optdigits-test.csv`](data/optdigits-test.csv), of the UCI Machine Learning Repository’s data [\[2\]](#ref-alpaydin1998optdigits). Each image’s 64 pixels, from 0 to 16, are divided by 16 so that they run from 0 to 1, and a random 1,200 images form a [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set), with the other images as a [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set).

# 2 Layers

## 2.1 Two layers with nothing between them

> **NOTE:**
>
> **Exercise 1 (Two layers with nothing between them)** A [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) `first = nn.Linear(64, 32)` [maps](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) a digit’s 64 pixels $\vx$ to 32 numbers $\mnnwtof{1} \vx + \vnnintof{1}$, and a layer `second = nn.Linear(32, 10)` maps 32 numbers $\vecf{u}$ to 10 numbers $\mnnwtof{2} \vecf{u} + \vnnintof{2}$. What kind of function of $\vx$ does the stack `second(first(x))` compute?

> **NOTE:**
>
> *Solution 1*. Substituting the first layer into the second,
>
> $$\begin{aligned}
> \mnnwtof{2} \paren{\mnnwtof{1} \vx + \vnnintof{1}} + \vnnintof{2}
> &= \mnnwtof{2} \mnnwtof{1} \vx + \mnnwtof{2} \vnnintof{1} + \vnnintof{2}
> && \text{(distribute $\mnnwtof{2}$)} \\
> &= \underbrace{\paren{\mnnwtof{2} \mnnwtof{1}}}_{10 \times 64} \vx
> + \underbrace{\paren{\mnnwtof{2} \vnnintof{1} + \vnnintof{2}}}_{10 \times 1}
> && \text{(group the terms that do not involve $\vx$)}
> \end{aligned}$$
>
> So the stack is an [affine function](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-map) of $\vx$, the same kind of function as one `nn.Linear(64, 10)`, with weight [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) $\mnnwtof{2} \mnnwtof{1}$ and [bias](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-offset) $\mnnwtof{2} \vnnintof{1} + \vnnintof{2}$. The 32 numbers in the middle add nothing that one layer could not compute.
>
> Show code
>
> ``` python
> first = nn.Linear(64, 32)
> second = nn.Linear(32, 10)
> weight = second.weight @ first.weight
> bias = second.weight @ first.bias + second.bias
> stacked = second(first(x_test))
> one_layer = x_test @ weight.T + bias
> stack_gap = (stacked - one_layer).abs().max().item()
> print(weight.shape, bias.shape, stack_gap)
> ```
>
>     torch.Size([10, 64]) torch.Size([10]) 1.341104507446289e-07
>
> On the 597 test images, the stack and the single layer agree to within 1.3e-07, a rounding error. `nn.Linear` stores $\mnnwt$ with one [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) per output, and computes `x @ weight.T + bias` for a [tensor](../chapters/pytorch-basics.llms.md#def-tensor) `x` with one row per image.

## 2.2 A function between the layers

> **NOTE:**
>
> **Exercise 2 (A function between the layers)** Suppose the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function), $\sigmoidf{z} = 1 / \paren{1 + \e{-z}}$, is applied to each of the 32 numbers between the two layers of [Exercise 1](#exr-two-linear), giving `second(torch.sigmoid(first(x)))`. Is that stack still an [affine function](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-map) of $\vx$?
>
> > **TIP:**
> >
> > An [affine function](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-map) $f$ maps the midpoint of two inputs to the midpoint of their outputs: $f\paren{\frac{1}{2}(\vx + \vx')} = \frac{1}{2}\paren{f(\vx) + f(\vx')}$. Try two digits.

> **NOTE:**
>
> *Solution 2*.
>
> Show code
>
> ``` python
> def midpoint_gap(f, a, b):
>     # Largest gap between f at the midpoint and the midpoint of f.
>     return (f((a + b) / 2) - (f(a) + f(b)) / 2).abs().max().item()
>
> a, b = x_test[0], x_test[1]
> gap_linear = midpoint_gap(lambda v: second(first(v)), a, b)
> gap_logistic = midpoint_gap(lambda v: second(torch.sigmoid(first(v))), a, b)
> mean_abs_pre = first(torch.stack([a, b])).abs().mean().item()
> print(gap_linear, gap_logistic, mean_abs_pre)
> ```
>
>     2.9802322387695312e-08 0.0003224611282348633 0.2633136212825775
>
> No. Take the first two test images, which show the digits 2 and 8. For them, the stack with nothing between its layers maps their midpoint to the midpoint of their outputs, to within 3e-08, a rounding error. With $\sigmoid$ between the layers it misses by up to 0.00032, far more than a rounding error, so it is not an [affine function](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-map). Even so, $\sigmoid$ bends the untrained stack only a little. The untrained first layer’s numbers for these two images have a mean absolute value of 0.26, and near 0, $\sigmoid$ is close to its tangent line, $\frac{1}{2} + \frac{z}{4}$. Training can move the numbers to where $\sigmoid$ bends.
>
> The [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) bends each of the 32 numbers, so each of the 10 outputs is an affine function of 32 bent [features](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature), not of the pixels. Training moves $\mnnwtof{1}$ and $\vnnintof{1}$ as well as $\mnnwtof{2}$ and $\vnnintof{2}$, so it chooses those features.

> **NOTE:**
>
> **Definition 1 (Hidden layer)**
>
> A **[hidden layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-hidden-layer)** of a network is a vector that the network computes from its input on the way to its output, and that is neither the input nor the output [\[1, Ch. 6\]](#ref-goodfellow2016deep).
>
> The [training data](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training-data) give an input and a target output for each example, but no target for a hidden layer: training chooses the [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) that compute it. These notes write a hidden layer as $\vhidval$.

> **NOTE:**
>
> **Example 1 (The 32 hidden values of one digit)**
>
> Show code
>
> ``` python
> hidden = torch.sigmoid(first(x_test[0]))
> print(hidden.shape)
> ```
>
>     torch.Size([32])
>
> Show code
>
> ``` python
> print(hidden.detach().numpy().round(2))
> ```
>
>     [0.39 0.42 0.48 0.41 0.57 0.49 0.51 0.51 0.54 0.6  0.44 0.53 0.64 0.41
>      0.44 0.63 0.61 0.41 0.43 0.56 0.49 0.54 0.56 0.56 0.46 0.42 0.59 0.46
>      0.55 0.54 0.6  0.46]
>
> In [Solution 2](#sol-function-between), `torch.sigmoid(first(x))` is a [hidden layer](#def-hidden-layer) of [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 32. For the first test image it holds the 32 numbers printed, each between 0 and 1. [`.detach()`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html) drops the record that [automatic differentiation](../chapters/pytorch-basics.llms.md#def-automatic-differentiation) keeps, so that NumPy can print the values.

> **NOTE:**
>
> **Definition 2 (Unit (neuron))**
>
> A **[unit](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-unit)**, or **neuron**, is one entry of a [hidden layer](#def-hidden-layer) [\[1, Ch. 6\]](#ref-goodfellow2016deep). The number of units in a hidden layer is its [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width).

> **NOTE:**
>
> **Example 2 (One unit of the digits network)** The [hidden layer](#def-hidden-layer) of [Example 1](#exm-hidden-layer) has 32 [units](#def-unit). For the first test image, [unit](#def-unit) 1 holds 0.39, the first number printed there.

> **NOTE:**
>
> **Definition 3 (Activation function (nonlinearity))**
>
> An **[activation function](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-activation-function)**, or **nonlinearity**, is a fixed function $g: \reals \to \reals$, not an [affine function](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-map), that a network applies to each entry of an affine function of the layer before, so that a [hidden layer](#def-hidden-layer) is
>
> $$\vhidval = g\paren{\mnnwt \vx + \vnnint},$$
>
> with $g$ applied entry by entry [\[1, Sec. 6.3\]](#ref-goodfellow2016deep).

> **NOTE:**
>
> **Example 3 (The logistic function as an activation function)**
>
> Show code
>
> ``` python
> pre = first(x_test[0])
> print(pre[:4].detach().numpy().round(3))
> ```
>
>     [-0.458 -0.31  -0.068 -0.356]
>
> Show code
>
> ``` python
> print(torch.sigmoid(pre[:4]).detach().numpy().round(3))
> ```
>
>     [0.387 0.423 0.483 0.412]
>
> In [Example 1](#exm-hidden-layer) the [activation function](#def-activation-function) is the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function), $g(z) = \sigmoidf{z} = 1 / \paren{1 + \e{-z}}$. The first line printed holds the first 4 entries of $\mnnwtof{1} \vx + \vnnintof{1}$ for the first [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) image, and the second holds the logistic function of each. The logistic function maps each entry separately: entry 1 of the output depends only on entry 1 of the input.

> **NOTE:**
>
> **Definition 4 (Pre-activation)**
>
> The **[pre-activation](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-pre-activation)** of a [hidden layer](#def-hidden-layer) $\vhidval = g\paren{\mnnwt \vx + \vnnint}$ is the [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) $\mnnwt \vx + \vnnint$ that goes into its [activation function](#def-activation-function) $g$.

> **NOTE:**
>
> **Example 4 (The pre-activation of one digit)** In [Example 3](#exm-activation-function), the first line printed holds the first 4 entries of the [pre-activation](#def-pre-activation) of the [hidden layer](#def-hidden-layer) of [Example 1](#exm-hidden-layer), for the first test image, and the second line holds the same entries of the hidden layer itself.

## 2.3 Three activation functions

> **NOTE:**
>
> **Exercise 3 (Three activation functions)** How do the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) $\sigmoidf{z}$, the hyperbolic tangent $\tanhf{z}$, and the function $\maxf{0, z}$ behave as $\abs{z}$ grows large?

> **NOTE:**
>
> *Solution 3*.
>
> Show code
>
> ``` python
> z = torch.linspace(-4, 4, 401)
> activations = {
>     "logistic": torch.sigmoid(z),
>     "tanh": torch.tanh(z),
>     "max(0, z)": torch.relu(z),
> }
> for name, value in activations.items():
>     print(name, value[[0, -1]].numpy().round(3))
> ```
>
>     logistic [0.018 0.982]
>     tanh [-0.999  0.999]
>     max(0, z) [0. 4.]
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> > for (name, value), style in zip(activations.items(), ["-", "--", ":"]):
> >     ax.plot(z, value, style, label=name);
> > ax.axhline(0, color="gray", linewidth=0.5);
> > ax.set_xlabel("z");
> > ax.set_ylabel("g(z)");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![Graphs of the logistic function, tanh and max(0, z) for z from -4 to 4. The logistic and tanh curves are S-shaped and level off on both sides; max(0, z) is 0 for negative z and rises along the line z for positive z.](feedforward-networks_files/figure-html/unnamed-chunk-8-1.png)](feedforward-networks_files/figure-html/unnamed-chunk-8-1.png "Figure 1: The logistic function, \tanh and \maxf{0, z}.")
> >
> > Figure 1: The [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function), $\tanh$ and $\maxf{0, z}$.
>
> The printed pairs are each function’s values at $z = -4$ and $z = 4$, the ends of [Figure 1](#fig-three-activations).
>
> - **Large positive** $z$. $\sigmoidf{z}$ levels off at 1, and $\tanhf{z}$ levels off at 1, while $\maxf{0, z} = z$ keeps growing.
> - **Large negative** $z$. $\sigmoidf{z}$ levels off at 0, and $\tanhf{z}$ levels off at $-1$, while $\maxf{0, z}$ is exactly 0 for every negative $z$.
>
> $\tanh$ is a rescaled [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function), $\tanhf{z} = 2 \sigmoidf{2z} - 1$, so its graph is the same S curve, centred on 0 instead of $\frac{1}{2}$.

> **NOTE:**
>
> **Definition 5 (Rectified linear unit (ReLU))**
>
> The **[rectified linear unit](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-relu)**, or **ReLU**, is the [activation function](#def-activation-function)
>
> $$\reluf{z} = \maxf{0, z}$$
>
> [\[1, Sec. 6.3.1\]](#ref-goodfellow2016deep), [\[3\]](#ref-nair2010rectified). PyTorch provides it as `torch.relu` and as the layer `nn.ReLU()`. In mathematics $\maxf{0, z}$ is also called the positive part of $z$, written $z^+$. *Deep Learning* recommends ReLU as the default activation function for [hidden layers](#def-hidden-layer) [\[1, Sec. 6.1\]](#ref-goodfellow2016deep).

> **NOTE:**
>
> **Example 5 (ReLU on the digits)**
>
> Show code
>
> ``` python
> hidden_relu = torch.relu(first(x_test))
> zero_share = (hidden_relu == 0).float().mean().item()
> print(hidden_relu.shape, zero_share)
> ```
>
>     torch.Size([597, 32]) 0.4586997628211975
>
> Applying the [ReLU](#def-relu) to the [pre-activation](#def-pre-activation)s of the first layer of [Exercise 1](#exr-two-linear), for all 597 test images, gives a [hidden layer](#def-hidden-layer) of [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 32 for each image. 46% of its entries are exactly 0, one for each negative pre-activation.

> **NOTE:**
>
> **Exercise 4 (Where the slopes vanish)** Using [automatic differentiation](../chapters/pytorch-basics.llms.md#def-automatic-differentiation), find the values of $z$ at which the derivative of each [activation function](#def-activation-function) of [Exercise 3](#exr-three-activations) is close to 0.

> **NOTE:**
>
> *Solution 4*.
>
> Show code
>
> ``` python
> z = torch.linspace(-4, 4, 401, requires_grad=True)
> functions = {"logistic": torch.sigmoid, "tanh": torch.tanh, "ReLU": torch.relu}
> slopes = {}
> for name, g in functions.items():
>     (slopes[name],) = torch.autograd.grad(g(z).sum(), z)
> largest_logistic_slope = slopes["logistic"].max().item()
> logistic_slope_at_4 = slopes["logistic"][-1].item()
> print(largest_logistic_slope, logistic_slope_at_4)
> ```
>
>     0.25 0.017662733793258667
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> > for (name, slope), style in zip(slopes.items(), ["-", "--", ":"]):
> >     # The ReLU's derivative jumps at 0, so its two sides are drawn apart.
> >     height = slope.where(z.abs() > 1e-6, torch.nan) if name == "ReLU" else slope
> >     ax.plot(z.detach(), height.detach(), style, label=name);
> > ax.set_xlabel("z");
> > ax.set_ylabel("g'(z)");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![Derivatives of the logistic function, tanh and the ReLU for z from -4 to 4. The logistic and tanh derivatives peak at z = 0 and fall toward 0 on both sides; the ReLU derivative is 0 for negative z and 1 for positive z.](feedforward-networks_files/figure-html/unnamed-chunk-12-3.png)](feedforward-networks_files/figure-html/unnamed-chunk-12-3.png "Figure 2: The derivatives of the three activation functions of Exercise 3.")
> >
> > Figure 2: The [derivatives](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) of the three [activation functions](#def-activation-function) of [Exercise 3](#exr-three-activations).
>
> Each output of `g(z)` depends only on the matching entry of `z`, so the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of `g(z).sum()` holds the derivative $g'(z)$ at each point.
>
> - **Logistic.** Its derivative peaks at 0.25 at $z = 0$, and is close to 0 once $\abs{z}$ is large: 0.018 at $z = 4$.
> - **tanh.** Its derivative peaks at 1 at $z = 0$ and is also close to 0 for large $\abs{z}$.
> - **[ReLU](#def-relu).** Its derivative is 1 for every positive $z$ and exactly 0 for every negative $z$. At $z = 0$ it has no derivative; PyTorch uses 0 there.
>
> A [unit](#def-unit) whose [pre-activation](#def-pre-activation) sits where the derivative is near 0 is [saturated](../chapters/training-deep-networks.llms.md#def-saturation): a small change in its weights barely changes its output, so the gradient that training follows is small too. The [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) and $\tanh$ [saturate](../chapters/training-deep-networks.llms.md#def-saturation) on both sides, and ReLU only on its negative side.

## 2.4 Feedforward networks

> **NOTE:**
>
> **Definition 6 (Feedforward network (multilayer perceptron, MLP))** A **feedforward network**, or **multilayer perceptron** (**MLP**), computes its output $\vecf{\hy}$ from its input $\vx$ through a sequence of $K$ [hidden layers](#def-hidden-layer),
>
> $$\begin{aligned}
> \vhidval^{(1)} &= g\paren{\mnnwtof{1} \vx + \vnnintof{1}}, \\
> \vhidval^{(\layeridx)} &= g\paren{\mnnwtof{\layeridx} \vhidval^{(\layeridx - 1)} + \vnnintof{\layeridx}},
> \qquad \layeridx = 2, \dots, K, \\
> \vecf{\hy} &= \mnnwtof{K + 1} \vhidval^{(K)} + \vnnintof{K + 1},
> \end{aligned}$$
>
> where $g$ is an [activation function](#def-activation-function) and the weight [matrices](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) $\mnnwtof{\layeridx}$ and [bias](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-offset) [vectors](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) $\vnnintof{\layeridx}$ are the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)’s [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) [\[1, Ch. 6\]](#ref-goodfellow2016deep). Information flows from the input to the output, with no path from a later layer back to an earlier one; “feedforward” names that.
>
> Every layer of an MLP is [fully connected](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-fully-connected), so it is also called a fully connected network, and *Deep Learning* calls it a deep feedforward network. It contains no perceptron in Rosenblatt’s sense, a threshold function of a weighted sum [\[4\]](#ref-rosenblatt1958perceptron), so the name is historical. Its [depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) is $K + 1$. The last layer has no activation function; how its numbers become predictions depends on the task.

> **NOTE:**
>
> **Example 6 (A network with two hidden layers, drawn)** [Figure 3](#fig-drawn-network) draws a small [feedforward network](#def-feedforward-network) with $K = 2$ [hidden layers](#def-hidden-layer). Each circle is one entry of a [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector): an [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input), a [unit](#def-unit) or an output. Each line is one weight, the entry of $\mnnwtof{\layeridx}$ that multiplies the circle on its left in the [sum](https://morrison-lab.github.io/mds/algebra-sums.html#def-summation) for the circle on its right. The [biases](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-intercept-term) and the [activation function](#def-activation-function) are not drawn.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def draw_network(ax, sizes, labels):
> >     # One column of circles per layer, and a line for each weight.
> >     heights = [[(size - 1) / 2 - i for i in range(size)] for size in sizes]
> >     for k in range(len(sizes) - 1):
> >         for left in heights[k]:
> >             for right in heights[k + 1]:
> >                 ax.plot([k, k + 1], [left, right], color="gray", lw=0.8, zorder=1);
> >     for k, column in enumerate(heights):
> >         ax.scatter([k] * len(column), column, s=350, color="white",
> >                    edgecolor="black", zorder=2);
> >         ax.text(k, -2.2, labels[k], ha="center", va="center");
> >     for k in range(len(sizes) - 1):
> >         weight_name = r"$\mathbf{\Omega}^{(" + str(k + 1) + ")}$"
> >         ax.text(k + 0.5, 1.9, weight_name, ha="center", va="center");
> >     ax.set_ylim(-2.6, 2.2);
> >     ax.axis("off");
> >
> >
> > fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
> > layer_names = ["input", "hidden layer 1", "hidden layer 2", "output"]
> > draw_network(ax, [3, 4, 3, 2], layer_names)
> > plt.show()
> > ```
> >
> > [![Four columns of circles, from left to right: 3 inputs, a hidden layer of 4 units, a hidden layer of 3 units, and 2 outputs. A line joins every circle to every circle in the next column, and no line skips a column or stays inside one.](feedforward-networks_files/figure-html/unnamed-chunk-13-5.png)](feedforward-networks_files/figure-html/unnamed-chunk-13-5.png "Figure 3: A feedforward network with 3 inputs, hidden layers of 4 and 3 units, and 2 outputs.")
> >
> > Figure 3: A [feedforward network](#def-feedforward-network) with 3 [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input), [hidden layers](#def-hidden-layer) of 4 and 3 [units](#def-unit), and 2 outputs.
>
> Each circle in one column is joined to every circle in the next, which is what [fully connected](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-fully-connected) means, and every line runs from left to right.

> **NOTE:**
>
> **Example 7 (An MLP for the digits)**
>
> Show code
>
> ``` python
> _ = torch.manual_seed(1)
> mlp = nn.Sequential(
>     nn.Linear(64, 32),
>     nn.ReLU(),
>     nn.Linear(32, 10),
> )
> print(mlp)
> ```
>
>     Sequential(
>       (0): Linear(in_features=64, out_features=32, bias=True)
>       (1): ReLU()
>       (2): Linear(in_features=32, out_features=10, bias=True)
>     )
>
> Show code
>
> ``` python
> scores = mlp(x_test[:5])
> print(scores.shape)
> ```
>
>     torch.Size([5, 10])
>
> `nn.Sequential` applies its layers in order, so `mlp` is a [feedforward network](#def-feedforward-network) with one [hidden layer](#def-hidden-layer) of [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 32, the [ReLU](#def-relu) as its [activation function](#def-activation-function), and 10 outputs, one per digit. For 5 test images it returns a [tensor](../chapters/pytorch-basics.llms.md#def-tensor) of [shape](../chapters/pytorch-basics.llms.md#def-shape) (5, 10): 10 numbers for each image.

> **NOTE:**
>
> *Remark 1* (Writing a layer). One [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) is written here as $g\paren{\mnnwt \vx + \vnnint}$, with $\vx$ a [column vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector). The weight [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) $\mnnwt$ (capital omega) has one [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) per output and one [column](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-column) per [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input), so its entry $\nnwt_{jk}$ is the weight from input $k$ to output $j$. The [bias](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-offset) [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) $\vnnint$ has one entry per output, and $\nnintof{j}$ is its entry $j$. A superscript in parentheses names the layer, as in $\mnnwtof{2}$. Other sources write a layer differently:
>
> - Many papers, such as Glorot and Bengio [\[5\]](#ref-glorot2010understanding), call the [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) $W$ and the bias $b$, and PyTorch calls them `weight` and `bias`.
> - PyTorch’s `nn.Linear` stores the weights in the same orientation as $\mnnwt$, but takes a batch of inputs with one row per example, and computes `x @ weight.T + bias`.
> - *Deep Learning* writes $g\paren{\tp{\matr{W}} \vx + \vecf{c}}$, with one column of $\matr{W}$ per output [\[1, Sec. 6.1\]](#ref-goodfellow2016deep).
> - [lds](https://morrison-lab.github.io/lds/chapters/neural-nets.html#sec-learning-the-features) puts a 1 at the start of $\vx$ and writes $\mnnwt$ the other way round, with one column per output and one row per entry of that longer $\vx$, so the biases are its first row.

> **NOTE:**
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) draws what shallow and deep networks compute in chapters 3 and 4, and derives their losses in chapter 5 [\[6, Ch. 3, 4, 5\]](#ref-prince2023understanding).
> - [Chapter 5](https://d2l.ai/chapter_multilayer-perceptrons/index.html) of Zhang et al. [\[7, Secs. 5.1, 5.2\]](#ref-zhang2023dive) builds multilayer perceptrons from scratch and then with PyTorch’s layers.
> - *Deep Learning*’s [chapter 6](https://www.deeplearningbook.org/contents/mlp.html) covers [feedforward networks](#def-feedforward-network), their output units, and their [activation functions](#def-activation-function) [\[1, Ch. 6\]](#ref-goodfellow2016deep).

# 3 Representational power

## 3.1 Bends in a ReLU network

> **NOTE:**
>
> **Exercise 5 (The shape of a small ReLU network)** An [MLP](#def-feedforward-network) has one input $z \in \reals$, one [hidden layer](#def-hidden-layer) of $L$ [ReLU](#def-relu) [unit](#def-unit)s, and one output with no [activation function](#def-activation-function):
>
> $$\hy = c + \sumto{i}{L} v_i \maxf{0, \nnwt_i z + \nnintof{i}}.$$
>
> What does the graph of $\hy$ against $z$ look like?

> **NOTE:**
>
> *Solution 5*. For $\nnwt_i \neq 0$, [unit](#def-unit) $i$ is 0 on one side of $z = -\nnintof{i} / \nnwt_i$ and the line $\nnwt_i z + \nnintof{i}$ on the other, so its graph is two straight pieces that meet at that point. A weighted sum of such graphs, plus a constant, is still made of straight pieces. It can change slope only where some unit does. So the graph of $\hy$ is a connected chain of straight pieces, with at most $L$ bends.
>
> Show code
>
> ``` python
> _ = torch.manual_seed(3)
> tiny = nn.Sequential(nn.Linear(1, 3), nn.ReLU(), nn.Linear(3, 1))
> z = torch.linspace(-3, 3, 601).unsqueeze(1)
> with torch.no_grad():
>     y_hat = tiny(z)
>     bends = (-tiny[0].bias / tiny[0].weight.squeeze()).numpy()
> print(bends)
> ```
>
>     [-0.9542271  -0.07196611 -2.0540195 ]
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> > ax.plot(z, y_hat);
> > for bend in bends:
> >     ax.axvline(bend, color="gray", linestyle=":");
> > ax.set_xlabel("z");
> > ax.set_ylabel("network output");
> > plt.show()
> > ```
> >
> > [![Output of a random ReLU network with 3 hidden units for inputs from -3 to 3: a chain of straight segments that changes slope only at the dotted vertical lines marking the units' bend points.](feedforward-networks_files/figure-html/unnamed-chunk-16-7.png)](feedforward-networks_files/figure-html/unnamed-chunk-16-7.png "Figure 4: A random network with one hidden layer of 3 ReLU units. Each dotted line marks where one unit bends. ")
> >
> > Figure 4: A [random](https://morrison-lab.github.io/pds/notation.html#def-random) [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) with one [hidden layer](#def-hidden-layer) of 3 [ReLU units](#def-relu). Each dotted line marks where one [unit](#def-unit) bends.
>
> For a random network with $L = 3$, the dotted lines mark the three points $-\nnintof{i} / \nnwt_i$, and the graph bends at each one that lies in the plotted range.

> **NOTE:**
>
> **Exercise 6 (Following any curve)** Let $f$ be a continuous function on an interval $[a, b]$. Could a network like the one in [Exercise 5](#exr-relu-bends) follow $f$ as closely as you like?

> **NOTE:**
>
> *Solution 6*. Yes, with enough [unit](#def-unit)s. Mark points on the graph of $f$ at closely spaced values of $z$, and join neighbouring points with straight lines. Because $f$ is continuous on a closed interval, it changes little between nearby points, so the joined-up graph stays as close to $f$ as you like once the points are close enough together. Call the inner points $t_1 < \dots < t_{n - 1}$, and the slopes of the $n$ pieces $s_1, \dots, s_n$. A network like the one in [Exercise 5](#exr-relu-bends) draws the joined-up graph on $[a, b]$ with $n$ [unit](#def-unit)s, one per piece, each with $\nnwt_i = 1$:
>
> - $c = f(a)$ starts the graph at the first point;
> - the unit $s_1 \maxf{0, z - a}$ gives the first piece its slope;
> - for each inner point $t_j$, the unit $\paren{s_{j + 1} - s_j} \maxf{0, z - t_j}$ is 0 to the left of $t_j$, and changes the slope from $s_j$ to $s_{j + 1}$ at $t_j$.

> **NOTE:**
>
> **Theorem 1 (Universal approximation)** Let $g$ be a continuous [activation function](#def-activation-function) that is not a polynomial, such as the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) or the [ReLU](#def-relu). For every continuous function $f$ on a closed and bounded set $\mathcal{X} \subset \reals^{\inputdim}$ and every $\epsilon > 0$, there is a [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) $L$ and [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) $\vnnwt_i \in \reals^{\inputdim}$ and $\nnintof{i}, v_i, c \in \reals$ such that
>
> $$\abs{f(\vx) - \paren{c + \sumto{i}{L} v_i \, g\paren{\tp{\vnnwt_i} \vx + \nnintof{i}}}} < \epsilon
> \quad \text{for every } \vx \in \mathcal{X}.$$
>
> [\[1, Sec. 6.4.1\]](#ref-goodfellow2016deep), [\[8\]](#ref-leshno1993multilayer).

> **NOTE:**
>
> *Proof*. For one input and the [ReLU](#def-relu), [Solution 6](#sol-any-curve) gives the idea. Cybenko [\[9\]](#ref-cybenko1989approximation) proved the theorem for logistic-shaped [activation functions](#def-activation-function), Hornik [\[10\]](#ref-hornik1991approximation) for bounded nonconstant ones, and Leshno et al. [\[8\]](#ref-leshno1993multilayer) for every [activation function](#def-activation-function) that is not a polynomial; those proofs need more analysis than these notes assume.

> **NOTE:**
>
> **Example 8 (Universal approximation for one input)** For one [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input), the [ReLU](#def-relu) and a [closed interval](https://morrison-lab.github.io/mcs/chapters/subsets.html#def-closed-interval) $\sb{a, b}$, [Solution 6](#sol-any-curve) builds the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) that [Theorem 1](#thm-universal-approximation) promises. Here it follows $f(z) = \sinf{z}$ on $\sb{0, 2 \pi}$ with $n$ [unit](#def-unit)s, one for each straight piece.
>
> Show code
>
> ``` python
> def follow(f, a, b, n):
>     # The network of n ReLU units that joins n + 1 points on the graph of f.
>     points = torch.linspace(a, b, n + 1)
>     slopes = f(points).diff() / points.diff()
>     v = torch.cat([slopes[:1], slopes.diff()])
>
>     def network(z):
>         units = torch.relu(z.unsqueeze(1) - points[:-1])
>         return f(points[0]) + (v * units).sum(dim=1)
>
>     return network
>
>
> z = torch.linspace(0, 2 * torch.pi, 1001)
> gaps = {}
> for n in [4, 8, 16]:
>     network = follow(torch.sin, 0, 2 * torch.pi, n)
>     gaps[n] = (network(z) - torch.sin(z)).abs().max().item()
> print(gaps)
> ```
>
>     {4: 0.21051323413848877, 8: 0.07037723064422607, 16: 0.018846452236175537}
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
> > ax.plot(z, torch.sin(z), color="black", lw=2, label="f(z) = sin z");
> > for n, style in [(4, "--"), (8, "-")]:
> >     ax.plot(z, follow(torch.sin, 0, 2 * torch.pi, n)(z), style, label=f"{n} units");
> > ax.set_xlabel("z");
> > ax.set_ylabel("height");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![One period of the sine curve, with two chains of straight pieces that join points on it. The chain of 4 pieces cuts across the curve's peak and trough sides; the chain of 8 pieces stays closer to the curve.](feedforward-networks_files/figure-html/unnamed-chunk-19-9.png)](feedforward-networks_files/figure-html/unnamed-chunk-19-9.png "Figure 5: The networks of Solution 6 with 4 and 8 units, following \sinf{z}.")
> >
> > Figure 5: The [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) of [Solution 6](#sol-any-curve) with 4 and 8 [units](#def-unit), following $\sinf{z}$.
>
> The largest gap between the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) and $f$ is 0.21 with 4 [unit](#def-unit)s, 0.07 with 8 and 0.02 with 16. So any $\epsilon > 0$ can be met, at the cost of more [unit](#def-unit)s.

## 3.2 What more layers add

> **NOTE:**
>
> **Exercise 7 (A network applied to its own output)** Take the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)
>
> $$t(z) = \reluf{2 z} - \reluf{4 z - 2},
> \tag{1}$$
>
> which is an [MLP](#def-feedforward-network) with one [hidden layer](#def-hidden-layer) of 2 [ReLU units](#def-relu). On $\sb{0, 1}$ the [graph](https://morrison-lab.github.io/mcs/chapters/functions.html#def-graph) of $t$ rises in a straight line from 0 to 1 at $z = \frac{1}{2}$, then falls in a straight line back to 0.
>
> What does the graph of $t(t(z))$ look like on $\sb{0, 1}$?

> **NOTE:**
>
> *Solution 7*. As $z$ goes from 0 to $\frac{1}{2}$, $t(z)$ goes from 0 all the way to 1, so $t(t(z))$ runs through the whole [graph](https://morrison-lab.github.io/mcs/chapters/functions.html#def-graph) of $t$, up to 1 and back to 0, in half the space. As $z$ goes from $\frac{1}{2}$ to 1, $t(z)$ comes back from 1 to 0, so $t(t(z))$ runs through the same graph again, from right to left. The graph therefore has 2 peaks and 4 straight pieces. Each further application of $t$ doubles both numbers.
>
> Show code
>
> ``` python
> def tent(z):
>     return torch.relu(2 * z) - torch.relu(4 * z - 2)
>
>
> z = torch.linspace(0, 1, 1025)
> heights = [z]
> for k in range(3):
>     heights.append(tent(heights[-1]))
> # Between two bends the height changes at a constant rate, so a bend is
> # a grid point where the difference between neighbours changes.
> n_bends = [(h.diff().diff() != 0).sum().item() for h in heights[1:]]
> print(n_bends)
> ```
>
>     [1, 3, 7]
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.4), sharey=True, layout="constrained")
> > titles = ["t(z)", "t(t(z))", "t(t(t(z)))"]
> > for ax, height, title in zip(axes, heights[1:], titles):
> >     ax.plot(z, height);
> >     ax.set_title(title, fontsize=10);
> >     ax.set_xlabel("z");
> > axes[0].set_ylabel("height");
> > plt.show()
> > ```
> >
> > [![Three graphs over the interval from 0 to 1, each made of straight pieces between 0 and 1. The first has one peak, the second two, and the third four.](feedforward-networks_files/figure-html/unnamed-chunk-22-11.png)](feedforward-networks_files/figure-html/unnamed-chunk-22-11.png "Figure 6: The function t of Equation 1 applied once, twice and three times.")
> >
> > Figure 6: The function $t$ of [Equation 1](#eq-tent) applied once, twice and three times.
>
> The numbers printed are the bends for one, two and three applications of $t$, each one fewer than the number of pieces.
>
> $t(t(z))$ is an [MLP](#def-feedforward-network) too, with two [hidden layers](#def-hidden-layer) of 2 [unit](#def-unit)s: the [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) to the second [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s [ReLU](#def-relu)s, $2 t(z)$ and $4 t(z) - 2$, are [affine functions](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-map) of the first layer’s [unit](#def-unit)s. The construction is Telgarsky’s [\[11, Sec. 3\]](#ref-telgarsky2016benefits).

> **NOTE:**
>
> **Exercise 8 (Depth against width)** Applying the function $t$ of [Equation 1](#eq-tent) $K$ times in a row is a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) with $K$ [hidden layers](#def-hidden-layer) of 2 [unit](#def-unit)s, so it has $2 K$ [unit](#def-unit)s in all. At least how many [unit](#def-unit)s does a [ReLU](#def-relu) network with one [hidden layer](#def-hidden-layer) need to draw the same [graph](https://morrison-lab.github.io/mcs/chapters/functions.html#def-graph) on $\sb{0, 1}$?

> **NOTE:**
>
> *Solution 8*. The minimum is $2^K$ [unit](#def-unit)s.
>
> By [Solution 7](#sol-tent-twice) the [graph](https://morrison-lab.github.io/mcs/chapters/functions.html#def-graph) has $2^K$ straight pieces, and by [Solution 6](#sol-any-curve) one [unit](#def-unit) per piece is enough. Fewer are not enough:
>
> - **Each bend needs a [unit](#def-unit) of its own.** The [graph](https://morrison-lab.github.io/mcs/chapters/functions.html#def-graph) has $2^K - 1$ bends, and by [Solution 5](#sol-relu-bends) each [unit](#def-unit) makes at most one.
> - **One [unit](#def-unit) per bend cannot give the first piece its [slope](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-slope).** Each piece covers a height of 1 over a length of $2^{-K}$, so the slopes alternate between $2^K$ and $-2^K$, and each bend changes the slope by $2^{K + 1}$, up or down. A [ReLU unit](#def-relu) is flat on one side of its bend, so on the other side its slope is $2^{K + 1}$ or $-2^{K + 1}$. On the first piece the slopes of the [unit](#def-unit)s then add up to a multiple of $2^{K + 1}$, never to $2^K$.
>
> Here are both counts for several numbers of [hidden layers](#def-hidden-layer):
>
> Show code
>
> ``` python
> for K in [2, 3, 5, 10]:
>     print(f"{K} layers: {2 * K} units; one layer: {2 ** K} units")
> ```
>
>     2 layers: 4 units; one layer: 4 units
>     3 layers: 6 units; one layer: 8 units
>     5 layers: 10 units; one layer: 32 units
>     10 layers: 20 units; one layer: 1024 units
>
> From $K = 3$ on, the deeper [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) needs fewer [unit](#def-unit)s. Its count grows in proportion to $K$, while the count for one [hidden layer](#def-hidden-layer) doubles with each step of $K$.

> **NOTE:**
>
> *Remark 2* (What universal approximation leaves out). [Theorem 1](#thm-universal-approximation) says that some network of one [hidden layer](#def-hidden-layer) comes within $\epsilon$ of $f$. It does not say how wide that network must be, a [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) that can grow very fast with the number of inputs $\inputdim$, nor that training finds its [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), nor that it predicts new data well [\[1, Sec. 6.4.1\]](#ref-goodfellow2016deep).
>
> [Depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) can cut the number of [unit](#def-unit)s, as it did in [Solution 8](#sol-tent-units). In general, for [ReLU](#def-relu) networks with the same total number of [unit](#def-unit)s, the number of pieces a deep network can make grows exponentially with its number of layers, while a network with one hidden layer makes far fewer [\[12\]](#ref-montufar2014linear). Some functions with many pieces therefore need far fewer [unit](#def-unit)s in a network with several layers.

# 4 Output units and losses

## 4.1 From scores to probabilities

> **NOTE:**
>
> **Exercise 9 (From scores to probabilities)** The [MLP](#def-feedforward-network) of [Example 7](#exm-feedforward-network) gives each image 10 real numbers, positive or negative. How can they become 10 probabilities, one per digit, each positive and adding up to 1?

> **NOTE:**
>
> *Solution 9*. Apply the [softmax function](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax): exponentiate each number, which makes it positive, then divide by the sum of the exponentials, which makes them add up to 1.
>
> Show code
>
> ``` python
> probabilities = torch.softmax(scores, dim=1)
> print(probabilities.detach().numpy().round(3))
> ```
>
>     [[0.094 0.092 0.106 0.102 0.141 0.098 0.083 0.104 0.099 0.081]
>      [0.084 0.091 0.121 0.093 0.153 0.085 0.073 0.109 0.109 0.082]
>      [0.094 0.084 0.121 0.097 0.142 0.089 0.082 0.098 0.113 0.08 ]
>      [0.09  0.088 0.119 0.1   0.143 0.087 0.076 0.106 0.103 0.087]
>      [0.09  0.088 0.129 0.1   0.144 0.084 0.075 0.108 0.105 0.075]]
>
> Show code
>
> ``` python
> print(probabilities.sum(dim=1))
> ```
>
>     tensor([1.0000, 1.0000, 1.0000, 1.0000, 1.0000], grad_fn=<SumBackward1>)
>
> `dim=1` applies softmax across the 10 numbers in each row, one row per image. Each row of probabilities adds up to 1, and each is near $\frac{1}{10}$, since the network is untrained.

> **NOTE:**
>
> **Definition 7 (Logits)** The **logits** of a classification network are the numbers its output layer computes for each class, before the [softmax function](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) turns them into probabilities. PyTorch’s documentation uses this name.
>
> The name comes from the logit function, the [log odds](https://morrison-lab.github.io/pds/probability-basics.html#def-log-odds), but most logits are not log odds. Adding one number to every logit leaves the softmax unchanged, so only their differences matter: with two classes, the difference $z_2 - z_1$ is the log odds of class 2. Other names for logits are scores and unnormalized log probabilities.

> **NOTE:**
>
> **Example 9 (Shifting the logits)**
>
> Show code
>
> ``` python
> logits = mlp(x_test[:1])
> shifted = logits + 5
> gaps = torch.softmax(shifted, dim=1) - torch.softmax(logits, dim=1)
> softmax_gap = gaps.abs().max().item()
> print(logits.detach().numpy().round(3))
> ```
>
>     [[ 0.    -0.024  0.112  0.08   0.404  0.04  -0.133  0.095  0.045 -0.158]]
>
> Show code
>
> ``` python
> print(softmax_gap)
> ```
>
>     2.9802322387695312e-08
>
> The [logits](#def-logits) of the first test image are the 10 numbers printed. Adding 5 to each changes the softmax probabilities by at most 3e-08, a rounding error.

> **NOTE:**
>
> **Exercise 10 (The loss before training)** The untrained [MLP](#def-feedforward-network) of [Example 7](#exm-feedforward-network) gives each test image probabilities near $\frac{1}{10}$. About what mean [cross-entropy](https://morrison-lab.github.io/pds/cross-entropy.html#def-cross-entropy) loss should it have on the [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set)?

> **NOTE:**
>
> *Solution 10*. The [cross-entropy](https://morrison-lab.github.io/pds/cross-entropy.html#def-cross-entropy) loss of one image is $-\log$ of the probability the network gives its true class. If every probability is $\frac{1}{10}$, every image’s loss is $-\log \frac{1}{10} = \log 10$, and so is their mean.
>
> Show code
>
> ``` python
> start_loss = nn.functional.cross_entropy(mlp(x_test), y_test).item()
> print(start_loss, np.log(10))
> ```
>
>     2.3070170879364014 2.302585092994046
>
> `nn.functional.cross_entropy` takes the [logits](#def-logits) and the true digits, and returns the mean loss over the [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set), 2.307, close to $\log 10 \approx 2.303$. A training run whose first loss is far from $\log C$, for $C$ classes, is worth checking for a bug before it runs further.

## 4.2 Computing the loss from logits

> **NOTE:**
>
> **Exercise 11 (Softmax straight from its formula)** A trained network can be confident, with [logits](#def-logits) in the hundreds. Take `z` to be the first test image’s logits from [Example 9](#exm-logits) times 1,000. What goes wrong when the softmax of `z` is computed with its formula, `torch.exp(z) / torch.exp(z).sum()`?

> **NOTE:**
>
> *Solution 11*.
>
> Show code
>
> ``` python
> z = (1000 * logits[0]).detach()
> naive = torch.exp(z) / torch.exp(z).sum()
> largest_float = torch.finfo(torch.float32).max
> print(z.numpy().round(1))
> ```
>
>     [ 4.000e-01 -2.380e+01  1.118e+02  7.990e+01  4.042e+02  3.990e+01
>      -1.331e+02  9.520e+01  4.500e+01 -1.576e+02]
>
> Show code
>
> ``` python
> print(naive)
> ```
>
>     tensor([0., 0., nan, 0., nan, 0., 0., nan, 0., 0.])
>
> Show code
>
> ``` python
> print(np.log(largest_float))
> ```
>
>     88.72283905206835
>
> Show code
>
> ``` python
> n_nan = torch.isnan(naive).sum().item()
> n_zero = (naive == 0).sum().item()
> print(n_nan, n_zero)
> ```
>
>     3 7
>
> The result holds 3 `nan`s and 7 zeros. A `float32` number cannot be larger than about $3.4 \times 10^{38}$, so `torch.exp(z)` is infinite for every $z$ above the log of that number, about 88.7, and infinity divided by infinity is `nan`. Every other entry has a finite exponential divided by that infinite sum, so its probability is 0, and the log of 0 is $-\infty$.

> **NOTE:**
>
> **Definition 8 (Log-sum-exp)** The **log-sum-exp** function maps a vector $\vz \in \reals^C$ to
>
> $$\logsumexpf{\vz} = \log \sumto{k}{C} \e{z_k}
> \tag{2}$$
>
> [\[1, Sec. 6.2.2.3\]](#ref-goodfellow2016deep). It is the log of the denominator of the [softmax function](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax). PyTorch provides it as `torch.logsumexp`. $\logsumexp$ is [differentiable](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-differentiable). $\logsumexpf{\vz}$ is at least the largest entry of $\vz$ and at most that entry plus $\log C$. So it is called a smooth maximum.

> **NOTE:**
>
> **Example 10 (Log-sum-exp of the logits)**
>
> Show code
>
> ``` python
> lse = torch.logsumexp(logits[0], dim=0).item()
> largest_logit = logits[0].max().item()
> print(lse, largest_logit, largest_logit + np.log(10))
> ```
>
>     2.360166072845459 0.4042101502418518 2.7067952432358977
>
> For the first test image’s [logits](#def-logits), $\logsumexp$ is 2.360, between the largest [logit](#def-logits), 0.404, and that logit plus $\log 10$.

> **NOTE:**
>
> **Exercise 12 (The log of a softmax probability)** The [cross-entropy loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-cross-entropy-loss) needs $\log \softmaxf{\vz}_m$, not the probability itself. Write $\log \softmaxf{\vz}_m$ without a [fraction](https://morrison-lab.github.io/mds/algebra-sums.html#def-fraction).

> **NOTE:**
>
> *Solution 12*. $$\begin{aligned}
> \log \softmaxf{\vz}_m
> &= \log \frac{\e{z_m}}{\sumto{k}{C} \e{z_k}}
> && \text{(the softmax function)} \\
> &= \log \e{z_m} - \log \sumto{k}{C} \e{z_k}
> && \text{(log of a quotient)} \\
> &= z_m - \log \sumto{k}{C} \e{z_k}
> && \text{($\log$ undoes $\expt$)}
> \end{aligned}$$
>
> The first term needs no exponential at all. Only the second, the log of a sum of exponentials, can still overflow.

> **NOTE:**
>
> **Theorem 2 (The log of a softmax probability is the logit minus log-sum-exp)** The [log](https://morrison-lab.github.io/mds/algebra-exponentials.html#def-logarithm) of a [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $\softmaxf{\vz}_m$ is its [logit](#def-logits) $z_m$ minus the [log-sum-exp](#def-log-sum-exp) of all the logits. For $\vz \in \reals^C$ and $m = 1, \dots, C$,
>
> $$\log \softmaxf{\vz}_m = z_m - \logsumexpf{\vz}.
> \tag{3}$$

> **NOTE:**
>
> *Proof*. By [Solution 12](#sol-log-softmax) and [Definition 8](#def-log-sum-exp).

> **NOTE:**
>
> **Example 11 (Log softmax of the logits)**
>
> Show code
>
> ``` python
> by_theorem = logits[0] - torch.logsumexp(logits[0], dim=0)
> by_torch = torch.log_softmax(logits[0], dim=0)
> log_softmax_gap = (by_theorem - by_torch).abs().max().item()
> print(by_theorem.detach().numpy().round(3))
> ```
>
>     [-2.36  -2.384 -2.248 -2.28  -1.956 -2.32  -2.493 -2.265 -2.315 -2.518]
>
> Show code
>
> ``` python
> print(log_softmax_gap)
> ```
>
>     2.384185791015625e-07
>
> For the first test image, the [logits](#def-logits) minus their [log-sum-exp](#def-log-sum-exp) agree with PyTorch’s `torch.log_softmax` to within 2.4e-07. Each is near $\log \frac{1}{10} \approx -2.30$.

> **NOTE:**
>
> **Exercise 13 (Computing log-sum-exp without overflow)** The [exponential](https://morrison-lab.github.io/mds/algebra-exponentials.html#def-exponential-function) of a large [logit](#def-logits) overflows, and [log-sum-exp](#def-log-sum-exp) adds up such exponentials. Subtracting a number $c$ from every entry of the [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) $\vz$ gives the shifted vector $\vz - c$, whose entries are $z_k - c$.
>
> Express $\logsumexpf{\vz}$ in terms of $c$ and $\logsumexpf{\vz - c}$.

> **NOTE:**
>
> *Solution 13*. $$\begin{aligned}
> \logsumexpf{\vz}
> &= \log \sumto{k}{C} \e{z_k}
> && \text{(definition of $\logsumexp$)} \\
> &= \log \sumto{k}{C} \e{c} \e{z_k - c}
> && \text{(add and subtract $c$ in each exponent)} \\
> &= \log \paren{\e{c} \sumto{k}{C} \e{z_k - c}}
> && \text{(take $\e{c}$ out of the sum)} \\
> &= c + \log \sumto{k}{C} \e{z_k - c}
> && \text{(log of a product)} \\
> &= c + \logsumexpf{\vz - c}
> && \text{(definition of $\logsumexp$)}
> \end{aligned}
> \tag{4}$$

> **NOTE:**
>
> **Theorem 3 (The log-sum-exp of shifted logits is shifted by the same number)** Subtracting a number $c$ from all the [logits](#def-logits) subtracts it from their [log-sum-exp](#def-log-sum-exp). For $\vz \in \reals^C$ and any $c \in \reals$,
>
> $$\logsumexpf{\vz} = c + \logsumexpf{\vz - c}.
> \tag{5}$$

> **NOTE:**
>
> *Proof*. By [Solution 13](#sol-shift-lse).

> **NOTE:**
>
> **Exercise 14 (Choosing the shift)** Which $c$ in [Theorem 3](#thm-shift-lse) keeps every [exponential](https://morrison-lab.github.io/mds/algebra-exponentials.html#def-exponential-function) in $\logsumexpf{\vz - c}$ from overflowing?

> **NOTE:**
>
> *Solution 14*. Take $c = \max_k z_k$. Then every exponent $z_k - c$ is at most 0, so no exponential exceeds 1. One exponent is exactly 0, so the sum is at least 1, and its log is not $-\infty$.

> **NOTE:**
>
> **Example 12 (The confident logits again)**
>
> Show code
>
> ``` python
> c = z.max()
> shifted_lse = (c + torch.log(torch.exp(z - c).sum())).item()
> print(shifted_lse, torch.logsumexp(z, dim=0).item())
> ```
>
>     404.21014404296875 404.21014404296875
>
> Show code
>
> ``` python
> print(torch.log_softmax(z, dim=0))
> ```
>
>     tensor([-403.7620, -428.0196, -292.4266, -324.3521,    0.0000, -364.2654,
>             -537.2988, -308.9669, -359.2179, -561.8227])
>
> For the [logits](#def-logits) times 1,000 of [Solution 11](#sol-naive-softmax), shifting by their largest entry gives $\logsumexp = 404.2$, the same value `torch.logsumexp` returns, and `torch.log_softmax` gives finite log probabilities where the formula gave `nan`.

> **NOTE:**
>
> *Remark 3* (Why PyTorch’s cross-entropy takes logits). `nn.CrossEntropyLoss` and `nn.functional.cross_entropy` take [logits](#def-logits), not probabilities. They compute the log probabilities by [Theorem 2](#thm-log-softmax), with the shift of [Theorem 3](#thm-shift-lse), so the loss stays finite for any logits. A classification network built for them ends with a linear layer and no softmax: softmax is applied only when probabilities are wanted for their own sake, as in [Solution 9](#sol-scores-to-probabilities). Putting `nn.Softmax` at the end of the network and then calling `nn.CrossEntropyLoss` applies softmax twice.

## 4.3 Other kinds of output

> **NOTE:**
>
> **Exercise 15 (An output layer for two classes)** An [MLP](#def-feedforward-network) is to tell 0s from 1s, predicting the probability that a digit is a 1. What should its output layer compute?

> **NOTE:**
>
> *Solution 15*. One number $z$, the [logit](#def-logits) of a 1, turned into a probability by the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function), $\sigmoidf{z}$. That is the [soft 0-or-1 rule](../chapters/pytorch-basics.llms.md#sol-soft-rule-module) of the PyTorch chapter, with $z$ computed by a network instead of from one [feature](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature).
>
> Two outputs with softmax would also work, but they carry one number too many: $\softmaxf{z_1, z_2}_2 = \sigmoidf{z_2 - z_1}$, so only the difference of the two [logits](#def-logits) matters.

> **NOTE:**
>
> **Exercise 16 (An output layer for a number)** An [MLP](#def-feedforward-network) is to predict a car’s fuel economy in miles per gallon. What should its output layer compute?

> **NOTE:**
>
> *Solution 16*. One number, with no [activation function](#def-activation-function): any real number can be a prediction, and squashing it with the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) or the [ReLU](#def-relu) would rule some out.

> **NOTE:**
>
> *Remark 4* (Output layers and their losses). This table gathers the answers of [Solution 9](#sol-scores-to-probabilities), [Solution 15](#sol-two-class-output) and [Solution 16](#sol-real-output):
>
> | Target | Output layer | Distribution | PyTorch loss |
> |:---|:---|:---|:---|
> | A real number | One number, no activation | Normal with fixed variance | `nn.MSELoss` |
> | One of 2 classes | One [logit](#def-logits), [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) | Bernoulli | `nn.BCEWithLogitsLoss` |
> | One of $C$ classes | $C$ [logits](#def-logits), softmax | Categorical | `nn.CrossEntropyLoss` |
>
> Each [output layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-output-layer) goes with a [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function), the negative [log-likelihood](https://morrison-lab.github.io/sds/intro-MLEs.html#def-loglik) of a [distribution](https://morrison-lab.github.io/pds/random-variables.html#def-distribution) for the [target](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable) [\[1, Sec. 6.2.2\]](#ref-goodfellow2016deep).
>
> - **A real number.** Minimizing the mean squared error is maximum likelihood when the output is the mean of a normal distribution with a fixed variance [\[1, Sec. 6.2.2.1\]](#ref-goodfellow2016deep).
> - **One of 2 classes.** This loss is the [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss), the [cross-entropy loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-cross-entropy-loss) for two classes. PyTorch’s version takes the [logit](#def-logits) itself, for the reason of [Remark 3](#rem-cross-entropy-takes-logits).

# 5 Training a network

## 5.1 Training the MLP

> **NOTE:**
>
> **Exercise 17 (Training the MLP on the digits)** Train the [MLP](#def-feedforward-network) of [Example 7](#exm-feedforward-network) on the 1,200 training images, with `nn.CrossEntropyLoss`, taking 500 steps of `torch.optim.SGD` with a [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) of 0.5, each on the whole [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set). What fraction of the test images does it classify correctly?

> **NOTE:**
>
> *Solution 17*.
>
> Show code
>
> ``` python
> loss_fn = nn.CrossEntropyLoss()
> optimizer = torch.optim.SGD(mlp.parameters(), lr=0.5)
> for step in range(500):
>     optimizer.zero_grad()
>     loss = loss_fn(mlp(x_train), y_train)
>     loss.backward()
>     optimizer.step()
>
> with torch.no_grad():
>     predicted = mlp(x_test).argmax(dim=1)
> test_accuracy = (predicted == y_test).float().mean().item()
> print(loss.item(), test_accuracy)
> ```
>
>     0.044963538646698 0.9698492288589478
>
> The trained network classifies 97.0% of the 597 test images correctly, against 10% for guessing. The loop is the [training step](../chapters/pytorch-basics.llms.md#def-training-step) of the PyTorch chapter, and the predicted digit is the one with the largest [logit](#def-logits), which is also the one with the largest softmax probability.

## 5.2 Wider networks

> **NOTE:**
>
> **Exercise 18 (Wider networks on the Auto data)** Fit networks with one [hidden layer](#def-hidden-layer) of [ReLU](#def-relu) [unit](#def-unit)s, of [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 1, 3 and 20, to miles per gallon in the [Auto data](https://morrison-lab.github.io/lds/chapters/course-overview.html#dat-auto), from horsepower rescaled to mean 0 and [standard deviation](https://morrison-lab.github.io/pds/variance-covariance.html#def-sd) 1. [Train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) each [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 10 times, from different [random](https://morrison-lab.github.io/pds/notation.html#def-random) starting [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter), by 3,000 steps of [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) on all the cars, with a [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) of 0.01. How does the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [mean squared error](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-mse) depend on the [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) and on the start?

> **NOTE:**
>
> *Solution 18*.
>
> Show code
>
> ``` python
> auto = pd.read_csv("data/auto.csv")
> hp = torch.tensor(auto["horsepower"].to_numpy(), dtype=torch.float32)
> mpg = torch.tensor(auto["mpg"].to_numpy(), dtype=torch.float32)
> print(auto[["horsepower", "mpg"]].head(3))
> ```
>
>        horsepower   mpg
>     0         130  18.0
>     1         165  15.0
>     2         150  18.0
>
> Show code
>
> ``` python
> n_runs, n_steps = 10, 3000
>
>
> def predict(params, z):
>     # The network of the bends exercise, one row of output per run.
>     c, v, w, b = params
>     pre = z.unsqueeze(1) * w.unsqueeze(1) + b.unsqueeze(1)
>     return c + (torch.relu(pre) * v.unsqueeze(1)).sum(dim=2)
>
>
> def fit_width(width):
>     # Train n_runs networks of `width` units at once, from nn.Linear's
>     # default starting weights for these two layers.
>     torch.manual_seed(481)
>     output_bound = 1 / width ** 0.5
>     shapes = [(1, output_bound), (width, output_bound), (width, 1), (width, 1)]
>     params = [torch.empty(n_runs, n).uniform_(-bound, bound).requires_grad_()
>               for n, bound in shapes]
>     optimizer = torch.optim.SGD(params, lr=0.01)
>     for step in range(n_steps):
>         optimizer.zero_grad()
>         mse = ((predict(params, hp_scaled) - mpg) ** 2).mean(dim=1)
>         # Each run's error depends only on its own row, so one backward pass
>         # through the sum gives every run its own gradient.
>         mse.sum().backward()
>         optimizer.step()
>     return [p.detach() for p in params]
>
>
> hp_scaled = (hp - hp.mean()) / hp.std()
> widths = [1, 3, 20]
> fits = {width: fit_width(width) for width in widths}
> fitted = {width: predict(fits[width], hp_scaled) for width in widths}
> auto_mse = {width: ((fitted[width] - mpg) ** 2).mean(dim=1) for width in widths}
> for width in widths:
>     print(width, auto_mse[width].sort().values.numpy().round(1))
> ```
>
>     1 [19.6 19.6 19.6 19.9 23.9 23.9 60.8 60.8 60.8 60.8]
>     3 [18.5 18.5 18.9 19.2 19.2 19.2 19.4 19.6 23.9 60.8]
>     20 [18.1 18.1 18.1 18.1 18.2 18.2 18.2 18.3 18.3 18.4]
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > grid = torch.linspace(hp.min().item(), hp.max().item(), 300)
> > fig, (left, right) = plt.subplots(1, 2, figsize=(7, 3.2), layout="constrained")
> > left.scatter(hp, mpg, s=6, color="gray", alpha=0.6);
> > for k, (width, style) in enumerate(zip(widths, ["-", "--", ":"])):
> >     best = auto_mse[width].argmin()
> >     curve = predict(fits[width], (grid - hp.mean()) / hp.std())[best]
> >     left.plot(grid, curve, style, linewidth=2, label=f"width {width}");
> >     right.scatter([k] * n_runs, auto_mse[width], alpha=0.5);
> > left.set_xlabel("horsepower");
> > left.set_ylabel("miles per gallon");
> > left.legend();
> > right.set_xticks(range(len(widths)), widths);
> > right.set_xlabel("width");
> > right.set_ylabel("training mean squared error");
> > right.set_ylim(bottom=0);
> > plt.show()
> > ```
> >
> > [![Two graphs side by side. On the left, miles per gallon against horsepower for the Auto data, with the best fitted curve of each width: all three fall as horsepower grows. On the right, the training mean squared error of each run at widths 1, 3 and 20. At widths 1 and 3 some runs lie far above the others; at width 20 the 10 runs lie almost on top of one another.](feedforward-networks_files/figure-html/unnamed-chunk-34-13.png)](feedforward-networks_files/figure-html/unnamed-chunk-34-13.png "Figure 7: Networks of three widths fitted to the Auto data.  Left: the run with the smallest error at each width.  Right: the error of every run. ")
> >
> > Figure 7: Networks of three widths fitted to the [Auto data](https://morrison-lab.github.io/lds/chapters/course-overview.html#dat-auto). Left: the run with the smallest error at each [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width). Right: the error of every run.
>
> The [Auto data](https://morrison-lab.github.io/lds/chapters/course-overview.html#dat-auto) hold 392 cars from the UCI Auto MPG dataset [\[13\]](#ref-quinlan1993auto), from a local copy, [`data/auto.csv`](data/auto.csv), of the version in lds. Each run takes 3,000 steps of [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) on the [mean squared error](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-mse).
>
> - **The best run improves with [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width).** Its [training error](https://morrison-lab.github.io/lds/chapters/first-model.html#def-training-error) is 19.6 with 1 [unit](#def-unit), 18.5 with 3 and 18.1 with 20.
> - **The narrowest [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) was stuck at a poor fit most often.** A run can end with the same [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) for every car, the mean miles per gallon of all the cars, and an error of 60.8. With 1 [unit](#def-unit), 4 of the 10 runs do so, against 1 of 10 with 3 [unit](#def-unit)s. With 20 [unit](#def-unit)s, the errors of all 10 runs lie between 18.1 and 18.4.
>
> The best run with 1 unit shows that one unit can do better than the runs with one prediction for every car. In those runs [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) did not find the better [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), which [Remark 2](#rem-approximation-limits) warns about. The remark also warns that a smaller training error does not promise better predictions for new cars.

# References

\[1\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

\[2\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[3\]

V. Nair and G. E. Hinton, “Rectified linear units improve restricted Boltzmann machines,” in *Proceedings of the 27th international conference on machine learning*, 2010, pp. 807–814. Available: <https://icml.cc/Conferences/2010/papers/432.pdf>

\[4\]

F. Rosenblatt, “The perceptron: A probabilistic model for information storage and organization in the brain,” *Psychological Review*, vol. 65, no. 6, pp. 386–408, 1958, doi: [10.1037/h0042519](https://doi.org/10.1037/h0042519).

\[5\]

X. Glorot and Y. Bengio, “Understanding the difficulty of training deep feedforward neural networks,” in *Proceedings of the thirteenth international conference on artificial intelligence and statistics*, in Proceedings of machine learning research, vol. 9. PMLR, 2010, pp. 249–256. Available: <https://proceedings.mlr.press/v9/glorot10a.html>

\[6\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[7\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

\[8\]

M. Leshno, V. Ya. Lin, A. Pinkus, and S. Schocken, “Multilayer feedforward networks with a nonpolynomial activation function can approximate any function,” *Neural Networks*, vol. 6, no. 6, pp. 861–867, 1993, doi: [10.1016/S0893-6080(05)80131-5](https://doi.org/10.1016/S0893-6080(05)80131-5).

\[9\]

G. Cybenko, “Approximation by superpositions of a sigmoidal function,” *Mathematics of Control, Signals and Systems*, vol. 2, no. 4, pp. 303–314, 1989, doi: [10.1007/BF02551274](https://doi.org/10.1007/BF02551274).

\[10\]

K. Hornik, “Approximation capabilities of multilayer feedforward networks,” *Neural Networks*, vol. 4, no. 2, pp. 251–257, 1991, doi: [10.1016/0893-6080(91)90009-T](https://doi.org/10.1016/0893-6080(91)90009-T).

\[11\]

M. Telgarsky, “Benefits of depth in neural networks,” in *29th annual conference on learning theory*, in Proceedings of machine learning research, vol. 49. 2016, pp. 1517–1539. Available: <https://proceedings.mlr.press/v49/telgarsky16.html>

\[12\]

G. Montúfar, R. Pascanu, K. Cho, and Y. Bengio, “On the number of linear regions of deep neural networks,” in *Advances in neural information processing systems*, 2014. Available: <https://arxiv.org/abs/1402.1869>

\[13\]

R. Quinlan, “Auto MPG.” UCI Machine Learning Repository, 1993. doi: [10.24432/C5859H](https://doi.org/10.24432/C5859H).

Back to top
