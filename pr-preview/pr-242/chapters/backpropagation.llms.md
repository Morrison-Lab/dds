# Backpropagation

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-25

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers the lecture on computing [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) in his module on [machine learning](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-machine-learning) fundamentals. The exercises are new. Recording a computation and running it backward follow *Deep Learning*, Section 6.5 [\[1\]](#ref-goodfellow2016deep).

# 1 Welcome

## 1.1 Plan for this lecture

[Automatic differentiation](../chapters/pytorch-basics.llms.md#def-automatic-differentiation) gave the derivative of a loss without anyone writing it down. This lecture opens it up for the [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) on the digits:

1.  how PyTorch records the operations that compute a loss;
2.  how the [chain rule](https://morrison-lab.github.io/mds/calculus-derivatives.html#thm-chain-rule), applied to those operations from the loss back to the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input), gives the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) with respect to every [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) at once, and how to compute it by hand and match PyTorch;
3.  why that costs only a few times as much as computing the loss once, and why the calculation starts from the loss rather than from the input;
4.  why the gradient can shrink layer by layer in a deep network.

[lds’s chapter on the same algorithm](https://morrison-lab.github.io/lds/chapters/backpropagation.html) derives it for a general network with one hidden layer, and runs more experiments on [depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth).

## 1.2 The digits and the network

Show code

``` python
import time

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

_ = torch.manual_seed(1)
mlp = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
loss_fn = nn.CrossEntropyLoss()
print(mlp)
```

    Sequential(
      (0): Linear(in_features=64, out_features=32, bias=True)
      (1): ReLU()
      (2): Linear(in_features=32, out_features=10, bias=True)
    )

The exercises use the same digits, split and network as the [feedforward networks chapter](../chapters/feedforward-networks.llms.md#exm-feedforward-network): the 1,797 images of [`data/optdigits-test.csv`](data/optdigits-test.csv) [\[2\]](#ref-alpaydin1998optdigits), with pixels divided by 16, a random 1,200 of them as the [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set), and an untrained [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) with one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) of 32 [ReLU](../chapters/feedforward-networks.llms.md#def-relu) [units](../chapters/feedforward-networks.llms.md#def-unit).

# 2 Recording a computation

## 2.1 What the loss is made of

> **NOTE:**
>
> **Exercise 1 (From an image to its loss)** List, in order, the operations that take one image $\vx$ with true digit $y$ to the [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network)’s [cross-entropy](https://morrison-lab.github.io/pds/cross-entropy.html#def-cross-entropy) loss.

> **NOTE:**
>
> *Solution 1*. The first [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) are $\mnnwtof{1}$ and $\vnnintof{1}$, and the second’s are $\mnnwtof{2}$ and $\vnnintof{2}$.
>
> 1.  $\vz^{(1)} = \mnnwtof{1} \vx + \vnnintof{1}$, an [affine function](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-map) of the pixels;
> 2.  $\vhidval = \reluf{\vz^{(1)}}$, entry by entry;
> 3.  $\vz^{(2)} = \mnnwtof{2} \vhidval + \vnnintof{2}$, the [logits](../chapters/feedforward-networks.llms.md#def-logits);
> 4.  $\loss = -\log \softmaxf{\vz^{(2)}}_y$, the [cross-entropy loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-cross-entropy-loss), where softmax is the [softmax function](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax).
>
> Each step uses only the input and the results of earlier steps.

> **NOTE:**
>
> **Definition 1 (Computational graph)** A **computational graph** of a calculation has one node for each variable, whether an input, a [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) or an intermediate result, and an arrow from each node to every node computed from it [\[1, Sec. 6.5.1\]](#ref-goodfellow2016deep). It has no cycles: following the arrows never returns to a node.

> **NOTE:**
>
> **Example 1 (The graph of one image’s loss)** [Figure 1](#fig-computational-graph) draws the [computational graph](#def-computational-graph) of the four steps of [Solution 1](#sol-loss-operations). Each node with no arrow into it is given: the image, its digit and the four [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter). Every other node is computed from the nodes whose arrows point to it.
>
> Show code
>
> ``` python
> def draw_graph(ax, nodes, arrows, color="black", labels=None, gray=()):
>     # nodes: {name: (x, y, text)}; arrows: [(from, to)];
>     # labels: {name: text beside the node}.
>     boxes = {}
>     for name, (x_at, y_at, text) in nodes.items():
>         ink = "gray" if name in gray else "black"
>         frame = dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=ink)
>         boxes[name] = ax.text(x_at, y_at, text, ha="center", va="center",
>                               fontsize=12, color=ink, bbox=frame)
>         if labels and name in labels:
>             # Above a node in the top row, below any other.
>             y_label = y_at + 0.36 if y_at > 0 else y_at - 0.36
>             _ = ax.text(x_at, y_label, labels[name], ha="center", va="center",
>                         fontsize=9, color=color)
>     for start, end in arrows:
>         _ = ax.annotate("", xy=nodes[end][:2], xytext=nodes[start][:2],
>                         arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5,
>                                         shrinkA=3, shrinkB=3,
>                                         patchA=boxes[start].get_bbox_patch(),
>                                         patchB=boxes[end].get_bbox_patch()))
>     x_all, y_all = zip(*[node[:2] for node in nodes.values()])
>     _ = ax.set_xlim(min(x_all) - 0.5, max(x_all) + 0.5)
>     _ = ax.set_ylim(min(y_all) - 0.5, max(y_all) + 0.5)
>     ax.axis("off");
>
>
> mlp_nodes = {
>     "x": (0, 0, r"$\underset{\sim}{x}$"),
>     "W1": (0.6, 1, r"$\mathbf{\Omega}^{(1)}$"),
>     "b1": (1.4, 1, r"$\underset{\sim}{\omega}_0^{(1)}$"),
>     "z1": (1, 0, r"$\underset{\sim}{z}^{(1)}$"),
>     "h": (2, 0, r"$\underset{\sim}{h}$"),
>     "W2": (2.6, 1, r"$\mathbf{\Omega}^{(2)}$"),
>     "b2": (3.4, 1, r"$\underset{\sim}{\omega}_0^{(2)}$"),
>     "z2": (3, 0, r"$\underset{\sim}{z}^{(2)}$"),
>     "y": (4, 1, "$y$"), "loss": (4, 0, "$L$"),
> }
> mlp_arrows = [("x", "z1"), ("W1", "z1"), ("b1", "z1"), ("z1", "h"),
>               ("h", "z2"), ("W2", "z2"), ("b2", "z2"),
>               ("z2", "loss"), ("y", "loss")]
> ```
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6.5, 2.5), layout="constrained")
> > draw_graph(ax, mlp_nodes, mlp_arrows)
> > plt.show()
> > ```
> >
> > [![Ten boxes joined by nine arrows. Along the bottom, arrows lead from x to the z of layer 1, h, the z of layer 2 and the loss L. From above, each layer's weights and biases point to its z, and y points to L.](backpropagation_files/figure-html/unnamed-chunk-4-1.png)](backpropagation_files/figure-html/unnamed-chunk-4-1.png "Figure 1: The computational graph of the MLP’s loss on one image.  Each arrow points from a node to a node computed from it. ")
> >
> > Figure 1: The [computational graph](#def-computational-graph) of the [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network)’s [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) on one image. Each arrow points from a node to a node computed from it.

> **NOTE:**
>
> **Example 2 (The graph PyTorch records)**
>
> Show code
>
> ``` python
> loss = loss_fn(mlp(x_train[:1]), y_train[:1])
> node = loss.grad_fn
> recorded = []
> while node is not None:
>     recorded.append(type(node).__name__)
>     # Follow the first input that is not a leaf parameter.
>     earlier = [f for f, _ in node.next_functions
>                if f is not None and type(f).__name__ != "AccumulateGrad"]
>     node = earlier[0] if earlier else None
> print(*recorded, sep="\n")
> ```
>
>     NllLossBackward0
>     LogSoftmaxBackward0
>     AddmmBackward0
>     ReluBackward0
>     AddmmBackward0
>     TBackward0
>
> PyTorch records the same [computational graph](#def-computational-graph) as it runs, but its nodes are the operations rather than the variables: the `grad_fn` of a [tensor](../chapters/pytorch-basics.llms.md#def-tensor) names the operation that made it. For the first training image, read from the [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) back to the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input):
>
> - `NllLossBackward0` and `LogSoftmaxBackward0` are step 4 of [Solution 1](#sol-loss-operations), which `nn.CrossEntropyLoss` computes as a log softmax followed by picking out entry $y$;
> - `AddmmBackward0` (“add matrix multiply”) is each affine step, 3 and then 1;
> - `ReluBackward0` is step 2;
> - `TBackward0` is the transpose of $\mnnwtof{1}$ in `x @ weight.T`.
>
> The only node after the transpose is the one for $\mnnwtof{1}$ itself, which the code leaves out. The image has no node, since it was not made with `requires_grad=True`.

# 3 The backward pass

## 3.1 The gradient at the logits

> **NOTE:**
>
> **Exercise 2 (The gradient at the logits)** Find the [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) of the [cross-entropy loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-cross-entropy-loss) $\loss = -\log \softmaxf{\vz}_y$, where softmax is the [softmax function](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax), with respect to each [logit](../chapters/feedforward-networks.llms.md#def-logits) $z_m$, for $m = 1, \dots, C$, where $C$ is the number of classes.
>
> > **TIP:**
> >
> > Start from [the log softmax theorem](../chapters/feedforward-networks.llms.md#thm-log-softmax).

> **NOTE:**
>
> *Solution 2*. By [the log softmax theorem](../chapters/feedforward-networks.llms.md#thm-log-softmax), $\loss = \logsumexpf{\vz} - z_y$, where $\logsumexp$ is [log-sum-exp](../chapters/feedforward-networks.llms.md#def-log-sum-exp).
>
> $$\begin{aligned}
> \derivf{\logsumexpf{\vz}}{z_m}
> &= \derivf{}{z_m} \log \sumto{k}{C} \e{z_k}
> && \text{(definition of $\logsumexp$)} \\
> &= \frac{1}{\sumto{k}{C} \e{z_k}} \derivf{}{z_m} \sumto{k}{C} \e{z_k}
> && \text{(chain rule for $\log$)} \\
> &= \frac{1}{\sumto{k}{C} \e{z_k}} \derivf{}{z_m} \e{z_m}
> && \text{(only term $k = m$ depends on $z_m$)} \\
> &= \frac{\e{z_m}}{\sumto{k}{C} \e{z_k}}
> && \text{(derivative of the exponential)} \\
> &= \softmaxf{\vz}_m
> && \text{(definition of softmax)}
> \end{aligned}
> \tag{1}$$
>
> The second term, $z_y$, has derivative 1 with respect to $z_y$ and 0 with respect to every other [logit](../chapters/feedforward-networks.llms.md#def-logits). So
>
> $$\derivf{\loss}{z_m} = \softmaxf{\vz}_m - \indicf{m = y}.$$

> **NOTE:**
>
> **Theorem 1 (Gradient of the cross-entropy loss at the logits)** For [logits](../chapters/feedforward-networks.llms.md#def-logits) $\vz \in \reals^C$ and true class $y$, the [cross-entropy loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-cross-entropy-loss) $\loss = -\log \softmaxf{\vz}_y$, where softmax is the [softmax function](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax), has [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient)
>
> $$\gradwrt{\vz} \loss = \softmaxf{\vz} - \ve_y,$$
>
> where $\ve_y$ has 1 in entry $y$ and 0 in every other entry.

> **NOTE:**
>
> *Proof*. By [Solution 2](#sol-ce-logit-grad).

> **NOTE:**
>
> **Example 3 (Checking the gradient at the logits)**
>
> Show code
>
> ``` python
> logits = mlp(x_train[:1]).detach().requires_grad_()
> loss = loss_fn(logits, y_train[:1])
> loss.backward()
> by_theorem = torch.softmax(logits, dim=1) - nn.functional.one_hot(y_train[:1], 10)
> logit_grad_gap = (logits.grad - by_theorem).abs().max().item()
> print(y_train[0].item())
> ```
>
>     0
>
> Show code
>
> ``` python
> print(logits.grad.numpy().round(3))
> ```
>
>     [[-0.921  0.104  0.125  0.092  0.142  0.082  0.072  0.113  0.106  0.085]]
>
> Show code
>
> ``` python
> print(logit_grad_gap)
> ```
>
>     1.4901161193847656e-08
>
> For the first training image, a 0, autograd’s [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at the [logits](../chapters/feedforward-networks.llms.md#def-logits) matches [Theorem 1](#thm-ce-logit-grad) to within 1.5e-08. Every entry is a predicted probability, near $\frac{1}{10}$, except entry 0, the true digit, which is that probability minus 1.

## 3.2 Through a linear layer

> **NOTE:**
>
> **Exercise 3 (Gradient for a layer’s weight matrix)** A [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) computes $\vz = \mnnwt \vhidval + \vnnint$, and the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) $\vbackerr = \gradwrt{\vz} \loss$ of the loss with respect to its output is known. What is the gradient of $\loss$ with respect to $\mnnwt$?

> **NOTE:**
>
> *Solution 3*. Entry $j$ of the output is $z_j = \sum_k \nnwt_{jk} h_k + \nnintof{j}$, so $\nnwt_{jk}$ affects $\loss$ only through $z_j$.
>
> $$\begin{aligned}
> \derivf{\loss}{\nnwt_{jk}}
> &= \derivf{\loss}{z_j} \derivf{z_j}{\nnwt_{jk}}
> && \text{(chain rule through $z_j$)} \\
> &= \backerr_j h_k
> && \text{(since $\derivf{z_j}{\nnwt_{jk}} = h_k$)}
> \end{aligned}$$
>
> As a matrix,
>
> $$\gradwrt{\mnnwt} \loss = \oprod{\vbackerr}{\vhidval},$$
>
> an $m \times n$ outer product for a layer with $n$ inputs and $m$ outputs, with the same [shape](../chapters/pytorch-basics.llms.md#def-shape) as $\mnnwt$.

> **NOTE:**
>
> *Remark 1* (The gradient for the bias). [Bias](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-offset) $\nnintof{j}$ in [Solution 3](#sol-linear-param-grad) affects $\loss$ only through $z_j$, and the [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) $\derivf{z_j}{\nnintof{j}}$ is 1. So $\derivf{\loss}{\nnintof{j}} = \backerr_j \cdot 1 = \backerr_j$, and the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) with respect to the whole bias [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) is
>
> $$\gradwrt{\vnnint} \loss = \vbackerr.$$

> **NOTE:**
>
> **Exercise 4 (The gradient passed back)** For the layer of [Exercise 3](#exr-linear-param-grad), find the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of $\loss$ with respect to the layer’s input $\vhidval$.

> **NOTE:**
>
> *Solution 4*. Input $h_k$ affects every output $z_j$, so the chain rule adds up a term for each:
>
> $$\begin{aligned}
> \derivf{\loss}{h_k}
> &= \sum_j \derivf{\loss}{z_j} \derivf{z_j}{h_k}
> && \text{(chain rule through every $z_j$)} \\
> &= \sum_j \backerr_j \nnwt_{jk}
> && \text{(since $\derivf{z_j}{h_k} = \nnwt_{jk}$)} \\
> &= \paren{\tp{\mnnwt} \vbackerr}_k
> && \text{(entry $k$ of a matrix-vector product)}
> \end{aligned}$$
>
> So $\gradwrt{\vhidval} \loss = \tp{\mnnwt} \vbackerr$: the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) travels back through the layer by the transpose of its weight matrix.

## 3.3 Through the ReLU

> **NOTE:**
>
> **Exercise 5 (Back through the ReLU)** The [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) is $\vhidval = \reluf{\vz^{(1)}}$, entry by entry, and $\gradwrt{\vhidval} \loss$ is known. Find $\gradwrt{\vz^{(1)}} \loss$.

> **NOTE:**
>
> *Solution 5*. Entry $h_k = \maxf{0, z^{(1)}_k}$ depends only on $z^{(1)}_k$, with [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) 1 where $z^{(1)}_k > 0$ and 0 where $z^{(1)}_k < 0$; at $z^{(1)}_k = 0$ PyTorch, and these notes, take it to be 0, as in [the slopes of the activation functions](../chapters/feedforward-networks.llms.md#sol-activation-slopes). So
>
> $$\derivf{\loss}{z^{(1)}_k} = \derivf{\loss}{h_k} \, \indicf{z^{(1)}_k > 0}:$$
>
> the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) passes through each [unit](../chapters/feedforward-networks.llms.md#def-unit) that was positive and stops at each unit that was 0.

## 3.4 The whole backward pass

> **NOTE:**
>
> **Exercise 6 (The backward pass by hand)** Computed by hand from [Theorem 1](#thm-ce-logit-grad), [Solution 3](#sol-linear-param-grad), [Remark 1](#rem-linear-bias-grad), [Solution 4](#sol-linear-input-grad) and [Solution 5](#sol-relu-grad), without `.backward()`, how closely does the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of the [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network)’s mean loss over the [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) with respect to $\mnnwtof{1}$, $\vnnintof{1}$, $\mnnwtof{2}$ and $\vnnintof{2}$ match the one `loss.backward()` gives?

> **NOTE:**
>
> *Solution 6*.
>
> Show code
>
> ``` python
> first, second = mlp[0], mlp[2]
>
> # Forward, keeping every intermediate result.
> z1 = x_train @ first.weight.T + first.bias
> h = torch.relu(z1)
> z2 = h @ second.weight.T + second.bias
> loss = loss_fn(z2, y_train)
>
> mlp.zero_grad()
> loss.backward()
>
> with torch.no_grad():
>     # Backward, from the loss to the first layer, one row per image.
>     g2 = (torch.softmax(z2, dim=1) - nn.functional.one_hot(y_train, 10)) / n_train
>     grad_W2 = g2.T @ h
>     grad_b2 = g2.sum(dim=0)
>     grad_h = g2 @ second.weight
>     grad_z1 = grad_h * (z1 > 0)
>     grad_W1 = grad_z1.T @ x_train
>     grad_b1 = grad_z1.sum(dim=0)
>
> pairs = [(grad_W1, first.weight), (grad_b1, first.bias),
>          (grad_W2, second.weight), (grad_b2, second.bias)]
> backward_gap = max((mine - p.grad).abs().max().item() for mine, p in pairs)
> print(backward_gap)
> ```
>
>     3.725290298461914e-09
>
> The four [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) match autograd’s to within 3.7e-09. The code runs the steps of [Solution 1](#sol-loss-operations) forward, then their derivatives in reverse:
>
> - `g2` is $\gradwrt{\vz^{(2)}} \loss$ from [Theorem 1](#thm-ce-logit-grad), for every image at once, divided by 1200 because the loss is the mean over that many images;
> - `grad_W2` and `grad_b2` are [Solution 3](#sol-linear-param-grad) and [Remark 1](#rem-linear-bias-grad), with the outer products of the images added up by one matrix product;
> - `grad_h` is [Solution 4](#sol-linear-input-grad), written for rows instead of columns;
> - `grad_z1` is [Solution 5](#sol-relu-grad);
> - `grad_W1` and `grad_b1` are [Solution 3](#sol-linear-param-grad) and [Remark 1](#rem-linear-bias-grad) again, for the first layer.
>
> The backward steps reuse `z1` and `h` from the forward pass.

> **NOTE:**
>
> **Definition 2 (Backpropagation (backprop))**
>
> **[Backpropagation](https://morrison-lab.github.io/lds/chapters/backpropagation.html#def-backpropagation)**, or **backprop**, computes the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of a scalar, such as a loss, with respect to every node of a [computational graph](#def-computational-graph): it visits the nodes in the reverse of the order the forward computation made them, and at each node applies the [chain rule](https://morrison-lab.github.io/mds/calculus-derivatives.html#thm-chain-rule). Each arrow out of the node leads into an operation, and contributes that operation’s [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) combined with the gradient with respect to that operation’s output. The gradient with respect to the node is the [sum](https://morrison-lab.github.io/mds/algebra-sums.html#def-summation) of the contributions of all its arrows [\[1, Sec. 6.5\]](#ref-goodfellow2016deep), [\[3\]](#ref-rumelhart1986learning).
>
> Backpropagation is reverse-mode [automatic differentiation](../chapters/pytorch-basics.llms.md#def-automatic-differentiation) applied to a network’s loss, and PyTorch’s `.backward()` runs it. Some sources use “backpropagation” for the whole training algorithm, including the [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) update; these notes use it only for computing the gradient.

> **NOTE:**
>
> **Example 4 (Backpropagation through the MLP)** [Solution 6](#sol-manual-backward) is [backpropagation](#def-backpropagation) through the four steps of [Solution 1](#sol-loss-operations). It visits them in reverse order, as [Figure 2](#fig-backward-graph) shows: the loss gives the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at the [logits](../chapters/feedforward-networks.llms.md#def-logits) `g2`; the second [affine](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-map) step gives the [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of $\mnnwtof{2}$, $\vnnintof{2}$ and the [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer); the [ReLU](../chapters/feedforward-networks.llms.md#def-relu) gives the gradient at $\vz^{(1)}$; and the first affine step gives the gradients of $\mnnwtof{1}$ and $\vnnintof{1}$.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > given = {"x", "y"}
> > backward_arrows = [(end, start) for start, end in mlp_arrows if start not in given]
> > grad_names = {"z2": "g2", "W2": "grad_W2", "b2": "grad_b2", "h": "grad_h",
> >               "z1": "grad_z1", "W1": "grad_W1", "b1": "grad_b1"}
> > fig, ax = plt.subplots(figsize=(6.5, 2.5), layout="constrained")
> > draw_graph(ax, mlp_nodes, backward_arrows, color="teal",
> >            labels=grad_names, gray=given)
> > plt.show()
> > ```
> >
> > [![The boxes of the forward graph with the arrows reversed. Arrows lead from the loss L back to the z of layer 2, from there to h and the weights and biases of layer 2, from h to the z of layer 1, and from there to the weights and biases of layer 1. Beside each box they reach, above it in the top row and below it in the bottom row, is the name of its gradient in the code. The boxes for the image x and the digit y are gray, and no arrow reaches them.](backpropagation_files/figure-html/unnamed-chunk-9-3.png)](backpropagation_files/figure-html/unnamed-chunk-9-3.png "Figure 2: Backpropagation on the computational graph of Figure 1, with the name Solution 6’s code gives the gradient at each node. The image and its digit are gray  because training needs no gradient with respect to them.")
> >
> > Figure 2: [Backpropagation](#def-backpropagation) on the [computational graph](#def-computational-graph) of [Figure 1](#fig-computational-graph), with the name [Solution 6](#sol-manual-backward)’s code gives the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at each node. The image and its digit are gray because [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) needs no gradient with respect to them.

> **NOTE:**
>
> **Example 5 (Adding up over two arrows)** [The log softmax theorem](../chapters/feedforward-networks.llms.md#thm-log-softmax) writes the [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) of one image as $\loss = \logsumexpf{\vz^{(2)}} - z^{(2)}_y$, where $\logsumexp$ is [log-sum-exp](../chapters/feedforward-networks.llms.md#def-log-sum-exp). On the [computational graph](#def-computational-graph) of that formula, the [logits](../chapters/feedforward-networks.llms.md#def-logits) $\vz^{(2)}$ have an arrow to each of the two terms.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > branch_nodes = {
> >     "z2": (0, 0.5, r"$\underset{\sim}{z}^{(2)}$"),
> >     "lse": (2, 1, r"$\mathrm{LSE}(\underset{\sim}{z}^{(2)})$"),
> >     "entry": (2, 0, r"$z^{(2)}_y$"),
> >     "loss": (4, 0.5, "$L$"),
> > }
> > branch_arrows = [("loss", "lse"), ("loss", "entry"), ("lse", "z2"), ("entry", "z2")]
> > fig, ax = plt.subplots(figsize=(6, 2.2), layout="constrained")
> > draw_graph(ax, branch_nodes, branch_arrows, color="teal")
> > # Not `_ = ax.text(...)`: a plot object in `_` hides what later chunks print.
> > for x_at, y_at, text in [(0.8, 1.0, r"$\mathrm{softmax}(\underset{\sim}{z}^{(2)})$"),
> >                          (0.8, 0.0, r"$-\underset{\sim}{e}_y$")]:
> >     label = ax.text(x_at, y_at, text, ha="center", va="center",
> >                     fontsize=11, color="teal")
> > plt.show()
> > ```
> >
> > [![Four boxes: the layer 2 logits z on the left, LSE of z and entry y of z in the middle, and the loss L on the right. Arrows run back from L to both middle boxes, and from each middle box to z. The arrow from LSE to z is labeled softmax of z, and the arrow from entry y to z is labeled minus e y.](backpropagation_files/figure-html/unnamed-chunk-10-5.png)](backpropagation_files/figure-html/unnamed-chunk-10-5.png "Figure 3: The backward pass from the loss to the logits, with the two terms of the loss as separate nodes. Each arrow into \vz^{(2)} is labeled with what it contributes.")
> >
> > Figure 3: The backward pass from the [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) to the [logits](../chapters/feedforward-networks.llms.md#def-logits), with the two terms of the loss as separate nodes. Each arrow into $\vz^{(2)}$ is labeled with what it contributes.
>
> The first arrow contributes $\softmaxf{\vz^{(2)}}$, which [Solution 2](#sol-ce-logit-grad) derives, and the second contributes $-\ve_y$. Their [sum](https://morrison-lab.github.io/mds/algebra-sums.html#def-summation), $\softmaxf{\vz^{(2)}} - \ve_y$, is the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of [Theorem 1](#thm-ce-logit-grad).

# 4 Cost

## 4.1 Backpropagation against finite differences

> **NOTE:**
>
> **Exercise 7 (The cost of finite differences)** A finite difference, $\paren{\loss(\theta_i + \smallconst) - \loss(\theta_i)} / \smallconst$ for a small $\smallconst$, estimates the derivative of the [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network)’s mean training loss $\loss$ with respect to one [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) $\theta_i$, with every other parameter held fixed. How many evaluations of the loss does that take to estimate the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) with respect to $P$ [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter)?

> **NOTE:**
>
> *Solution 7*. $P + 1$: one at the current [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), and one more for each [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) nudged. [Backpropagation](#def-backpropagation) gets all $P$ derivatives from one forward pass and one backward pass, and each backward step costs a small multiple of its forward step: a matrix product forward becomes two matrix products backward, as in [Solution 3](#sol-linear-param-grad) and [Solution 4](#sol-linear-input-grad), so the two passes together cost about three forward passes.
>
> Show code
>
> ``` python
> def mean_loss():
>     return loss_fn(mlp(x_train), y_train)
>
> start = time.perf_counter()
> for repeat in range(20):
>     mlp.zero_grad()
>     mean_loss().backward()
> backprop_seconds = (time.perf_counter() - start) / 20
>
> start = time.perf_counter()
> with torch.no_grad():
>     base = mean_loss()
>     w = second.weight
>     estimate = torch.zeros_like(w)
>     for j in range(w.shape[0]):
>         for k in range(w.shape[1]):
>             w[j, k] += 1e-3
>             estimate[j, k] = (mean_loss() - base) / 1e-3
>             w[j, k] -= 1e-3
> difference_seconds = time.perf_counter() - start
> fd_gap = (estimate - second.weight.grad).abs().max().item()
> print(backprop_seconds, difference_seconds, fd_gap)
> ```
>
>     0.0007595587999986719 0.06203780500004541 0.00042344233952462673
>
> One forward and backward pass over the [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) took 0.76 milliseconds, for every parameter of the [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network). Finite differences for only the 320 entries of $\mnnwtof{2}$ took 62 milliseconds, 82 times as long, and agree with backpropagation only to within 0.00042, mostly because rounding error in the loss is divided by the small step. Timings vary from run to run; the ratio grows with the number of [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter).

> **NOTE:**
>
> *Remark 2* (What backpropagation stores). The backward steps of [Solution 6](#sol-manual-backward) reuse `z1` and `h` from the forward pass, so PyTorch keeps every intermediate result that a later backward step needs until `.backward()` has run. That memory grows with the number of layers and with the batch size, and it is often what limits the batch size on a GPU. Code run inside `torch.no_grad()`, such as computing test [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy), records nothing and keeps nothing.

## 4.2 Starting from the loss

> **NOTE:**
>
> **Exercise 8 (Which end to start from)** For one image, the [chain rule](https://morrison-lab.github.io/mds/calculus-derivatives.html#thm-chain-rule) gives the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of the [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) with respect to the pixels, written as a [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row), as a [product](https://morrison-lab.github.io/lads/linear-algebra-matrix-multiplication.html#def-matrix-mult):
>
> $$\tp{\paren{\gradwrt{\vx} \loss}}
> = \underbrace{\tp{\paren{\gradwrt{\vz^{(2)}} \loss}}}_{1 \times 10}
> \underbrace{\mnnwtof{2}}_{10 \times 32}
> \underbrace{\matr{D}}_{32 \times 32}
> \underbrace{\mnnwtof{1}}_{32 \times 64},$$
>
> where $\matr{D}$ is the [diagonal matrix](https://morrison-lab.github.io/lads/linear-algebra-special-matrices.html#def-diagonal-matrix) with $\indicf{z^{(1)}_k > 0}$ as entry $k$ of its diagonal. Every order of multiplying gives the same answer. Does multiplying from the left, the loss end, or from the right, the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) end, take fewer multiplications of numbers?
>
> > **TIP:**
> >
> > A $p \times q$ [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) times a $q \times r$ matrix takes $p q r$ multiplications. Multiplying by the [diagonal matrix](https://morrison-lab.github.io/lads/linear-algebra-special-matrices.html#def-diagonal-matrix) $\matr{D}$ takes only one for each entry of the other matrix.

> **NOTE:**
>
> *Solution 8*.
>
> Show code
>
> ``` python
> n_pixels, n_hidden, n_classes = 64, 32, 10
> from_loss = [1 * n_classes * n_hidden,         # the row times W2
>              1 * n_hidden,                     # the result times D
>              1 * n_hidden * n_pixels]          # the result times W1
> from_input = [n_hidden * n_pixels,             # D times W1
>               n_classes * n_hidden * n_pixels, # W2 times the result
>               1 * n_classes * n_pixels]        # the row times the result
> print(from_loss, sum(from_loss))
> ```
>
>     [320, 32, 2048] 2400
>
> Show code
>
> ``` python
> print(from_input, sum(from_input))
> ```
>
>     [2048, 20480, 640] 23168
>
> The [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) end takes fewer:
>
> - **From the loss end:** 320 + 32 + 2,048 = 2,400 multiplications, for multiplying by $\mnnwtof{2}$, $\matr{D}$ and $\mnnwtof{1}$ in turn.
> - **From the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) end:** 2,048 + 20,480 + 640 = 23,168, for $\matr{D} \mnnwtof{1}$, then $\mnnwtof{2}$ times the result, then the [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) $\tp{\paren{\gradwrt{\vz^{(2)}} \loss}}$ times that result: about 10 times as many.
>
> The loss is one number, so every partial [product](https://morrison-lab.github.io/lads/linear-algebra-matrix-multiplication.html#def-matrix-mult) from the loss end is a single [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row). From the input end, every partial product is a [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) with one [column](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-column) for each of the 64 pixels. The [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) with respect to the 2,048 entries of $\mnnwtof{1}$ would need one column for each of those weights. [Training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) always differentiates one loss with respect to many [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), so [backpropagation](#def-backpropagation) starts from the loss. Starting from the input end can take fewer multiplications when a calculation has more outputs than inputs [\[1, Sec. 6.5.9\]](#ref-goodfellow2016deep).

# 5 Gradients in deep networks

## 5.1 Gradient sizes layer by layer

> **NOTE:**
>
> **Exercise 9 (Gradients in a deep network)** Take two [MLPs](../chapters/feedforward-networks.llms.md#def-feedforward-network) for the digits with 10 [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) of 32 [unit](../chapters/feedforward-networks.llms.md#def-unit)s each, one with the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) as its [activation function](../chapters/feedforward-networks.llms.md#def-activation-function) and one with the [ReLU](../chapters/feedforward-networks.llms.md#def-relu). At their starting weights, how does the size of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of the mean training loss with respect to each layer’s weight matrix change from the last layer to the first?

> **NOTE:**
>
> *Solution 9*.
>
> Show code
>
> ``` python
> def deep_mlp(activation, n_hidden=10, width=32):
>     _ = torch.manual_seed(0)
>     layers, n_in = [], 64
>     for layer in range(n_hidden):
>         layers += [nn.Linear(n_in, width), activation()]
>         n_in = width
>     layers.append(nn.Linear(width, 10))
>     return nn.Sequential(*layers)
>
>
> grad_norms, deep_nets = {}, {}
> for name, activation in [("logistic", nn.Sigmoid), ("ReLU", nn.ReLU)]:
>     net = deep_mlp(activation)
>     loss_fn(net(x_train), y_train).backward()
>     linear_layers = [m for m in net if isinstance(m, nn.Linear)]
>     grad_norms[name] = [m.weight.grad.norm().item() for m in linear_layers]
>     deep_nets[name] = net
> shrink = {name: norms[-1] / norms[0] for name, norms in grad_norms.items()}
> print({name: f"{ratio:.2g}" for name, ratio in shrink.items()})
> ```
>
>     {'logistic': '1.3e+08', 'ReLU': '2.5e+02'}
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> > for (name, norms), marker in zip(grad_norms.items(), ["o", "s"]):
> >     ax.semilogy(range(1, len(norms) + 1), norms, marker=marker, label=name);
> > ax.set_xlabel("layer (1 = first)");
> > ax.set_ylabel("size of weight gradient");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![Size of the weight gradient at each of the 11 layers of two deep networks, on a log scale. For the logistic network it falls at every layer from the last to the first, by more than six orders of magnitude. For the ReLU network it falls over the last layers by far less, and is nearly level over the first four.](backpropagation_files/figure-html/unnamed-chunk-17-7.png)](backpropagation_files/figure-html/unnamed-chunk-17-7.png "Figure 4: Size of the gradient of the mean training loss with respect to each layer’s weight matrix,  in two networks with 10 hidden layers at their starting weights. ")
> >
> > Figure 4: Size of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of the mean [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) with respect to each [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s weight [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix), in two [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) with 10 [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) at their starting weights.
>
> The size of a matrix here is the square root of the sum of its squared entries. In both networks the weight [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is largest at the last layer. With the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function), the weight gradient shrinks at every layer going back, and the last layer’s weight gradient is about $10^{8}$ times the first layer’s. With the [ReLU](../chapters/feedforward-networks.llms.md#def-relu), the weight gradient shrinks over the last few layers and then levels off, and the last layer’s is 251 times the first layer’s. A [training step](../chapters/pytorch-basics.llms.md#def-training-step) with one [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) would move the logistic network’s first layers almost not at all.

## 5.2 Why they shrink

> **NOTE:**
>
> **Exercise 10 (Why the gradient shrinks)** In a deep [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network), [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) $\layeridx$ is $\vhidval^{(\layeridx)} = g\paren{\vz^{(\layeridx)}}$ with $\vz^{(\layeridx)} = \mnnwtof{\layeridx} \vhidval^{(\layeridx - 1)} + \vnnintof{\layeridx}$. Why does the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) shrink from layer to layer, going back, when $g$ is the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function)?

> **NOTE:**
>
> *Solution 10*. Applying [Solution 5](#sol-relu-grad)’s reasoning to $g$, then [Solution 4](#sol-linear-input-grad), takes the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) back one layer:
>
> $$\gradwrt{\vhidval^{(\layeridx - 1)}} \loss
> = \tp{\mnnwtof{\layeridx}} \vbackerr^{(\layeridx)},
> \qquad
> \vbackerr^{(\layeridx)} = \gradwrt{\vz^{(\layeridx)}} \loss = g'(\vz^{(\layeridx)}) \odot \gradwrt{\vhidval^{(\layeridx)}} \loss,$$
>
> where $\odot$ multiplies entry by entry. Each layer back multiplies the gradient by $\tp{\mnnwtof{\layeridx}}$ and by the slopes $g'(\vz^{(\layeridx - 1)})$, and at the starting weights both make it smaller:
>
> - **Slopes:** the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function)’s slope is at most $\frac{1}{4}$ ([lds’s bound on it](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#thm-logistic-derivative-bound)), and less where [unit](../chapters/feedforward-networks.llms.md#def-unit)s [saturate](../chapters/training-deep-networks.llms.md#def-saturation).
> - **Weights:** PyTorch draws each weight of a layer with $n$ [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) [uniformly](https://morrison-lab.github.io/pds/random-variables.html#def-uniform) from $-1/\sqrt{n}$ to $1/\sqrt{n}$, which has [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $\frac{1}{3n}$. Each of the $n$ entries of $\tp{\mnnwtof{\layeridx}} \vbackerr^{(\layeridx)}$ then has mean [square](https://morrison-lab.github.io/mds/algebra-basics.html#def-square) about $\frac{1}{3n}$ of the [sum](https://morrison-lab.github.io/mds/algebra-sums.html#def-summation) of [squares](https://morrison-lab.github.io/mds/algebra-basics.html#def-square) of $\vbackerr^{(\layeridx)}$, so the size is multiplied by about $\sqrt{n \cdot \frac{1}{3n}} = \sqrt{\frac{1}{3}} \approx 0.58$.
>
> Each layer therefore multiplies the gradient by about $\frac{1}{4} \times 0.58 \approx 0.14$, and 10 layers multiply 10 such factors.

> **NOTE:**
>
> **Example 6 (Checking the predicted factor)**
>
> Show code
>
> ``` python
> def back_sizes(net):
>     # The average size, over the images, of each layer's input h
>     # and of the gradient at its output z.
>     inputs, outputs, h = [], [], x_train
>     for step in net:
>         if isinstance(step, nn.Linear):
>             inputs.append(h)
>         h = step(h)
>         if isinstance(step, nn.Linear):
>             h.retain_grad()
>             outputs.append(h)
>     # The sum, not the mean, so that each row is the gradient of one image's loss.
>     nn.functional.cross_entropy(h, y_train, reduction="sum").backward()
>     return ([z.grad.norm(dim=1).mean().item() for z in outputs],
>             [h.norm(dim=1).mean().item() for h in inputs])
>
>
> delta_sizes, input_sizes, layer_factor = {}, {}, {}
> for name, net in deep_nets.items():
>     delta_sizes[name], input_sizes[name] = back_sizes(net)
>     layer_factor[name] = (delta_sizes[name][0] / delta_sizes[name][-1]) ** (1 / 10)
> print({name: f"{factor:.2f}" for name, factor in layer_factor.items()})
> ```
>
>     {'logistic': '0.14', 'ReLU': '0.40'}
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
> > for (name, sizes), marker in zip(delta_sizes.items(), ["o", "s"]):
> >     ax.semilogy(range(1, 12), sizes, marker=marker, label=name);
> > ax.set_xlabel("layer (1 = first)");
> > ax.set_ylabel("size of gradient at layer's output");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![Average size of the gradient at each layer's output on a log scale, for the 11 layers of two deep networks. Both sets of points fall along nearly straight lines from the last layer to the first. The logistic network's line is much steeper than the ReLU network's.](backpropagation_files/figure-html/unnamed-chunk-20-9.png)](backpropagation_files/figure-html/unnamed-chunk-20-9.png "Figure 5: Average size over the training images of \vbackerr^{(\layeridx)},  the gradient of one image’s loss with respect to layer \layeridx’s output,  in the two networks of Solution 9.")
> >
> > Figure 5: Average size over the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) images of $\vbackerr^{(\layeridx)}$, the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of one image’s [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) with respect to [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $\layeridx$’s output, in the two [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) of [Solution 9](#sol-deep-grad-norms).
>
> A constant factor per [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) is a straight line on the [log](https://morrison-lab.github.io/mds/algebra-exponentials.html#def-logarithm) scale of [Figure 5](#fig-layer-factor). The logistic [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)’s average factor is 0.14, close to the 0.14 that [Solution 10](#sol-why-shrink) predicts.

> **NOTE:**
>
> *Remark 3* (The factor for the ReLU network). The [ReLU](../chapters/feedforward-networks.llms.md#def-relu)’s slope has no $\frac{1}{4}$ bound: it is 1 at each [unit](../chapters/feedforward-networks.llms.md#def-unit) that is positive and 0 at each unit that is not. About half the units are positive here, which halves the [sum](https://morrison-lab.github.io/mds/algebra-sums.html#def-summation) of [squares](https://morrison-lab.github.io/mds/algebra-basics.html#def-square), so the predicted factor is about $\sqrt{\frac{1}{2} \cdot \frac{1}{3}} \approx 0.41$, and the measured one is 0.40.

> **NOTE:**
>
> *Remark 4* (Why the ReLU network’s weight gradients level off). For one image, the weight [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $\layeridx$ is $\oprod{\vbackerr^{(\layeridx)}}{\vhidval^{(\layeridx - 1)}}$, by [Solution 3](#sol-linear-param-grad). Its size is the size of $\vbackerr^{(\layeridx)}$ times the size of the layer’s [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) $\vhidval^{(\layeridx - 1)}$. In the [ReLU](../chapters/feedforward-networks.llms.md#def-relu) [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) of [Figure 4](#fig-deep-grad-norms), going back from layer 4 to layer 1 makes $\vbackerr^{(\layeridx)}$ about 12 times smaller, and the layer’s input about 10 times larger, on average over the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) images: layer 1’s input is the image itself, and each layer after it passes on smaller values. The two nearly cancel.

> **NOTE:**
>
> **Definition 3 (Vanishing gradient)** A network has a **vanishing gradient** when the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of its loss with respect to the [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) of its early layers is many orders of magnitude smaller than with respect to those of its later layers, because [backpropagation](#def-backpropagation) multiplies it by a factor smaller than 1 at each layer [\[1, Sec. 8.2.5\]](#ref-goodfellow2016deep), [\[4\]](#ref-glorot2010understanding). The early layers then learn far more slowly than the later ones, or not at all.
>
> The opposite, a gradient that grows layer by layer, is an [exploding gradient](../chapters/training-deep-networks.llms.md#def-exploding-gradient).

> **NOTE:**
>
> **Example 7 (The deep logistic network)**
>
> The 10-hidden-layer logistic network of [Solution 9](#sol-deep-grad-norms) has a [vanishing gradient](#def-vanishing-gradient): its first layer’s weight [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is about $10^{-8}$ times its last layer’s.

> **NOTE:**
>
> *Remark 5* (What keeps gradients from vanishing). The [ReLU](../chapters/feedforward-networks.llms.md#def-relu) removes the $\frac{1}{4}$ bound on each layer’s slopes. Other remedies are starting the weights at a scale that keeps the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient)’s size steady from layer to layer, such as [He initialization](../chapters/training-deep-networks.llms.md#def-he-initialization) or [Glorot initialization](../chapters/training-deep-networks.llms.md#def-glorot-initialization), normalizing each layer’s values, and [residual connections](../chapters/training-deep-networks.llms.md#def-residual-connection), which give the gradient a path around each layer. The [experiment on depth](../chapters/training-deep-networks.llms.md#sec-vanishing-experiment) measures the same effect.

## 5.3 Further reading

> **NOTE:**
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) works through a toy example before the general algorithm in chapter 7 [\[5, Ch. 7\]](#ref-prince2023understanding).
> - [Section 5.3](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html) of Zhang et al. [\[6\]](#ref-zhang2023dive) derives the backward pass of a network with one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer).
> - *Deep Learning*’s [section 6.5](https://www.deeplearningbook.org/contents/mlp.html) covers [backpropagation](#def-backpropagation) on general [computational graph](#def-computational-graph)s [\[1, Sec. 6.5\]](#ref-goodfellow2016deep).

# 6 References

\[1\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

\[2\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[3\]

D. E. Rumelhart, G. E. Hinton, and R. J. Williams, “Learning representations by back-propagating errors,” *Nature*, vol. 323, no. 6088, pp. 533–536, 1986, doi: [10.1038/323533a0](https://doi.org/10.1038/323533a0).

\[4\]

X. Glorot and Y. Bengio, “Understanding the difficulty of training deep feedforward neural networks,” in *Proceedings of the thirteenth international conference on artificial intelligence and statistics*, in Proceedings of machine learning research, vol. 9. PMLR, 2010, pp. 249–256. Available: <https://proceedings.mlr.press/v9/glorot10a.html>

\[5\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[6\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

Back to top
