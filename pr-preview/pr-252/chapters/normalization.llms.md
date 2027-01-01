# Normalization and residual connections

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-25

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers the part of his module on optimization and [regularization](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-regularization) that deals with normalization and [residual connections](../chapters/training-deep-networks.llms.md#def-residual-connection). The exercises are new.

# 1 Welcome

## 1.1 Plan for this lecture

The [backpropagation chapter](../chapters/backpropagation.llms.md#sol-deep-grad-norms) found that the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of a deep [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) can shrink layer by layer, and the [optimization chapter](../chapters/optimization.llms.md#sol-init-scale) chose starting weights to keep each layer’s values at a steady size. This lecture tries two more ways to train a network of 20 such layers:

1.  rescaling each layer’s values during training, across the images of a minibatch or across the [unit](../chapters/feedforward-networks.llms.md#def-unit)s of one image;
2.  adding each layer’s input to its output.

## 1.2 The digits and a deep network

Show code

``` python
import numpy as np
import pandas as pd
import torch
from torch import nn

_ = torch.manual_seed(481)
digits = pd.read_csv("data/optdigits-test.csv", header=None)
x = torch.tensor(digits.iloc[:, :64].to_numpy(), dtype=torch.float32) / 16
y = torch.tensor(digits[64].to_numpy())
n_train = 1200
order = torch.randperm(len(x))
x_train, y_train = x[order[:n_train]], y[order[:n_train]]
x_test, y_test = x[order[n_train:]], y[order[n_train:]]
loss_fn = nn.CrossEntropyLoss()


class Block(nn.Module):
    # One hidden layer of `width` ReLU units.
    # make_norm(width) builds a layer applied to its pre-activations;
    # nn.Identity leaves them unchanged.

    def __init__(self, width, make_norm=nn.Identity, residual=False):
        super().__init__()
        self.linear = nn.Linear(width, width)
        self.norm = make_norm(width)
        self.residual = residual

    def forward(self, h):
        out = torch.relu(self.norm(self.linear(h)))
        if self.residual:
            return h + out
        return out


def make_deep(make_norm=nn.Identity, residual=False, depth=20, width=64, seed=1):
    # A first layer from the 64 pixels, `depth` blocks, then 10 logits.
    torch.manual_seed(seed)
    blocks = [Block(width, make_norm, residual) for _ in range(depth)]
    return nn.Sequential(nn.Linear(64, width), nn.ReLU(), *blocks, nn.Linear(width, 10))


def train(net, n_epochs=5, lr=0.01, batch_size=32, seed=0):
    # Minibatch SGD; returns the training loss and the test accuracy at the end.
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(n_epochs):
        net.train()
        shuffled = torch.randperm(n_train, generator=generator)
        for start in range(0, n_train, batch_size):
            batch = shuffled[start:start + batch_size]
            optimizer.zero_grad()
            loss_fn(net(x_train[batch]), y_train[batch]).backward()
            optimizer.step()
    net.eval()
    with torch.no_grad():
        train_loss = loss_fn(net(x_train), y_train).item()
        test_acc = (net(x_test).argmax(dim=1) == y_test).float().mean().item()
    return train_loss, test_acc


def train_seeds(n_seeds=10, **options):
    # Runs train() once for each seed from 1 to n_seeds; one row per run.
    # The seed sets the starting weights and the order of the minibatches.
    runs = [train(make_deep(seed=seed, **options), seed=seed) for seed in range(1, n_seeds + 1)]
    return pd.DataFrame(runs, columns=["train_loss", "test_accuracy"])


def first_layer_grad(net):
    # Size of the loss gradient for the first layer's weights, on 256 training images.
    net.train()
    net.zero_grad()
    loss_fn(net(x_train[:256]), y_train[:256]).backward()
    return net[0].weight.grad.norm().item()


def image_spread(net):
    # For each block of an untrained network: the standard deviation of each unit's
    # output across 256 training images, averaged over the units.
    net.train()
    spreads = []
    with torch.no_grad():
        h = net[:2](x_train[:256])
        for block in net[2:-1]:
            h = block(h)
            spreads.append(h.std(dim=0, correction=0).mean().item())
    return spreads


chance_loss = np.log(10)

print(make_deep()[:3])
```

    Sequential(
      (0): Linear(in_features=64, out_features=64, bias=True)
      (1): ReLU()
      (2): Block(
        (linear): Linear(in_features=64, out_features=64, bias=True)
        (norm): Identity()
      )
    )

The exercises use the digits split of the [feedforward networks chapter](../chapters/feedforward-networks.llms.md), with 1,200 [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) images, read from [`data/optdigits-test.csv`](data/optdigits-test.csv) [\[1\]](#ref-alpaydin1998optdigits). `make_deep()` builds an [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) with 21 [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) of 64 [ReLU](../chapters/feedforward-networks.llms.md#def-relu) [units](../chapters/feedforward-networks.llms.md#def-unit): a first layer from the pixels, then 20 copies of `Block`. `train()` runs 5 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of minibatch stochastic [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent), with batch size 32 and [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.01. `train_seeds()` repeats `train()` for 10 values of the [seed](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed), which sets the starting [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) and the order of the minibatches. `first_layer_grad()` measures the size of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) that reaches the first layer. `image_spread()` measures how much the images differ after each block: the [standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) of each [unit](../chapters/feedforward-networks.llms.md#def-unit)’s output across 256 images, averaged over the units. Standard deviations on this page divide by the number of values $n$, not by $n - 1$. The exercises count a network as having learned something when its training [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) after `train()` is below 90% of $\logf{10} \approx 2.303$, the loss of predicting $\frac{1}{10}$ for every digit.

# 2 A deep network

## 2.1 Training 20 layers

> **NOTE:**
>
> **Exercise 1 (A 20-block network)** Does `make_deep()` learn anything in the 5 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of `train()`?

> **NOTE:**
>
> *Solution 1*.
>
> Show code
>
> ``` python
> plain_grad = first_layer_grad(make_deep())
> plain_loss, plain_acc = train(make_deep())
> plain_spread = image_spread(make_deep())
> print(plain_grad, plain_loss, plain_acc)
> ```
>
>     1.927740855833804e-09 2.3031463623046875 0.1072026789188385
>
> Show code
>
> ``` python
> print([f"{spread:.1e}" for spread in plain_spread])
> ```
>
>     ['2.8e-02', '1.2e-02', '4.8e-03', '2.0e-03', '5.9e-04', '2.3e-04', '1.1e-04', '4.4e-05', '2.0e-05', '8.2e-06', '3.4e-06', '1.4e-06', '4.3e-07', '2.1e-07', '8.9e-08', '2.8e-08', '1.1e-08', '5.0e-09', '2.6e-09', '1.7e-09']
>
> No. Its training loss after 5 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) is 2.303, against $\logf{10} \approx 2.303$ for probabilities of $\frac{1}{10}$. It classifies 10.7% of the test images correctly.
>
> The spread shows why. A [unit](../chapters/feedforward-networks.llms.md#def-unit) of the first block has a [standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) of 2.8e-02 across images, on average. By the last block that spread is 1.7e-09, so every image gives almost the same output, and the last [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) has nothing to tell the digits apart with. The [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) shrinks on its way back too: at the first layer it has size 1.9e-09, the [vanishing gradient](../chapters/backpropagation.llms.md#def-vanishing-gradient) of the [backpropagation](../chapters/backpropagation.llms.md#def-backpropagation) chapter.

# 3 Batch normalization

## 3.1 Keeping the images apart

> **NOTE:**
>
> **Exercise 2 (Keeping the images apart)** In [Solution 1](#sol-deep-plain), a [unit](../chapters/feedforward-networks.llms.md#def-unit)’s values differ less from image to image after every block, on average over the units. What could a block do to the [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation)s of one unit, using only the images in the [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch), so that their [standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) across those images is 1?

> **NOTE:**
>
> *Solution 2*. A block could subtract the [mean](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) of the [unit](../chapters/feedforward-networks.llms.md#def-unit)’s [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation)s over the [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch), and divide by their [standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) over the minibatch. This step is the [standardization](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-standardization) that the DATA 471 notes apply to each [feature](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature) before [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training), now applied inside the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network), to every unit, at every minibatch.

## 3.2 Definition

> **NOTE:**
>
> **Definition 1 (Batch normalization (batch norm))** **Batch normalization**, or **batch norm**, rescales each [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) of a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) across the examples of a [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch). For a minibatch of $B$ examples, let $z_{ij}$ be pre-activation $j$ for example $i$, with mean and variance over the minibatch
>
> $$\smean{z}_j = \avgto{i}{B} z_{ij},
> \qquad
> \sigma_j\sq = \avgto{i}{B} \paren{z_{ij} - \smean{z}_j}\sq.$$
>
> Batch normalization replaces $z_{ij}$ with
>
> $$\gamma_j \frac{z_{ij} - \smean{z}_j}{\sqrt{\sigma_j\sq + \smallconst}} + \beta_j,$$
>
> where $\gamma_j$ and $\beta_j$ are [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) learned with the rest and $\smallconst$ is a small constant that keeps the division finite [\[2\]](#ref-ioffe2015batch), [\[3, Sec. 8.7.1\]](#ref-goodfellow2016deep). When the network makes predictions, [averages](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) of $\smean{z}_j$ and $\sigma_j\sq$ stored during [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) take the place of the minibatch’s.

> **NOTE:**
>
> **Example 1 (`nn.BatchNorm1d` on a minibatch)**
>
> Show code
>
> ``` python
> linear = nn.Linear(64, 64)
> batch_norm = nn.BatchNorm1d(64)
> pre = linear(x_train[:32]).detach()
> normed = batch_norm(pre).detach()
> largest_mean = normed.mean(dim=0).abs().max().item()
> std_min = normed.std(dim=0, correction=0).min().item()
> std_max = normed.std(dim=0, correction=0).max().item()
> print(largest_mean, std_min, std_max)
> ```
>
>     3.3155083656311035e-07 0.9994674921035767 0.9998973608016968
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > import matplotlib.pyplot as plt
> >
> > by_mean = pre.mean(dim=0).argsort()
> > fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2), sharey=True, layout="constrained")
> > panels = [
> >     (pre, "before batch normalization"),
> >     (normed, "after batch normalization"),
> > ]
> > for ax, (values, title) in zip(axes, panels):
> >     ax.errorbar(
> >         range(64), values.mean(dim=0)[by_mean],
> >         yerr=values.std(dim=0, correction=0)[by_mean],
> >         fmt="o", markersize=2.5, linewidth=0.8,
> >     );
> >     ax.set_title(title);
> >     ax.set_xlabel("unit, sorted by its mean before");
> > axes[0].set_ylabel("mean ± standard deviation");
> > plt.show()
> > ```
> >
> > [![Two panels, each with a dot and a vertical bar for each of 64 units, sorted by mean. Before batch normalization the dots climb from below -0.5 to above 0.5, and the bars, one standard deviation each way, are short and uneven. After it every dot sits at 0 and every bar runs from -1 to 1.](normalization_files/figure-html/unnamed-chunk-7-1.png)](normalization_files/figure-html/unnamed-chunk-7-1.png "Figure 1: Mean and standard deviation of 64 pre-activations over a minibatch of 32 training images,  before and after nn.BatchNorm1d(64).")
> >
> > Figure 1: Mean and [standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) of 64 [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation)s over a [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) of 32 [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) images, before and after `nn.BatchNorm1d(64)`.
>
> `nn.BatchNorm1d(64)` applies [batch normalization](#def-batch-norm) to 64 [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation)s. It starts with every $\gamma_j = 1$ and every $\beta_j = 0$ [\[4\]](#ref-pytorch_batchnorm1d). The pre-activations come from a random [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer). After batch normalization, no [unit](../chapters/feedforward-networks.llms.md#def-unit)’s mean is farther from 0 than 3.3e-07, and the standard deviations run from 0.999 to 1.000.

> **NOTE:**
>
> *Remark 1* (Other notation for batch normalization). In [Definition 1](#def-batch-norm), $j$ names a [unit](../chapters/feedforward-networks.llms.md#def-unit) and $i$ an example. Other sources [denote](https://morrison-lab.github.io/mcs/chapters/expressions-algorithms.html#def-denotes) the mean $\smean{z}_j$ and the [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $\sigma_j\sq$ differently:
>
> - Ioffe and Szegedy [\[2\]](#ref-ioffe2015batch) drop the unit’s index, and denote the two by $\mu_{\mathcal{B}}$ and $\sigma_{\mathcal{B}}\sq$ for a [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) $\mathcal{B}$;
> - PyTorch’s documentation denotes them by $\mathrm{E}[x]$ and $\mathrm{Var}[x]$, with $x$ for the [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) [\[4\]](#ref-pytorch_batchnorm1d).

## 3.3 Shifting and scaling

> **NOTE:**
>
> **Exercise 3 (Shifting and scaling a pre-activation)** Suppose [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) $j$ changes from $z_{ij}$ to $z'_{ij} = c z_{ij} + d$ for every example $i$ of a [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch), with $c > 0$ and any $d$. Take $\smallconst = 0$. How does its [batch normalization](#def-batch-norm) output change?

> **NOTE:**
>
> *Solution 3*. [Batch normalization](#def-batch-norm) gives the same output as before. The new mean is
>
> $$\begin{aligned}
> \smean{z'}_j
> &= \avgto{i}{B} \paren{c z_{ij} + d}
> && \text{(definition of the mean)} \\
> &= c \, \avgto{i}{B} z_{ij} + d
> && \text{(linearity of the sum)} \\
> &= c \, \smean{z}_j + d
> && \text{(definition of $\smean{z}_j$)},
> \end{aligned}$$
>
> so each deviation from the mean is multiplied by $c$:
>
> $$\begin{aligned}
> z'_{ij} - \smean{z'}_j
> &= \paren{c z_{ij} + d} - \paren{c \, \smean{z}_j + d}
> && \text{(substitute both)} \\
> &= c \paren{z_{ij} - \smean{z}_j}
> && \text{($d$ cancels)}.
> \end{aligned}$$
>
> The new [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) is
>
> $$\begin{aligned}
> (\sigma'_j)\sq
> &= \avgto{i}{B} \paren{z'_{ij} - \smean{z'}_j}\sq
> && \text{(definition of the variance)} \\
> &= \avgto{i}{B} \paren{c \paren{z_{ij} - \smean{z}_j}}\sq
> && \text{(substitute the deviation)} \\
> &= \avgto{i}{B} c\sq \paren{z_{ij} - \smean{z}_j}\sq
> && \text{(square of a product)} \\
> &= c\sq \, \avgto{i}{B} \paren{z_{ij} - \smean{z}_j}\sq
> && \text{(linearity of the sum)} \\
> &= c\sq \, \sigma_j\sq
> && \text{(definition of $\sigma_j\sq$)},
> \end{aligned}$$
>
> so $\sigma'_j = c \, \sigma_j$, since $c > 0$. In the normalized value the two factors of $c$ cancel:
>
> $$\frac{z'_{ij} - \smean{z'}_j}{\sigma'_j}
> = \frac{c \paren{z_{ij} - \smean{z}_j}}{c \, \sigma_j}
> = \frac{z_{ij} - \smean{z}_j}{\sigma_j}.$$
>
> With $\smallconst = 0$, [batch normalization](#def-batch-norm) therefore returns a [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) at the same size however much the earlier [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) shrink it. With $\smallconst > 0$, the size is the same only while $\sigma_j\sq$ stays much larger than $\smallconst$, which PyTorch sets to $10^{-5}$ [\[4\]](#ref-pytorch_batchnorm1d). Normalizing in every block keeps $\sigma_j\sq$ that large, because the shrinking starts over at each block instead of building up.

> **NOTE:**
>
> *Remark 2* (The bias before batch normalization). A linear [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s [bias](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-offset) adds the same $d$ to a [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) for every example. In [Solution 3](#sol-batch-norm-shift-scale), $d$ cancels when the mean is subtracted, so [batch normalization](#def-batch-norm) removes it whatever $\smallconst$ is, and $\beta_j$ does its job instead [\[2, Sec. 3.2\]](#ref-ioffe2015batch). So a linear layer that feeds batch normalization can be built with `nn.Linear(..., bias=False)`. `Block` keeps its bias, because the same class also runs without batch normalization.

> **NOTE:**
>
> > **NOTE:**
> >
> > **Exercise 4 (The gradient of rescaled weights)** Suppose the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) depends on a weight [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) $\mnnwt$ only through the [batch normalization](#def-batch-norm) of $\mnnwt \vhidval$, with $\smallconst = 0$.
> >
> > How does the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) with respect to $\mnnwt$ change when $\mnnwt$ is multiplied by $c > 0$?

> **NOTE:**
>
> > **NOTE:**
> >
> > *Solution 4*. Multiplying $\mnnwt$ by $c$ divides the gradient by $c$. By [Solution 3](#sol-batch-norm-shift-scale) with $d = 0$, the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) is the same at $c \mnnwt$ as at $\mnnwt$:
> >
> > $$\lossf{c \mnnwt} = \lossf{\mnnwt} \quad \text{for every } \mnnwt.
> > \tag{1}$$
> >
> > Differentiate both sides with respect to $\mnnwt$. The chain rule gives a factor of $c$ on the left:
> >
> > $$\begin{aligned}
> > c \, \grad \lossf{c \mnnwt} &= \grad \lossf{\mnnwt}
> > && \text{(chain rule)} \\
> > \grad \lossf{c \mnnwt} &= \frac{1}{c} \grad \lossf{\mnnwt}
> > && \text{(divide by $c$)}.
> > \end{aligned}
> > \tag{2}$$
> >
> > Show code
> >
> > ``` python
> > _ = torch.manual_seed(2)
> > scaled_net = nn.Sequential(
> >     nn.Linear(64, 64, bias=False),
> >     nn.BatchNorm1d(64, eps=1e-12),
> >     nn.ReLU(),
> >     nn.Linear(64, 10),
> > )
> >
> >
> > def weight_grad(net):
> >     net.zero_grad()
> >     loss_fn(net(x_train[:256]), y_train[:256]).backward()
> >     return net[0].weight.grad.clone()
> >
> >
> > grad_before = weight_grad(scaled_net)
> > with torch.no_grad():
> >     _ = scaled_net[0].weight.mul_(10)
> > grad_after = weight_grad(scaled_net)
> > grad_ratio = (grad_before.norm() / grad_after.norm()).item()
> > print(grad_ratio)
> > ```
> >
> >     10.0
> >
> > With the [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) of a small [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) multiplied by 10, PyTorch’s [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is 10.00 times smaller. So larger weights take smaller [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) steps [\[2, Sec. 3.3\]](#ref-ioffe2015batch).

## 3.4 A batch of one

> **NOTE:**
>
> **Exercise 5 (Predicting for one image)** Why can [batch normalization](#def-batch-norm) not use the mean and variance of the minibatch when a network makes a prediction for a single image?

> **NOTE:**
>
> *Solution 5*. A [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) of one image has $\smean{z}_j = z_{1j}$ and $\sigma_j\sq = 0$, so every normalized [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) would be 0, whatever the image. The prediction would not depend on the image at all.
>
> Show code
>
> ``` python
> try:
>     _ = batch_norm(pre[:1])
> except ValueError as error:
>     batch_of_one_error = str(error)
> print(batch_of_one_error)
> ```
>
>     Expected more than 1 value per channel when training, got input size torch.Size([1, 64])
>
> Show code
>
> ``` python
> _ = batch_norm.eval()
> one_image_output = batch_norm(pre[:1])
> print(one_image_output.shape)
> ```
>
>     torch.Size([1, 64])
>
> `nn.BatchNorm1d` treats a minibatch of one differently in its two modes:
>
> - **Training mode.** It refuses the minibatch: “Expected more than 1 value per channel when training, got input size torch.Size(\[1, 64\])”.
> - **Evaluation mode.** It uses its stored [averages](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) instead, so it accepts a single image.
>
> Evaluation mode is what makes predictions use the stored averages. That is why `train()` calls `net.eval()` before it computes the test [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy).

> **NOTE:**
>
> **Definition 2 (Running average (exponential moving average))** A **running average**, or **exponential moving average**, of the values $a_1, a_2, \dots$ starts from a value $r_0$ and moves a fraction $m$ of the way to each new value:
>
> $$r_t = (1 - m) \, r_{t - 1} + m \, a_t,
> \qquad 0 < m < 1.$$
>
> Elsewhere, “running average” can also mean the plain average of all the values so far, which weights them equally.
>
> PyTorch’s [batch normalization](#def-batch-norm) [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) call $m$ the `momentum`, and its documentation notes that it is not the [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum) of an optimizer [\[4\]](#ref-pytorch_batchnorm1d).

> **NOTE:**
>
> **Example 2 (The running mean of one unit)**
>
> Show code
>
> ``` python
> tracker = nn.BatchNorm1d(64)
> pre_all = linear(x_train).detach()
> tracked_unit = pre_all.mean(dim=0).argmax().item()
> batch_means, running_means = [], [tracker.running_mean[tracked_unit].item()]
> for start in range(0, n_train, 32):
>     pre_batch = pre_all[start:start + 32]
>     _ = tracker(pre_batch)
>     batch_means.append(pre_batch[:, tracked_unit].mean().item())
>     running_means.append(tracker.running_mean[tracked_unit].item())
> n_updates = len(batch_means)
> epoch_mean = np.mean(batch_means)
> start_weight = (1 - tracker.momentum) ** n_updates
> print(tracker.momentum, n_updates, start_weight)
> ```
>
>     0.1 38 0.01824800363140075
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
> > ax.plot(
> >     range(1, n_updates + 1), batch_means, "o", markersize=4,
> >     label="mean of each minibatch",
> > );
> > ax.plot(range(n_updates + 1), running_means, label="running mean");
> > ax.set_xlabel("minibatches seen");
> > ax.set_ylabel("mean of the pre-activation");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![The mean of one unit's pre-activation against the number of minibatches seen, from 0 to 38. Dots for the minibatch means scatter around one level. A line for the running mean starts at 0, climbs quickly at first and then more slowly, and ends close to that level, varying less than the dots.](normalization_files/figure-html/unnamed-chunk-13-3.png)](normalization_files/figure-html/unnamed-chunk-13-3.png "Figure 2: The running mean that nn.BatchNorm1d stores for one unit, over one epoch of minibatches of 32 images. ")
> >
> > Figure 2: The running mean that `nn.BatchNorm1d` stores for one [unit](../chapters/feedforward-networks.llms.md#def-unit), over one [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) of 32 images.
>
> For each [unit](../chapters/feedforward-networks.llms.md#def-unit), `nn.BatchNorm1d` stores a [running average](#def-running-average) of the [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) [means](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean), with $m = 0.1$ and $r_0 = 0$. Every update multiplies the weight of the starting value by $1 - m$, so after the 38 minibatches of one [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) that weight is $0.9^{38} \approx 0.018$. The [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) keeps a running average of the [variances](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) too, which starts at 1 and divides each minibatch’s sum of squared deviations by $B - 1$ instead of $B$ [\[4\]](#ref-pytorch_batchnorm1d).

## 3.5 Batch normalization in the deep network

> **NOTE:**
>
> **Exercise 6 (Batch normalization in the 20-block network)** Does `make_deep(make_norm=nn.BatchNorm1d)` learn in the 5 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of `train()`?

> **NOTE:**
>
> *Solution 6*.
>
> Show code
>
> ``` python
> batch_net = make_deep(make_norm=nn.BatchNorm1d)
> batch_loss, batch_acc = train(batch_net)
> batch_grad = first_layer_grad(make_deep(make_norm=nn.BatchNorm1d))
> batch_spread = image_spread(make_deep(make_norm=nn.BatchNorm1d))
> print(batch_loss, batch_acc, batch_grad)
> ```
>
>     1.1181384325027466 0.7386934757232666 20.3425235748291
>
> Yes. With [batch normalization](#def-batch-norm) in every block, the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) after 5 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) is 1.118, and the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) classifies 73.9% of the [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) images correctly. The [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at the first layer has size 2.0e+01, against 1.9e-09 without it. The larger gradient lets the first layer learn.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
> > blocks = range(1, 21)
> > ax.semilogy(blocks, batch_spread, "s-", markersize=4, label="batch normalization");
> > ax.semilogy(blocks, plain_spread, "o-", markersize=4, label="no normalization");
> > ax.set_xticks(range(2, 21, 2));
> > ax.set_xlabel("block");
> > ax.set_ylabel("spread across images");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![Spread across images against block number, 1 to 20, on a logarithmic axis. Without normalization the line falls at every block, from below 0.1 to below 1e-7. With batch normalization the line stays level, between 0.4 and 0.8.](normalization_files/figure-html/unnamed-chunk-16-5.png)](normalization_files/figure-html/unnamed-chunk-16-5.png "Figure 3: image_spread() of the 20-block network before training, with and without batch normalization.")
> >
> > Figure 3: `image_spread()` of the 20-block [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) before [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training), with and without [batch normalization](#def-batch-norm).
>
> Each block brings every [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) back to [standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) 1 across the [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) before the [ReLU](../chapters/feedforward-networks.llms.md#def-relu), so the images stay as far apart at the last block as at the first.

> **NOTE:**
>
> *Remark 3* (Why batch normalization helps). Ioffe and Szegedy [\[2\]](#ref-ioffe2015batch) proposed [batch normalization](#def-batch-norm) to reduce *internal covariate shift*, their name for the change in the distribution of a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) as the earlier layers [train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training). Santurkar et al. [\[5\]](#ref-santurkar2018batch) tested that explanation, and found that the stability of those distributions has little to do with the method’s success. They argue that batch normalization makes the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) surface smoother, so the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) changes less from one step to the next. [Solution 6](#sol-batch-norm-deep) shows a third effect, present before any [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training): without normalization, the images have almost the same values by the last block.

## 3.6 The rest of the minibatch

> **NOTE:**
>
> **Example 3 (The other images in the minibatch)** Put one test image in two minibatches, each with 31 other images, and compare the [predicted probabilities](https://morrison-lab.github.io/sds/classification.html#def-predicted-probability) of `batch_net` in its two modes.
>
> Show code
>
> ``` python
> def first_image_probs(others):
>     # Predicted probabilities for the first test image,
>     # in a minibatch with the images in `others`.
>     with torch.no_grad():
>         logits = batch_net(torch.cat([x_test[:1], others]))
>     return torch.softmax(logits, dim=1)[0]
>
>
> def largest_change():
>     # Largest change in a probability when the other 31 images change.
>     change = first_image_probs(x_test[1:32]) - first_image_probs(x_test[32:63])
>     return change.abs().max().item()
>
>
> _ = batch_net.eval()
> eval_change = largest_change()
> _ = batch_net.train()
> train_change = largest_change()
> _ = batch_net.eval()
> print(eval_change, train_change)
> ```
>
>     0.0 0.15065139532089233
>
> The predictions depend on the other 31 images only in [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) mode. There the [means](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) and [variances](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) come from the whole [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch), so changing the other 31 images moves one of the 10 [probabilities](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) by 0.151. In evaluation mode the largest change is 0, up to rounding, because the [running averages](#def-running-average) do not depend on the minibatch. A [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) left in training mode makes predictions that depend on how the [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) images are grouped, and it raises no error.

# 4 Layer normalization

## 4.1 Averaging over units

[Batch normalization](#def-batch-norm) needs other images to compute a mean and a [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance). One image has no others to average over, but it has one [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) for each [unit](../chapters/feedforward-networks.llms.md#def-unit) of a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer). The layer can compute a mean and a variance from those pre-activations.

## 4.2 Definition

> **NOTE:**
>
> **Definition 3 (Layer normalization (layer norm))** **Layer normalization**, or **layer norm**, rescales the [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation)s of a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) across the [unit](../chapters/feedforward-networks.llms.md#def-unit)s of one example. For example $i$, with pre-activations $z_{i1}, \dots, z_{iD}$, it uses their mean and variance
>
> $$\smean{z}_i = \avgto{j}{D} z_{ij},
> \qquad
> \sigma_i\sq = \avgto{j}{D} \paren{z_{ij} - \smean{z}_i}\sq,$$
>
> and replaces each $z_{ij}$ with
>
> $$\gamma_j \frac{z_{ij} - \smean{z}_i}{\sqrt{\sigma_i\sq + \smallconst}} + \beta_j,$$
>
> with learned $\gamma_j$ and $\beta_j$ as in [Definition 1](#def-batch-norm). It does the same in training and in prediction, since it never looks at other examples.

> **NOTE:**
>
> **Example 4 (`nn.LayerNorm` on one image)**
>
> Show code
>
> ``` python
> layer_norm = nn.LayerNorm(64)
> row_normed = layer_norm(pre[:1]).detach()
> print(row_normed.mean().item(), row_normed.std(correction=0).item())
> ```
>
>     -2.0489096641540527e-08 0.9999433159828186
>
> `nn.LayerNorm(64)` applies [layer normalization](#def-layer-norm) to each row of its input [\[6\]](#ref-pytorch_layernorm). For the first training image alone, its 64 outputs have mean -2.0e-08 and standard deviation 1.000.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > from matplotlib.patches import Rectangle
> >
> > fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True, layout="constrained")
> > boxes = [
> >     ("batch normalization: one unit", Rectangle((2.5, -0.5), 1, 8)),
> >     ("layer normalization: one image", Rectangle((-0.5, 2.5), 12, 1)),
> > ]
> > for ax, (title, box) in zip(axes, boxes):
> >     heat = ax.imshow(pre[:8, :12], cmap="viridis")
> >     box.set(fill=False, edgecolor="red", linewidth=3, clip_on=False)
> >     _ = ax.add_patch(box)
> >     ax.set_title(title);
> >     ax.set_xlabel("unit $j$");
> >     ax.set_xticks(range(12), range(1, 13));
> >     ax.set_yticks(range(8), range(1, 9));
> > axes[0].set_ylabel("image $i$");
> > _ = fig.colorbar(heat, ax=axes, label="pre-activation $z_{ij}$")
> > plt.show()
> > ```
> >
> > [![Two copies of one heat map of pre-activations, with 8 images down the side and 12 units across. In the left copy, for batch normalization, a box surrounds one column: one unit, all images. In the right copy, for layer normalization, a box surrounds one row: one image, all units.](normalization_files/figure-html/unnamed-chunk-20-7.png)](normalization_files/figure-html/unnamed-chunk-20-7.png "Figure 4: Pre-activations of the first 12 units for the first 8 training images.  The box holds values that share one mean and one variance. Each box would run on over the other images of the minibatch, or over the other units of the layer. ")
> >
> > Figure 4: [Pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation)s of the first 12 [units](../chapters/feedforward-networks.llms.md#def-unit) for the first 8 [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) images. The box holds values that share one mean and one [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance). Each box would run on over the other images of the [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch), or over the other units of the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer).

## 4.3 Layer normalization in the deep network

> **NOTE:**
>
> **Exercise 7 (Layer normalization in the 20-block network)** Does `make_deep(make_norm=nn.LayerNorm)` learn as much as `make_deep(make_norm=nn.BatchNorm1d)` in the 5 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of `train()`, on average over 10 [random seed](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed)s?

> **NOTE:**
>
> *Solution 7*.
>
> Show code
>
> ``` python
> layer_grad = first_layer_grad(make_deep(make_norm=nn.LayerNorm))
> layer_runs = train_seeds(make_norm=nn.LayerNorm)
> batch_runs = train_seeds(make_norm=nn.BatchNorm1d)
> layer_spread = image_spread(make_deep(make_norm=nn.LayerNorm))
> print("layer normalization", layer_runs.agg(["mean", "min", "max"]).round(3), sep="\n")
> ```
>
>     layer normalization
>           train_loss  test_accuracy
>     mean       2.000          0.269
>     min        1.639          0.099
>     max        2.845          0.432
>
> Show code
>
> ``` python
> print("batch normalization", batch_runs.agg(["mean", "min", "max"]).round(3), sep="\n")
> ```
>
>     batch normalization
>           train_loss  test_accuracy
>     mean       1.306          0.659
>     min        1.175          0.590
>     max        1.531          0.729
>
> Show code
>
> ``` python
> print(layer_grad, layer_spread[0], layer_spread[-1])
> ```
>
>     0.39439770579338074 0.21284210681915283 0.08201524615287781
>
> No. With [layer normalization](#def-layer-norm), the mean [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) after 5 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) is 2.000, and the mean [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) is 26.9%, against 1.306 and 65.9% with [batch normalization](#def-batch-norm). One run would say little about layer normalization here: its training loss goes from 1.639 to 2.845, depending on the [seed](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed). The [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at the first layer has size 3.9e-01.
>
> Layer normalization fixes the spread over the [unit](../chapters/feedforward-networks.llms.md#def-unit)s of each image, not the spread across images. Before training, the spread across images falls from 0.21 at the first block to 0.08 at the last, where batch normalization holds it at 0.60.

> **NOTE:**
>
> *Remark 4* (Which normalization to use).
>
> - **[Batch normalization](#def-batch-norm)** suits [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) trained on large [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) of [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) of one size. The image networks of He et al. [\[7\]](#ref-he2016resnet) use it.
> - **[Layer normalization](#def-layer-norm)** never uses other examples, so it also works for a minibatch of one and for [sequences](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence) of different lengths [\[8\]](#ref-ba2016layer). The Transformer of Vaswani et al. [\[9\]](#ref-vaswani2017attention) uses it.

# 5 Residual connections

## 5.1 A residual block

> **NOTE:**
>
> *Remark 5* (Residual connections in `Block`). `Block(width, residual=True)` returns $\vhidval + \reluf{\mnnwt \vhidval + \vnnint}$ for its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) $\vhidval$, a [residual connection](../chapters/training-deep-networks.llms.md#def-residual-connection) around one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer). This block is simpler than those of He et al. [\[7\]](#ref-he2016resnet), which go around two or three convolutional layers and apply the [ReLU](../chapters/feedforward-networks.llms.md#def-relu) after the sum. The input and output have the same [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width), 64, so the sum is defined.

## 5.2 Gradients with residual connections

> **NOTE:**
>
> **Exercise 8 (The gradient through residual connections)** How large is the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at the first layer of `make_deep(residual=True)`, compared with `make_deep()`?

> **NOTE:**
>
> *Solution 8*.
>
> Show code
>
> ``` python
> residual_grad = first_layer_grad(make_deep(residual=True))
> print(residual_grad, plain_grad)
> ```
>
>     25.320859909057617 1.927740855833804e-09
>
> The [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) has size 2.5e+01, against 1.9e-09 without [residual connections](../chapters/training-deep-networks.llms.md#def-residual-connection). A block computes $\vhidval + f(\vhidval)$, with $f(\vhidval) = \reluf{\mnnwt \vhidval + \vnnint}$ from [Remark 5](#rem-residual-block), so its derivative with respect to $\vhidval$ is the identity matrix plus the derivative of $f$. Going back through a block, the gradient keeps a copy of itself through the identity. It keeps that copy however small the derivative of $f$ is. Without the [residual connection](../chapters/training-deep-networks.llms.md#def-residual-connection), the gradient passes only through the derivative of $f$, and shrinks when that derivative is small. Across 20 blocks these derivatives multiply. So when each factor is below 1 in size, the gradient shrinks geometrically.

## 5.3 Four networks

> **NOTE:**
>
> **Exercise 9 (Four 20-block networks)** Which of `make_deep()`, `make_deep(make_norm=nn.BatchNorm1d)`, `make_deep(residual=True)` and `make_deep(make_norm=nn.BatchNorm1d, residual=True)` reaches the lowest [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) in the 5 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of `train()`, on average over 10 [random seed](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed)s?

> **NOTE:**
>
> *Solution 9*.
>
> Show code
>
> ``` python
> # batch_runs holds the ten runs with batch normalization from the layer normalization solution.
> four_runs = {
>     "no normalization or residual connections": train_seeds(),
>     "batch normalization": batch_runs,
>     "residual connections": train_seeds(residual=True),
>     "batch normalization and residual connections": train_seeds(
>         make_norm=nn.BatchNorm1d, residual=True
>     ),
> }
> four_losses = pd.DataFrame({name: runs["train_loss"] for name, runs in four_runs.items()})
> four_accuracies = pd.DataFrame({name: runs["test_accuracy"] for name, runs in four_runs.items()})
> four_table = pd.DataFrame({
>     "mean_loss": four_losses.mean(),
>     "mean_accuracy": four_accuracies.mean(),
> })
> best_name = four_table["mean_loss"].idxmin()
> best_wins = int((four_losses.idxmin(axis=1) == best_name).sum())
> batch_wins = int(
>     (four_losses["batch normalization"] < four_losses["residual connections"]).sum()
> )
> print(four_table.round(3))
> ```
>
>                                                   mean_loss  mean_accuracy
>     no normalization or residual connections          2.304          0.100
>     batch normalization                               1.306          0.659
>     residual connections                              1.227          0.605
>     batch normalization and residual connections      0.129          0.931
>
> Show code
>
> ``` python
> print(best_wins, batch_wins)
> ```
>
>     10 4
>
> The [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) with batch normalization and residual connections reaches the lowest mean [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function), 0.129. It has the lowest loss of the four in 10 of the 10 runs, and classifies 93.1% of the [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) images correctly on average.
>
> These runs do not settle whether [batch normalization](#def-batch-norm) alone or [residual connections](../chapters/training-deep-networks.llms.md#def-residual-connection) alone works better. Batch normalization reaches the smaller loss in 4 of the 10 runs, and residual connections in the other 6. The residual networks of He et al. [\[7\]](#ref-he2016resnet) also put batch normalization inside each block.

## 5.4 Further reading

> **NOTE:**
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) covers [residual connection](../chapters/training-deep-networks.llms.md#def-residual-connection)s and [batch normalization](#def-batch-norm) together in chapter 11 [\[10, Ch. 11\]](#ref-prince2023understanding).
> - Zhang et al. [\[11, Secs. 8.5, 8.6\]](#ref-zhang2023dive) cover [batch normalization](https://d2l.ai/chapter_convolutional-modern/batch-norm.html), with [layer normalization](#def-layer-norm) beside it, and [residual networks](https://d2l.ai/chapter_convolutional-modern/resnet.html).
> - *Deep Learning*’s [section 8.7.1](https://www.deeplearningbook.org/contents/optimization.html) covers batch normalization [\[3, Sec. 8.7.1\]](#ref-goodfellow2016deep).
> - Ioffe and Szegedy [\[2\]](#ref-ioffe2015batch) introduced batch normalization.
> - Ba et al. [\[8\]](#ref-ba2016layer) introduced [layer normalization](#def-layer-norm).
> - He et al. [\[7\]](#ref-he2016resnet) introduced residual networks.

# 6 References

\[1\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[2\]

S. Ioffe and C. Szegedy, “Batch normalization: Accelerating deep network training by reducing internal covariate shift,” in *Proceedings of the 32nd international conference on machine learning*, in Proceedings of machine learning research, vol. 37. 2015, pp. 448–456. Available: <https://proceedings.mlr.press/v37/ioffe15.html>

\[3\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

\[4\]

PyTorch Contributors, “Torch.nn.BatchNorm1d.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html>

\[5\]

S. Santurkar, D. Tsipras, A. Ilyas, and A. Madry, “How does batch normalization help optimization?” in *Advances in neural information processing systems*, 2018. Available: <https://proceedings.neurips.cc/paper_files/paper/2018/hash/905056c1ac1dad141560467e0a99e1cf-Abstract.html>

\[6\]

PyTorch Contributors, “Torch.nn.LayerNorm.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html>

\[7\]

K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proceedings of the IEEE conference on computer vision and pattern recognition*, 2016, pp. 770–778. doi: [10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).

\[8\]

J. L. Ba, J. R. Kiros, and G. E. Hinton, “Layer normalization.” 2016. Available: <https://arxiv.org/abs/1607.06450>

\[9\]

A. Vaswani *et al.*, “Attention is all you need,” in *Advances in neural information processing systems*, 2017. Available: <https://arxiv.org/abs/1706.03762>

\[10\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[11\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

Back to top
