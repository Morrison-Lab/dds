# Regularization

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-25

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers the [regularization](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-regularization) part of his module on optimization and regularization. The exercises are new. This page’s methods follow *Deep Learning*, Chapter 7 [\[1\]](#ref-goodfellow2016deep).

# 1 Welcome

## 1.1 Plan for this lecture

The [optimization chapter](../chapters/optimization.llms.md) made training faster. This lecture is about what training finds: a network with many [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) can fit its [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) far better than new images, and [regularization](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-regularization) trades some of that fit for better predictions. It covers

1.  watching a [validation set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-validation-set) during training, and stopping at the best point;
2.  weight decay in PyTorch’s optimizers;
3.  a [penalty](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-regularization) that pushes the [hidden units](../chapters/feedforward-networks.llms.md#def-unit) to zero;
4.  randomly switching off [units](../chapters/feedforward-networks.llms.md#def-unit) during training;
5.  randomly dropping single connections during training;
6.  training on transformed copies of the training images.

## 1.2 The digits and the network

Show code

``` python
import copy

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

_ = torch.manual_seed(481)
digits = pd.read_csv("data/optdigits-test.csv", header=None)
x = torch.tensor(digits.iloc[:, :64].to_numpy(), dtype=torch.float32) / 16
y = torch.tensor(digits[64].to_numpy())
n_train, n_val = 150, 400
order = torch.randperm(len(x))
train_idx = order[:n_train]
val_idx = order[n_train:n_train + n_val]
test_idx = order[n_train + n_val:]
x_train, y_train = x[train_idx], y[train_idx]
x_val, y_val = x[val_idx], y[val_idx]
x_test, y_test = x[test_idx], y[test_idx]
n_test = len(x_test)
loss_fn = nn.CrossEntropyLoss()


def make_net(seed=1):
    # 64 pixels, a hidden layer of 256 ReLU units, then 10 logits.
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))


def accuracy(net, inputs, targets):
    # Share of `inputs` whose largest logit is the true digit.
    net.eval()
    with torch.no_grad():
        return (net(inputs).argmax(dim=1) == targets).float().mean().item()


def fit(net, n_epochs=300, weight_decay=0.0, transform=None, seed=0):
    # Full-batch AdamW on the training images.
    # Records both losses after every epoch, and keeps the parameters
    # from the epoch with the lowest validation loss.
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    history, best_state, best_val = [], None, float("inf")
    for epoch in range(1, n_epochs + 1):
        net.train()
        inputs = x_train if transform is None else transform(x_train, generator)
        optimizer.zero_grad()
        loss_fn(net(inputs), y_train).backward()
        optimizer.step()
        net.eval()
        with torch.no_grad():
            train_loss = loss_fn(net(x_train), y_train).item()
            val_loss = loss_fn(net(x_val), y_val).item()
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        if val_loss < best_val:
            best_val, best_state = val_loss, copy.deepcopy(net.state_dict())
    return pd.DataFrame(history), best_state


n_params = sum(p.numel() for p in make_net().parameters())
print(len(x_train), len(x_val), len(x_test), n_params)
```

    150 400 1247 19210

The exercises use the 1,797 digits of [`data/optdigits-test.csv`](data/optdigits-test.csv) [\[2\]](#ref-alpaydin1998optdigits). To make a network fit its training images too well, the [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) here is small, 150 random images. Another 400 form a [validation set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-validation-set), and the other 1,247 a [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set). `make_net()` builds an [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) with one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) of 256 [ReLU](../chapters/feedforward-networks.llms.md#def-relu) [units](../chapters/feedforward-networks.llms.md#def-unit), which has 19,210 [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter). `fit()` trains it by full-batch AdamW, PyTorch’s variant of [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam) with weight decay, with [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.01 and no weight decay unless asked. It records the training and validation losses after every [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch).

# 2 Stopping early

## 2.1 Watching the validation loss

> **NOTE:**
>
> **Exercise 1 (Watching the validation loss)** How do the training loss and the validation loss of `make_net()` change over 300 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of `fit()`?

> **NOTE:**
>
> *Solution 1*.
>
> Show code
>
> ``` python
> plain_net = make_net()
> plain_history, plain_best_state = fit(plain_net)
> best_row = plain_history.loc[plain_history["val"].idxmin()]
> best_epoch = int(best_row["epoch"])
> best_val_loss = best_row["val"]
> final_row = plain_history.iloc[-1]
> fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> ax.plot(plain_history["epoch"], plain_history["train"], label="training");
> ax.plot(plain_history["epoch"], plain_history["val"], "--", label="validation");
> ax.axvline(best_epoch, color="gray", linestyle=":");
> ax.set_yscale("log");
> ax.set_xlabel("epoch");
> ax.set_ylabel("cross-entropy loss");
> ax.legend();
> plt.show()
> ```
>
> [![Training and validation loss on a log scale against epoch, over 300 epochs. The training loss falls steadily toward 0. The validation loss falls to a minimum early in training and then rises.](regularization_files/figure-html/unnamed-chunk-3-1.png)](regularization_files/figure-html/unnamed-chunk-3-1.png)
>
> Show code
>
> ``` python
> print(best_epoch, best_val_loss, final_row["train"], final_row["val"])
> ```
>
>     28 0.27951210737228394 0.0001482013612985611 0.36295410990715027
>
> The training loss falls the whole time, to 1.5e-04 after 300 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch). The validation loss falls to its lowest value, 0.280, at [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) 28, marked by the dotted line, and then rises to 0.363. After epoch 28 the network goes on fitting the training images in ways that do not carry over to new images: it [overfits](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-overfitting).

## 2.2 Stopping at the best epoch

> **NOTE:**
>
> **Definition 1 (Early stopping)**
>
> **[Early stopping](https://morrison-lab.github.io/lds/chapters/ml-experimentation.html#def-early-stopping)** records the validation loss after every [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of training, and returns the [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) from the epoch with the lowest validation loss [\[1, Sec. 7.8\]](#ref-goodfellow2016deep).

> **NOTE:**
>
> **Example 1 (Stopping at the lowest validation loss)**
>
> Show code
>
> ``` python
> stopped_net = make_net()
> _ = stopped_net.load_state_dict(plain_best_state)
> with torch.no_grad():
>     test_loss_stopped = loss_fn(stopped_net(x_test), y_test).item()
>     test_loss_final = loss_fn(plain_net(x_test), y_test).item()
> acc_stopped = accuracy(stopped_net, x_test, y_test)
> acc_final = accuracy(plain_net, x_test, y_test)
> print(test_loss_stopped, test_loss_final, acc_stopped, acc_final)
> ```
>
>     0.30516546964645386 0.3837578296661377 0.9238171577453613 0.9230152368545532
>
> `fit()` already does [early stopping](#def-early-stopping): it keeps the [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) of [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) 28 of [Solution 1](#sol-overfit-curves). On the 1247 test images, those parameters have loss 0.305, against 0.384 after all 300 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch). The test accuracies are 92.4% and 92.3%. The [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) moves much less than the loss, because the loss also measures how much probability the network gives the true digit, not only whether that digit gets the most. `fit()` runs all 300 epochs; an early-stopping loop can instead end training once the validation loss has not improved for a set number of epochs.

# 3 Weight decay

## 3.1 Weight decay in PyTorch

> **NOTE:**
>
> *Remark 1* (Weight decay in PyTorch). [lds defines weight decay](https://morrison-lab.github.io/lds/chapters/regularization.html#def-weight-decay) for gradient descent, with decay coefficient $\lambda_{\text{wd}}$. PyTorch’s optimizers take an argument `weight_decay`, and its meaning depends on the optimizer. `torch.optim.SGD` and `torch.optim.Adam` add $\lambda_{\text{wd}} \theta$ to the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of each [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) $\theta$ before they take their step, an L2 penalty [\[3\]](#ref-pytorch_sgd), [\[4\]](#ref-pytorch_adam). For plain gradient descent, adding $\lambda_{\text{wd}} \theta$ shrinks every parameter by the same factor at each step, so the penalty is weight decay. [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam) divides the added $\lambda_{\text{wd}} \theta$ by its running scale of past [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient), so the penalty shrinks [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) with small past gradients more than parameters with large ones [\[5\]](#ref-loshchilov2019decoupled). `torch.optim.AdamW` instead multiplies each parameter by $1 - \learnrate \lambda_{\text{wd}}$ before Adam’s step [\[6\]](#ref-pytorch_adamw), PyTorch’s form of the decoupled weight decay of Loshchilov and Hutter [\[5\]](#ref-loshchilov2019decoupled). `fit()` uses AdamW. `weight_decay` applies to the biases too, unless the optimizer is given them as a separate group with `weight_decay=0`.

## 3.2 Choosing the weight decay

> **NOTE:**
>
> **Exercise 2 (Choosing the weight decay)** Which `weight_decay` among 0, 0.1, 1 and 10, passed to the AdamW of `fit()`, gives `make_net()` the lowest validation loss after 300 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch)?

> **NOTE:**
>
> *Solution 2*.
>
> Show code
>
> ``` python
> def weight_norm(net):
>     # Euclidean norm of all the weights, leaving out the biases.
>     weights = [p.flatten() for name, p in net.named_parameters() if "weight" in name]
>     return torch.cat(weights).norm().item()
>
>
> decay_rows = []
> for weight_decay in [0, 0.1, 1, 10]:
>     decay_net = make_net()
>     decay_history, _ = fit(decay_net, weight_decay=weight_decay)
>     decay_rows.append({
>         "weight_decay": weight_decay,
>         "train_loss": decay_history["train"].iloc[-1],
>         "val_loss": decay_history["val"].iloc[-1],
>         "weight_norm": weight_norm(decay_net),
>     })
> decay_table = pd.DataFrame(decay_rows)
> best_decay = decay_table.loc[decay_table["val_loss"].idxmin()]
> print(decay_table.round(4))
> ```
>
>        weight_decay  train_loss  val_loss  weight_norm
>     0           0.0      0.0001    0.3630      22.9366
>     1           0.1      0.0007    0.3178      21.0996
>     2           1.0      0.0038    0.2757      15.5803
>     3          10.0      0.2164    0.4595       9.4235
>
> `weight_decay` $= 1$ ends with the lowest validation loss, 0.276, against 0.363 with no weight decay. Weight decay keeps the weights smaller: their norm after 300 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) falls from 22.9 with no weight decay to 9.4 with `weight_decay` $= 10$. At 10 its training loss is 0.216, against 1.5e-04 with no weight decay, so it fits its training images less closely.

# 4 Penalizing the hidden units

## 4.1 Pushing hidden values to zero

> **NOTE:**
>
> **Exercise 3 (Penalize activations instead of weights)** [Weight decay](https://morrison-lab.github.io/lds/chapters/regularization.html#def-weight-decay) adds a [penalty](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-regularization) on the size of a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)’s [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) to the [loss](https://morrison-lab.github.io/lds/chapters/generalization.html#def-objective-function). Write a loss whose penalty instead pushes most of a [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer)’s values toward zero at each [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) image.
>
> > **TIP:**
> >
> > The [lasso](https://morrison-lab.github.io/lds/chapters/lasso.html#def-lasso) penalizes the [absolute values](https://morrison-lab.github.io/mds/algebra-basics.html#def-absolute-value) of a [linear model](https://morrison-lab.github.io/lds/chapters/first-model.html#def-linear-model)’s [slopes](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-slope-affine-map), and drives many of them to exactly zero.

> **NOTE:**
>
> *Solution 3*. Let $\vhidval_i$ be the [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) at the $i$th [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) image, for $i = 1, \ldots, n$. Add a [penalty weight](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-penalty-weight) $\regpar \ge 0$ times the [average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) of their $\lpnorm{1}$ [norms](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) to the [loss](https://morrison-lab.github.io/lds/chapters/generalization.html#def-objective-function) $\objfnf{\param}$. The $\lpnorm{1}$ norm of $\vhidval_i$ is the [sum](https://morrison-lab.github.io/mds/algebra-sums.html#def-summation) of the [absolute values](https://morrison-lab.github.io/mds/algebra-basics.html#def-absolute-value) of its entries $\hidvalof{ij}$, so the penalized loss is
>
> $$\objfnf{\param} + \regpar \avgin \sum_{j} \abs{\hidvalof{ij}} .
> \tag{1}$$
>
> The $\lpnorm{1}$ norm charges for every entry of $\vhidval_i$ that is not zero. As with the [lasso](https://morrison-lab.github.io/lds/chapters/lasso.html#def-lasso), [units](../chapters/feedforward-networks.llms.md#def-unit) that can give exactly zero, such as [ReLU](../chapters/feedforward-networks.llms.md#def-relu) units, which give $\maxf{0, z}$, are pushed to exactly zero at many images. Units whose values are always positive, such as logistic units, can only be pushed toward zero. The hidden values depend on the [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), so the [penalty](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-regularization) on them is still a penalty on the parameters, but an indirect and complicated one [\[1, Sec. 7.10\]](#ref-goodfellow2016deep).

## 4.2 Sparse representations

> **NOTE:**
>
> **Definition 2 (Sparse representation)** A [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) gives a **sparse representation** of an [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) $\vx$ when many of its [units](../chapters/feedforward-networks.llms.md#def-unit) are zero or close to zero at $\vx$ [\[1, Sec. 7.10\]](#ref-goodfellow2016deep). *Deep Learning* contrasts it with a sparse parametrization, such as the [lasso](https://morrison-lab.github.io/lds/chapters/lasso.html#def-lasso) gives, in which many of the [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) are zero or close to zero.

> **NOTE:**
>
> **Example 2 (How sparse the digits network already is)**
>
> Show code
>
> ``` python
> _ = plain_net.eval()
> with torch.no_grad():
>     plain_hidden = plain_net[:2](x_test)  # the 256 ReLU units at each test image
> plain_zero_share = (plain_hidden == 0).float().mean().item()
> plain_active = (plain_hidden > 0).sum(dim=1)  # nonzero units per image
> plain_fewest, plain_most = int(plain_active.min()), int(plain_active.max())
> print(plain_zero_share, plain_fewest, plain_most)
> ```
>
>     0.2565438449382782 159 206
>
> `plain_net[:2]` is the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)’s first two [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer), so it returns the [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) of `plain_net`, the network trained without [regularization](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-regularization) in [Solution 1](#sol-overfit-curves). On the 1,247 [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) images, 26% of its [ReLU](../chapters/feedforward-networks.llms.md#def-relu) [units](../chapters/feedforward-networks.llms.md#def-unit) are exactly zero, and each image leaves between 159 and 206 of the 256 units nonzero. A ReLU unit is zero wherever its [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) is negative, so a ReLU layer gives a partly [sparse representation](#def-sparse-representation) with no [penalty](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-regularization) at all.

## 4.3 The activation penalty on the digits

> **NOTE:**
>
> **Exercise 4 (Penalizing the digits network’s hidden units)** [Train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) `make_net()` for 300 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) on the [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) of [Equation 1](#eq-activation-penalty), with the [cross-entropy loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-cross-entropy-loss) as $\objfnf{\param}$ and [penalty weights](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-penalty-weight) $\regpar = 0$, $0.001$, $0.01$ and $0.1$. For each one, what share of the [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer)’s values on the [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) images is exactly zero, and what is the final validation loss?

> **NOTE:**
>
> *Solution 4*.
>
> Show code
>
> ``` python
> def fit_sparse(net, penalty, n_epochs=300):
>     # fit() with the activation penalty of eq-activation-penalty added to the loss.
>     optimizer = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.0)
>     for epoch in range(n_epochs):
>         net.train()
>         optimizer.zero_grad()
>         hidden = net[:2](x_train)
>         loss = loss_fn(net[2](hidden), y_train)
>         penalty_term = penalty * hidden.abs().sum(dim=1).mean()
>         (loss + penalty_term).backward()
>         optimizer.step()
>     return net
>
>
> sparse_rows, sparse_hidden = [], {}
> for penalty in [0, 0.001, 0.01, 0.1]:
>     sparse_net = fit_sparse(make_net(), penalty)
>     _ = sparse_net.eval()
>     with torch.no_grad():
>         hidden = sparse_net[:2](x_test)
>         val_loss = loss_fn(sparse_net(x_val), y_val).item()
>     sparse_hidden[penalty] = hidden
>     sparse_rows.append({
>         "penalty": penalty,
>         "zero_share": (hidden == 0).float().mean().item(),
>         "median_nonzero": (hidden > 0).sum(dim=1).median().item(),
>         "most_nonzero": (hidden > 0).sum(dim=1).max().item(),
>         "never_nonzero": int(((hidden > 0).sum(dim=0) == 0).sum()),
>         "val_loss": val_loss,
>         "test_accuracy": accuracy(sparse_net, x_test, y_test),
>     })
> sparse_table = pd.DataFrame(sparse_rows)
> print(sparse_table.round(4).to_string())
> ```
>
>        penalty  zero_share  median_nonzero  most_nonzero  never_nonzero  val_loss  test_accuracy
>     0    0.000      0.2565             192           206             42    0.3630         0.9230
>     1    0.001      0.8947              27            55             49    0.2888         0.9118
>     2    0.010      0.9774               6            18            142    0.3664         0.9046
>     3    0.100      0.9999               0             2            250    2.3535         0.0946
>
> The fits at the four [penalty weights](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-penalty-weight) compare as follows.
>
> - **No [penalty](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-regularization):** 26% of the hidden values are zero. The [median](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-median) [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) image leaves 192 of the 256 [units](../chapters/feedforward-networks.llms.md#def-unit) nonzero. Some test image leaves 206 of them nonzero.
> - **Penalty weight** $0.001$: 89% of the hidden values are zero. The median image leaves 27 units nonzero. No test image leaves more than 55 nonzero. The final validation [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) is 0.289, against 0.363 without the penalty. Test [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) is 0.912, against 0.923 without the penalty.
> - **Penalty weight** $0.01$: The median image uses 6 units. Of the 256 units, 142 are zero on every test image. The validation loss is 0.366.
> - **Penalty weight** $0.1$: 99.99% of the hidden values are zero. Test accuracy falls to 0.095. At this [weight](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-penalty-weight) the penalty outweighs the fit.
>
> So the penalty weight $0.001$ gives a [sparse representation](#def-sparse-representation) of every test image. [Figure 1](#fig-activation-penalty) shows the number of nonzero units per test image for the fits without the penalty and at $0.001$.
>
> Show code
>
> ``` python
> fig, axes = plt.subplots(1, 2, figsize=(6, 2.8), sharey=True, layout="constrained")
> for ax, penalty in zip(axes, [0, 0.001]):
>     counts = (sparse_hidden[penalty] > 0).sum(dim=1).numpy()
>     ax.hist(counts, bins=range(0, 257, 8));
>     ax.set_title(f"penalty weight {penalty}");
>     ax.set_xlabel("nonzero units");
> axes[0].set_ylabel("test images");
> plt.show()
> ```
>
> > **NOTE:**
> >
> > [![Two histograms of the number of nonzero hidden units per test image. Without the penalty, every image has most of its 256 units nonzero, in a narrow peak toward the right of the axis. With the penalty weight 0.001, every image has only a small share of its units nonzero, in a narrow peak near the left, well apart from the first histogram.](regularization_files/figure-html/fig-activation-penalty-3.png)](regularization_files/figure-html/fig-activation-penalty-3.png "Figure 1: Number of nonzero hidden units, out of 256, at each test image, for the digits network trained without and with a penalty weight of 0.001 on its hidden values.")
> >
> > Figure 1: Number of nonzero hidden units, out of 256, at each test image, for the digits network trained without and with a penalty weight of 0.001 on its hidden values.

# 5 Switching off units at random

## 5.1 Not relying on any one unit

> **NOTE:**
>
> **Exercise 5 (Not relying on any one unit)** How could training stop a network from relying on any single [unit](../chapters/feedforward-networks.llms.md#def-unit) of its [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer)?

> **NOTE:**
>
> *Solution 5*. Switch off a random set of [unit](../chapters/feedforward-networks.llms.md#def-unit)s at each [training step](../chapters/pytorch-basics.llms.md#def-training-step). A [unit](../chapters/feedforward-networks.llms.md#def-unit) that may be missing at any step cannot carry a prediction on its own, so each prediction has to rest on many [unit](../chapters/feedforward-networks.llms.md#def-unit)s [\[7\]](#ref-srivastava2014dropout).

## 5.2 Definition

> **NOTE:**
>
> **Definition 3 (Dropout)**
>
> **[Dropout](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-dropout)** with rate $p$ sets each [unit](../chapters/feedforward-networks.llms.md#def-unit) of a layer to 0 independently with probability $p$ at each [training step](../chapters/pytorch-basics.llms.md#def-training-step), and multiplies the [unit](../chapters/feedforward-networks.llms.md#def-unit)s it keeps by $1 / (1 - p)$. When the network makes predictions, dropout leaves the layer unchanged [\[1, Sec. 7.12\]](#ref-goodfellow2016deep), [\[7\]](#ref-srivastava2014dropout). Srivastava et al. [\[7\]](#ref-srivastava2014dropout) write $p$ for the probability of keeping a unit, and multiply the weights out of the layer at prediction time instead, which gives the same expected values; PyTorch’s `nn.Dropout` scales during training [\[8\]](#ref-pytorch_dropout).

> **NOTE:**
>
> **Example 3 (`nn.Dropout` in training and in evaluation)**
>
> Show code
>
> ``` python
> dropout = nn.Dropout(p=0.5)
> ones = torch.ones(8)
> _ = torch.manual_seed(0)
> _ = dropout.train()
> print(dropout(ones))
> ```
>
>     tensor([0., 0., 2., 0., 0., 0., 2., 2.])
>
> Show code
>
> ``` python
> _ = dropout.eval()
> print(dropout(ones))
> ```
>
>     tensor([1., 1., 1., 1., 1., 1., 1., 1.])
>
> In training mode, `nn.Dropout(p=0.5)` sets each entry of a vector of 8 ones to 0 with probability $\frac{1}{2}$, and multiplies the others by $1 / (1 - \frac{1}{2}) = 2$. After `.eval()` it returns its input unchanged. `net.train()` and `net.eval()` switch every [dropout](#def-dropout) layer of a network, which is why `fit()` and `accuracy()` call them.

## 5.3 Why scale the units that are kept?

> **NOTE:**
>
> **Exercise 6 (Why scale the units that are kept?)** Why does [dropout](#def-dropout) multiply the [units](../chapters/feedforward-networks.llms.md#def-unit) it keeps by $1 / (1 - p)$?

> **NOTE:**
>
> *Solution 6*. So that each [unit](../chapters/feedforward-networks.llms.md#def-unit)’s expected value during training equals its value at prediction time. A [unit](../chapters/feedforward-networks.llms.md#def-unit) with value $h$ becomes $D = 0$ with probability $p$, and $D = h / (1 - p)$ with probability $1 - p$, so its expected value is
>
> $$\E{D} = p \cdot 0 + (1 - p) \cdot \frac{h}{1 - p} = h.$$
>
> The next layer then sees inputs of the same size on average in both modes.
>
> Show code
>
> ``` python
> _ = torch.manual_seed(0)
> _ = dropout.train()
> mean_kept = dropout(torch.ones(100_000)).mean().item()
> print(mean_kept)
> ```
>
>     0.9985799789428711
>
> Averaged over 100,000 ones, `nn.Dropout(p=0.5)` in training mode gives 0.999.

## 5.4 Dropout on the digits

> **NOTE:**
>
> **Exercise 7 (Dropout on the digits)** Suppose `make_net()` gets an `nn.Dropout(0.5)` after its [ReLU](../chapters/feedforward-networks.llms.md#def-relu) layer. Is its lowest validation loss under `fit()` lower than without [dropout](#def-dropout)?

> **NOTE:**
>
> *Solution 7*.
>
> Show code
>
> ``` python
> def make_dropout_net(p_drop=0.5, seed=1):
>     # make_net() with dropout after the hidden layer.
>     torch.manual_seed(seed)
>     return nn.Sequential(
>         nn.Linear(64, 256), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(256, 10)
>     )
>
>
> drop_net = make_dropout_net()
> drop_history, _ = fit(drop_net)
> drop_best_val = drop_history["val"].min()
> drop_final_val = drop_history["val"].iloc[-1]
> print(drop_best_val, best_val_loss)
> ```
>
>     0.26976096630096436 0.27951210737228394
>
> Yes. With [dropout](#def-dropout) the lowest validation loss is 0.270, against 0.280 without it.

## 5.5 Dropout after 300 epochs

> **NOTE:**
>
> **Exercise 8 (Dropout after 300 epochs)** Is the validation loss of the network of [Exercise 7](#exr-dropout-best) after all 300 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) lower than without [dropout](#def-dropout)?

> **NOTE:**
>
> *Solution 8*.
>
> Show code
>
> ``` python
> # One run can favor either network, so compare them on several random seeds.
> # The two runs above used seed 1, so train only seeds 2 to 5 here.
> final_rows = [
>     {"seed": 1, "network": "plain", "val": final_row["val"]},
>     {"seed": 1, "network": "dropout", "val": drop_final_val},
> ]
> for seed in range(2, 6):
>     for name, net in [("plain", make_net(seed)), ("dropout", make_dropout_net(seed=seed))]:
>         history, _ = fit(net)
>         final_rows.append({"seed": seed, "network": name, "val": history["val"].iloc[-1]})
> final_runs = pd.DataFrame(final_rows).pivot(index="seed", columns="network", values="val")
> n_drop_lower = int((final_runs["dropout"] < final_runs["plain"]).sum())
> print(final_runs.round(4))
> ```
>
>     network  dropout   plain
>     seed                    
>     1         0.3978  0.3630
>     2         0.3665  0.3807
>     3         0.4039  0.3877
>     4         0.3485  0.3753
>     5         0.3803  0.3795
>
> In this run, no. After 300 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) its validation loss is 0.398, against 0.363 without [dropout](#def-dropout). Each of the [random seeds](https://morrison-lab.github.io/sds/model-validation.html#def-random-seed) 1 to 5 sets both the starting [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) and the dropped [units](../chapters/feedforward-networks.llms.md#def-unit). Over those five pairs of runs, the loss with dropout is the smaller one on 2 of the 5. The mean loss is 0.379 with dropout and 0.377 without it. [Training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) results differ between computers, so your losses may differ from the ones above. In the first run, the validation loss with dropout still rises after reaching its lowest value, so in that run dropout does not replace [early stopping](#def-early-stopping).

# 6 Dropping connections at random

## 6.1 Dropping single connections

> **NOTE:**
>
> **Exercise 9 (Find the mean pre-activation when connections are dropped)** [Dropout](#def-dropout) zeroes a [unit](../chapters/feedforward-networks.llms.md#def-unit)’s value, so it drops every connection out of that unit at once. Suppose instead that each connection into a unit is kept or dropped on its own. Take unit $k$ of a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) with [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) $\vx = (x_1, \ldots, x_L)$, [weights](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight) $\nnwt_{k1}, \ldots, \nnwt_{kL}$, and [bias](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-offset) $\nnintof{k}$, so its [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) is $a_k = \sumto{j}{L} \nnwt_{kj} x_j + \nnintof{k}$. At each [training step](../chapters/pytorch-basics.llms.md#def-training-step), keep each weight and the bias with [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $1 - p$, [independently](https://morrison-lab.github.io/pds/independence.html#def-indpt) of one another, and zero the rest. The keep [indicators](https://morrison-lab.github.io/mds/indicator-functions.html#def-indicator-function) $m_{k1}, \ldots, m_{kL}$ and $m_{0k}$, each 1 for a kept term and 0 for a dropped one, then give the pre-activation
>
> $$u_k = \sumto{j}{L} m_{kj} \nnwt_{kj} x_j + m_{0k} \nnintof{k} .
> \tag{2}$$
>
> Treat the input as fixed. Find the [expected value](https://morrison-lab.github.io/pds/expectation.html#def-expectation) of $u_k$.
>
> > **TIP:**
> >
> > Use [linearity of expectation](https://morrison-lab.github.io/pds/expectation.html#thm-linearity-expectation).

> **NOTE:**
>
> *Solution 9*. Only the keep [indicators](https://morrison-lab.github.io/mds/indicator-functions.html#def-indicator-function) are [random](https://morrison-lab.github.io/pds/random-variables.html#def-random-variable), and each one has the [Bernoulli distribution](https://morrison-lab.github.io/pds/random-variables.html#def-bernoulli) $\dBernf{1 - p}$. So
>
> $$\begin{aligned}
> \E{u_k}
> &= \sumto{j}{L} \nnwt_{kj} x_j \E{m_{kj}} + \nnintof{k} \E{m_{0k}}
> && \text{(linearity of expectation)}
> \\
> &= \sumto{j}{L} \nnwt_{kj} x_j (1 - p) + \nnintof{k} (1 - p)
> && \text{(the mean of a Bernoulli variable is its success probability)}
> \\
> &= (1 - p) \paren{\sumto{j}{L} \nnwt_{kj} x_j + \nnintof{k}}
> && \text{(factor out } 1 - p \text{)}
> \\
> &= (1 - p) \, a_k
> && \text{(the pre-activation with every term kept)}.
> \end{aligned}
> \tag{3}$$
>
> The second step uses the [mean of a Bernoulli variable](https://morrison-lab.github.io/pds/expectation.html#thm-bernoulli-mean). Without a rescaling, the dropped connections shrink the [unit](../chapters/feedforward-networks.llms.md#def-unit)’s [expected](https://morrison-lab.github.io/pds/expectation.html#def-expectation) [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) to the share $1 - p$ of its full value. Wan et al. [\[9\]](#ref-wan2013regularization), who introduced the method, keep each [weight](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight) and each [bias](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-offset) with [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $1 - p$, and do not rescale the kept ones [\[9, Sec. 3.1\]](#ref-wan2013regularization).

## 6.2 How much a dropped-connection pre-activation varies

> **NOTE:**
>
> **Exercise 10 (Find how much a dropped-connection pre-activation varies)** For the [unit](../chapters/feedforward-networks.llms.md#def-unit) of [Exercise 9](#exr-dropconnect-mean), whose [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) during [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) is $u_k$ of [Equation 2](#eq-dropconnect-unit), treat the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) as fixed again. Find how much $u_k$ spreads around its [mean](https://morrison-lab.github.io/pds/expectation.html#def-expectation): its [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance).
>
> > **TIP:**
> >
> > Use the [variance of a sum of independent variables](https://morrison-lab.github.io/pds/variance-covariance.html#cor-var-sum-indpt).

> **NOTE:**
>
> *Solution 10*. The keep [indicators](https://morrison-lab.github.io/mds/indicator-functions.html#def-indicator-function) are drawn [independently](https://morrison-lab.github.io/pds/independence.html#def-indpt), and each term of [Equation 2](#eq-dropconnect-unit) is a fixed number times a different indicator, so the terms are [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) too. So
>
> $$\begin{aligned}
> \Var{u_k}
> &= \sumto{j}{L} \Var{m_{kj} \nnwt_{kj} x_j} + \Var{m_{0k} \nnintof{k}}
> && \text{(the variance of a sum of independent terms)}
> \\
> &= \sumto{j}{L} \nnwt_{kj}^2 x_j^2 \Var{m_{kj}} + \nnintof{k}^2 \Var{m_{0k}}
> && \text{(a constant factor comes out of a variance squared)}
> \\
> &= \sumto{j}{L} \nnwt_{kj}^2 x_j^2 \, p (1 - p) + \nnintof{k}^2 \, p (1 - p)
> && \text{(the variance of } \dBernf{1 - p} \text{ is } p (1 - p) \text{)}
> \\
> &= p (1 - p) \paren{\sumto{j}{L} \nnwt_{kj}^2 x_j^2 + \nnintof{k}^2}
> && \text{(factor out } p (1 - p) \text{)}.
> \end{aligned}
> \tag{4}$$
>
> The third step uses the [variance of a Bernoulli variable](https://morrison-lab.github.io/pds/variance-covariance.html#exm-variance-bernoulli). Wan et al. [\[9\]](#ref-wan2013regularization) give the same [mean](https://morrison-lab.github.io/pds/expectation.html#def-expectation) and [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance), [Equation 3](#eq-dropconnect-mean) and [Equation 4](#eq-dropconnect-variance), written for a whole [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) at once [\[9, Sec. 3.2\]](#ref-wan2013regularization).

## 6.3 DropConnect

> **NOTE:**
>
> **Definition 4 (DropConnect)** **DropConnect** with [rate](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $p \in [0, 1)$ on a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) sets each [weight](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight) and each [bias](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-offset) of the layer to 0 independently with probability $p$ at each [training step](../chapters/pytorch-basics.llms.md#def-training-step), when it computes the layer’s [pre-activations](../chapters/feedforward-networks.llms.md#def-pre-activation) [\[9, Sec. 2.2\]](#ref-wan2013regularization), [\[9, Sec. 3.1\]](#ref-wan2013regularization), [\[10\]](#ref-wikipedia_dropconnect). With weight [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) $\mnnwt$, bias $\vnnint$ and [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) $\vx$, the pre-activations $\vecf{u}$ during [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) are
>
> $$\vecf{u} = (\matr{M} \odot \mnnwt) \vx + \vecf{m} \odot \vnnint,
> \tag{5}$$
>
> where $\mnnwt$ has one [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) per [unit](../chapters/feedforward-networks.llms.md#def-unit), and every entry of the keep masks $\matr{M}$ and $\vecf{m}$ is drawn from $\dBernf{1 - p}$, afresh at each step, and $\odot$ multiplies entry by entry. Wan et al. [\[9\]](#ref-wan2013regularization) draw a new mask for each training example, and let $p$ denote the probability of keeping a connection rather than dropping it. PyTorch has no DropConnect layer.

> **NOTE:**
>
> **Example 4 (DropConnect on the hidden layer of the digits network)** Take the first [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) image and the [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) of `plain_net`, the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) trained without [regularization](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-regularization) in [Solution 1](#sol-overfit-curves). The code draws $10{,}000$ pairs of keep masks for [DropConnect](#def-dropconnect) at [rate](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $p = 0.5$, near the rate at which both DropConnect and [dropout](#def-dropout) did best in an MNIST experiment of Wan et al. [\[9, Sec. 6.1\]](#ref-wan2013regularization), and computes the $256$ [pre-activations](../chapters/feedforward-networks.llms.md#def-pre-activation) of [Equation 5](#eq-dropconnect) for each pair. It draws the masks $1{,}000$ pairs at a time, to keep the memory it needs small.
>
> Show code
>
> ``` python
> layer = plain_net[0]
> image = x_test[0]
> p_drop = 0.5
> n_chunks, chunk_size = 10, 1000
> generator = torch.Generator().manual_seed(2537)
> with torch.no_grad():
>     weights, biases = layer.weight, layer.bias
>     full_pre = weights @ image + biases  # every connection kept
>     mean_formula = (1 - p_drop) * full_pre  # eq-dropconnect-mean
>     var_formula = p_drop * (1 - p_drop) * ((weights**2) @ (image**2) + biases**2)
>     chunks = []
>     for _ in range(n_chunks):
>         keep_weights = torch.bernoulli(
>             torch.full((chunk_size, *weights.shape), 1 - p_drop), generator=generator
>         )
>         keep_biases = torch.bernoulli(
>             torch.full((chunk_size, len(biases)), 1 - p_drop), generator=generator
>         )
>         chunks.append((keep_weights * weights) @ image + keep_biases * biases)
>     dropped_pre = torch.cat(chunks)  # 10,000 draws of the 256 pre-activations
> mean_error = (dropped_pre.mean(dim=0) - mean_formula).abs().max().item()
> var_error = ((dropped_pre.var(dim=0) - var_formula).abs() / var_formula).max().item()
> # Megabytes that all the float32 weight masks would take if drawn at once.
> all_masks_mb = n_chunks * chunk_size * weights.numel() * 4 / 1e6
> print(mean_error, var_error, all_masks_mb)
> ```
>
>     0.011581659317016602 0.04275437071919441 655.36
>
> All $10{,}000$ [weight](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight) masks at once would take 655 MB.
>
> Over the $256$ [units](../chapters/feedforward-networks.llms.md#def-unit), the [average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) of the draws is within 0.012 of the [mean](https://morrison-lab.github.io/pds/expectation.html#def-expectation) in [Equation 3](#eq-dropconnect-mean), and their [sample variance](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-variance) is within 4.3% of the [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) in [Equation 4](#eq-dropconnect-variance).
>
> The next chunk puts the draws through the [ReLU](../chapters/feedforward-networks.llms.md#def-relu), and compares the average of the results with the ReLU of the mean pre-activation, for the unit at which the two differ most.
>
> Show code
>
> ``` python
> with torch.no_grad():
>     relu_of_draws = torch.relu(dropped_pre).mean(dim=0)
>     relu_of_mean = torch.relu(mean_formula)
>     gap_unit = int((relu_of_draws - relu_of_mean).abs().argmax())
>     normal_draws = mean_formula + var_formula.sqrt() * torch.randn(
>         1000, len(biases), generator=generator
>     )
>     relu_of_normal = torch.relu(normal_draws).mean(dim=0)
> gap_mean = mean_formula[gap_unit].item()
> gap_sd = var_formula[gap_unit].sqrt().item()
> gap_relu_draws = relu_of_draws[gap_unit].item()
> gap_relu_mean = relu_of_mean[gap_unit].item()
> gap_relu_normal = relu_of_normal[gap_unit].item()
> print(gap_unit, gap_mean, gap_sd, gap_relu_draws, gap_relu_mean, gap_relu_normal)
> ```
>
>     32 0.007761687505990267 0.40905216336250305 0.17041316628456116 0.007761687505990267 0.1630295217037201
>
> Unit 32 has mean pre-activation 0.008 and [standard deviation](https://morrison-lab.github.io/pds/variance-covariance.html#def-sd) 0.409 under DropConnect. Its ReLU averages 0.170 over the draws, but the ReLU of its mean pre-activation is 0.008, because the ReLU is not linear. [Figure 2](#fig-dropconnect) shows its draws: the ReLU sends the negative half to zero, and keeps the positive half. Drawing $1{,}000$ values from a [Gaussian distribution](https://morrison-lab.github.io/pds/random-variables.html#def-normal) with the same mean and variance, and [averaging](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) their ReLU, gives 0.163, close to the average over the masks. [Remark 2](#rem-dropconnect) says how Wan et al. [\[9\]](#ref-wan2013regularization) use that at [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) time.
>
> Show code
>
> ``` python
> draws = dropped_pre[:, gap_unit].numpy()
> grid = np.linspace(draws.min(), draws.max(), 200)
> density = np.exp(-((grid - gap_mean) ** 2) / (2 * gap_sd**2)) / (gap_sd * np.sqrt(2 * np.pi))
> fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
> ax.hist(draws, bins=50, density=True, color="lightgray");
> ax.plot(grid, density);
> ax.axvline(0, color="black", linestyle="--");
> ax.set_xlabel("pre-activation under DropConnect");
> ax.set_ylabel("density");
> plt.show()
> ```
>
> > **NOTE:**
> >
> > [![A histogram of the pre-activations of one hidden unit, roughly bell-shaped and straddling zero, with a Gaussian density curve that follows its outline. A dashed vertical line at zero marks where the ReLU starts to pass values through.](regularization_files/figure-html/fig-dropconnect-5.png)](regularization_files/figure-html/fig-dropconnect-5.png "Figure 2: Pre-activations of one hidden unit of the digits network at the first test image, over 10,000 DropConnect masks at rate 0.5, with the Gaussian density of the same mean and variance.")
> >
> > Figure 2: Pre-activations of one hidden unit of the digits network at the first test image, over 10,000 DropConnect masks at rate 0.5, with the Gaussian density of the same mean and variance.

## 6.4 DropConnect at prediction time

> **NOTE:**
>
> *Remark 2* (DropConnect at prediction time, and its tie to dropout).
>
> - At [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) time, Wan et al. [\[9\]](#ref-wan2013regularization) draw no masks. To stand in for the [expected value](https://morrison-lab.github.io/pds/expectation.html#def-expectation) over the keep masks, they treat each [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) as a [Gaussian](https://morrison-lab.github.io/pds/random-variables.html#def-normal) variable with the [mean](https://morrison-lab.github.io/pds/expectation.html#def-expectation) that [Solution 9](#sol-dropconnect-mean) finds and the [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) that [Solution 10](#sol-dropconnect-variance) finds, draw $1000$ values from it, put each through the [activation function](../chapters/feedforward-networks.llms.md#def-activation-function), and pass on the [average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) of the results [\[9, Sec. 3.2\]](#ref-wan2013regularization), [\[9, Sec. 6\]](#ref-wan2013regularization). They put the draws through the activation function before [averaging](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) because, as [Example 4](#exm-dropconnect) shows, putting the [expected](https://morrison-lab.github.io/pds/expectation.html#def-expectation) pre-activation through it gives a different value.
> - Sources write the [rate](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) two ways. These notes give the [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $p$ that a connection is dropped, as for [dropout](#def-dropout). Wan et al. [\[9\]](#ref-wan2013regularization) let $p$ denote the probability that it is kept.
> - The [ReLU](../chapters/feedforward-networks.llms.md#def-relu) sends $0$ to $0$, so zeroing a [unit](../chapters/feedforward-networks.llms.md#def-unit)’s value gives the same value as zeroing every [weight](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight) and the [bias](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-offset) into that unit. So, apart from the rescaling by $1 / (1 - p)$ in [Definition 3](#def-dropout), dropout on a [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer)’s values [trains](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) the same way as [DropConnect](#def-dropconnect) with the keep [indicators](https://morrison-lab.github.io/mds/indicator-functions.html#def-indicator-function) of each unit tied together. The two still differ at prediction time. Wan et al. [\[9, Sec. 2.2\]](#ref-wan2013regularization) call DropConnect a generalization of dropout. Goodfellow et al. [\[1, Sec. 7.12\]](#ref-goodfellow2016deep) list it among the methods that dropout inspired, and frame it the other way round: as dropout in which each weight, multiplied by the hidden value it carries, counts as a unit that can be dropped.

# 7 Transformed training images

## 7.1 More training images for free

> **NOTE:**
>
> **Exercise 11 (More training images for free)** The [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) has only 150 images. How could training see more images of digits without anyone labelling new ones?

> **NOTE:**
>
> *Solution 11*. Change the training images in ways that leave the digit the same, such as adding a little noise or moving the digit slightly, and train on the changed copies with the original labels [\[1, Sec. 7.4\]](#ref-goodfellow2016deep).

## 7.2 Definition

> **NOTE:**
>
> **Definition 5 (Data augmentation)**
>
> **[Data augmentation](https://morrison-lab.github.io/lds/chapters/regularization.html#def-data-augmentation)** trains on transformed copies of the training inputs, made by transformations that should not change the target [\[1, Sec. 7.4\]](#ref-goodfellow2016deep). Usually a new random transformation is drawn for each input at each [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch).

> **NOTE:**
>
> **Example 5 (Noise and shifts for the digits)**
>
> Show code
>
> ``` python
> def add_noise(images, generator, sd=0.2):
>     # Add independent normal noise with standard deviation `sd` to every pixel.
>     return images + sd * torch.randn(images.shape, generator=generator)
>
>
> def shift_images(images, rows, cols):
>     # Move each 8-by-8 image by (rows, cols) pixels, filling the gap with 0.
>     grid = images.reshape(-1, 8, 8)
>     moved = torch.roll(grid, shifts=(rows, cols), dims=(1, 2))
>     if rows > 0:
>         moved[:, :rows, :] = 0
>     if rows < 0:
>         moved[:, rows:, :] = 0
>     if cols > 0:
>         moved[:, :, :cols] = 0
>     if cols < 0:
>         moved[:, :, cols:] = 0
>     return moved.reshape(-1, 64)
>
>
> example = x_train[:1]
> noisy = add_noise(example, torch.Generator().manual_seed(0))
> shifted = shift_images(example, 0, 1)
> fig, axes = plt.subplots(1, 3, figsize=(6, 2.2), layout="constrained")
> for ax, image, title in zip(axes, [example, noisy, shifted], ["original", "noise", "shifted"]):
>     ax.imshow(image.reshape(8, 8), cmap="gray_r");
>     ax.set_title(title);
>     ax.axis("off");
> plt.show()
> ```
>
> [![Three 8 by 8 grayscale images of the same training digit: the original, a copy with random noise added to every pixel, and a copy moved one pixel to the right.](regularization_files/figure-html/unnamed-chunk-14-7.png)](regularization_files/figure-html/unnamed-chunk-14-7.png)
>
> The first training image is a 0. Adding normal noise with standard deviation 0.2 to every pixel leaves it recognizable, and so does moving it one pixel to the right. Both are candidate transformations for [data augmentation](#def-data-augmentation) on the digits.

## 7.3 Noisy digits

> **NOTE:**
>
> **Exercise 12 (Training on noisy digits)** Suppose `fit()` is given `transform=add_noise`, so that it trains on new noisy copies of the training images at every [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch). Is the lowest validation loss of `make_net()` then lower than without noise?

> **NOTE:**
>
> *Solution 12*.
>
> Show code
>
> ``` python
> noise_net = make_net()
> noise_history, _ = fit(noise_net, transform=add_noise)
> noise_best_val = noise_history["val"].min()
> print(noise_best_val, best_val_loss)
> ```
>
>     0.246241956949234 0.27951210737228394
>
> Yes. The lowest validation loss with noise is 0.246, against 0.280 without it. Noise added to the inputs is one of the regularizers *Deep Learning* discusses [\[1, Sec. 7.5\]](#ref-goodfellow2016deep).

## 7.4 Shifted digits

> **NOTE:**
>
> **Exercise 13 (Training on shifted digits)** Suppose instead each training image is moved at random by $-1$, 0 or 1 pixels in each direction at every [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch). Is the lowest validation loss of `make_net()` then lower than without shifts?

> **NOTE:**
>
> *Solution 13*.
>
> Show code
>
> ``` python
> def random_shift(images, generator):
>     # Move each image by its own random (rows, cols), each -1, 0 or 1.
>     moves = torch.randint(-1, 2, (len(images), 2), generator=generator)
>     out = images.clone()
>     for rows in [-1, 0, 1]:
>         for cols in [-1, 0, 1]:
>             chosen = (moves[:, 0] == rows) & (moves[:, 1] == cols)
>             out[chosen] = shift_images(images[chosen], rows, cols)
>     return out
>
>
> shift_net = make_net()
> shift_history, _ = fit(shift_net, transform=random_shift)
> shift_best_val = shift_history["val"].min()
> val_acc_plain = accuracy(stopped_net, x_val, y_val)
> val_acc_moved = accuracy(stopped_net, shift_images(x_val, 0, 1), y_val)
> print(shift_best_val, best_val_loss, val_acc_plain, val_acc_moved)
> ```
>
>     0.3100764751434326 0.27951210737228394 0.925000011920929 0.4300000071525574
>
> No. The lowest validation loss with shifts is 0.310, against 0.280 without them. A one-pixel move is not a small change for these images. Each pixel counts the ink in a 4-by-4 block of a 32-by-32 bitmap [\[2\]](#ref-alpaydin1998optdigits), so it moves the digit by 4 pixels of the original bitmap. The early-stopped network of [Example 1](#exm-early-stopping) classifies 92.5% of the validation images correctly, but only 43.0% of the same images moved one pixel to the right.

## 7.5 Further reading

> **NOTE:**
>
> - The chapter on [regularization](https://morrison-lab.github.io/lds/chapters/regularization.html) in the [DATA 471 notes](https://morrison-lab.github.io/lds/) covers penalties on the weights in linear models.
> - The same notes cover three topics that this page leaves out: [averaging several networks](https://morrison-lab.github.io/lds/chapters/neural-nets-fitting.html#sec-ensembling-networks), [double descent](https://morrison-lab.github.io/lds/chapters/neural-nets-fitting.html#sec-double-descent), and [multi-task learning](https://morrison-lab.github.io/lds/chapters/neural-nets-fitting.html#def-multi-task-learning). They also define [noise injection](https://morrison-lab.github.io/lds/chapters/regularization.html#def-noise-injection), of which adding noise to each image is one kind.
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) covers explicit penalties, implicit regularization, and heuristics such as [dropout](#def-dropout) in chapter 9, and has a notebook on the [Bayesian approach](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap09/9_4_Bayesian_Approach.ipynb) [\[11, Ch. 9\]](#ref-prince2023understanding).
> - Zhang et al. [\[12, Secs. 3.7, 5.5, 5.6, 14.1\]](#ref-zhang2023dive) cover [weight decay](https://d2l.ai/chapter_linear-regression/weight-decay.html), [generalization in deep networks](https://d2l.ai/chapter_multilayer-perceptrons/generalization-deep.html), [dropout](https://d2l.ai/chapter_multilayer-perceptrons/dropout.html), and [image augmentation](https://d2l.ai/chapter_computer-vision/image-augmentation.html).
> - *Deep Learning*’s [chapter 7](https://www.deeplearningbook.org/contents/regularization.html) covers [early stopping](#def-early-stopping), [weight decay](https://morrison-lab.github.io/lds/chapters/regularization.html#def-weight-decay), [sparse representations](#def-sparse-representation), [dropout](#def-dropout), [DropConnect](#def-dropconnect), and [data augmentation](#def-data-augmentation) [\[1, Ch. 7\]](#ref-goodfellow2016deep).

# 8 References

\[1\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

\[2\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[3\]

PyTorch Contributors, “Torch.optim.SGD.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html>

\[4\]

PyTorch Contributors, “Torch.optim.Adam.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html>

\[5\]

I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in *7th international conference on learning representations*, 2019. doi: [10.48550/arXiv.1711.05101](https://doi.org/10.48550/arXiv.1711.05101).

\[6\]

PyTorch Contributors, “Torch.optim.AdamW.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html>

\[7\]

N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, “Dropout: A simple way to prevent neural networks from overfitting,” *Journal of Machine Learning Research*, vol. 15, no. 56, pp. 1929–1958, 2014, Available: <https://jmlr.org/papers/v15/srivastava14a.html>

\[8\]

PyTorch Contributors, “Torch.nn.Dropout.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html>

\[9\]

L. Wan, M. Zeiler, S. Zhang, Y. Le Cun, and R. Fergus, “Regularization of neural networks using DropConnect,” in *Proceedings of the 30th international conference on machine learning*, S. Dasgupta and D. McAllester, Eds., in Proceedings of machine learning research, no. 3, vol. 28. Atlanta, Georgia, USA: PMLR, 2013, pp. 1058–1066. Available: <https://proceedings.mlr.press/v28/wan13.html>

\[10\]

Wikipedia contributors, “Convolutional neural network — Wikipedia, the free encyclopedia.” 2026. Available: <https://en.wikipedia.org/wiki/DropConnect>

\[11\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[12\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

Back to top
