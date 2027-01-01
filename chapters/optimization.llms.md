# Optimization

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-25

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers the training algorithms and starting weights of his module on optimization and [regularization](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-regularization). The exercises are new. Minibatches, momentum, Adam and starting weights follow *Deep Learning*, Chapter 8 [\[1\]](#ref-goodfellow2016deep).

# 1 Welcome

## 1.1 Plan for this lecture

The [feedforward networks chapter](../chapters/feedforward-networks.llms.md) trained its [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) with full-batch [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent), and [lds’s chapter on gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent.html) covers the algorithms that do better. This lecture runs them in PyTorch on the digits:

1.  training on small random subsets of the training images instead of all of them at each step;
2.  [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum) and [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam) as PyTorch optimizers;
3.  changing the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) during training, starting with a short ramp up;
4.  choosing the scale of the starting weights.

## 1.2 The digits and the network

Show code

``` python
import math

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
loss_fn = nn.CrossEntropyLoss()


def make_mlp(seed=1):
    # A fresh copy of the digits MLP, with the same starting weights for a given seed.
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))


print(make_mlp())
```

    Sequential(
      (0): Linear(in_features=64, out_features=32, bias=True)
      (1): ReLU()
      (2): Linear(in_features=32, out_features=10, bias=True)
    )

The exercises use the 1,797 digits of [`data/optdigits-test.csv`](data/optdigits-test.csv) [\[2\]](#ref-alpaydin1998optdigits), split as in the [feedforward networks chapter](../chapters/feedforward-networks.llms.md), with 1,200 images in the [training set](https://morrison-lab.github.io/lds/chapters/first-model.html#def-training-set). `make_mlp()` builds that chapter’s [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network), with the same starting weights each time, so that every method below starts from the same place.

# 2 Minibatches

## 2.1 Ten passes over the data

> **NOTE:**
>
> **Exercise 1 (Ten passes over the data)** Suppose one fresh [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) from `make_mlp()` is trained for 10 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of full-batch [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) with [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.5. Another is trained for 10 epochs of [minibatch gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) with batch size 32 and learning rate 0.1. The minibatches of each pass come from a fresh shuffle of the training images, rather than being drawn with replacement. Which has the lower training loss after 10 epochs?

> **NOTE:**
>
> *Solution 1*.
>
> Show code
>
> ``` python
> def train(mlp, optimizer, n_epochs, batch_size, scheduler=None, seed=0):
>     # Minibatch training; returns the training loss after each epoch.
>     shuffler = torch.Generator().manual_seed(seed)
>     losses = []
>     for epoch in range(n_epochs):
>         shuffled = torch.randperm(n_train, generator=shuffler)
>         for start in range(0, n_train, batch_size):
>             batch = shuffled[start:start + batch_size]
>             optimizer.zero_grad()
>             loss_fn(mlp(x_train[batch]), y_train[batch]).backward()
>             optimizer.step()
>             if scheduler is not None:
>                 scheduler.step()
>         with torch.no_grad():
>             losses.append(loss_fn(mlp(x_train), y_train).item())
>     return losses
>
>
> full_mlp = make_mlp()
> full_sgd = torch.optim.SGD(full_mlp.parameters(), lr=0.5)
> full_losses = train(full_mlp, full_sgd, 10, n_train)
> mini_mlp = make_mlp()
> mini_sgd = torch.optim.SGD(mini_mlp.parameters(), lr=0.1)
> mini_losses = train(mini_mlp, mini_sgd, 10, 32)
> print(f"full batch: {full_losses[-1]:.2f}, minibatches: {mini_losses[-1]:.2f}")
> ```
>
>     full batch: 1.95, minibatches: 0.24
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> > ax.plot(range(1, 11), full_losses, marker="o", label="full batch");
> > ax.plot(range(1, 11), mini_losses, "--", marker="s", label="minibatches of 32");
> > ax.set_xlabel("epoch");
> > ax.set_ylabel("training loss");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![Training loss after each of 10 epochs for full-batch gradient descent and for minibatches of 32. The full-batch loss falls slowly; the minibatch loss falls much faster and ends far lower.](optimization_files/figure-html/unnamed-chunk-5-1.png)](optimization_files/figure-html/unnamed-chunk-5-1.png "Figure 1: Training loss of the digits MLP after each pass over the training images,  for two batch sizes.")
> >
> > Figure 1: [Training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [loss](https://morrison-lab.github.io/pds/loss-risk.html#def-loss-function) of the digits [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) after each pass over the training images, for two [batch sizes](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch).
>
> Minibatches win by far: after 10 [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch)s the training loss is 0.24 for minibatches of 32 and 1.95 for the full batch. An epoch costs about the same either way, since it computes the loss and its [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) once for each training image. Full-batch descent spends that cost on one step per epoch, while the minibatch version spends it on many smaller, noisier steps, each of which already points roughly downhill. `batch_size=n_train` makes `train()` take full-batch steps.

## 2.2 How noisy is a minibatch gradient?

> **NOTE:**
>
> **Exercise 2 (How noisy is a minibatch gradient?)** [lds’s exercise on minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#exr-minibatch) shows that, for minibatches drawn with replacement, the minibatch [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient)’s variance is $1/b$ times that of one image’s gradient, for batch size $b$. For a fresh [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) at its starting [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter), and 200 minibatches each of sizes 8, 32 and 128, does $b$ times the mean squared distance between the minibatch gradient and the full-batch gradient stay about the same?

> **NOTE:**
>
> *Solution 2*.
>
> Show code
>
> ``` python
> noise_mlp = make_mlp()
>
>
> def flat_gradient(rows):
>     # The loss gradient on the given training images, as one long vector.
>     noise_mlp.zero_grad()
>     loss_fn(noise_mlp(x_train[rows]), y_train[rows]).backward()
>     return torch.cat([p.grad.flatten() for p in noise_mlp.parameters()])
>
>
> full_gradient = flat_gradient(torch.arange(n_train))
> sampler = torch.Generator().manual_seed(0)
> noise = {}
> for b in [8, 32, 128]:
>     distances = []
>     for draw in range(200):
>         rows = torch.randint(n_train, (b,), generator=sampler)
>         distances.append(((flat_gradient(rows) - full_gradient) ** 2).sum().item())
>     noise[b] = np.mean(distances)
> print({b: round(float(b * d), 2) for b, d in noise.items()})
> ```
>
>     {8: 4.55, 32: 4.6, 128: 4.44}
>
> Yes. The mean squared distance falls from 0.569 at $b = 8$ to 0.035 at $b = 128$, and $b$ times it stays between 4.4 and 4.6. The mean squared distance is the sum of the variances of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient)’s entries, so it falls as $1/b$, as each variance does. Quadrupling the batch size only halves the typical distance, which is one reason small batches are a good use of each gradient computation.

# 3 Momentum and Adam

## 3.1 Momentum in PyTorch

> **NOTE:**
>
> *Remark 1* (Momentum in PyTorch). `torch.optim.SGD(params, lr=alpha, momentum=beta)` takes the steps of [lds’s momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum), $\vv_t = \beta \vv_{t - 1} + \vg_t$ and $\vcoef_t = \vcoef_{t - 1} - \learnrate \vv_t$, where $\vg_t$ is the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at step $t$ and $\vcoef_t$ the [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) after it. Its first step sets $\vv_1 = \vg_1$, as $\vv_0 = \vzero$ would [\[3\]](#ref-pytorch_sgd). Some sources scale the gradient term by $1 - \beta$ or fold $\learnrate$ into $\vv_t$; the steps are the same up to a rescaled [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate).

## 3.2 Momentum on a steady slope

> **NOTE:**
>
> **Exercise 3 (Momentum on a steady slope)** Suppose the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is the same vector $\vg$ at every step, and [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum), updated as in [Remark 1](#rem-pytorch-momentum), starts from $\vv_0 = \vzero$. What does the step $\learnrate \vv_t$ approach as $t$ grows?

> **NOTE:**
>
> *Solution 3*. Unrolling $\vv_t = \beta \vv_{t - 1} + \vg$ from $\vv_0 = \vzero$:
>
> $$\begin{aligned}
> \vv_t
> &= \vg + \beta \vg + \dots + \beta^{t - 1} \vg
> && \text{(apply the update $t$ times)} \\
> &= \frac{1 - \beta^t}{1 - \beta} \vg
> && \text{(sum of a geometric series, for $0 \le \beta < 1$)} \\
> &\to \frac{1}{1 - \beta} \vg
> && \text{(since $\beta^t \to 0$)}
> \end{aligned}$$
>
> So the step approaches $\frac{\learnrate}{1 - \beta} \vg$: on a steady slope, [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum) moves like plain [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) with [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) $\learnrate / (1 - \beta)$. With $\beta = 0.9$, that learning rate is 10 times $\learnrate$.

## 3.3 Momentum across a valley

> **NOTE:**
>
> **Exercise 4 (Momentum on a gradient that keeps changing sign)** On a cost shaped like a long, narrow valley, [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) can jump from one wall to the other ([a picture of such a path](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#fig-momentum-paths)). The part of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) that points across the valley then changes sign at every step. As a model of that part, suppose the gradient at step $t$ is $\vg_t = (-1)^{t - 1} \vg$, and [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum), updated as in [Remark 1](#rem-pytorch-momentum), starts from $\vv_0 = \vzero$. What does the [size](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) of $\vv_t$ approach as $t$ grows, as a multiple of the size of $\vg$?

> **NOTE:**
>
> *Solution 4*. Unrolling the update as in [Solution 3](#sol-momentum-long-run), the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) from $k$ steps ago enters $\vv_t$ with factor $\beta^k$:
>
> $$\begin{aligned}
> \vv_t
> &= \vg_t + \beta \vg_{t - 1} + \dots + \beta^{t - 1} \vg_1
> && \text{(apply the update $t$ times)} \\
> &= (-1)^{t - 1} \paren{1 - \beta + \beta^2 - \dots + (-\beta)^{t - 1}} \vg
> && \text{(since $\vg_{t - k} = (-1)^k \vg_t$)} \\
> &= (-1)^{t - 1} \frac{1 - (-\beta)^t}{1 + \beta} \vg
> && \text{(geometric series)}
> \end{aligned}$$
>
> Since $(-\beta)^t \to 0$, the [size](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) of $\vv_t$ approaches $\frac{1}{1 + \beta}$ times the size of $\vg$.
>
> Show code
>
> ``` python
> beta, n_momentum_steps = 0.9, 40
> momentum_factors = {"steady gradient": [], "alternating gradient": []}
> for name, sign in [("steady gradient", 1), ("alternating gradient", -1)]:
>     v = 0.0
>     for t in range(1, n_momentum_steps + 1):
>         v = beta * v + sign ** (t - 1)
>         momentum_factors[name].append(v)
> steady_limit, alternating_limit = 1 / (1 - beta), 1 / (1 + beta)
> print(f"steady: {steady_limit:.2f}, alternating: {alternating_limit:.2f}")
> ```
>
>     steady: 10.00, alternating: 0.53
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> > steps = range(1, n_momentum_steps + 1)
> > for (name, factors), marker in zip(momentum_factors.items(), ["o", "s"]):
> >     ax.plot(steps, factors, marker=marker, markersize=3, label=name);
> > ax.axhline(steady_limit, color="gray", linestyle=":");
> > ax.set_xlabel("step");
> > ax.set_ylabel("multiple of g in the velocity");
> > ax.legend(loc="center right");
> > plt.show()
> > ```
> >
> > [![The multiple of g in the velocity against the step number, for 40 steps at beta 0.9. With a steady gradient it climbs toward a dotted line at 10. With an alternating gradient it switches sign at every step, in a band around 0 that narrows from 1 to about 0.5 on either side.](optimization_files/figure-html/unnamed-chunk-9-3.png)](optimization_files/figure-html/unnamed-chunk-9-3.png "Figure 2: The velocity \vv_t of momentum as a multiple of \vg,  for \beta = 0.9. The dotted line is the limit 1 / (1 - \beta) of Solution 3. ")
> >
> > Figure 2: The velocity $\vv_t$ of [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum) as a multiple of $\vg$, for $\beta = 0.9$. The dotted line is the [limit](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-sequence-limit) $1 / (1 - \beta)$ of [Solution 3](#sol-momentum-long-run).
>
> With $\beta = 0.9$ that factor is 0.53, against 10 for a steady [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient). So for gradient parts of equal size, [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum) steps 19 times as far along the valley as across it, where plain [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) steps equally far in both directions.

## 3.4 Adam in PyTorch

> **NOTE:**
>
> *Remark 2* (Adam in PyTorch). `torch.optim.Adam(params, lr=alpha)` takes the steps of [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam). It keeps running [averages](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) $\vg_t$ and of its square, starting from $\vm_0 = \vu_0 = \vzero$:
>
> $$\begin{aligned}
> \vm_t &= \beta_1 \vm_{t - 1} + (1 - \beta_1) \vg_t, \\
> \vu_t &= \beta_2 \vu_{t - 1} + (1 - \beta_2) \vg_t^2.
> \end{aligned}$$
>
> Averages that start at 0 are too small at first, so Adam’s bias correction divides each by the total weight it has given to gradients so far, and the step uses the results:
>
> $$\est{\vm}_t = \frac{\vm_t}{1 - \beta_1^t},
> \qquad
> \est{\vu}_t = \frac{\vu_t}{1 - \beta_2^t},
> \qquad
> \vcoef_t = \vcoef_{t - 1} - \learnrate \frac{\est{\vm}_t}{\sqrt{\est{\vu}_t} + \smallconst}.$$
>
> The square, the square root and the division act on each entry separately. PyTorch’s defaults are $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\smallconst = 10^{-8}$ [\[4\]](#ref-pytorch_adam). Kingma and Ba denote the average of the squares by $v_t$ [\[5\]](#ref-kingma2015adam); these notes denote it by $\vu_t$, since $\vv_t$ is already [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum)’s velocity.

## 3.5 Adam’s first step

> **NOTE:**
>
> **Exercise 5 (Adam’s first step)** At [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam)’s first step, one [parameter](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) has [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) $g \neq 0$. Ignoring $\smallconst$, how far does that step move the parameter?

> **NOTE:**
>
> *Solution 5*. With $\m_0 = u_0 = 0$, the first [averages](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) are $\m_1 = (1 - \beta_1) g$ and $u_1 = (1 - \beta_2) g^2$.
>
> $$\begin{aligned}
> \frac{\est{\m}_1}{\sqrt{\est{u}_1}}
> &= \frac{\m_1 / (1 - \beta_1)}{\sqrt{u_1 / (1 - \beta_2)}}
> && \text{(bias corrections at $t = 1$)} \\
> &= \frac{g}{\sqrt{g^2}}
> && \text{(substitute $\m_1$ and $u_1$)} \\
> &= \frac{g}{\abs{g}}
> && \text{($\sqrt{g^2} = \abs{g}$)}
> \end{aligned}$$
>
> So the first step moves the [parameter](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) by exactly $\learnrate$, against the sign of $g$, whatever the size of $g$.
>
> Show code
>
> ``` python
> w = torch.ones(2, requires_grad=True)
> adam = torch.optim.Adam([w], lr=0.01)
> w.grad = torch.tensor([1000.0, 0.001])
> adam.step()
> step = (1 - w.detach()).tolist()
> print(step)
> ```
>
>     [0.009999990463256836, 0.009999871253967285]
>
> [Gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of 1,000 and 0.001 move their [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) by 0.0100000 and 0.0099999, both close to the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate), 0.01. The small difference is the effect of $\smallconst$. So the learning rate of [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam) sets the size of each step on the [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter)’ own scale. Later steps are also bounded by about the learning rate [\[5, Sec. 2.1\]](#ref-kingma2015adam). A step of plain [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) is instead the learning rate times the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient).

## 3.6 Three optimizers on the digits

> **NOTE:**
>
> **Exercise 6 (Plain steps, momentum and Adam)** Suppose three fresh [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network)s are trained for 5 [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch)s on minibatches of 32, using `train()` from [Solution 1](#sol-minibatch-epochs):
>
> - one with `torch.optim.SGD` at [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.1;
> - one with `torch.optim.SGD` at learning rate 0.01 and [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum) 0.9;
> - one with `torch.optim.Adam`, PyTorch’s [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam), at learning rate 0.01.
>
> Which reaches the lowest training loss?

> **NOTE:**
>
> *Solution 6*.
>
> Show code
>
> ``` python
> optimizers = {
>     "SGD": lambda p: torch.optim.SGD(p, lr=0.1),
>     "momentum": lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
>     "Adam": lambda p: torch.optim.Adam(p, lr=0.01),
> }
> curves, final_loss, test_acc = {}, {}, {}
> for name, make_optimizer in optimizers.items():
>     mlp = make_mlp()
>     curves[name] = train(mlp, make_optimizer(mlp.parameters()), 5, 32)
>     final_loss[name] = curves[name][-1]
>     with torch.no_grad():
>         correct = mlp(x_test).argmax(dim=1) == y_test
>     test_acc[name] = correct.float().mean().item()
> for name in optimizers:
>     print(f"{name}: loss {final_loss[name]:.3f}, test accuracy {test_acc[name]:.3f}")
> ```
>
>     SGD: loss 0.530, test accuracy 0.886
>     momentum: loss 0.587, test accuracy 0.884
>     Adam: loss 0.106, test accuracy 0.948
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> > for (name, losses), marker in zip(curves.items(), ["o", "s", "^"]):
> >     ax.semilogy(range(1, 6), losses, marker=marker, label=name);
> > ax.set_xticks(range(1, 6));
> > ax.set_xlabel("epoch");
> > ax.set_ylabel("training loss");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![Training loss on a log scale after each of 5 epochs, for three optimizers. Adam's loss is the lowest after every epoch, and ends far below the other two. The losses of plain SGD and of momentum fall together, with momentum's slightly higher.](optimization_files/figure-html/unnamed-chunk-13-5.png)](optimization_files/figure-html/unnamed-chunk-13-5.png "Figure 3: Training loss of the digits MLP with three optimizers, all from the same starting weights and with the same minibatches.")
> >
> > Figure 3: [Training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [loss](https://morrison-lab.github.io/pds/loss-risk.html#def-loss-function) of the digits [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) with three optimizers, all from the same starting [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) and with the same [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch).
>
> [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam) reaches the lowest training loss, 0.11, against 0.53 for plain SGD and 0.59 with [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum). It also classifies the most images of the [test set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) correctly, 94.8%. Momentum and plain SGD stay close together, as [Solution 3](#sol-momentum-long-run) predicts: [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.01 with $\beta = 0.9$ moves like learning rate 0.1 on a steady slope. A comparison like this depends on the learning rates chosen for each method, so a fair one tunes each method’s learning rate separately, on a [validation set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set).

# 4 Changing the learning rate

## 4.1 Starting slowly

> **NOTE:**
>
> **Definition 1 (Learning-rate warmup)** **Learning-rate warmup** raises the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) from a small value to its target over the first steps of training, usually linearly, before the rest of the schedule takes over [\[6, Sec. 2.2\]](#ref-goyal2017accurate). With linear warmup over $T_w$ steps to a target learning rate $\learnrate$, step $t = 0, 1, \dots, T_w - 1$ uses learning rate $\learnrate (t + 1) / T_w$.

> **NOTE:**
>
> **Example 1 (Warmup to 0.1 over 100 steps)**
>
> Show code
>
> ``` python
> target_rate, n_warmup_steps = 0.1, 100
> warmup_rates = {t: target_rate * (t + 1) / n_warmup_steps for t in [0, 49, 99]}
> print(warmup_rates)
> ```
>
>     {0: 0.001, 49: 0.05, 99: 0.1}
>
> With $T_w = 100$ and $\learnrate = 0.1$, [learning-rate warmup](#def-warmup) uses [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.001 at step 0, 0.05 at step 49, and 0.1 at step 99, the last step of the [warmup](#def-warmup).

## 4.2 A schedule in PyTorch

> **NOTE:**
>
> **Exercise 7 (Warmup, then cosine decay)** A schedule for `torch.optim.SGD` at [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.1 uses [learning-rate warmup](#def-warmup) over 100 steps, and then [cosine decay](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-cosine-decay) to 0 at step 1,000. What learning rate does it give at step 550?

> **NOTE:**
>
> *Solution 7*.
>
> Show code
>
> ``` python
> def warmup_cosine(step, n_warmup=100, n_steps=1000):
>     # The factor that multiplies the base learning rate at this step.
>     if step < n_warmup:
>         return (step + 1) / n_warmup
>     progress = (step - n_warmup) / (n_steps - n_warmup)
>     return 0.5 * (1 + math.cos(math.pi * progress))
>
>
> schedule_mlp = make_mlp()
> sgd = torch.optim.SGD(schedule_mlp.parameters(), lr=0.1)
> scheduler = torch.optim.lr_scheduler.LambdaLR(sgd, warmup_cosine)
> rates = []
> for step in range(1000):
>     rates.append(sgd.param_groups[0]["lr"])
>     sgd.step()
>     scheduler.step()
> rate_550 = rates[550]
> print(f"{rate_550:.3f}")
> ```
>
>     0.050
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> > ax.plot(rates);
> > ax.set_xlabel("step");
> > ax.set_ylabel("learning rate");
> > plt.show()
> > ```
> >
> > [![Learning rate against step for 1,000 steps: a straight ramp from near 0 to 0.1 over the first 100 steps, then a half cosine curve down to 0 at step 1,000.](optimization_files/figure-html/unnamed-chunk-17-7.png)](optimization_files/figure-html/unnamed-chunk-17-7.png "Figure 4: Learning rate at each of 1,000 steps: warmup to 0.1 over 100 steps, then cosine decay to 0.")
> >
> > Figure 4: [Learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) at each of 1,000 steps: [warmup](#def-warmup) to 0.1 over 100 steps, then [cosine decay](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-cosine-decay) to 0.
>
> 0.050. Step 550 is halfway through the cosine part, from step 100 to step 1,000, and halfway there [cosine decay](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-cosine-decay) gives half the base [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate), since $\frac{1}{2}\paren{1 + \cosf{\frac{\pi}{2}}} = \frac{1}{2}$. The loop calls `scheduler.step()` after `sgd.step()`, the order PyTorch expects, and `train()` in [Solution 1](#sol-minibatch-epochs) does the same at every minibatch. Here `sgd.step()` changes nothing, since no [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) have been computed; it is there only to show the order.

> **NOTE:**
>
> *Remark 3* (Why warm up). At the start of training the [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) are far from good ones, and the [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) can be large, so a [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) that works later can throw the network into a bad region in the first few steps. Goyal et al. [\[6\]](#ref-goyal2017accurate) proposed gradual [warmup](#def-warmup) for training with very large minibatches. For [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam), its running average of squared gradients rests on only a few gradients at first, so its step sizes vary widely, and warmup keeps those early steps small [\[7\]](#ref-liu2020variance).

## 4.3 Does the schedule help?

> **NOTE:**
>
> **Exercise 8 (Does the schedule help?)** The [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) that `make_mlp()` builds is trained for 10 [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch)s on [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) of 32, by `torch.optim.SGD` with [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum) 0.9 and [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.2, under three schedules:
>
> - the same learning rate at every step;
> - [cosine decay](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-cosine-decay) to 0 at the end of [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training);
> - [learning-rate warmup](#def-warmup) over the first epoch, then cosine decay to 0 at the end of training.
>
> Each schedule is run 10 times, from 10 different draws of the starting [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) and orders of the images. Which schedule reaches the lowest training [loss](https://morrison-lab.github.io/pds/loss-risk.html#def-loss-function) on average?

> **NOTE:**
>
> *Solution 8*.
>
> Show code
>
> ``` python
> n_epochs, n_seeds = 10, 10
> steps_per_epoch = math.ceil(n_train / 32)
> total_steps = n_epochs * steps_per_epoch
> schedules = {
>     "constant": lambda step: 1.0,
>     "cosine decay": lambda step: warmup_cosine(step, 0, total_steps),
>     "warmup, then cosine decay": lambda step: warmup_cosine(
>         step, steps_per_epoch, total_steps
>     ),
> }
> schedule_losses = {}
> for name, factor in schedules.items():
>     runs = []
>     for seed in range(n_seeds):
>         mlp = make_mlp(seed)
>         sgd = torch.optim.SGD(mlp.parameters(), lr=0.2, momentum=0.9)
>         scheduler = torch.optim.lr_scheduler.LambdaLR(sgd, factor)
>         runs.append(train(mlp, sgd, n_epochs, 32, scheduler, seed))
>     schedule_losses[name] = np.array(runs)
> constant, cosine, warmed = schedule_losses.values()
> final = pd.DataFrame({
>     name: runs[:, -1] for name, runs in schedule_losses.items()
> })
> final_summary = final.agg(["mean", "min", "max"])
> print(final_summary.round(3).to_string())
> ```
>
>           constant  cosine decay  warmup, then cosine decay
>     mean     0.059         0.021                      0.019
>     min      0.015         0.017                      0.016
>     max      0.271         0.024                      0.022
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> > for (name, runs), marker in zip(schedule_losses.items(), ["o", "s", "^"]):
> >     mean_loss = runs.mean(axis=0)
> >     ax.semilogy(range(1, n_epochs + 1), mean_loss, marker=marker, label=name);
> > ax.set_xlabel("epoch");
> > ax.set_ylabel("mean training loss");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![Mean training loss on a log scale after each of 10 epochs, under three schedules. After the first epoch the run with warmup has the highest loss. Over the last epochs both runs with cosine decay fall well below the constant learning rate, and they end close together.](optimization_files/figure-html/unnamed-chunk-20-9.png)](optimization_files/figure-html/unnamed-chunk-20-9.png "Figure 5: Training loss of the digits MLP under three schedules of the learning rate, each averaged over the same 10 random seeds.")
> >
> > Figure 5: [Training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [loss](https://morrison-lab.github.io/pds/loss-risk.html#def-loss-function) of the digits [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) under three schedules of the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate), each averaged over the same 10 [random seeds](https://morrison-lab.github.io/sds/model-validation.html#def-random-seed).
>
> Both schedules with [cosine decay](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-cosine-decay) end well below the constant [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate): the mean final [loss](https://morrison-lab.github.io/pds/loss-risk.html#def-loss-function) is 0.021 with cosine decay alone and 0.019 with [warmup](#def-warmup) first, against 0.059 at the constant rate. The constant learning rate’s final loss also varies most from run to run, from 0.015 to 0.271. Each [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch)’s [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is a noisy [estimate](https://morrison-lab.github.io/sds/estimation.html#def-estimate) ([Solution 2](#sol-gradient-noise)), and a large learning rate turns that noise into large steps, so the loss keeps bouncing. Lowering the learning rate shrinks those steps near the end of [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training).
>
> The [warmup](#def-warmup) costs this small [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) some progress in the first [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch), and the two schedules with cosine decay end close together. The reasons for warmup in [Remark 3](#rem-why-warmup), large minibatches and [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam), do not apply to these runs.

# 5 Starting weights

## 5.1 The scale of the starting weights

> **NOTE:**
>
> **Exercise 9 (How the starting scale grows or shrinks)** Suppose the training images are pushed through 10 layers, each computing $\reluf{\mnnwt \vhidval}$ with [width](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width) 256 and no bias. Every weight is drawn independently from a normal distribution with mean 0 and standard deviation $\sigma$.
>
> How does the standard deviation of the values change from layer to layer, for $\sigma = 0.01$, for $\sigma = \sqrt{2 / n_{\text{in}}}$, where $n_{\text{in}}$ is the layer’s number of inputs, and for $\sigma = 0.2$?

> **NOTE:**
>
> *Solution 9*.
>
> Show code
>
> ``` python
> def layer_sds(scale, depth=10, width=256):
>     # The standard deviation of the pixels, then of the values after each layer.
>     # scale(n_in): the standard deviation of the weights, given n_in inputs.
>     torch.manual_seed(0)
>     h = x_train
>     sds = [h.std().item()]
>     for layer in range(depth):
>         n_in = h.shape[1]
>         weight = scale(n_in) * torch.randn(width, n_in)
>         h = torch.relu(h @ weight.T)
>         sds.append(h.std().item())
>     return sds
>
>
> init_sds = {
>     "0.2": layer_sds(lambda n_in: 0.2),
>     "square root of 2 / n_in": layer_sds(lambda n_in: math.sqrt(2 / n_in)),
>     "0.01": layer_sds(lambda n_in: 0.01),
> }
> large_sds, he_sds, small_sds = init_sds.values()
> for name, sds in init_sds.items():
>     print(f"{name}: {sds[0]:.2g} at the pixels, {sds[-1]:.2g} after 10 layers")
> ```
>
>     0.2: 0.38 at the pixels, 5.3e+02 after 10 layers
>     square root of 2 / n_in: 0.38 at the pixels, 0.3 after 10 layers
>     0.01: 0.38 at the pixels, 5.2e-11 after 10 layers
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> > for (name, sds), marker in zip(init_sds.items(), ["^", "o", "s"]):
> >     ax.semilogy(range(11), sds, marker=marker, label=name);
> > ax.set_xlabel("layer (0 = pixels)");
> > ax.set_ylabel("standard deviation of values");
> > ax.legend(title="sd of the weights");
> > plt.show()
> > ```
> >
> > [![Standard deviation of the values on a log scale against layer number, from the pixels at layer 0 to layer 10, for three scales of the starting weights. With standard deviation 0.01 the points fall along a nearly straight line, through ten orders of magnitude. With standard deviation 0.2 they rise along a nearly straight line, through about three. With the square root of 2 over the number of inputs they stay nearly level.](optimization_files/figure-html/unnamed-chunk-23-11.png)](optimization_files/figure-html/unnamed-chunk-23-11.png "Figure 6: Standard deviation of the values after each of 10 random ReLU layers,  for three standard deviations \sigma of the starting weights.")
> >
> > Figure 6: [Standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) of the values after each of 10 random [ReLU](../chapters/feedforward-networks.llms.md#def-relu) [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer), for three standard deviations $\sigma$ of the starting [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter).
>
> The pixels have [standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) 0.38. After 10 layers, $\sigma = 0.01$ leaves values with standard deviation about $10^{-10}$, $\sigma = 0.2$ gives about $10^{3}$, and $\sigma = \sqrt{2 / n_{\text{in}}}$ gives 0.30, close to where it started. Each layer multiplies the typical size of the values by about $\sigma \sqrt{n_{\text{in}} / 2}$: the weighted sum of $n_{\text{in}}$ values has variance proportional to $n_{\text{in}} \sigma^2$, and the [ReLU](../chapters/feedforward-networks.llms.md#def-relu) zeroes about half of the results. From the second layer on, $n_{\text{in}} = 256$, so that factor is about 0.11 for $\sigma = 0.01$ and 2.26 for $\sigma = 0.2$, the same at every layer. A constant factor per layer is a straight line on [Figure 6](#fig-init-scale)’s log scale. The factor is 1 for $\sigma^2 = 2 / n_{\text{in}}$, which is [He initialization](../chapters/training-deep-networks.llms.md#def-he-initialization) [\[8\]](#ref-he2015delving). Since [backpropagation](../chapters/backpropagation.llms.md#def-backpropagation) multiplies by the same weight matrices on the way back, the [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) shrink or grow layer by layer in the same way.

## 5.2 PyTorch’s default

> **NOTE:**
>
> **Exercise 10 (PyTorch’s starting weights)** `nn.Linear(n_in, n_out)` draws each weight independently and uniformly from the interval $\paren{-1 / \sqrt{n_{\text{in}}}, 1 / \sqrt{n_{\text{in}}}}$ [\[9\]](#ref-pytorch_linear). What is the variance of each weight?

> **NOTE:**
>
> *Solution 10*. A weight $\nnwt$ drawn [uniformly](https://morrison-lab.github.io/pds/random-variables.html#def-uniform) from $(-a, a)$ has mean 0, so its variance is
>
> $$\begin{aligned}
> \Var{\nnwt}
> &= \E{\nnwt^2}
> && \text{(the mean is 0)} \\
> &= \int_{-a}^{a} \nnwt^2 \frac{1}{2a} \, d\nnwt
> && \text{(the density is $\frac{1}{2a}$ on $(-a, a)$)} \\
> &= \frac{1}{2a} \cdot \frac{2 a^3}{3}
> && \text{(integrate $\nnwt^2$ from $-a$ to $a$)} \\
> &= \frac{a^2}{3},
> \end{aligned}
> \tag{1}$$
>
> so with $a = 1 / \sqrt{n_{\text{in}}}$ each weight has variance $1 / (3 n_{\text{in}})$.
>
> Show code
>
> ``` python
> _ = torch.manual_seed(0)
> layer = nn.Linear(256, 256)
> default_var_times_n = layer.weight.var().item() * 256
> print(default_var_times_n)
> ```
>
>     0.33143436908721924
>
> For `nn.Linear(256, 256)` the sample variance of the weights times 256 is 0.331, close to $\frac{1}{3}$. This variance is $\frac{1}{6}$ of [He initialization](../chapters/training-deep-networks.llms.md#def-he-initialization)’s $2 / n_{\text{in}}$, so by [Solution 9](#sol-init-scale) each [ReLU](../chapters/feedforward-networks.llms.md#def-relu) layer with PyTorch’s starting weights shrinks the values by a factor of about $1 / \sqrt{6}$. `nn.init.kaiming_normal_` gives a layer He initialization instead.

## 5.3 Training a deep network from two starts

> **NOTE:**
>
> **Exercise 11 (Training a deep network from two starts)** An [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) for the digits has 10 [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer)s of 256 [unit](../chapters/feedforward-networks.llms.md#def-unit)s. It is trained for 10 [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch)s on [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) of 32, with `torch.optim.SGD` at [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.03, once from PyTorch’s starting [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) and [biases](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-intercept-term), and once from [He initialization](../chapters/training-deep-networks.llms.md#def-he-initialization) with every bias at 0. Which run ends with the lower [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [loss](https://morrison-lab.github.io/pds/loss-risk.html#def-loss-function)?

> **NOTE:**
>
> *Solution 11*.
>
> Show code
>
> ``` python
> def deep_mlp(he, depth=10, width=256):
>     torch.manual_seed(1)
>     layers, n_in = [], 64
>     for layer in range(depth):
>         layers += [nn.Linear(n_in, width), nn.ReLU()]
>         n_in = width
>     layers.append(nn.Linear(width, 10))
>     mlp = nn.Sequential(*layers)
>     if he:
>         for layer in mlp:
>             if isinstance(layer, nn.Linear):
>                 _ = nn.init.kaiming_normal_(layer.weight)
>                 _ = nn.init.zeros_(layer.bias)
>     return mlp
>
>
> deep_losses, image_spread, deep_acc = {}, {}, {}
> for name, he in [("PyTorch's default", False), ("He initialization", True)]:
>     mlp = deep_mlp(he)
>     with torch.no_grad():
>         # mlp[:-1] is every layer but the output layer.
>         image_spread[name] = mlp[:-1](x_train).std(dim=0).mean().item()
>     sgd = torch.optim.SGD(mlp.parameters(), lr=0.03)
>     deep_losses[name] = train(mlp, sgd, 10, 32)
>     with torch.no_grad():
>         correct = mlp(x_test).argmax(dim=1) == y_test
>     deep_acc[name] = correct.float().mean().item()
> default_losses, he_losses = deep_losses.values()
> default_spread, he_spread = image_spread.values()
> default_acc, he_acc = deep_acc.values()
> deep_summary = pd.DataFrame({
>     "loss": {name: losses[-1] for name, losses in deep_losses.items()},
>     "test accuracy": deep_acc,
>     "spread at the start": image_spread,
> })
> print(deep_summary.map("{:.2g}".format).to_string())
> ```
>
>                          loss test accuracy spread at the start
>     PyTorch's default     2.3          0.09             2.1e-05
>     He initialization  0.0039          0.98                 0.1
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
> > for (name, losses), marker in zip(deep_losses.items(), ["o", "s"]):
> >     ax.semilogy(range(1, 11), losses, marker=marker, label=name);
> > ax.set_xlabel("epoch");
> > ax.set_ylabel("training loss");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![Training loss on a log scale after each of 10 epochs, for one deep network from two starts. From PyTorch's starting weights the loss is a flat line at about 2.3. From He initialization it falls, with some bumps, to less than a hundredth of that.](optimization_files/figure-html/unnamed-chunk-27-13.png)](optimization_files/figure-html/unnamed-chunk-27-13.png "Figure 7: Training loss of an MLP with 10 hidden layers of 256 units, from PyTorch’s starting weights and from He initialization.")
> >
> > Figure 7: [Training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [loss](https://morrison-lab.github.io/pds/loss-risk.html#def-loss-function) of an [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) with 10 [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer)s of 256 [unit](../chapters/feedforward-networks.llms.md#def-unit)s, from PyTorch’s starting [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) and from [He initialization](../chapters/training-deep-networks.llms.md#def-he-initialization).
>
> The run from [He initialization](../chapters/training-deep-networks.llms.md#def-he-initialization) ends with the smaller [loss](https://morrison-lab.github.io/pds/loss-risk.html#def-loss-function), 0.004, and 97.7% of the [test images](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) [classified](https://morrison-lab.github.io/lds/chapters/learning-with-and-without-labels.html#def-classification) correctly. The run from PyTorch’s [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) never leaves loss 2.30, which is $\logf{10}$, the loss of giving every digit [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $\frac{1}{10}$ ([feedforward networks chapter](../chapters/feedforward-networks.llms.md#sol-loss-at-start)).
>
> By [Solution 10](#sol-default-init), each [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) with PyTorch’s weights shrinks the values that depend on the image. Before [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training), one [unit](../chapters/feedforward-networks.llms.md#def-unit) of the last [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) has a [standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) over the training images of 2e-05 on average, against 0.1 from He initialization. So the [output layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-output-layer) starts with almost the same input for every image, and has almost nothing to tell the digits apart by. The two-layer [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) of `make_mlp()` also starts from PyTorch’s weights, but loses only one such factor.

## 5.4 Starting every weight at the same value

> **NOTE:**
>
> **Exercise 12 (Starting every weight at the same value)** Suppose every weight and bias of a fresh [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) is set to 0.1. It is then trained for 5 [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch)s on minibatches of 32, with `torch.optim.SGD` at [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.1. What happens to the 32 [units](../chapters/feedforward-networks.llms.md#def-unit) of its [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer)?

> **NOTE:**
>
> *Solution 12*.
>
> Show code
>
> ``` python
> constant_mlp = make_mlp()
> with torch.no_grad():
>     for p in constant_mlp.parameters():
>         _ = p.fill_(0.1)
> _ = train(constant_mlp, torch.optim.SGD(constant_mlp.parameters(), lr=0.1), 5, 32)
> first_weights = constant_mlp[0].weight
> largest_row_gap = (first_weights - first_weights[0]).abs().max().item()
> with torch.no_grad():
>     constant_acc = (constant_mlp(x_test).argmax(dim=1) == y_test).float().mean().item()
> print(largest_row_gap, constant_acc)
> ```
>
>     0.0 0.09380234777927399
>
> They stay identical: after training, the largest difference between any row of the first layer’s weight matrix and the first row is 0, so all 32 [unit](../chapters/feedforward-networks.llms.md#def-unit)s compute the same function of the pixels, and the network classifies only 9.4% of the test images correctly. [Unit](../chapters/feedforward-networks.llms.md#def-unit)s that start equal receive equal [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient), since each enters the output in the same way, so every step changes them equally. The network has, in effect, one hidden [unit](../chapters/feedforward-networks.llms.md#def-unit).

> **NOTE:**
>
> *Remark 4* (Random starting weights break the symmetry). Drawing the starting weights at random makes each [unit](../chapters/feedforward-networks.llms.md#def-unit) start as a different function, so the [unit](../chapters/feedforward-networks.llms.md#def-unit)s receive different [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) and can come to compute different functions [\[1, Sec. 8.4\]](#ref-goodfellow2016deep). The biases can start at 0, since the random weights already tell the [unit](../chapters/feedforward-networks.llms.md#def-unit)s apart. [Solution 9](#sol-init-scale) and [Solution 10](#sol-default-init) show how to choose the scale of the random weights.

## 5.5 Further reading

> **NOTE:**
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) covers minibatches, momentum, and Adam in chapter 6 [\[10, Ch. 6\]](#ref-prince2023understanding).
> - [Chapter 12](https://d2l.ai/chapter_optimization/index.html) of Zhang et al. [\[11\]](#ref-zhang2023dive) gives each optimizer its own section, with code, and ends with learning rate schedules.
> - *Deep Learning*’s [chapter 8](https://www.deeplearningbook.org/contents/optimization.html) covers minibatches, [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum), [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam), and starting weights for deep networks [\[1, Ch. 8\]](#ref-goodfellow2016deep).

# 6 References

\[1\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

\[2\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[3\]

PyTorch Contributors, “Torch.optim.SGD.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html>

\[4\]

PyTorch Contributors, “Torch.optim.Adam.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html>

\[5\]

D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in *3rd international conference on learning representations*, 2015. doi: [10.48550/arXiv.1412.6980](https://doi.org/10.48550/arXiv.1412.6980).

\[6\]

P. Goyal *et al.*, “Accurate, large minibatch SGD: Training ImageNet in 1 hour.” 2017. doi: [10.48550/arXiv.1706.02677](https://doi.org/10.48550/arXiv.1706.02677).

\[7\]

L. Liu *et al.*, “On the variance of the adaptive learning rate and beyond,” in *International conference on learning representations*, 2020. Available: <https://arxiv.org/abs/1908.03265>

\[8\]

K. He, X. Zhang, S. Ren, and J. Sun, “Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification,” in *Proceedings of the IEEE international conference on computer vision*, 2015, pp. 1026–1034. Available: <https://arxiv.org/abs/1502.01852>

\[9\]

PyTorch Contributors, “Torch.nn.Linear.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html>

\[10\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[11\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

Back to top
