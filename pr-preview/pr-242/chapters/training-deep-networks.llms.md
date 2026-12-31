# Training Deep Networks

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-31

> **NOTE:**
>
> Converted from the “Training deep networks” part of Brian Hutchinson’s Fall 2025 lecture notes for DATA 471/571: the sections on [exploding gradients](#def-exploding-gradient), choosing the hidden non-linearity and [residual connections](#def-residual-connection), and the remark on shattered [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient), with measurements and [He initialization](#def-he-initialization) added. The section on gradients with respect to the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) comes from Logan Sizemore’s Spring 2025 lecture on [backpropagation](../chapters/backpropagation.llms.md#def-backpropagation).
>
> We computed every number in the solutions rather than quoting it.

[Backpropagation](https://morrison-lab.github.io/lds/chapters/backpropagation.html) in the DATA 571 notes computes the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)’s [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) one [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) at a time, from the output down. This chapter asks what that recursion does to the gradient in a [deep](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) network, and works through the fixes.

This chapter keeps the [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) [shape](../chapters/pytorch-basics.llms.md#def-shape) of the [DATA 571 notes](https://morrison-lab.github.io/lds/), so that its formulas match the ones they derive: $\mnnwtof{k}$ has one [column](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-column) per [unit](../chapters/feedforward-networks.llms.md#def-unit) of layer $k$, one [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) per [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) to the layer, and a first row that holds the [biases](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-offset). The remark [Writing a layer](../chapters/feedforward-networks.llms.md#rem-layer-notation) gives the other shape, which the other chapters use for a layer.

# 1 What depth costs

The arithmetic stays linear in the [parameter](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) count however [deep](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) is, which makes [depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) look free. It is not.

The recursion multiplies $\vbackerr$ by a [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) of the [activation function](../chapters/feedforward-networks.llms.md#def-activation-function) at every [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) it passes, and the logistic [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function)’s derivative is never larger than $1/4$. Over ten layers that is a factor of $10^{-6}$. This shrinkage is a large part of why networks deeper than two or three layers resisted [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) from the 1980s until the late 2000s, when better initialization, [unsupervised](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-unsupervised) pre-training and then the [rectified linear unit](../chapters/feedforward-networks.llms.md#def-relu) ([ReLU](../chapters/feedforward-networks.llms.md#def-relu)) each addressed one part of it.

# 2 Measuring it

The bound of [Section 1](#sec-depth-cost) is for the worst case. Whether it matters in practice is a question about real initialized [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network), so we measure it on $200$ [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) networks with $10$ [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) of $20$ [units](../chapters/feedforward-networks.llms.md#def-unit), $20$ [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) and $3$ [classes](https://morrison-lab.github.io/sds/classification.html#def-class), each [weight](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) drawn from $\ndist{0, 1/(\text{fan-in} + 1)}$, each fed one standard [normal](https://morrison-lab.github.io/pds/random-variables.html#def-normal) input against one uniformly chosen one-hot [target](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable) under [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) and [cross-entropy](https://morrison-lab.github.io/pds/entropy.html#def-cross-entropy). We report the [Frobenius norm](https://morrison-lab.github.io/lads/linear-algebra-trace.html#def-frobenius-norm) of $\derivf{\loss}{\mnnwtof{k}}$, averaged over the $200$ networks, together with the geometric [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) of the ratios between consecutive [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer).

Replacing the sigmoid with $\max(a, 0)$ gives the [ReLU](../chapters/feedforward-networks.llms.md#def-relu) figures of [Exercise 14](#exr-relu-fix).

``` python
import numpy as np

K, L, D, C, N = 10, 20, 20, 3, 200
rng = np.random.default_rng(0)
widths = [D] + [L] * K + [C]
norms = np.zeros(K + 1)

for _ in range(N):
    W = [rng.normal(0, 1 / np.sqrt(widths[k] + 1), (widths[k] + 1, widths[k + 1]))
         for k in range(K + 1)]
    post = [np.concatenate(([1.0], rng.normal(0, 1, D)))]
    pre = []
    for k in range(K + 1):
        a = W[k].T @ post[k]
        pre.append(a)
        if k < K:
            post.append(np.concatenate(([1.0], 1 / (1 + np.exp(-a)))))

    e = np.exp(pre[K] - pre[K].max())
    t = np.zeros(C)
    t[rng.integers(C)] = 1.0
    d = e / e.sum() - t

    for k in range(K, -1, -1):
        norms[k] += np.linalg.norm(np.outer(post[k], d))
        if k > 0:
            h = post[k][1:]
            d = (W[k][1:, :] @ d) * h * (1 - h)

norms /= N
r = norms[1:] / norms[:-1]
print(f"layer 1 {norms[0]:.2e}")
```

    layer 1 1.11e-06

``` python
print(f"output  {norms[K]:.2f}")
```

    output  2.12

``` python
print(f"ratio   {norms[0] / norms[K]:.1e}")
```

    ratio   5.2e-07

``` python
print(f"geomean {np.exp(np.mean(np.log(r))):.2f}")
```

    geomean 4.25

Show code

``` python
# The Python measurement above as a function of the activation and its
# derivative, so the exercises below can rerun it with another activation.
# Run with the sigmoid it reproduces the norms above (checked below).
def measure(act, dact, K=10, L=20, D=20, C=3, N=200, seed=0):
    rng = np.random.default_rng(seed)
    widths = [D] + [L] * K + [C]
    norms = np.zeros(K + 1)
    for _ in range(N):
        W = [rng.normal(0, 1 / np.sqrt(widths[k] + 1),
                        (widths[k] + 1, widths[k + 1]))
             for k in range(K + 1)]
        post = [np.concatenate(([1.0], rng.normal(0, 1, D)))]
        pre = []
        for k in range(K + 1):
            a = W[k].T @ post[k]
            pre.append(a)
            if k < K:
                post.append(np.concatenate(([1.0], act(a))))
        e = np.exp(pre[K] - pre[K].max())
        t = np.zeros(C)
        t[rng.integers(C)] = 1.0
        d = e / e.sum() - t
        for k in range(K, -1, -1):
            norms[k] += np.linalg.norm(np.outer(post[k], d))
            if k > 0:
                h = post[k][1:]
                d = (W[k][1:, :] @ d) * dact(h)
    return norms / N

sigmoid_norms = measure(lambda a: 1 / (1 + np.exp(-a)), lambda h: h * (1 - h))
```

> **NOTE:**
>
> Show code
>
> ``` python
> # The norms are the measurement above,
> # so the figure shows the numbers the prose quotes.
> import matplotlib.pyplot as plt
>
> layers = np.arange(1, len(norms) + 1)
> fig, ax = plt.subplots()
> ax.plot(layers, norms, marker="o", color="#1f77b4");
> ax.set_yscale("log");
> ax.set_xticks(layers);
> ax.set_xlabel("layer (1 = nearest the input)");
> ax.set_ylabel("average gradient norm (log scale)");
> fig.tight_layout();
> ```
>
> [![Line plot of average gradient norm against layer number on a logarithmic vertical axis. The norm rises steadily from the layer nearest the input to the output layer, so on the log axis the points form a nearly straight line rising to the right, spanning many orders of magnitude. ](training-deep-networks_files/figure-html/gradient-norms-plot-1.png)](training-deep-networks_files/figure-html/gradient-norms-plot-1.png "Figure 1: Frobenius norm of the gradient of the loss with respect to each layer’s weights, averaged over the 200 sigmoid networks of the measurement, from the layer nearest the input to the output layer. The vertical axis is logarithmic.")
>
> Figure 1: [Frobenius norm](https://morrison-lab.github.io/lads/linear-algebra-trace.html#def-frobenius-norm) of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) with respect to each [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter), averaged over the 200 [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) of the measurement, from the layer nearest the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) to the [output layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-output-layer). The vertical axis is logarithmic.

> **NOTE:**
>
> **Exercise 1 (Find out what the recursion does to the size of a gradient)** The [deep-recursion exercise](https://morrison-lab.github.io/lds/chapters/backpropagation.html#exr-deep-recursion) of the DATA 571 notes says [depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) costs no extra arithmetic. It says nothing about whether the numbers coming back are useful when they arrive.
>
> Unroll the recursion from the output down to [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $1$:
>
> $$\vbackerr^{(1)}
>   = \sb{ \prod_{k=2}^{K+1} \text{(a matrix, then an elementwise } f'
>     \text{)} } \vbackerr^{(K+1)}.$$
>
> Write that product out in full, as an alternating chain of [matrices](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) $\mnnwtof{k}_{1:L_{k-1},:}$ and [diagonal matrices](https://morrison-lab.github.io/lads/linear-algebra-special-matrices.html#def-diagonal-matrix) holding $f'(\va^{(k)})$.

> **NOTE:**
>
> *Solution 1*. Writing $F^{(k)} = \diagf{f'(\va^{(k)})}$,
>
> $$\vbackerr^{(1)} = F^{(1)} \paren{\mnnwtof{2}_{1:L,:}}
>   F^{(2)} \paren{\mnnwtof{3}_{1:L,:}} \cdots
>   F^{(K)} \paren{\mnnwtof{K+1}_{1:L,:}} \vbackerr^{(K+1)}. \tag{1}$$

> **NOTE:**
>
> **Exercise 2 (Find out what the recursion does to the size of a gradient (part 1b))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> How many factors of $f'$ does $\vbackerr^{(1)}$ carry in the product of [Exercise 1](#exr-vanishing-gradient)?

> **NOTE:**
>
> *Solution 2*. In [Solution 1](#sol-vanishing-gradient), $\vbackerr^{(1)}$ carries $K$ factors of $f'$ — one per [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) it has passed through. The count is the whole story: every one of them is a number no larger than $\sigmoid$’s maximum [slope](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-slope).

> **NOTE:**
>
> **Exercise 3 (Find out what the recursion does to the size of a gradient (part 2))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> For $f = \sigmoid$, [part 6 of the hidden-gradient exercise](https://morrison-lab.github.io/lds/chapters/backpropagation.html#exr-hidden-gradient-part6) of the DATA 571 notes gives $\sigmoid'(a) = \hidval(1-\hidval)$. Give its maximum over all $a$.

> **NOTE:**
>
> *Solution 3*. $\sigmoid'(a) = \hidval(1-\hidval)$ with $\hidval \in (0,1)$, maximized at $\hidval = 1/2$:
>
> $$\begin{aligned}
> \max_a \sigmoid'(a)
> &= \tfrac12 \times \tfrac12 \\
> &= \tfrac14.
> \end{aligned}$$

> **NOTE:**
>
> **Exercise 4 (Find out what the recursion does to the size of a gradient (part 2b))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> Deduce from your answer to [Exercise 3](#exr-vanishing-gradient-part2) a bound on how much each [activation](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-activation) factor can multiply the size of $\vbackerr$ by.

> **NOTE:**
>
> *Solution 4*. From the maximum in [Solution 3](#sol-vanishing-gradient-part2), each [activation](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-activation) factor therefore multiplies the size of $\vbackerr$ by at most $1/4$, and by less than that whenever any [unit](../chapters/feedforward-networks.llms.md#def-unit) is away from the middle of its [range](https://morrison-lab.github.io/mcs/chapters/functions.html#def-range).

> **NOTE:**
>
> **Exercise 5 (Find out what the recursion does to the size of a gradient (part 3))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> Ignoring the [weight](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) [matrices](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) for a moment, evaluate the bound of [Solution 4](#sol-vanishing-gradient-part2b), with the $K$ factors of $f'$ of [Solution 2](#sol-vanishing-gradient-part1b), for $K = 2, 5, 10$ and $20$ [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer).

> **NOTE:**
>
> *Solution 5*. At best, the product shrinks by $4^{-K}$:
>
> > **NOTE:**
> >
> > | $K$  | $4^{-K}$              |
> > |------|-----------------------|
> > | $2$  | $6.25 \times 10^{-2}$ |
> > | $5$  | $9.8 \times 10^{-4}$  |
> > | $10$ | $9.5 \times 10^{-7}$  |
> > | $20$ | $9.1 \times 10^{-13}$ |
> >
> > Table 1: The best-case factor for four numbers of [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $K$.

> **NOTE:**
>
> **Exercise 6 (Find out what the recursion does to the size of a gradient (part 3b))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> State plainly what the bound of [Exercise 5](#exr-vanishing-gradient-part3) says about the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) reaching [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $1$ of a twenty-layer [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network).

> **NOTE:**
>
> *Solution 6*. From the table of [Solution 5](#sol-vanishing-gradient-part3), at twenty [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) reaching layer $1$ is smaller than the one at the output by twelve orders of magnitude **in the most favorable case available** — every [unit](../chapters/feedforward-networks.llms.md#def-unit) sitting exactly at $\hidval = 1/2$, which is also the case where the units are carrying the least information. In double [precision](https://morrison-lab.github.io/lds/chapters/metrics.html#def-precision) it is not yet zero; in the single precision used for [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training), and against the [noise](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-noise) of a stochastic gradient, it is effectively zero.

> **NOTE:**
>
> **Exercise 7 (Find out what the recursion does to the size of a gradient (part 4))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> The bound is worst-case only if the [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) do nothing. Say what a weight [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) could do to push in the opposite [direction](https://morrison-lab.github.io/vcods/vector-calculus-gradients.html#def-direction).

> **NOTE:**
>
> *Solution 7*. Large [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter). $\mnnwtof{k+1}$ can multiply $\vbackerr$ up, and with entries large enough it can exceed the factor of $1/4$.

> **NOTE:**
>
> **Exercise 8 (Find out what the recursion does to the size of a gradient (part 4b))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> Say why the remedy of [Exercise 7](#exr-vanishing-gradient-part4) conflicts with [part 6c of the hidden-gradient exercise](https://morrison-lab.github.io/lds/chapters/backpropagation.html#exr-hidden-gradient-part6c) of the DATA 571 notes in the other [direction](https://morrison-lab.github.io/vcods/vector-calculus-gradients.html#def-direction).

> **NOTE:**
>
> *Solution 8*. The large [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) of [Solution 7](#sol-vanishing-gradient-part4) also drive the [pre-activations](../chapters/feedforward-networks.llms.md#def-pre-activation) $\va^{(k)}$ to large magnitudes on the forward pass, which is precisely where $\sigmoid'$ collapses: $\sigmoid'(4) = 0.018$, $\sigmoid'(6) = 0.0025$. So the remedy makes the problem worse, and by more than it helps.

> **NOTE:**
>
> **Exercise 9 (Find out what the recursion does to the size of a gradient (part 4c))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> When the [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) are small, follow a signal forward through the chain rather than a [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) backward, and say what reaches the output.

> **NOTE:**
>
> *Solution 9*. Small [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), the other extreme from [Solution 7](#sol-vanishing-gradient-part4), fail the other way, and the failure is on the forward pass rather than the backward one. A [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) with small entries shrinks $\va^{(k)}$ towards $0$, where $\sigmoid$ is close to [affine](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-map) and every [unit](../chapters/feedforward-networks.llms.md#def-unit) reports very nearly $1/2$ whatever its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) was. After ten such [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) has compressed the [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) into a small neighborhood of one point, so the output carries almost no information about $\vx$ — and there is nothing useful for the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) to be large *about*. The signal shrinks to nothing going forward, where large weights ([Solution 8](#sol-vanishing-gradient-part4b)) shrink the gradient to nothing coming back.
>
> The two failure modes are the same phenomenon seen from each end, which is why no choice of scale for a [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) network escapes it — there is a best [range of](https://morrison-lab.github.io/mcs/chapters/functions.html#def-range) scales, it is narrow, and [depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) narrows it.

> **NOTE:**
>
> **Exercise 10 (Find out what the recursion does to the size of a gradient (part 5))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> [Section 2](#sec-vanishing-experiment) measures exactly this shrinkage, on $200$ freshly initialized [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) with $10$ [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) of $20$ [units](../chapters/feedforward-networks.llms.md#def-unit), $20$ [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input)s and $3$ [classes](https://morrison-lab.github.io/sds/classification.html#def-class). Averaged over the $200$, the [Frobenius norm](https://morrison-lab.github.io/lads/linear-algebra-trace.html#def-frobenius-norm) of $\derivf{\loss}{\mnnwtof{k}}$ runs from $1.11 \times 10^{-6}$ at layer $1$ to $2.12$ at the output — a ratio of $5.2 \times 10^{-7}$ — and the ratio between consecutive layers has geometric [mean](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) $4.25$.
>
> Say which of those numbers is the $1/4$ of [Exercise 3](#exr-vanishing-gradient-part2) reappearing.

> **NOTE:**
>
> *Solution 10*. The geometric [mean](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) of $4.25$ is the $1/4$ of [Solution 3](#sol-vanishing-gradient-part2) reappearing, almost exactly: the bound said each [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) costs at most a factor of four, and freshly initialized [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) lose very nearly that full factor. The end-to-end ratio $5.2 \times 10^{-7}$ adds no evidence of its own: the ten consecutive ratios multiply to it, so it is exactly the geometric mean to the power $-10$. The evidence is the geometric mean itself, which is within 6% of the factor of four the bound allows, so nothing else has a significant effect — the [weight](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) [matrices](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) are neither restoring the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) nor making it much worse.

> **NOTE:**
>
> **Exercise 11 (Find out what the recursion does to the size of a gradient (part 5b))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> Given [Solution 10](#sol-vanishing-gradient-part5), say which [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) move when [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) such a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network).

> **NOTE:**
>
> *Solution 11*. In the measurement of [Solution 10](#sol-vanishing-gradient-part5), [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) such a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) moves the last [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) or two and leaves the rest where initialization put them.

> **NOTE:**
>
> **Exercise 12 (Find out what the recursion does to the size of a gradient (part 5c))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> Given [Solution 11](#sol-vanishing-gradient-part5b), say what the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) effectively becomes.

> **NOTE:**
>
> *Solution 12*. Since only the last [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) or two move ([Solution 11](#sol-vanishing-gradient-part5b)), the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) is in effect **a [random](https://morrison-lab.github.io/pds/notation.html#def-random) [feature map](https://morrison-lab.github.io/lds/chapters/feature-expansion.html#def-feature-expansion) with a trained [classifier](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-classification) on top**: whatever the early layers compute, they compute it by accident, and the only thing being [fitted](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-fitted-model) is the last [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix). That last matrix is a real [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model). [Fitting](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) a linear (strictly, [affine](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-map)) classifier on top of a fixed random map is a method in its own right, and one with theory behind it — Rahimi and Recht’s random [features](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature), published in 2007, are the best-known version. But it is not the [deep](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) network anyone intended to [train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training), and ten [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) layers are a very expensive way to draw random features.

> **NOTE:**
>
> **Exercise 13 (Find out what the recursion does to the size of a gradient (part 6))** Use the setup of [Exercise 1](#exr-vanishing-gradient).
>
> Does making the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) larger fix it? Answer for the early [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) and the late layers separately.

> **NOTE:**
>
> *Solution 13*. No, and it fails in both [directions](https://morrison-lab.github.io/vcods/vector-calculus-gradients.html#def-direction) at once.
>
> A [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) large enough to move the early [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) is $10^{6}$ times too large for the last layer, which will diverge immediately. A learning rate that keeps the last layer stable leaves the early layers unchanged. There is no single number that serves both. Fixing that needs either a per-layer [step size](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) — the direction the adaptive optimizers of [gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#exr-condition-number) take — or an [activation function](../chapters/feedforward-networks.llms.md#def-activation-function) that does not shrink the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at all. [Exercise 14](#exr-relu-fix) takes the second route.

The diagnosis names the cause precisely enough to suggest a remedy: if $\max_a f'(a)$ is small, use a function whose [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is not.

> **NOTE:**
>
> **Exercise 14 (Change the activation function and see what moves)** [Exercise 1](#exr-vanishing-gradient) traced the problem to a single number: the largest value $\sigmoid'$ can take. That number suggests a simple fix — use an [activation function](../chapters/feedforward-networks.llms.md#def-activation-function) whose [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is not small.
>
> The [rectified linear unit (ReLU)](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-relu) activation function is
>
> $$f(a) = \max(a, 0).$$
>
> Give $f'(a)$.

> **NOTE:**
>
> *Solution 14*. $$f'(a) = \begin{cases} 1 & a > 0 \\ 0 & a < 0. \end{cases}$$

> **NOTE:**
>
> **Exercise 15 (Change the activation function and see what moves (part 1b))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> Say what happens to the [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) $f'$ that [Exercise 14](#exr-relu-fix) asks for at $a = 0$.

> **NOTE:**
>
> *Solution 15*. At $a = 0$ the function of [Solution 14](#sol-relu-fix) is not [differentiable](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-differentiable): the left [slope](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-slope) is $0$ and the right slope is $1$. Implementations pick one by convention, usually $0$. This ambiguity is less troubling than it sounds — the set of [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) for which any [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) falls exactly on $0$ has [measure zero](https://morrison-lab.github.io/mds/measures-measure-spaces.html#def-measure-zero) — but it is worth knowing that the “[gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient)” your library returns is a **subgradient**, and that the convergence guarantees of [gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#exr-error-recursion) were not written for it.

> **NOTE:**
>
> **Exercise 16 (Change the activation function and see what moves (part 2))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> Substitute your answer into the unrolled product of [Exercise 1](#exr-vanishing-gradient). What does each [activation](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-activation) factor do to the size of $\vbackerr$ now?

> **NOTE:**
>
> *Solution 16*. Each factor is now $1$ or $0$: the [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) either passes through unchanged or is switched off entirely.

> **NOTE:**
>
> **Exercise 17 (Change the activation function and see what moves (part 2b))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> What replaces the $4^{-K}$ bound, given what each [activation](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-activation) factor does in [Exercise 16](#exr-relu-fix-part2)?

> **NOTE:**
>
> *Solution 17*. From the factors of [Solution 16](#sol-relu-fix-part2), the product of $K$ factors is therefore $1$ along any path whose [units](../chapters/feedforward-networks.llms.md#def-unit) are all active, rather than $4^{-K}$. There is no shrinkage bound to replace it, because there is no shrinkage: the [activation function](../chapters/feedforward-networks.llms.md#def-activation-function) selects which paths carry [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) and does not attenuate the gradient on the paths it selects.

> **NOTE:**
>
> **Exercise 18 (Change the activation function and see what moves (part 3))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> Repeating [Section 2](#sec-vanishing-experiment) with [ReLU](../chapters/feedforward-networks.llms.md#def-relu) in place of $\sigmoid$ gives a first-to-last [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) ratio of $5.6 \times 10^{-2}$ where the [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) gave $5.2 \times 10^{-7}$, and a geometric-mean per-layer ratio of $1.33$ against $4.25$. Say which of those four numbers is the one the fix was aimed at.

> **NOTE:**
>
> *Solution 18*. The [ReLU](../chapters/feedforward-networks.llms.md#def-relu) measurement is the Python one with the [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function)’s two [functions](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) swapped for ReLU’s:
>
> Show code
>
> ``` python
> # ReLU in place of the sigmoid: max(a, 0), with derivative [h > 0].
> # Where it runs, before "Change the activation function and see what moves",
> # this line is hidden, because it gives away part 1 of that exercise, and the
> # exercise quotes its result, so it cannot run later. Its solution shows it.
> relu_norms = measure(lambda a: np.maximum(a, 0), lambda h: (h > 0) * 1.0)
> ```
>
> The fix was aimed at the **per-layer ratio**: $4.25$ was the $1/4$ of $\sigmoid'$ made visible, and $1.33$ is the ratio once that factor is gone.

> **NOTE:**
>
> **Exercise 19 (Change the activation function and see what moves (part 3b))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> Say whether the remaining decay is the same phenomenon as the one the fix of [Exercise 18](#exr-relu-fix-part3) was aimed at.

> **NOTE:**
>
> *Solution 19*. Compared with the number singled out in [Solution 18](#sol-relu-fix-part3), the remaining decay is a different phenomenon. It comes from the [weight](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) [matrices](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) and from the [units](../chapters/feedforward-networks.llms.md#def-unit) that happen to be inactive on a given [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input), not from an upper limit on $f'$ — so it depends on the initialization scale and can be tuned, where the [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function)’s $1/4$ could not be. Over ten [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) the difference is $5.6 \times 10^{-2}$ against $5.2 \times 10^{-7}$: five orders of magnitude, from one change to one function.

> **NOTE:**
>
> **Exercise 20 (Change the activation function and see what moves (part 4))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> The fix has a cost. Consider a [unit](../chapters/feedforward-networks.llms.md#def-unit) whose [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) is negative for **every** [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) example. What is its [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient)?

> **NOTE:**
>
> *Solution 20*. A dead [unit](../chapters/feedforward-networks.llms.md#def-unit)’s [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is zero, because $f'(a) = 0$ for every example, so $\backerr^{\,a}_j = 0$ and none of the [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) feeding it move.

> **NOTE:**
>
> **Exercise 21 (Change the activation function and see what moves (part 4b))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> What will the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of the [unit](../chapters/feedforward-networks.llms.md#def-unit) in [Exercise 20](#exr-relu-fix-part4) be at the next step?

> **NOTE:**
>
> *Solution 21*. Since the [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) feeding the [unit](../chapters/feedforward-networks.llms.md#def-unit) do not move ([Solution 20](#sol-relu-fix-part4)), the [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) is negative for every example at the next step too, and at every step after that, so the [gradient vanishes](../chapters/backpropagation.llms.md#def-vanishing-gradient) again each time.

> **NOTE:**
>
> **Exercise 22 (Change the activation function and see what moves (part 4c))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> What have you lost with the [unit](../chapters/feedforward-networks.llms.md#def-unit) of [Exercise 20](#exr-relu-fix-part4)?

> **NOTE:**
>
> *Solution 22*. The [unit](../chapters/feedforward-networks.llms.md#def-unit) of [Solution 20](#sol-relu-fix-part4) is **dead**: it has no output and no prospect of recovering one, and it will consume memory and arithmetic for the rest of [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) without contributing anything. You have lost the guarantee, which the [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) did give, that every [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) receives some [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) from every example. The leaky variants — $f(a) = \max(a, \leak a)$ for a small $\leak > 0$, which Maas, Hannun and Ng introduced in 2013 — exist for exactly this reason: a negative [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) still passes a small gradient, so no unit can be permanently stuck. They give up the exact zeros that make [ReLU](../chapters/feedforward-networks.llms.md#def-relu) fast.

> **NOTE:**
>
> **Exercise 23 (Change the activation function and see what moves (part 5))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> [ReLU](../chapters/feedforward-networks.llms.md#def-relu) is linear on each side of the origin, and [the neural networks chapter](https://morrison-lab.github.io/lds/chapters/neural-nets.html#exr-why-nonlinear) showed that a linear $f$ collapses the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) to a single [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix). Explain why this argument does not apply.

> **NOTE:**
>
> *Solution 23*. Because [ReLU](../chapters/feedforward-networks.llms.md#def-relu) is piecewise linear rather than linear. [The neural networks chapter](https://morrison-lab.github.io/lds/chapters/neural-nets.html#exr-why-nonlinear)’s collapse needed one [affine map](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-map) valid everywhere. ReLU gives a different affine map on each side of the [hyperplane](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-hyperplane) $\dprod{\vnnwt_j}{\vx} = 0$, and with $L$ [units](../chapters/feedforward-networks.llms.md#def-unit) the [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) can cut the plane into as many as $1 + L + \binom{L}{2}$ pieces, with a different [affine function](https://morrison-lab.github.io/lads/linear-algebra-linear-maps.html#def-affine-map) on each.

> **NOTE:**
>
> **Exercise 24 (Change the activation function and see what moves (part 5b))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> Check your explanation of [Exercise 23](#exr-relu-fix-part5) by building the exclusive-or (XOR) function from two [ReLU units](../chapters/feedforward-networks.llms.md#def-relu).

> **NOTE:**
>
> *Solution 24*. Following the explanation of [Solution 23](#sol-relu-fix-part5), XOR in two [units](../chapters/feedforward-networks.llms.md#def-unit), on binary [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input):
>
> $$\hidvalof{1} = \max(x_1 + x_2,\; 0), \qquad
>   \hidvalof{2} = \max(x_1 + x_2 - 1,\; 0), \qquad
>   y = \hidvalof{1} - 2\hidvalof{2}.$$
>
> > **NOTE:**
> >
> > | $x_1$ | $x_2$ | $\hidvalof{1}$ | $\hidvalof{2}$ | $y$ | XOR |
> > |-------|-------|----------------|----------------|-----|-----|
> > | $0$   | $0$   | $0$            | $0$            | $0$ | $0$ |
> > | $0$   | $1$   | $1$            | $0$            | $1$ | $1$ |
> > | $1$   | $0$   | $1$            | $0$            | $1$ | $1$ |
> > | $1$   | $1$   | $2$            | $1$            | $0$ | $0$ |
> >
> > Table 2: The four corners of XOR, with the two hidden units and the output.
>
> Both hidden units see the same quantity $x_1 + x_2$ and differ only in their [bias](https://morrison-lab.github.io/sds/estimation.html#def-bias); the second one switches on only when both inputs are, and subtracting twice it turns the ramp back down.

> **NOTE:**
>
> **Exercise 25 (Change the activation function and see what moves (part 6))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> The construction in [Exercise 24](#exr-relu-fix-part5b) is exact, where the [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) version in [the neural networks chapter](https://morrison-lab.github.io/lds/chapters/neural-nets.html#exr-xor-network) was only accurate to about $4.5 \times 10^{-5}$. Say which property of [ReLU](../chapters/feedforward-networks.llms.md#def-relu) gives that accuracy.

> **NOTE:**
>
> *Solution 25*. Exactness comes from [ReLU](../chapters/feedforward-networks.llms.md#def-relu) being **unbounded above and exactly zero below**. The [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) can only approach $0$ and $1$ asymptotically, so its logic [gates](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-gate) are always off by about $\sigmoid(-10) = 4.5 \times 10^{-5}$ at each [unit](../chapters/feedforward-networks.llms.md#def-unit), and no choice of finite [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) removes that fixed error. The error does not grow with [depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) — weights of $\pm 20$ push each [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) about $10$ away from the boundary, so every stage re-sharpens its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) and the final output of the sigmoid [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) is off by $4.5440 \times 10^{-5}$ against the $4.5398 \times 10^{-5}$ of a single unit. The error has a fixed size, and the ReLU construction has none.

> **NOTE:**
>
> **Exercise 26 (Change the activation function and see what moves (part 6b))** Use the setup of [Exercise 14](#exr-relu-fix).
>
> Say what [ReLU](../chapters/feedforward-networks.llms.md#def-relu) gives up in exchange for the property of [Exercise 25](#exr-relu-fix-part6).

> **NOTE:**
>
> *Solution 26*. For the property of [Solution 25](#sol-relu-fix-part6), [ReLU](../chapters/feedforward-networks.llms.md#def-relu) gives up the probabilistic reading. A [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) output is in $(0,1)$ and we can report it as a [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability). A ReLU output is any non-negative number and [means](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) nothing on its own. So we use ReLU for [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) and the [output layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-output-layer) keeps $g$ = [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) or $g$ = $\sigmoid$: the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) computes in unbounded [units](../chapters/feedforward-networks.llms.md#def-unit) and converts to probabilities once, at the end.

> **NOTE:**
>
> GeeksforGeeks explains:
>
> - [vanishing and exploding gradients](https://www.geeksforgeeks.org/deep-learning/vanishing-and-exploding-gradients-problems-in-deep-learning/) [\[1\]](#ref-gfg2026vanishing)
> - [the ReLU activation function](https://www.geeksforgeeks.org/deep-learning/relu-activation-function-in-deep-learning/) [\[2\]](#ref-gfg2026relu)

# 3 Exploding gradients

[ReLU](../chapters/feedforward-networks.llms.md#def-relu) took away the $1/4$ cap on each factor of $f'$. The [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) now decide each factor’s size.

> **NOTE:**
>
> **Exercise 27 (Turn the weights up)** [Exercise 14](#exr-relu-fix) replaced a factor of $f'$ that was at most $1/4$ with one that is $0$ or $1$. That leaves the [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) alone to set how much each [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) of the chain in the [vanishing-gradient](../chapters/backpropagation.llms.md#def-vanishing-gradient) exercise ([Exercise 1](#exr-vanishing-gradient)) multiplies a vector by, and nothing stops that from being more than one.
>
> Draw every weight of layer $k$ from $\ndist{0, s^2 / (L_{k-1} + 1)}$, with [ReLU units](../chapters/feedforward-networks.llms.md#def-relu) throughout. The measurement of [Section 2](#sec-vanishing-experiment) used $s = 1$.
>
> Take a layer with [input](https://morrison-lab.github.io/mcs/chapters/functions.html#def-argument) $\vhidval$, ignore its [bias](https://morrison-lab.github.io/sds/estimation.html#def-bias), and let $n$ denote its fan-in. Give the [mean](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) of one [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) $a_j$.

> **NOTE:**
>
> *Solution 27*. Without the [bias](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-intercept-term), $a_j = \sumin \nnwt_{ij} \hidvalof{i}$, a sum of [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) terms with [mean](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) $0$, so $\Ep[a_j] = 0$.

> **NOTE:**
>
> **Exercise 28 (Turn the weights up (part 1f))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> Give the [variance of](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) the [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) $a_j$ of [Exercise 27](#exr-exploding-gradient).

> **NOTE:**
>
> *Solution 28*. In [Solution 27](#sol-exploding-gradient), the [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) are [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) with [mean](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) $0$. Taking the weight [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) as $s^2/n$ (the $+1$ added to the fan-in is for the [bias](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-intercept-term), set aside here),
>
> $$\begin{aligned}
> \Var{a_j}
> &= \frac{s^2}{n} \sumin \hidvalof{i}^2 \\
> &= \frac{s^2\norm{\vhidval}^2}{n}.
> \end{aligned}$$

> **NOTE:**
>
> **Exercise 29 (Turn the weights up (part 1b))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> Say what [ReLU](../chapters/feedforward-networks.llms.md#def-relu) does to the [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) $a_j$ of [Exercise 27](#exr-exploding-gradient).

> **NOTE:**
>
> *Solution 29*. [ReLU](../chapters/feedforward-networks.llms.md#def-relu) keeps the $a_j$ of [Solution 27](#sol-exploding-gradient) when it is positive and replaces it with $0$ otherwise. Since $a_j$ is symmetric about $0$, that keeps half the [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) square $s^2\norm{\vhidval}^2 / n$ of [Solution 28](#sol-exploding-gradient-part1f): $\Ep\sb{\max(a_j, 0)^2} = s^2\norm{\vhidval}^2 / (2n)$.

> **NOTE:**
>
> **Exercise 30 (Turn the weights up (part 1c))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> From [Solution 29](#sol-exploding-gradient-part1b), deduce that, when the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) is as wide as its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input), it multiplies the typical size of $\vhidval$ by about $s / \sqrt 2$.

> **NOTE:**
>
> *Solution 30*. In the setting of [Solution 27](#sol-exploding-gradient), adding up the $n$ [units](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-unit) of a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) as wide as its [input](https://morrison-lab.github.io/mcs/chapters/functions.html#def-argument) (using [Solution 29](#sol-exploding-gradient-part1b)), the output has [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) square $s^2\norm{\vhidval}^2 / 2$, so the layer multiplies the typical size of $\vhidval$ by $s/\sqrt 2$.

> **NOTE:**
>
> **Exercise 31 (Turn the weights up (part 1d))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> Argue that the backward pass multiplies $\vbackerr$ by the same factor as in [Solution 30](#sol-exploding-gradient-part1c).

> **NOTE:**
>
> *Solution 31*. In the setting of [Solution 27](#sol-exploding-gradient), the backward pass has the same two ingredients: $\vbackerr^{(k)} = \matr{F}^{(k)} \mnnwtof{k+1}_{1:L,:} \vbackerr^{(k+1)}$ multiplies by a matrix of the same independent [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter), then by $\matr{F}^{(k)}$, whose diagonal is $1$ for the [units](../chapters/feedforward-networks.llms.md#def-unit) that are on and $0$ for the rest. Treating $\vbackerr^{(k+1)}$ as [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) of $\mnnwtof{k+1}$, and about half the units as on, as He and colleagues do [\[3, Sec. 2.2\]](#ref-he2015delving), the same count gives the same factor, $s/\sqrt 2$. Going backward the [bias](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-intercept-term) [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) is dropped, so the factor there is in fact $\frac{s}{\sqrt 2}\sqrt{L/(L+1)}$, just under $1$ at $s = \sqrt 2$: part of why the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at $s = \sqrt 2$ still falls a little towards [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $1$.

> **NOTE:**
>
> **Exercise 32 (Turn the weights up (part 1e))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> Say which $s$ makes the factor of [Solution 30](#sol-exploding-gradient-part1c) equal to $1$.

> **NOTE:**
>
> *Solution 32*. The factor $s/\sqrt 2$ of [Solution 30](#sol-exploding-gradient-part1c) becomes $1$ when $s = \sqrt 2$: [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) with [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $2/n$, in the setting of [Solution 27](#sol-exploding-gradient).

> **NOTE:**
>
> **Exercise 33 (Turn the weights up (part 2))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> With $K = 10$ [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer), by what factor does [Solution 30](#sol-exploding-gradient-part1c) [predict](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) $\norm{\vhidval^{(K)}}$ to differ from $\norm{\vx}$ at $s = 1$, $\sqrt 2$ and $2$?

> **NOTE:**
>
> *Solution 33*. With $K = 10$, $(s/\sqrt 2)^K$ is $2^{-5} = 1/32$ at $s = 1$, exactly $1$ at $s = \sqrt 2$, and $2^{5} = 32$ at $s = 2$.

> **NOTE:**
>
> **Exercise 34 (Turn the weights up (part 3))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> Repeating [Section 2](#sec-vanishing-experiment) with [ReLU units](../chapters/feedforward-networks.llms.md#def-relu) at those three values of $s$ gives these results:
>
> > **NOTE:**
> >
> > | quantity | ${s = 1}$ | ${s = \sqrt 2}$ | ${s = 2}$ |
> > |----|----|----|----|
> > | $\norm{\vx}$ | $4.44$ | $4.44$ | $4.44$ |
> > | $\norm{\vhidval^{(K)}}\rule[-1.4ex]{0pt}{4ex}$ | $0.925$ | $3.80$ | $87.1$ |
> > | $\norm{\derivf{\loss}{\mnnwtof{1}}}\rule[-1.4ex]{0pt}{4ex}$ | $0.0629$ | $2.21$ | $91.7$ |
> > | $\norm{\derivf{\loss}{\mnnwtof{K+1}}}\rule[-1.4ex]{0pt}{4ex}$ | $1.13$ | $3.59$ | $91.6$ |
> >
> > Table 3: Averages of four quantities at three values of the scale $s$.
>
> Each number is an [average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) over the same $200$ [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network). Compare the second [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) with [Exercise 33](#exr-exploding-gradient-part2).

> **NOTE:**
>
> *Solution 34*. The measurement uses the same draws as [Section 2](#sec-vanishing-experiment). At $s = 1$ it reproduces the [ReLU](../chapters/feedforward-networks.llms.md#def-relu) [norms](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) of [Solution 18](#sol-relu-fix-part3), which the page checks before quoting any of these figures.
>
> ``` python
> # The measurement with ReLU units, with every weight's standard
> # deviation multiplied by `scale`. Besides the per-layer gradient norms it
> # returns the average norm and mean square of each layer's output, the norm
> # of each network's whole gradient, and the norm of each network's W^(1).
> def measure_scaled(scale, K=10, L=20, D=20, C=3, N=200, seed=0):
>     rng = np.random.default_rng(seed)
>     widths = [D] + [L] * K + [C]
>     norms = np.zeros(K + 1)
>     forward = np.zeros(K + 1)
>     forward_sq = np.zeros(K + 1)
>     total = np.zeros(N)
>     first_weights = np.zeros(N)
>     for i in range(N):
>         W = [rng.normal(0, scale / np.sqrt(widths[k] + 1),
>                         (widths[k] + 1, widths[k + 1]))
>              for k in range(K + 1)]
>         post = [np.concatenate(([1.0], rng.normal(0, 1, D)))]
>         pre = []
>         for k in range(K + 1):
>             a = W[k].T @ post[k]
>             pre.append(a)
>             if k < K:
>                 post.append(np.concatenate(([1.0], np.maximum(a, 0))))
>         sizes = np.array([np.linalg.norm(p[1:]) for p in post])
>         forward += sizes
>         forward_sq += sizes ** 2
>         e = np.exp(pre[K] - pre[K].max())
>         t = np.zeros(C)
>         t[rng.integers(C)] = 1.0
>         d = e / e.sum() - t
>         sq = 0.0
>         for k in range(K, -1, -1):
>             g = np.linalg.norm(np.outer(post[k], d))
>             norms[k] += g
>             sq += g ** 2
>             if k > 0:
>                 h = post[k][1:]
>                 d = (W[k][1:, :] @ d) * (h > 0)
>         total[i] = np.sqrt(sq)
>         first_weights[i] = np.linalg.norm(W[0])
>     return {"norms": norms / N, "forward": forward / N,
>             "forward_sq": forward_sq / N, "total": total,
>             "first_weights": first_weights}
>
>
> scaled = {name: measure_scaled(scale) for name, scale in
>           [("one", 1.0), ("root2", np.sqrt(2)), ("two", 2.0)]}
> ```
>
> The ordering is right, with $s = \sqrt 2$ holding the size steady and $s = 2$ growing it by a factor of $19.6$. But $s = 1$ shrinks it by a factor of only $4.80$, where [Solution 33](#sol-exploding-gradient-part2) [predicted](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) $32$.

> **NOTE:**
>
> **Exercise 35 (Turn the weights up (part 3b))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> Say what keeps the $s = 1$ figure of [Exercise 34](#exr-exploding-gradient-part3) from falling as far as [predicted](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction).

> **NOTE:**
>
> *Solution 35*. The $s = 1$ figure of [Solution 34](#sol-exploding-gradient-part3) falls less than [predicted](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) because [Solution 27](#sol-exploding-gradient) left out the [bias](https://morrison-lab.github.io/sds/estimation.html#def-bias). Every [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) is $[1;\, \vhidval]$, so every [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) keeps a term with [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $s^2/(L+1)$ however small $\vhidval$ gets. With it, the [mean](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) square $m_k = \Ep\norm{\vhidval^{(k)}}^2$ obeys
>
> $$m_k = r\,(m_{k-1} + 1), \qquad r = \frac{L s^2}{2(L+1)}.$$
>
> At $s = 1$, $r = \tfrac{10}{21}$, and $m_k$ settles at the fixed point $r/(1-r) = \tfrac{10}{11}$, a [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) of about $0.953$, at which the norm of the $s = 1$ [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) stops falling.

> **NOTE:**
>
> **Exercise 36 (Turn the weights up (part 3c))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> Using the table of [Exercise 34](#exr-exploding-gradient-part3) and the factors of [Solution 30](#sol-exploding-gradient-part1c) and [Solution 31](#sol-exploding-gradient-part1d), explain why, at $s = 2$, the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is about the same size at [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $1$ as at the output, although everything in the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) is growing.

> **NOTE:**
>
> *Solution 36*. In the [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) of [Solution 34](#sol-exploding-gradient-part3), the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $k$ is $\derivf{\loss}{\mnnwtof{k}} = [1;\, \vhidval^{(k-1)}]
> \pt{\vbackerr^{(k)}}$. Going forward, $\vhidval$ gains a factor of $g = s/\sqrt 2$ per layer ([Solution 30](#sol-exploding-gradient-part1c)). Going backward, $\vbackerr$ gains the same $g$ per layer ([Solution 31](#sol-exploding-gradient-part1d)). So $\vhidval^{(k-1)}$ carries $g^{k-1}$ and $\vbackerr^{(k)}$ carries $g^{K+1-k}$, and their product carries $g^K$ at every layer. So the $s = 2$ gradient is $91.7$ at layer $1$ and $91.6$ at the output: the growth is the same everywhere, and large. At $s = 1$ the [bias](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-intercept-term) stops $\vhidval$ from shrinking but nothing stops $\vbackerr$, so the gradient there still falls towards layer $1$.

> **NOTE:**
>
> **Exercise 37 (Turn the weights up (part 3d))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> Compare the recursion of [Solution 35](#sol-exploding-gradient-part3b), started from the measured [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) square of $\vx$, with the measured [norms](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) of $\vhidval^{(K)}$ in [Exercise 34](#exr-exploding-gradient-part3).

> **NOTE:**
>
> *Solution 37*. The recursion of [Solution 35](#sol-exploding-gradient-part3b), like [Solution 30](#sol-exploding-gradient-part1c), [predicts](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) mean squares, where the table [averages](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) [norms](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm). Run from the measured [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) square of $\vx$, the recursion predicts root-mean-square norms for $\vhidval^{(K)}$ of $0.960$, $4.49$ and $119$; the [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) give $0.963$, $4.55$ and $115$. The average norm at $s = 2$, $87.1$, is smaller than its root mean square because the growth varies from network to network, and the networks that grow fastest raise a mean square more than a mean.

> **NOTE:**
>
> **Exercise 38 (Turn the weights up (part 4))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> At $s = 2$, $\norm{\mnnwtof{1}}$ [averages](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) $8.96$. [Gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) with [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) $\learnrate = 0.1$ would move $\mnnwtof{1}$ by $\learnrate\norm{\derivf{\loss}{\mnnwtof{1}}}$ on its first step.
>
> Compare the two.

> **NOTE:**
>
> *Solution 38*. At $s = 2$, a [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) step has length about $0.1 \times 91.7 = 9.17$, against the [norm](https://morrison-lab.github.io/lads/linear-algebra-orthogonality.html#def-euclidean-norm) $\norm{\mnnwtof{1}} \approx 8.96$: one step changes $\mnnwtof{1}$ by about as much as $\mnnwtof{1}$ is.

> **NOTE:**
>
> **Exercise 39 (Turn the weights up (part 4b))** Use the setup of [Exercise 27](#exr-exploding-gradient).
>
> Say why the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) that chose the step of [Exercise 38](#exr-exploding-gradient-part4) says little about where the step lands.

> **NOTE:**
>
> *Solution 39*. Given the step of [Solution 38](#sol-exploding-gradient-part4), the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) describes the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) only near the current [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), as the [slope](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-slope) of its linear (strictly, [affine](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-map)) approximation there. A step that size lands where the approximation no longer holds: [units](../chapters/feedforward-networks.llms.md#def-unit) switch on and off, the loss can rise instead of fall, and a few such steps in a [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) can overflow to `Inf` and then `NaN`.

> **NOTE:**
>
> **Definition 1 (Exploding gradient)** An **exploding gradient** is one whose size grows geometrically with the number of [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) it passes back through, because the factors of the chain in [Exercise 1](#exr-vanishing-gradient) are larger than one. A [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) step that large overshoots the region where the gradient describes the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) [\[4\]](#ref-wikipedia_vanishing_gradient_problem).

> **NOTE:**
>
> **Definition 2 (He initialization)** **He initialization** draws each [weight](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) feeding a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) that applies the [ReLU](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-relu) from $\ndist{0, 2/n}$, where $n$ is the layer’s fan-in. It keeps the [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) square of the vector passing through a layer as wide as its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) unchanged, on the forward pass and on the backward pass [\[3, Sec. 2.2\]](#ref-he2015delving). He and colleagues set the [biases](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-intercept-term) to zero. The experiment in [Exercise 27](#exr-exploding-gradient) draws them too, and its $s = \sqrt 2$ is the same rule with the bias counted in the fan-in.

> **NOTE:**
>
> **Definition 3 (Glorot initialization)**
>
> **Glorot initialization** takes the scale of a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s [random](https://morrison-lab.github.io/pds/notation.html#def-random) [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) from the layer’s [shape](../chapters/pytorch-basics.llms.md#def-shape) rather than from experiment [\[5\]](#ref-glorot2010understanding). For a layer with $n_{\text{in}}$ [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) and $n_{\text{out}}$ outputs, draw each weight with [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) zero and
>
> $$\Var{\nnwt} = \frac{2}{n_{\text{in}} + n_{\text{out}}}, \tag{2}$$
>
> which is a [standard deviation](https://morrison-lab.github.io/pds/variance-covariance.html#def-sd) of $\sqrt{2/(n_{\text{in}} + n_{\text{out}})}$ for a [normal](https://morrison-lab.github.io/pds/random-variables.html#def-normal) draw, or bounds $\pm\sqrt{6/(n_{\text{in}} + n_{\text{out}})}$ for the uniform draw the original paper states.

> **NOTE:**
>
> **Example 1 (A layer from 784 inputs to 256 units)** Take a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) with $n_{\text{in}} = 784$ [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input), the pixels of a $28 \times 28$ image, and $n_{\text{out}} = 256$ [units](../chapters/feedforward-networks.llms.md#def-unit).
>
> Show code
>
> ``` downlit
> # The Glorot variance, the standard deviation of the normal version,
> # and the half-width of the uniform version, which has the same variance.
> n_in <- 784
> n_out <- 256
> glorot_var <- 2 / (n_in + n_out)
> glorot_sd <- sqrt(glorot_var)
> glorot_bound <- sqrt(6 / (n_in + n_out))
> # The variance He initialization would use, which counts only the inputs.
> he_var <- 2 / n_in
> ```
>
> [Glorot initialization](#def-glorot-initialization) draws each of the $784 \times 256$ [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) with [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $2/(784 + 256) =$ 0.00192, so a [normal](https://morrison-lab.github.io/pds/random-variables.html#def-normal) draw has [standard deviation](https://morrison-lab.github.io/pds/variance-covariance.html#def-sd) 0.0439, and a uniform draw is on $(-a, a)$ with $a =$ 0.076. [He initialization](#def-he-initialization), which counts only the inputs, would use variance $2/784 =$ 0.00255. Glorot’s is smaller, because its denominator counts the $256$ outputs as well as the inputs.

[Glorot initialization](#def-glorot-initialization)’s denominator, $n_{\text{in}} + n_{\text{out}}$, is a compromise between two requirements that cannot both be met unless the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) is square. Holding the [variance of](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) the [activations](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-activation) steady from one layer to the next asks for $1/n_{\text{in}}$; holding the variance of the back-propagated error steady asks for $1/n_{\text{out}}$. The Glorot [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) is the [harmonic mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-harmonic-mean) of those two. [He initialization](#def-he-initialization) makes the same trade for [ReLU units](../chapters/feedforward-networks.llms.md#def-relu), but keeps only the forward requirement, with the factor of $2$ that the rectifier’s discarded half calls for.

The two schemes set the scale of the [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter). [Biases](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-intercept-term) are a separate and less important choice, because a bias belongs to one unit and so breaks no symmetry by itself. Zero is the usual value. A common exception starts the biases of [rectified linear units](../chapters/feedforward-networks.llms.md#def-relu) at a small positive number, $0.1$ say, so that the [units](../chapters/feedforward-networks.llms.md#def-unit) begin on the active side of the rectifier where the [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is not zero.

> **NOTE:**
>
> GeeksforGeeks explains [weight initialization techniques](https://www.geeksforgeeks.org/machine-learning/weight-initialization-techniques-for-deep-neural-networks/) [\[6\]](#ref-gfg2025weightinit).

> **NOTE:**
>
> **Exercise 40 (Cap the length of a step)** He initialization ([Definition 2](#def-he-initialization)) chooses a good starting point, but [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) moves the [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) away from it, and a [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) can still grow too large later on. A safeguard should touch only the steps that would do damage.
>
> Stack the gradient of every [parameter](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) into one vector $\vg$, and pick a threshold $\clipthresh > 0$.
>
> Write a rule that returns a vector pointing the same way as $\vg$, returns $\vg$ itself when $\norm{\vg} \le \clipthresh$, and otherwise returns a vector of length $\clipthresh$.

> **NOTE:**
>
> *Solution 40*. $$\vg \leftarrow \minf{1, \frac{\clipthresh}{\norm{\vg}}} \vg.$$
>
> The multiplier is positive, so the [direction](https://morrison-lab.github.io/vcods/vector-calculus-gradients.html#def-direction) does not change. It is $1$ when $\norm{\vg} \le \clipthresh$, and otherwise it is $\clipthresh /\norm{\vg}$, which makes the length exactly $\clipthresh$.

> **NOTE:**
>
> **Exercise 41 (Cap the length of a step (part 2))** Use the setup of [Exercise 40](#exr-gradient-clipping).
>
> On the [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) of [Exercise 27](#exr-exploding-gradient), the [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) of $\vg$ has [median](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-median) $1.50$, $6.64$ and $216$ at $s = 1$, $\sqrt 2$ and $2$, and with $\clipthresh = 10$ your rule would change $0$%, $34$% and $76$% of them. With $\learnrate = 0.1$, how long can a step now be?

> **NOTE:**
>
> *Solution 41*. A step is now at most $\learnrate \clipthresh = 1$ long.

> **NOTE:**
>
> **Exercise 42 (Cap the length of a step (part 3))** Use the setup of [Exercise 40](#exr-gradient-clipping).
>
> How does that length compare with the [step length](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) of [Exercise 38](#exr-exploding-gradient-part4)?

> **NOTE:**
>
> *Solution 42*. That compares with the $9.17$ of [Solution 38](#sol-exploding-gradient-part4) of [Exercise 38](#exr-exploding-gradient-part4), which was about the size of $\mnnwtof{1}$ itself.

> **NOTE:**
>
> **Exercise 43 (Cap the length of a step (part 4))** Use the setup of [Exercise 40](#exr-gradient-clipping).
>
> What do the three percentages of [Exercise 41](#exr-gradient-clipping-part2) say about when the rule is the right remedy?

> **NOTE:**
>
> *Solution 43*. At $s = 1$ the rule never acts, and at $s = 2$ it acts on most [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network). At $s = \sqrt 2$ it acts on $34$%, which says $\clipthresh = 10$ is low for those networks. We choose $\clipthresh$ from the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) [norms](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) that a healthy [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) actually produces, for example their [average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) over many updates [\[7, Sec. 3.2\]](#ref-pascanu2013difficulty). The rule is a guard against the occasional spike. A network that needs it on most steps is badly scaled, and the remedy is to fix the scale, starting with [Definition 2](#def-he-initialization).

> **NOTE:**
>
> **Exercise 44 (Cap the length of a step (part 5))** Use the setup of [Exercise 40](#exr-gradient-clipping).
>
> Explain why the rule cannot help with the [vanishing gradients](../chapters/backpropagation.llms.md#def-vanishing-gradient) of [Exercise 1](#exr-vanishing-gradient).

> **NOTE:**
>
> *Solution 44*. The rule only ever shrinks a [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient), and it multiplies every [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s part of $\vg$ by the same factor. A [vanishing gradient](../chapters/backpropagation.llms.md#def-vanishing-gradient) is too small, and its trouble is the ratio between layer $1$ and the output, which the rule leaves exactly as it was.

> **NOTE:**
>
> **Definition 4 (Gradient clipping)** **Gradient clipping** by [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) replaces the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) $\vg$ with $\minf{1, \clipthresh /\norm{\vg}} \vg$ before each update, for a chosen threshold $\clipthresh$ [\[4\]](#ref-wikipedia_vanishing_gradient_problem), [\[7, Sec. 3.2\]](#ref-pascanu2013difficulty).

> **NOTE:**
>
> **Example 2 (Clipping a large gradient)** Fit `mpg` on [standardized](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-standardization) `horsepower` in the `Auto` data [\[8\]](#ref-james2021islr) by [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) from $\vcoef = \vzero$. The code reads a local copy of the data, [`data/auto.csv`](data/auto.csv). At the start the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of the [sample mean squared error](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-mse) ([sMSE](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-mse)) is large, because the [fitted](https://morrison-lab.github.io/lds/chapters/first-model.html#def-fitted-model) line is far from the data. Compute it, and clip it to [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) $\clipthresh = 5$:
>
> ``` python
> import numpy as np
> import pandas as pd
>
> auto_gc = pd.read_csv("data/auto.csv")[["mpg", "horsepower"]].dropna()
> y_gc = auto_gc["mpg"].to_numpy(float)
> hp_gc = auto_gc["horsepower"]
> X_gc = np.column_stack([np.ones(len(y_gc)), ((hp_gc - hp_gc.mean()) / hp_gc.std()).to_numpy()])
>
> # Gradient of the mean squared error at beta = 0.
> g_gc = 2 * X_gc.T @ (X_gc @ np.zeros(2) - y_gc) / len(y_gc)
>
> # Clip by norm: shrink the gradient to length clip_gc if it is longer, keep its direction.
> clip_gc = 5
> g_clipped_gc = min(1, clip_gc / np.linalg.norm(g_gc)) * g_gc
> print(g_gc, np.linalg.norm(g_gc))
> ```
>
>     [-46.89183673  12.12025566] 48.4328911950955
>
> ``` python
> print(g_clipped_gc, np.linalg.norm(g_clipped_gc))
> ```
>
>     [-4.84090827  1.25124222] 5.0
>
> The gradient has norm 48.4, far above the threshold, so clipping multiplies it by 0.103. The clipped gradient has norm 5.0 and points the same way. Clipping changes how far a step goes and not which way it goes. Once the fit improves and the gradient norm falls below 5, clipping leaves it alone.

> **NOTE:**
>
> *Remark 1* (Clipping and cliffs). At a [cliff](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-cliff) the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is so large that one step of ordinary [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) can leave the low region, as in the [cliff-step exercise](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#exr-cliff-step) of the DATA 571 notes. [Gradient clipping](#def-gradient-clipping) shortens that step and keeps its [direction](https://morrison-lab.github.io/vcods/vector-calculus-gradients.html#def-direction), so the step stays near the cliff [\[7, Sec. 3.2\]](#ref-pascanu2013difficulty).

# 4 Choosing the hidden non-linearity

$\sigmoid$ and [ReLU](../chapters/feedforward-networks.llms.md#def-relu) are two of several [functions](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) in use for hidden [units](../chapters/feedforward-networks.llms.md#def-unit). The measurement can compare them too.

> **NOTE:**
>
> **Exercise 45 (Compare four non-linearities)** So far we have used $\sigmoid$ and [ReLU](../chapters/feedforward-networks.llms.md#def-relu) as the non-linearity $f$, also called the [activation function](../chapters/feedforward-networks.llms.md#def-activation-function). Two more are common in [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer): $\tanh$, which part 5 of [Establishing properties of the logistic function](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#exr-sigmoid-properties) showed is $\tanh(a) = 2\sigmoid(2a) - 1$, and
>
> $$f(a) = \max(a, \leak a) \quad\text{for a small } \leak > 0,$$
>
> called the [leaky ReLU](#def-leaky-relu); take $\leak = 0.01$.
>
> Use $\tanh(a) = 2\sigmoid(2a) - 1$ to show that
>
> $$\begin{aligned}
> \tanh'(a) &= 4\sigmoid'(2a) \\
> &= 1 - \tanh(a)^2.
> \end{aligned}$$

> **NOTE:**
>
> *Solution 45*. Differentiating $\tanh(a) = 2\sigmoid(2a) - 1$ gives
>
> $$\begin{aligned}
> \tanh'(a) &= 2 \cdot 2\sigmoid'(2a) \\
> &= 4\sigmoid'(2a).
> \end{aligned}$$
>
> Since $\sigmoid' = \sigmoid(1-\sigmoid)$ and $\sigmoid(2a) = (1 + \tanh a)/2$,
>
> $$\begin{aligned}
> \tanh'(a)
> &= 4 \cdot \frac{1 + \tanh a}{2} \cdot \frac{1 - \tanh a}{2} \\
> &= 1 - \tanh(a)^2.
> \end{aligned}$$

> **NOTE:**
>
> **Proposition 1 (The derivative of the hyperbolic tangent is one minus its square)** For every [real number](https://morrison-lab.github.io/mcs/chapters/sets.html#def-real-numbers) $a$, the [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) of $\tanh$ at $a$ is one minus the [square](https://morrison-lab.github.io/mds/algebra-basics.html#def-square) of $\tanhf{a}$:
>
> $$\tanh'(a) = 1 - \tanhf{a}^2.$$

> **NOTE:**
>
> **Example 3 (Slope of the hyperbolic tangent at zero)**
>
> Since $\tanhf{0} = 0$, [Proposition 1](#prp-tanh-derivative) gives
>
> $$\tanh'(0) = 1 - \tanhf{0}^2 = 1.$$

> **NOTE:**
>
> **Exercise 46 (Compare four non-linearities (part 1b))** Use the setup of [Exercise 45](#exr-choose-nonlinearity).
>
> Give the largest value $\tanh'$ takes.

> **NOTE:**
>
> *Solution 46*. Since $\tanh'(a) = 4\sigmoid'(2a)$ ([Solution 45](#sol-choose-nonlinearity)), its largest value is $4 \times \tfrac14 = 1$, at $a = 0$.

> **NOTE:**
>
> **Exercise 47 (Compare four non-linearities (part 1c))** Use the setup of [Exercise 45](#exr-choose-nonlinearity).
>
> Compare the largest value of $\tanh'$ from [Exercise 46](#exr-choose-nonlinearity-part1b) with the $1/4$ that [Exercise 3](#exr-vanishing-gradient-part2) found for $\sigmoid'$.

> **NOTE:**
>
> *Solution 47*. The largest value of [Solution 46](#sol-choose-nonlinearity-part1b) is four times $\sigmoid$’s. A factor of the chain in [Exercise 1](#exr-vanishing-gradient) can now be as large as $1$, so the bound no longer forces the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) to shrink.

> **NOTE:**
>
> **Exercise 48 (Compare four non-linearities (part 2))** Use the setup of [Exercise 45](#exr-choose-nonlinearity).
>
> A [unit](../chapters/feedforward-networks.llms.md#def-unit) is [saturated](#def-saturation) when its [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is close to $0$, so that almost no [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) passes through it. The derivatives at $a = 0$, $2$ and $5$ are:
>
> > **NOTE:**
> >
> > | derivative     | $a = 0$ | $a = 2$  | $a = 5$    |
> > |----------------|---------|----------|------------|
> > | $\sigmoid'(a)$ | $0.250$ | $0.105$  | $0.00665$  |
> > | $\tanh'(a)$    | $1.00$  | $0.0707$ | $0.000182$ |
> >
> > Table 4: How steep $\sigmoid$ and $\tanh$ are at three points.
>
> For each of the four [functions](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function), say for which $a$ a unit is saturated.

> **NOTE:**
>
> *Solution 48*. $\sigmoid$ and $\tanh$ are [saturated](#def-saturation) when $|a|$ is large, in either [direction](https://morrison-lab.github.io/vcods/vector-calculus-gradients.html#def-direction), and $\tanh$ more sharply: at $a = 5$ its [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is $0.000182$ against $\sigmoid$’s $0.00665$.
>
> [ReLU](../chapters/feedforward-networks.llms.md#def-relu)’s derivative is exactly $1$ for $a > 0$, so it is never saturated there, and exactly $0$ for $a < 0$: by the definition, saturated completely. The [leaky ReLU](#def-leaky-relu)’s derivative is $\leak$ for $a < 0$: nearly saturated, but not completely.

> **NOTE:**
>
> **Exercise 49 (Compare four non-linearities (part 2b))** Use the setup of [Exercise 45](#exr-choose-nonlinearity).
>
> For each of the four [functions](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function), say what happens to a [unit](../chapters/feedforward-networks.llms.md#def-unit) whose [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) is negative for every [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) example.

> **NOTE:**
>
> *Solution 49*. A [unit](../chapters/feedforward-networks.llms.md#def-unit) of $\sigmoid$ or $\tanh$ whose [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) is negative on every example still has a nonzero [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) there, so it keeps [learning](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training), slowly if it sits far out in the tail ([Solution 48](#sol-choose-nonlinearity-part2)).
>
> That difference between [saturated](#def-saturation) and nearly saturated matters for a unit negative on every example. The [ReLU unit](../chapters/feedforward-networks.llms.md#def-relu) is dead, with a [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of $0$ that stays $0$ ([Solution 21](#sol-relu-fix-part4b)); the leaky one still receives $\leak$ of the gradient and can recover.

> **NOTE:**
>
> **Exercise 50 (Compare four non-linearities (part 3))** Use the setup of [Exercise 45](#exr-choose-nonlinearity).
>
> Repeating [Section 2](#sec-vanishing-experiment) with each function in turn gives these measurements:
>
> > **NOTE:**
> >
> > | measurement | $\sigmoid$ | $\tanh$ | [ReLU](../chapters/feedforward-networks.llms.md#def-relu) | [leaky ReLU](#def-leaky-relu) |
> > |----|----|----|----|----|
> > | layer $1$ / output | $5.2 \times 10^{-7}$ | $0.269$ | $0.0557$ | $0.0551$ |
> > | RMS derivative | $0.232$ | $0.846$ | $0.708$ | $0.708$ |
> > | below $0.1$ | $0.4$% | $0.7$% | $49.8$% | $49.9$% |
> >
> > Table 5: Layer 1 against the output, the RMS derivative and the share of units below the cutoff, for each of the four curves.
>
> The first [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) divides the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $1$ by the gradient at the output. The other two describe the hidden [units](../chapters/feedforward-networks.llms.md#def-unit)’ [derivatives](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative): their root [mean](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) square (RMS), and the share of units with one below $0.1$.
>
> Explain why $\tanh$ keeps far more of the gradient than $\sigmoid$, although both can [saturate](#def-saturation).

> **NOTE:**
>
> *Solution 50*. These figures come from the measurement of [Section 2](#sec-vanishing-experiment), run once for each function on the same draws.
>
> Show code
>
> ``` python
> # The forward pass of the measurement above, on the same draws, recording
> # every hidden unit's derivative. It returns their root mean square and the
> # fraction of them below flat_cut; measure() supplies the gradient norms.
> flat_cut = 0.1
>
>
> def hidden_slopes(act, dact, K=10, L=20, D=20, C=3, N=200, seed=0):
>     rng = np.random.default_rng(seed)
>     widths = [D] + [L] * K + [C]
>     slopes = []
>     for _ in range(N):
>         W = [rng.normal(0, 1 / np.sqrt(widths[k] + 1),
>                         (widths[k] + 1, widths[k + 1]))
>              for k in range(K + 1)]
>         post = [np.concatenate(([1.0], rng.normal(0, 1, D)))]
>         for k in range(K):
>             h = act(W[k].T @ post[k])
>             slopes.append(dact(h))
>             post.append(np.concatenate(([1.0], h)))
>         rng.integers(C)
>     slopes = np.concatenate(slopes)
>     return np.sqrt(np.mean(slopes ** 2)), np.mean(slopes < flat_cut)
>
>
> leak = 0.01
> nonlinearities = {
>     "sigmoid": (lambda a: 1 / (1 + np.exp(-a)), lambda h: h * (1 - h)),
>     "tanh": (np.tanh, lambda h: 1 - h ** 2),
>     "relu": (lambda a: np.maximum(a, 0), lambda h: (h > 0) * 1.0),
>     "leaky": (lambda a: np.maximum(a, leak * a),
>               lambda h: np.where(h > 0, 1.0, leak)),
> }
> activation_results = {}
> for name, (act, dact) in nonlinearities.items():
>     rms, flat = hidden_slopes(act, dact)
>     activation_results[name] = {"norms": measure(act, dact),
>                                 "rms": rms, "flat": flat}
> ```
>
> Each [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) multiplies $\vbackerr$ by $F^{(k)}$, the [diagonal matrix](https://morrison-lab.github.io/lads/linear-algebra-special-matrices.html#def-diagonal-matrix) of its [units](../chapters/feedforward-networks.llms.md#def-unit)’ [derivatives](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative), so $\norm{F^{(k)} \vbackerr}^2 = \sum_j f'(a_j)^2 \backerr_j^2$. With the derivatives [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) of $\vbackerr$, that multiplies the size of $\vbackerr$ by about the root [mean](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) square of the derivatives, not their mean.
>
> At this initialization the [pre-activations](../chapters/feedforward-networks.llms.md#def-pre-activation) are small, and almost no unit of $\sigmoid$ or $\tanh$ is [saturated](#def-saturation) ($0.4$% and $0.7$%). Near $a = 0$, though, $\sigmoid'$ is about $1/4$ and $\tanh'$ is about $1$: $\sigmoid$ loses most of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at every layer even unsaturated, and $\tanh$ keeps most of it.

> **NOTE:**
>
> **Exercise 51 (Compare four non-linearities (part 3b))** Use the setup of [Exercise 45](#exr-choose-nonlinearity).
>
> Using the table of [Exercise 50](#exr-choose-nonlinearity-part3), explain [ReLU](../chapters/feedforward-networks.llms.md#def-relu)’s RMS [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative), given that about half its [units](../chapters/feedforward-networks.llms.md#def-unit) pass nothing.

> **NOTE:**
>
> *Solution 51*. In the table of [Exercise 50](#exr-choose-nonlinearity-part3), on each [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) about half of [ReLU](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-relu)’s [units](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-unit) are on, with [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) $1$, and half are off, with derivative $0$. The [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) square of the derivatives is $1/2$, so the root mean square is $1/\sqrt 2 \approx 0.707$: the $s/\sqrt 2$ of [Solution 30](#sol-exploding-gradient-part1c) at $s = 1$.

> **NOTE:**
>
> **Exercise 52 (Compare four non-linearities (part 3c))** Use the setup of [Exercise 45](#exr-choose-nonlinearity).
>
> Say whether the comparison in [Exercise 50](#exr-choose-nonlinearity-part3) is fair to [ReLU](../chapters/feedforward-networks.llms.md#def-relu).

> **NOTE:**
>
> *Solution 52*. The comparison in [Solution 51](#sol-choose-nonlinearity-part3b) is not fair to [ReLU](../chapters/feedforward-networks.llms.md#def-relu). The experiment draws [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) with [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $1/(L+1) = 1/21$, close to Glorot and Bengio’s $2/(L_{k-1} + L_k) = 1/20$ for these equal [widths](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width), which is the scale recommended for $\tanh$ [\[5, Sec. 4.2\]](#ref-glorot2010understanding). For ReLU it is half of [He initialization](#def-he-initialization)’s variance ([Definition 2](#def-he-initialization)). At He’s scale, $s = \sqrt 2$, the ReLU [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) of [Exercise 27](#exr-exploding-gradient) keep $0.614$ of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) between the output and [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $1$, against $\tanh$’s $0.269$ here.

> **NOTE:**
>
> **Exercise 53 (Compare four non-linearities (part 3d))** Use the setup of [Exercise 45](#exr-choose-nonlinearity).
>
> Explain why the [leaky ReLU](#def-leaky-relu)’s figures in [Exercise 50](#exr-choose-nonlinearity-part3) are almost those of [ReLU](../chapters/feedforward-networks.llms.md#def-relu).

> **NOTE:**
>
> *Solution 53*. Compared with [ReLU](../chapters/feedforward-networks.llms.md#def-relu) in [Solution 51](#sol-choose-nonlinearity-part3b), the [leaky ReLU](#def-leaky-relu) differs from ReLU only through the [units](../chapters/feedforward-networks.llms.md#def-unit) that are off. At initialization each of those units is off for one [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input), not dead, and $\leak$ adds only $1$% of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) through it, so the figures barely move.

> **NOTE:**
>
> **Exercise 54 (Compare four non-linearities (part 3e))** Use the setup of [Exercise 45](#exr-choose-nonlinearity).
>
> Say when you would expect the [leaky ReLU](#def-leaky-relu)’s figures in [Exercise 50](#exr-choose-nonlinearity-part3) to differ from [ReLU](../chapters/feedforward-networks.llms.md#def-relu)’s.

> **NOTE:**
>
> *Solution 54*. Unlike at initialization ([Solution 53](#sol-choose-nonlinearity-part3d)), the two differ during [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training), when a [unit](../chapters/feedforward-networks.llms.md#def-unit) can end up negative on every example: the [ReLU unit](../chapters/feedforward-networks.llms.md#def-relu) stops [learning](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training), and the leaky one does not.

> **NOTE:**
>
> **Exercise 55 (Compare four non-linearities (part 4))** Use the setup of [Exercise 45](#exr-choose-nonlinearity).
>
> Which would you use in the [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) of a [deep](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)?

> **NOTE:**
>
> *Solution 55*. [ReLU](../chapters/feedforward-networks.llms.md#def-relu) is the usual default for the [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) of a [deep](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) [\[9, Sec. 6.3\]](#ref-goodfellow2016deep): its [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is exactly $1$ wherever a [unit](../chapters/feedforward-networks.llms.md#def-unit) is on, it is never [saturated](#def-saturation) on that side, and it takes one comparison to compute. The [leaky ReLU](#def-leaky-relu) is the fix when too many units die. Of the two [functions](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) that [saturate](#def-saturation) on both sides, $\tanh$ is the better hidden unit [\[9, Sec. 6.3.2\]](#ref-goodfellow2016deep). $\sigmoid$ is now rarely used in hidden layers, and belongs at the output of a binary [classifier](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-classification).

> **NOTE:**
>
> **Exercise 56 (Compare four non-linearities (part 4b))** Use the setup of [Exercise 45](#exr-choose-nonlinearity).
>
> Which initialization would you use with your choice in [Exercise 55](#exr-choose-nonlinearity-part4)?

> **NOTE:**
>
> *Solution 56*. For the choice of [Solution 55](#sol-choose-nonlinearity-part4), [ReLU](../chapters/feedforward-networks.llms.md#def-relu) takes [He initialization](#def-he-initialization) [\[3, Sec. 2.2\]](#ref-he2015delving), and $\tanh$ takes Glorot and Bengio’s initialization [\[5, Sec. 4.2\]](#ref-glorot2010understanding).

> **NOTE:**
>
> **Definition 5 (Saturated unit)** A [unit](../chapters/feedforward-networks.llms.md#def-unit) is **saturated** when its [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) lies where the [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) of its non-linearity is close to $0$, so that almost no [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) passes back through it. $\sigmoid$ and $\tanh$ saturate when $|a|$ is large; [ReLU](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-relu) is saturated completely for $a < 0$, where its derivative is $0$.

> **NOTE:**
>
> **Example 4 (How much gradient passes through a unit)** A non-linearity’s [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is the factor that multiplies the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) on its way back through the [unit](../chapters/feedforward-networks.llms.md#def-unit). Compute it for the [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function), $\tanh$ and [ReLU](../chapters/feedforward-networks.llms.md#def-relu) at several [pre-activations](../chapters/feedforward-networks.llms.md#def-pre-activation) $a$:
>
> ``` python
> import numpy as np
>
> a_sat = np.array([-10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0])
> sigmoid_sat = 1 / (1 + np.exp(-a_sat))
>
> # Closed forms: sigmoid' = s(1 - s), tanh' = 1 - tanh^2, ReLU' = 1 for a > 0 and 0 otherwise.
> d_sigmoid_sat = sigmoid_sat * (1 - sigmoid_sat)
> d_tanh_sat = 1 - np.tanh(a_sat) ** 2
> d_relu_sat = (a_sat > 0).astype(float)
> print(np.column_stack([a_sat, d_sigmoid_sat, d_tanh_sat, d_relu_sat]).round(5))
> ```
>
>     [[-1.0000e+01  5.0000e-05  0.0000e+00  0.0000e+00]
>      [-5.0000e+00  6.6500e-03  1.8000e-04  0.0000e+00]
>      [-2.0000e+00  1.0499e-01  7.0650e-02  0.0000e+00]
>      [ 0.0000e+00  2.5000e-01  1.0000e+00  0.0000e+00]
>      [ 2.0000e+00  1.0499e-01  7.0650e-02  1.0000e+00]
>      [ 5.0000e+00  6.6500e-03  1.8000e-04  1.0000e+00]
>      [ 1.0000e+01  5.0000e-05  0.0000e+00  1.0000e+00]]
>
> At $a = 0$ the sigmoid passes a quarter of the gradient and $\tanh$ passes all of it. By $|a| = 5$ the sigmoid passes 0.0066 and $\tanh$ passes 0.00018, so a unit whose pre-activation sits there is [saturated](#def-saturation): almost nothing flows back, and the [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) feeding it barely learn. ReLU never shrinks the gradient for $a > 0$, but for every $a < 0$ the factor is exactly $0$.

> **NOTE:**
>
> **Definition 6 (Leaky ReLU (leaky rectifier))** The **leaky ReLU**, or **leaky rectifier**, is $f(a) = \max(a, \leak a)$ for a small $\leak > 0$, often $0.01$. Its [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is $1$ for $a > 0$ and $\leak$ for $a < 0$, so no [unit](../chapters/feedforward-networks.llms.md#def-unit) can die [\[9, Sec. 6.3.1\]](#ref-goodfellow2016deep), [\[10\]](#ref-wikipedia_rectified_linear_unit).

> **NOTE:**
>
> **Example 5 (A unit that would be dead on the cars with above-average horsepower)**
>
> Let one hidden [unit](../chapters/feedforward-networks.llms.md#def-unit) read [standardized](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-standardization) `horsepower` in the `Auto` data [\[8\]](#ref-james2021islr), with [weight](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) $\nnwt = -1$ and [bias](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-intercept-term) $0$, so its [pre-activation](../chapters/feedforward-networks.llms.md#def-pre-activation) is $a = -z$. Count the cars that give the unit a zero [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) under [ReLU](../chapters/feedforward-networks.llms.md#def-relu), and the gradient each car passes under a [leaky ReLU](#def-leaky-relu) with $\leak = 0.01$:
>
> ``` python
> import numpy as np
> import pandas as pd
>
> hp_lr = pd.read_csv("data/auto.csv")["horsepower"].dropna()
> a_lr = -((hp_lr - hp_lr.mean()) / hp_lr.std()).to_numpy()   # pre-activation: weight -1, bias 0
>
> leak_lr = 0.01
> d_relu_lr = (a_lr > 0).astype(float)
> d_leaky_lr = np.where(a_lr > 0, 1.0, leak_lr)
> print(len(a_lr), (d_relu_lr == 0).sum(), np.unique(d_leaky_lr))
> ```
>
>     392 148 [0.01 1.  ]
>
> For 392 cars, 148 have $a \le 0$. Under ReLU the unit passes no gradient for any of them, so [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) on those cars cannot move its weight. Under the leaky ReLU each of them still passes a gradient of 0.01, which is small but not zero, so the weight can recover.

# 5 Residual connections

[ReLU](../chapters/feedforward-networks.llms.md#def-relu) and [He initialization](#def-he-initialization) keep each factor of the chain near one. The other way out is to give the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) a route that avoids the chain.

> **NOTE:**
>
> **Definition 7 (Residual connection (skip connection, shortcut connection))** A **residual connection** around [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) $k$ adds the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) to its output, so that the layer computes
>
> $$\vhidval^{(k)} = \vhidval^{(k-1)} + f\paren{\va^{(k)}}
>   \qquad\text{instead of}\qquad
>   \vhidval^{(k)} = f\paren{\va^{(k)}},$$
>
> with $\va^{(k)}$ as before. The layer then learns a change to its input, the *residual*, rather than a replacement for it [\[11\]](#ref-he2016resnet), [\[12\]](#ref-wikipedia_residual_neural_network). The sum needs the layer’s input and output to have the same [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width), $L_{k-1} = L_k$.
>
> Other names: **skip connection**, **shortcut connection**.

> **NOTE:**
>
> **Example 6 (Twenty layers with and without the skip)** Stack 20 [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) of [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 4 with tanh [units](../chapters/feedforward-networks.llms.md#def-unit) and small [random](https://morrison-lab.github.io/pds/notation.html#def-random) [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter), drawn with a fixed [seed](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed), and pass one [input vector](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature-vector) through them. Compare the [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $\vhidval^{(k)} = f\paren{\va^{(k)}}$ with the [residual](#def-residual-connection) layers $\vhidval^{(k)} = \vhidval^{(k-1)} + f\paren{\va^{(k)}}$, using the same weights for both:
>
> ``` python
> import numpy as np
>
> rng_rc = np.random.default_rng(3)
> width_rc = 4
> # Small weights (sd 0.2), so each layer's change to its input is small.
> Ws_rc = [rng_rc.normal(0, 0.2, (width_rc, width_rc)) for _ in range(20)]
> x_rc = np.array([1, -0.5, 0.25, 2])
>
> h_plain_rc = h_resid_rc = x_rc
> for W in Ws_rc:
>     h_plain_rc = np.tanh(W @ h_plain_rc)               # replaces the input
>     h_resid_rc = h_resid_rc + np.tanh(W @ h_resid_rc)  # adds a change to the input
> print(np.linalg.norm(x_rc), np.linalg.norm(h_plain_rc), np.linalg.norm(h_resid_rc))
> ```
>
>     2.3048861143232218 3.0444300019616166e-09 6.5117504592403
>
> The [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) has [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) 2.30. After 20 plain layers it has norm 3.0e-09: each layer shrank the signal, and little of the input survives. The residual stack still has norm 6.51, because every layer starts from its input and only adds a correction. The same holds for [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) going backward, since the identity path contributes a factor of $1$ at each layer.

> **NOTE:**
>
> **Exercise 57 (Give the gradient a path around the chain)** [Exercise 1](#exr-vanishing-gradient) found that $\vbackerr^{(1)}$ carries one factor of $f'$ for every [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer), and [Exercise 14](#exr-relu-fix) made each factor larger. A [residual connection](#def-residual-connection) attacks the count instead.
>
> Put a residual connection around every hidden layer from $k = 2$ to $K$, with all hidden [widths](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) equal to $L$, and write $\vhidgrad^{(k)} = \derivf{\loss}{\vhidval^{(k)}}$ for the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) with respect to a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s output.
>
> Differentiate $\vhidval^{(k)} = \vhidval^{(k-1)} + f(\va^{(k)})$ to get the recursion that takes $\vhidgrad^{(k)}$ to $\vhidgrad^{(k-1)}$, by way of $\vbackerr^{(k)} = \derivf{\loss}{\va^{(k)}}$.

> **NOTE:**
>
> *Solution 57*.
>
> Let $\mnnwtof{k}_{1:L,:}$ denote $\mnnwtof{k}$ without its [bias](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-intercept-term) [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row), as in [Solution 1](#sol-vanishing-gradient), and let $F^{(k)} = \diag(f'(\va^{(k)}))$. The output of the block depends on its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) twice: directly, and through $\va^{(k)}$. So
>
> $$\derivf{\vhidval^{(k)}}{\vhidval^{(k-1)}}
>   = I + F^{(k)} \pt{\mnnwtof{k}_{1:L,:}}, \tag{3}$$
>
> and the chain rule gives the recursion
>
> $$\vbackerr^{(k)} = f'\paren{\va^{(k)}} \odot \vhidgrad^{(k)},
>   \qquad
>   \vhidgrad^{(k-1)} = \vhidgrad^{(k)}
>     + \mnnwtof{k}_{1:L,:} \, \vbackerr^{(k)}. \tag{4}$$

> **NOTE:**
>
> **Exercise 58 (Give the gradient a path around the chain (part 1b))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> Compare your recursion in [Exercise 57](#exr-residual-connection) with the recursion for the same [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) without the [residual connection](#def-residual-connection).

> **NOTE:**
>
> *Solution 58*. Compared with [Solution 57](#sol-residual-connection), without the [residual connection](#def-residual-connection) the second equation loses its first term: $\vhidgrad^{(k-1)} = \mnnwtof{k}_{1:L,:} \, \vbackerr^{(k)}$. The residual connection hands the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) below a copy of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) it received, and adds the usual matrix-and-$f'$ term on top.

> **NOTE:**
>
> **Exercise 59 (Give the gradient a path around the chain (part 2))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> Unroll your recursion from $\vhidgrad^{(K)}$ down to $\vhidgrad^{(1)}$ as a product of $K - 1$ [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) factors.

> **NOTE:**
>
> *Solution 59*. Substituting the first equation into the second, $\vhidgrad^{(k-1)} = \paren{I + \mnnwtof{k}_{1:L,:} F^{(k)}} \vhidgrad^{(k)}$, so
>
> $$\vhidgrad^{(1)}
>   = \paren{I + \mnnwtof{2}_{1:L,:} F^{(2)}}
>     \paren{I + \mnnwtof{3}_{1:L,:} F^{(3)}} \cdots
>     \paren{I + \mnnwtof{K}_{1:L,:} F^{(K)}} \vhidgrad^{(K)}. \tag{5}$$

> **NOTE:**
>
> **Exercise 60 (Give the gradient a path around the chain (part 2b))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> In the expansion of the product of [Exercise 59](#exr-residual-connection-part2), find the term that carries no factor of $f'$ at all.

> **NOTE:**
>
> *Solution 60*. Expanding the product of [Solution 59](#sol-residual-connection-part2) gives $2^{K-1}$ terms, one for each choice of which factors contribute their $\mnnwt F$ part and which contribute $I$. Choosing $I$ every time gives $\vhidgrad^{(K)}$ itself, with no factor of $f'$ and no [weight](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix): the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) arriving at the top of the stack reaches [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $1$ at full size. The other terms add to it, and the shortest of them passes through one block.

> **NOTE:**
>
> **Exercise 61 (Give the gradient a path around the chain (part 2c))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> How many factors of $f'$ does $\vbackerr^{(1)}$ then carry along the term of [Exercise 60](#exr-residual-connection-part2b), compared with the $K$ of [Solution 2](#sol-vanishing-gradient-part1b)?

> **NOTE:**
>
> *Solution 61*. Along the term of [Solution 60](#sol-residual-connection-part2b), $\vbackerr^{(1)} = F^{(1)} \vhidgrad^{(1)}$ carries **one** factor of $f'$, where [Exercise 1](#exr-vanishing-gradient)’s $\vbackerr^{(1)}$ carried $K$. Along that term the bound $4^{-K}$ becomes $4^{-1}$, whatever the [depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth).

> **NOTE:**
>
> **Exercise 62 (Give the gradient a path around the chain (part 3))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> With $f = \relu$, set every [weight](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) in $\mnnwtof{2}, \ldots, \mnnwtof{K}$ to zero.
>
> What does the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) compute?

> **NOTE:**
>
> *Solution 62*. With $f = \relu$ and $\mnnwtof{k} = 0$, each block has $\va^{(k)} = \vzero$ and $f(\vzero) = \vzero$, so $\vhidval^{(k)} = \vhidval^{(k-1)}$: every block is the identity, and the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) computes exactly what its first [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) and [output layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-output-layer) compute on their own. A [residual](#def-residual-connection) network can start as a shallow one and use its extra [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) only where they help. A plain stack has no such default: to pass its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) through unchanged, each layer would have to learn the identity from its [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter).

> **NOTE:**
>
> **Exercise 63 (Give the gradient a path around the chain (part 3b))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> With the [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) of [Exercise 62](#exr-residual-connection-part3) set to zero and $f = \mathrm{ReLU}$, what is $\vhidgrad^{(1)}$?

> **NOTE:**
>
> *Solution 63*. With the zero [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) of [Solution 62](#sol-residual-connection-part3), the recursion of [Solution 57](#sol-residual-connection) gives $\vhidgrad^{(k-1)} = \vhidgrad^{(k)}$ at every block, so $\vhidgrad^{(1)} = \vhidgrad^{(K)}$.

> **NOTE:**
>
> **Exercise 64 (Give the gradient a path around the chain (part 3c))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> Now set every [weight](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) in $\mnnwtof{2}, \ldots, \mnnwtof{K}$ to zero with $f = \sigmoid$.
>
> What does each block add to its [input](https://morrison-lab.github.io/mcs/chapters/functions.html#def-argument) instead?

> **NOTE:**
>
> *Solution 64*. With $f = \sigmoid$ the zero [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) of [Solution 62](#sol-residual-connection-part3) give $\sigmoid(0) = 1/2$, so each block adds $1/2$ to every [unit](../chapters/feedforward-networks.llms.md#def-unit).

> **NOTE:**
>
> **Exercise 65 (Give the gradient a path around the chain (part 4))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> Repeating [Section 2](#sec-vanishing-experiment) on the same $200$ [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network), with a [residual connection](#def-residual-connection) around each of [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) $2$ to $10$, moves the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) at [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $1$ from $1.11 \times 10^{-6}$ to $0.95$. The geometric-mean ratio between consecutive hidden layers, leaving out the [output layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-output-layer), falls from $4.22$ to $1.10$, and the gradient norm at the output layer rises from $2.12$ to $21.1$. Say which of these numbers [Exercise 60](#exr-residual-connection-part2b) [predicted](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction).

> **NOTE:**
>
> *Solution 65*. The measurement uses the same draws as [Section 2](#sec-vanishing-experiment), so the two runs see the same $200$ [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network), [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) and [targets](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable). Without the [residual connections](#def-residual-connection), it reproduces the [norms](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) printed there, which the page checks before quoting either set.
>
> Show code
>
> ``` python
> # The measurement of the vanishing-gradient experiment, on the same draws, with an
> # optional residual connection around hidden layers 2 to K. Besides the
> # per-layer gradient norms it returns the average norm of [1; h^(K)], the
> # input to the output layer.
> def measure_residual(act, dact, residual, K=10, L=20, D=20, C=3, N=200,
>                      seed=0):
>     rng = np.random.default_rng(seed)
>     widths = [D] + [L] * K + [C]
>     norms = np.zeros(K + 1)
>     stream = 0.0
>     for _ in range(N):
>         W = [rng.normal(0, 1 / np.sqrt(widths[k] + 1),
>                         (widths[k] + 1, widths[k + 1]))
>              for k in range(K + 1)]
>         post = [np.concatenate(([1.0], rng.normal(0, 1, D)))]
>         pre, outs = [], []
>         for k in range(K + 1):
>             a = W[k].T @ post[k]
>             pre.append(a)
>             if k < K:
>                 out = act(a)
>                 outs.append(out)
>                 h = out + post[k][1:] if residual and k >= 1 else out
>                 post.append(np.concatenate(([1.0], h)))
>         stream += np.linalg.norm(post[K])
>         e = np.exp(pre[K] - pre[K].max())
>         t = np.zeros(C)
>         t[rng.integers(C)] = 1.0
>         d = e / e.sum() - t
>         norms[K] += np.linalg.norm(np.outer(post[K], d))
>         eps = W[K][1:, :] @ d
>         for k in range(K - 1, -1, -1):
>             d = eps * dact(outs[k])
>             norms[k] += np.linalg.norm(np.outer(post[k], d))
>             if k > 0:
>                 eps = (eps if residual else 0) + W[k][1:, :] @ d
>     return norms / N, stream / N
>
>
> sigmoid = lambda a: 1 / (1 + np.exp(-a))
> dsigmoid = lambda h: h * (1 - h)
> plain_norms, plain_stream = measure_residual(sigmoid, dsigmoid, False)
> res_norms, res_stream = measure_residual(sigmoid, dsigmoid, True)
> ```
>
> [Solution 60](#sol-residual-connection-part2b) [predicted](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) the first number. The [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) at [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $1$ grows by a factor of $8.6 \times 10^{5}$, from $1.11 \times 10^{-6}$ to $0.95$, and the ratio between consecutive [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) falls from $4.22$, the $1/4$ of [Exercise 1](#exr-vanishing-gradient) made visible, to $1.10$. These ratios leave out the [output layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-output-layer), so the first differs a little from the $4.25$ of [Section 2](#sec-vanishing-experiment); with the residual connections the output layer’s gradient rises for a separate reason, explained in [Solution 67](#sol-residual-connection-part4c).

> **NOTE:**
>
> **Exercise 66 (Give the gradient a path around the chain (part 4b))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> Say why the [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer)’ [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of [Exercise 65](#exr-residual-connection-part4) are still not all equal.

> **NOTE:**
>
> *Solution 66*. In the measurement of [Solution 65](#sol-residual-connection-part4), the [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer)’ [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) still differ, for two reasons. Each $\derivf{\loss}{\mnnwtof{k}} = [1;\, \vhidval^{(k-1)}] \pt{\vbackerr^{(k)}}$ still has its own factor of $f'$ in $\vbackerr^{(k)}$, which [Solution 60](#sol-residual-connection-part2b) cannot remove because it sits inside the block, not on the path around it. And its other factor, $\vhidval^{(k-1)}$, gets larger towards the output. [Layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $1$ is the exception: its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) is $\vx$ itself, whose entries are not squashed into $(0, 1)$.

> **NOTE:**
>
> **Exercise 67 (Give the gradient a path around the chain (part 4c))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> Use [Exercise 64](#exr-residual-connection-part3c) to explain the rise at the [output layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-output-layer) in [Exercise 65](#exr-residual-connection-part4).

> **NOTE:**
>
> *Solution 67*. The rise at the [output layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-output-layer) in [Solution 65](#sol-residual-connection-part4) is [Solution 64](#sol-residual-connection-part3c)’s [sigmoid](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) case. Every block adds an output in $(0, 1)$ to the stream, and the $K - 1 = 9$ blocks of the measurement, each adding $1/2$ ([Solution 64](#sol-residual-connection-part3c)), add $4.5$ to each entry of $\vhidval^{(1)}$ between them, so the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) to the output layer has [average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) $22.8$ with the [residual connections](#def-residual-connection), against $2.5$ without them. The output layer’s [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is that input times $\vbackerr^{(K+1)}$, so it rises with it, from $2.12$ to $21.1$. A deeper stack would push it further.

> **NOTE:**
>
> **Exercise 68 (Give the gradient a path around the chain (part 4d))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> Say what a transformer [pairs](https://morrison-lab.github.io/mcs/chapters/cartesian-products.html#def-ordered-pair) with each [residual connection](#def-residual-connection) to stop the rise at the [output layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-output-layer) in [Exercise 65](#exr-residual-connection-part4).

> **NOTE:**
>
> *Solution 68*. To stop that rise ([Solution 67](#sol-residual-connection-part4c)), a transformer follows each [residual connection](#def-residual-connection) with a [layer normalization](../chapters/normalization.llms.md#def-layer-norm), which rescales each position’s vector to [mean](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) $0$ and [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $1$ before a learned scale and shift; this pairing is the “Add & [Norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm)” of [Attention and Transformers](../chapters/attention-transformers.llms.md).

> **NOTE:**
>
> **Exercise 69 (Give the gradient a path around the chain (part 5))** Use the setup of [Exercise 57](#exr-residual-connection).
>
> The sum in [Definition 7](#def-residual-connection) needs $L_{k-1} = L_k$. Suggest how to keep a path around a [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) that changes the [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width).

> **NOTE:**
>
> *Solution 69*. Replace the identity on the path around the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) with a [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix):
>
> $$\vhidval^{(k)} = P^{(k)} \vhidval^{(k-1)} + f\paren{\va^{(k)}},$$
>
> where $P^{(k)}$ is $L_k \times L_{k-1}$, either learned or fixed. He and colleagues describe a learned linear [projection](https://morrison-lab.github.io/lads/linear-algebra-direct-sums.html#def-projection) of this kind and a fixed one that pads the shorter vector with zeros, keeping the identity wherever the [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) does not change [\[11, Secs. 3.2–3.3\]](#ref-he2016resnet), and find the learned projection only slightly better [\[11, Sec. 4.1\]](#ref-he2016resnet). The path around the layer then multiplies the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) by $\pt{P^{(k)}}$ once, rather than by a chain of matrices and $f'$ factors.

> **NOTE:**
>
> *Remark 2* (Shattered gradients). A [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) can be the right size and still be useless. Balduzzi and colleagues compared the gradients of [deep](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) rectifier [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) at nearby [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input). In a plain network the [correlation](https://morrison-lab.github.io/pds/variance-covariance.html#def-correlation) between them falls like $2^{-L}$ with [depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) $L$, until the gradient resembles white [noise](https://morrison-lab.github.io/lds/chapters/noise.html#def-noise). [Residual connections](#def-residual-connection) like those of [Definition 7](#def-residual-connection) slow this decay to $(3/4)^{L}$, and with [batch normalization](../chapters/normalization.llms.md#def-batch-norm) added the correlation falls only like $1/\sqrt{L}$ [\[13, Secs. 3.1–3.3\]](#ref-balduzzi2017shattered). Descent on such a gradient makes no consistent progress, and checking the gradient’s [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm), which catches vanishing and [exploding gradients](#def-exploding-gradient), does not catch this shattering.

> **NOTE:**
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) covers initialization in section 7.5 and residual networks in chapter 11 [\[14, Ch. 7, 11\]](#ref-prince2023understanding).
> - [Section 5.4](https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html) of Zhang et al. [\[15\]](#ref-zhang2023dive) covers [vanishing gradient](../chapters/backpropagation.llms.md#def-vanishing-gradient)s, [exploding gradient](#def-exploding-gradient)s, and initialization.
> - *Deep Learning*’s [chapter 8](https://www.deeplearningbook.org/contents/optimization.html) covers what makes a deep network hard to train and how to choose its starting weights [\[9, Secs. 8.2, 8.4\]](#ref-goodfellow2016deep).

# 6 Gradients with respect to the input

Back-propagation differentiates the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) with respect to the *[weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter)*, but the chain rule works for any variable it is applied to. Run the same backward sweep one step further, across $\mnnwt$, and it returns the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) with respect to the **[input](https://morrison-lab.github.io/pds/loss-risk.html#def-input)**:

$$\derivf{\loss}{\vx_{1:\ninputvars}} = \mnnwt_{1:\ninputvars,\,:}\;\vbackerr^{\,a}. \tag{6}$$

That crossing is the one the [hidden-gradient exercise](https://morrison-lab.github.io/lds/chapters/backpropagation.html#exr-hidden-gradient) of the DATA 571 notes made across $\matr{U}$, with the [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) for the constant dropped for the same reason: the constant is not an input anyone can change.

That [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) answers a different question — not “how should the [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) change?” but “which parts of *this input* is the [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-predicted-value) sensitive to?” Starting the sweep from the [indicator](https://morrison-lab.github.io/mds/indicator-functions.html#def-indicator-function) of one [class](https://morrison-lab.github.io/sds/classification.html#def-class) in place of $\vy - \vt$ gives the gradient of that class’s score instead of the loss’s.

> **NOTE:**
>
> **Definition 8 (Saliency map)** For an image [classifier](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-classification), a **saliency map** is the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of the [predicted](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) [class](https://morrison-lab.github.io/sds/classification.html#def-class)’s score with respect to each pixel of one [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) image, displayed as a picture. A large magnitude at a pixel means a small change to that pixel would move the [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-predicted-value) noticeably.

> **NOTE:**
>
> **Example 7 (Which pixels decide a 3 versus an 8)** Scikit-learn’s `digits` data [\[16\]](#ref-pedregosa2011scikit) are $8 \times 8$ gray-scale images of handwritten digits. Fit a [logistic regression](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#def-logistic-regression) that tells 3s from 8s, and take one 8. The [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of its [predicted probability](https://morrison-lab.github.io/sds/classification.html#def-predicted-probability) of “8” with respect to the 64 pixels is the [saliency map](#def-saliency-map) of [Definition 8](#def-saliency-map). For a logistic regression, $p = \sigmoidf{\dprod{\vw}{\vx} + b}$, so $\grad_{\vx}\, p = p(1 - p)\,\vw$:
>
> Show code
>
> ``` python
> import matplotlib.pyplot as plt
> import numpy as np
> from sklearn.datasets import load_digits
> from sklearn.linear_model import LogisticRegression
>
> digits_sm = load_digits()
> keep_sm = np.isin(digits_sm.target, [3, 8])
> X_sm = digits_sm.data[keep_sm] / 16.0        # pixel values scaled to [0, 1]
> y_sm = (digits_sm.target[keep_sm] == 8).astype(int)
>
> clf_sm = LogisticRegression(max_iter=1000).fit(X_sm, y_sm)
>
> # Take the first image of an 8, and compute p(1 - p) * w, the gradient of p with respect to the pixels.
> i_sm = int(np.flatnonzero(y_sm == 1)[0])
> p_sm = clf_sm.predict_proba(X_sm[i_sm:i_sm + 1])[0, 1]
> saliency_sm = p_sm * (1 - p_sm) * clf_sm.coef_[0]
>
> fig, axes = plt.subplots(1, 2, figsize=(6, 3), layout="constrained")
> axes[0].imshow(X_sm[i_sm].reshape(8, 8), cmap="Greys");
> axes[0].set_title("an 8");
> bound_sm = np.abs(saliency_sm).max()
> axes[1].imshow(saliency_sm.reshape(8, 8), cmap="coolwarm", vmin=-bound_sm, vmax=bound_sm);
> axes[1].set_title("saliency map");
> for ax in axes:
>     ax.set_xticks([]);
>     ax.set_yticks([]);
> plt.show()
> ```
>
> > **NOTE:**
> >
> > [![Two 8 by 8 pixel images side by side. The left shows a handwritten digit 8 in grey. The right shows a map of the same pixels in red and blue, where red marks pixels whose increase raises the probability of the class 8 and blue marks pixels whose increase lowers it.](training-deep-networks_files/figure-html/fig-saliency-map-1.png)](training-deep-networks_files/figure-html/fig-saliency-map-1.png "Figure 2: One image of an 8 from the scikit-learn digits data (left) and its saliency map for the class 8 (right). Red pixels would raise the predicted probability of 8 if they were darker; blue pixels would lower it.")
> >
> > Figure 2: One image of an 8 from the scikit-learn digits data (left) and its saliency map for the class 8 (right). Red pixels would raise the predicted probability of 8 if they were darker; blue pixels would lower it.
>
> The [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) gives this image a [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) of 0.985 of being an 8. Because the model’s [log odds](https://morrison-lab.github.io/pds/probability-basics.html#def-log-odds) are [affine](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-map) in the pixels, the map is the [weight](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) vector times the [scalar](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-scalar) $p(1 - p)$, so its pattern is the same for every image and only its size changes with the confidence: it is largest for images the model is unsure about, and nearly zero for images it is sure of. For a [deep](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network), where the gradient depends on the image, the map differs from image to image.

> **NOTE:**
>
> GeeksforGeeks explains [saliency maps](https://www.geeksforgeeks.org/machine-learning/what-is-saliency-map/) [\[17\]](#ref-gfg2021saliency).

A [saliency map](#def-saliency-map) costs one backward sweep and one extra [matrix-vector product](https://morrison-lab.github.io/lads/linear-algebra-matrix-multiplication.html#def-matvec-mult), because the computation already exists for [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training).

> **NOTE:**
>
> A small change to an input, chosen with the network’s [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient), can make the network misread it. An input changed on purpose in this way is an adversarial example.
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) has a notebook on [adversarial attacks](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap20/20_4_Adversarial_Attacks.ipynb) [\[14, Ch. 20\]](#ref-prince2023understanding).
> - [CS231n](https://cs231n.stanford.edu/schedule.html) covers adversarial examples with feature visualization in lecture 9 [\[18, lecture 9\]](#ref-adeli2026cs231n).
> - *Deep Learning*’s [section 7.13](https://www.deeplearningbook.org/contents/regularization.html) covers training a network on such inputs [\[9, Sec. 7.13\]](#ref-goodfellow2016deep).

# 7 References

\[1\]

GeeksforGeeks, “Vanishing and exploding gradients problems in deep learning.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/deep-learning/vanishing-and-exploding-gradients-problems-in-deep-learning/>

\[2\]

GeeksforGeeks, “ReLU activation function in deep learning.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/deep-learning/relu-activation-function-in-deep-learning/>

\[3\]

K. He, X. Zhang, S. Ren, and J. Sun, “Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification,” in *Proceedings of the IEEE international conference on computer vision*, 2015, pp. 1026–1034. Available: <https://arxiv.org/abs/1502.01852>

\[4\]

Wikipedia contributors, “Vanishing gradient problem — Wikipedia, the free encyclopedia.” 2026. Available: <https://en.wikipedia.org/wiki/Vanishing_gradient_problem>

\[5\]

X. Glorot and Y. Bengio, “Understanding the difficulty of training deep feedforward neural networks,” in *Proceedings of the thirteenth international conference on artificial intelligence and statistics*, in Proceedings of machine learning research, vol. 9. PMLR, 2010, pp. 249–256. Available: <https://proceedings.mlr.press/v9/glorot10a.html>

\[6\]

GeeksforGeeks, “Weight initialization techniques for deep neural networks.” GeeksforGeeks, tutorial article, 2025. Available: <https://www.geeksforgeeks.org/machine-learning/weight-initialization-techniques-for-deep-neural-networks/>

\[7\]

R. Pascanu, T. Mikolov, and Y. Bengio, “On the difficulty of training recurrent neural networks,” in *Proceedings of the 30th international conference on machine learning*, 2013, pp. 1310–1318. Available: <https://arxiv.org/abs/1211.5063>

\[8\]

G. James, D. Witten, T. Hastie, and R. Tibshirani, *An introduction to statistical learning with applications in R*, 2nd ed. Springer, 2021. doi: [10.1007/978-1-0716-1418-1](https://doi.org/10.1007/978-1-0716-1418-1).

\[9\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

\[10\]

Wikipedia contributors, “Rectified linear unit — Wikipedia, the free encyclopedia.” 2026. Available: <https://en.wikipedia.org/wiki/Rectified_linear_unit>

\[11\]

K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proceedings of the IEEE conference on computer vision and pattern recognition*, 2016, pp. 770–778. doi: [10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).

\[12\]

Wikipedia contributors, “Residual neural network — Wikipedia, the free encyclopedia.” 2026. Available: <https://en.wikipedia.org/wiki/Residual_neural_network>

\[13\]

D. Balduzzi, M. Frean, L. Leary, J. P. Lewis, K. W.-D. Ma, and B. McWilliams, “The shattered gradients problem: If resnets are the answer, then what is the question?” in *Proceedings of the 34th international conference on machine learning*, 2017, pp. 342–350. Available: <https://arxiv.org/abs/1702.08591>

\[14\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[15\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

\[16\]

F. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011, Available: <https://jmlr.org/papers/v12/pedregosa11a.html>

\[17\]

GeeksforGeeks, “What is saliency map?” GeeksforGeeks, tutorial article, 2021. Available: <https://www.geeksforgeeks.org/machine-learning/what-is-saliency-map/>

\[18\]

F.-F. Li and E. Adeli, “CS231n: Deep learning for computer vision, spring 2026.” Stanford University, course website, 2026. Available: <https://cs231n.stanford.edu/>

Back to top
