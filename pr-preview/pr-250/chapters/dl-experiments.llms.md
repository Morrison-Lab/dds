# Running Deep Learning Experiments

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-28

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers his module on running [deep learning](../chapters/course-overview.llms.md#def-deep-learning) experiments. The exercises are new.

# 1 Welcome

## 1.1 Plan for this lecture

Earlier chapters [trained](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) with settings picked for them: a [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate), a [width](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width), and a number of [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch). The topic here is choosing such settings with experiments, and deciding what the experiments show:

1.  how much a score changes when only the random [seed](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed) changes;
2.  how many [seeds](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed) a comparison needs;
3.  how to compare two [widths](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width) fairly when the best learning rate depends on the width;
4.  how to lay out a sweep of learning rates, and check that it was wide enough;
5.  when training longer would help;
6.  what it takes to run the same experiment twice and get the same numbers.

[lds’s chapter on machine learning experiments](https://morrison-lab.github.io/lds/chapters/ml-experimentation.html) covers what holds for any [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model): the training, [validation](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set), and [test sets](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set), data snooping, and grid and random search.

## 1.2 The digits

Show code

``` python
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

digits = pd.read_csv("data/optdigits-test.csv", header=None)
x = torch.tensor(digits.iloc[:, :64].to_numpy(), dtype=torch.float32) / 16
y = torch.tensor(digits[64].to_numpy())
order = torch.randperm(len(x), generator=torch.Generator().manual_seed(481))
train_idx, val_idx = order[:500], order[500:1000]
n_train, n_val = len(train_idx), len(val_idx)
n_unused = len(x) - n_train - n_val
loss_fn = nn.CrossEntropyLoss()


def train_and_score(width, lr, seed, n_epochs=20, batch_size=50):
    # One training run: an MLP with one hidden layer of `width` ReLU units,
    # trained by minibatch SGD. Returns the validation accuracy after each epoch.
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, 10))
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    shuffler = torch.Generator().manual_seed(seed)
    scores = []
    for epoch in range(n_epochs):
        for batch in torch.randperm(len(train_idx), generator=shuffler).split(batch_size):
            rows = train_idx[batch]
            optimizer.zero_grad()
            loss_fn(net(x[rows]), y[rows]).backward()
            optimizer.step()
        with torch.no_grad():
            correct = net(x[val_idx]).argmax(dim=1) == y[val_idx]
        scores.append(correct.float().mean().item())
    return scores


print(f"training images: {n_train}, validation images: {n_val}, unused images: {n_unused}")
```

    training images: 500, validation images: 500, unused images: 797

The exercises use the 1,797 digits of [`data/optdigits-test.csv`](data/optdigits-test.csv) [\[1\]](#ref-alpaydin1998optdigits), each an 8 by 8 image with 64 pixels. 500 random images form the [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) and another 500 the [validation set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-validation-set). The other 797 stay unused, as a [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set) would until the model is final. `train_and_score()` builds an [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) with one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) of `width` [ReLU](../chapters/feedforward-networks.llms.md#def-relu) [units](../chapters/feedforward-networks.llms.md#def-unit). It trains the MLP by [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) [SGD](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-sgd) with [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) `lr`, 50 images to a minibatch, for 20 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) unless asked for more. It returns the [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) on the validation set after each [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch).

# 2 Settings and seeds

## 2.1 What training does not learn

> **NOTE:**
>
> **Exercise 1 (Settings that training does not learn)** List the numbers that `train_and_score()` uses but [SGD](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-sgd) never changes.

> **NOTE:**
>
> *Solution 1*. [SGD](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-sgd) changes only the weights and biases of the two `nn.Linear` layers. These numbers are set before training starts, and stay as set:
>
> - the [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) of the [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer), `width`;
> - the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate), `lr`;
> - the number of [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch), `n_epochs`;
> - the [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) size, `batch_size`;
> - the random seed, `seed`;
> - the sizes of the training and [validation sets](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-validation-set), 500 and 500.
>
> The first four are [hyperparameters](https://morrison-lab.github.io/lds/chapters/model-selection.html#sec-hyperparameters): settings that we choose, rather than learn from the data. So are choices that are not numbers, such as SGD itself, the [ReLU](../chapters/feedforward-networks.llms.md#def-relu) activation and the single hidden layer. The seed is not a setting of that kind. No seed suits new data better than another, so a seed chosen for its validation score has been fitted to noise. The set sizes are a choice about the data, not the model.

## 2.2 The same settings, ten seeds

> **NOTE:**
>
> **Exercise 2 (Ten seeds)** Train a network of [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 64 with [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.1 once for each seed from 0 to 9. How much does the final validation [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) vary?

> **NOTE:**
>
> *Solution 2*.
>
> Show code
>
> ``` python
> wide_scores = torch.tensor([train_and_score(64, 0.1, seed)[-1] for seed in range(10)])
> seed_low, seed_high = wide_scores.min().item(), wide_scores.max().item()
> seed_sd = wide_scores.std().item()
> print("accuracy with each seed:", [round(score, 3) for score in wide_scores.tolist()])
> ```
>
>     accuracy with each seed: [0.89, 0.886, 0.874, 0.896, 0.876, 0.892, 0.904, 0.89, 0.89, 0.896]
>
> Show code
>
> ``` python
> print(f"lowest: {seed_low:.3f}, highest: {seed_high:.3f}")
> ```
>
>     lowest: 0.874, highest: 0.904
>
> Show code
>
> ``` python
> print(f"standard deviation: {seed_sd:.4f}")
> ```
>
>     standard deviation: 0.0090
>
> The ten validation [accuracies](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) run from 0.874 to 0.904, with standard deviation 0.009. Only the seed changed between the runs. The seed sets the starting weights and the order of the [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch). So two runs can differ by about 0.03 in validation [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) with every [hyperparameter](https://morrison-lab.github.io/lds/chapters/model-selection.html#sec-hyperparameters) the same.

## 2.3 The noise in a comparison

> **NOTE:**
>
> **Exercise 3 (The noise in a difference of two means)**
>
> [Train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) with one choice of settings once for each of $n$ [seeds](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed), and let $U_1, \dots, U_n$ be the [validation](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set) [accuracies](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy). Do the same with another choice of settings and $n$ other seeds, for accuracies $V_1, \dots, V_n$. Take the accuracies of each choice as [IID](https://morrison-lab.github.io/pds/independence.html#def-iid), with [variances](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $\Var{U}$ and $\Var{V}$, and the $U_i$ as [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) of the $V_i$.
>
> What is the [standard error](https://morrison-lab.github.io/sds/estimation.html#def-SE) of the difference between the two [sample means](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean), $\samplemean{U}{n} - \samplemean{V}{n}$?

> **NOTE:**
>
> *Solution 3*.
>
> The [variance of](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) a [sample mean](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) of $n$ [IID](https://morrison-lab.github.io/pds/independence.html#def-iid) values is the variance of one value divided by $n$ ([pds](https://morrison-lab.github.io/pds/limit-theorems.html#cor-mean-iid-moments)). The variance of a [sum](https://morrison-lab.github.io/mds/algebra-sums.html#def-summation) of [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) values is the sum of their [variances](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) ([pds](https://morrison-lab.github.io/pds/covariance-matrix.html#cor-var-sum-indpt)). So:
>
> $$\begin{aligned}
> \Var{\samplemean{U}{n} - \samplemean{V}{n}}
> &= \Var{\samplemean{U}{n} + (-1) \samplemean{V}{n}}
> && \text{(subtracting is adding the negative)}\\
> &= \Var{\samplemean{U}{n}} + \Var{(-1) \samplemean{V}{n}}
> && \text{(the }U_i\text{ and the }V_i\text{ are independent)}\\
> &= \Var{\samplemean{U}{n}} + (-1)^2 \Var{\samplemean{V}{n}}
> && \text{(a constant factor comes out squared)}\\
> &= \Var{\samplemean{U}{n}} + \Var{\samplemean{V}{n}}
> && \text{(} (-1)^2 = 1 \text{)}\\
> &= \frac{\Var{U}}{n} + \frac{\Var{V}}{n}
> && \text{(variance of a sample mean)}\\
> &= \frac{\Var{U} + \Var{V}}{n}
> && \text{(common denominator)}
> \end{aligned}
> \tag{1}$$
>
> The [standard error](https://morrison-lab.github.io/sds/estimation.html#def-SE) is the [standard deviation](https://morrison-lab.github.io/pds/variance-covariance.html#def-sd) of the difference, which is the [square root](https://morrison-lab.github.io/mds/algebra-basics.html#def-square-root) of its variance:
>
> $$\SE{\samplemean{U}{n} - \samplemean{V}{n}} = \sqrt{\frac{\Var{U} + \Var{V}}{n}}.
> \tag{2}$$

> **NOTE:**
>
> **Theorem 1 (The standard error of a difference between two mean scores shrinks like** $1/\sqrt{n}$)
>
> Let $U_1, \dots, U_n$ and $V_1, \dots, V_n$ be the scores of two choices of settings, each [trained](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) with $n$ [seeds](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed). If the scores of each choice are [IID](https://morrison-lab.github.io/pds/independence.html#def-iid) with finite [variances](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $\Var{U}$ and $\Var{V}$, and the $U_i$ are [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) of the $V_i$, then the [standard error](https://morrison-lab.github.io/sds/estimation.html#def-SE) $\SE{\samplemean{U}{n} - \samplemean{V}{n}}$ of the difference between their [sample means](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) shrinks like $1/\sqrt{n}$:
>
> $$\SE{\samplemean{U}{n} - \samplemean{V}{n}} = \sqrt{\frac{\Var{U} + \Var{V}}{n}}.
> \tag{3}$$

> **NOTE:**
>
> *Proof*. By [Solution 3](#sol-gap-se).

> **NOTE:**
>
> **Example 1 (Two settings that vary like width 64)**
>
> Show code
>
> ``` python
> def gap_se_if(sd, n):
>     # Standard error of a difference between two means of n scores,
>     # when the scores in both groups have standard deviation sd.
>     return (2 * sd**2 / n) ** 0.5
>
>
> se_1, se_10 = gap_se_if(seed_sd, 1), gap_se_if(seed_sd, 10)
> print(f"standard error with 1 seed each:   {se_1:.4f}")
> ```
>
>     standard error with 1 seed each:   0.0128
>
> Show code
>
> ``` python
> print(f"standard error with 10 seeds each: {se_10:.4f}")
> ```
>
>     standard error with 10 seeds each: 0.0040
>
> Suppose the scores of two settings both vary from [seed](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed) to seed as much as the runs of [Solution 2](#sol-seed-spread), with [standard deviation](https://morrison-lab.github.io/pds/variance-covariance.html#def-sd) 0.0090. By [Theorem 1](#thm-gap-se), the difference between one run of each has [standard error](https://morrison-lab.github.io/sds/estimation.html#def-SE) 0.0128. With ten runs of each, the difference between the [sample means](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) has standard error 0.0040, smaller by a factor of $\sqrt{10} \approx 3.2$.

## 2.4 One run of each

> **NOTE:**
>
> **Exercise 4 (One run of each)**
>
> Show code
>
> ``` python
> narrow_seed0 = train_and_score(32, 0.1, 0)[-1]
> wide_seed0 = wide_scores[0].item()
> print(f"accuracy with seed 0, width 32: {narrow_seed0:.3f}")
> ```
>
>     accuracy with seed 0, width 32: 0.882
>
> Show code
>
> ``` python
> print(f"accuracy with seed 0, width 64: {wide_seed0:.3f}")
> ```
>
>     accuracy with seed 0, width 64: 0.890
>
> With seed 0 and [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.1, a network of [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 32 reaches validation [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) 0.882, and one of width 64 reaches 0.890. Does this show that width 64 is better at this learning rate?

> **NOTE:**
>
> *Solution 4*.
>
> Show code
>
> ``` python
> # Seeds 10 to 19: wide_scores used 0 to 9, and a seed also sets the order of the images.
> narrow_scores = torch.tensor([train_and_score(32, 0.1, seed)[-1] for seed in range(10, 20)])
> mean_gap = (wide_scores.mean() - narrow_scores.mean()).item()
> gap_se = ((wide_scores.var() + narrow_scores.var()) / 10).sqrt().item()
> print(f"mean accuracy, width 32: {narrow_scores.mean().item():.4f}")
> ```
>
>     mean accuracy, width 32: 0.8822
>
> Show code
>
> ``` python
> print(f"mean accuracy, width 64: {wide_scores.mean().item():.4f}")
> ```
>
>     mean accuracy, width 64: 0.8894
>
> Show code
>
> ``` python
> print(f"difference:              {mean_gap:.4f}")
> ```
>
>     difference:              0.0072
>
> Show code
>
> ``` python
> print(f"its standard error:      {gap_se:.4f}")
> ```
>
>     its standard error:      0.0041
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def plot_seed_rows():
> >     fig, ax = plt.subplots(figsize=(6, 2.4), layout="constrained")
> >     for row, scores in enumerate([narrow_scores, wide_scores]):
> >         ax.scatter(scores, [row] * 10, color="C0", alpha=0.6)
> >         ax.plot([scores.mean()] * 2, [row - 0.2, row + 0.2], color="black")
> >     ax.set_yticks([0, 1], ["32", "64"])
> >     ax.set_ylim(-0.5, 1.5)
> >     ax.set_xlabel("validation accuracy")
> >     ax.set_ylabel("width")
> >
> >
> > plot_seed_rows()
> > plt.show()
> > ```
> >
> > [![Validation accuracy of twenty runs in two rows of ten dots, one row for width 32 and one for width 64. The two rows overlap. A vertical bar marks each row's mean. The two means are closer together than the dots in either row are spread.](dl-experiments_files/figure-html/unnamed-chunk-8-1.png)](dl-experiments_files/figure-html/unnamed-chunk-8-1.png "Figure 1: Validation accuracy of ten runs at each width, one dot for each seed. Each vertical bar marks the mean of the dots beside it.")
> >
> > Figure 1: [Validation](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set) [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) of ten runs at each [width](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width), one dot for each [seed](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed). Each vertical bar marks the mean of the dots beside it.
>
> No. The two runs differ by 0.008, less than the 0.030 that the seed alone moved [width](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width) 64 in [Solution 2](#sol-seed-spread). Ten runs of width 32, with ten other seeds so that the two widths’ scores are [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt), say more: the mean [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) of width 64 is higher by 0.0072. By [Theorem 1](#thm-gap-se), with the [sample variances](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-variance) in place of the true ones, that difference has [standard error](https://morrison-lab.github.io/sds/estimation.html#def-SE) 0.0041. So the difference is less than two standard errors from 0, and ten seeds each do not settle the question either: the dots of the two widths in [Figure 1](#fig-one-seed) overlap. A comparison of single runs measures the two seeds as much as the two [widths](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width).

## 2.5 Seeds for a small difference

> **NOTE:**
>
> **Exercise 5 (Seeds for a small difference)**
>
> Two choices of settings have mean [validation](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set) [accuracies](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) that differ by $d > 0$. Their scores have [variances](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $\Var{U}$ and $\Var{V}$, as in [Theorem 1](#thm-gap-se).
>
> How many [seeds](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed) $n$ does each choice need for the difference $d$ to be at least two [standard errors](https://morrison-lab.github.io/sds/estimation.html#def-SE) of the difference between their [sample means](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean)?

> **NOTE:**
>
> *Solution 5*.
>
> By [Theorem 1](#thm-gap-se), the difference $d$ is at least two [standard errors](https://morrison-lab.github.io/sds/estimation.html#def-SE) when:
>
> $$\begin{aligned}
> d &\ge 2 \sqrt{\frac{\Var{U} + \Var{V}}{n}}\\
> \iff d^2 &\ge \frac{4 \paren{\Var{U} + \Var{V}}}{n}
> && \text{(square both sides, which are positive)}\\
> \iff n d^2 &\ge 4 \paren{\Var{U} + \Var{V}}
> && \text{(multiply by } n > 0 \text{)}\\
> \iff n &\ge \frac{4 \paren{\Var{U} + \Var{V}}}{d^2}
> && \text{(divide by } d^2 > 0 \text{)}
> \end{aligned}
> \tag{4}$$

> **NOTE:**
>
> **Corollary 1 (The number of seeds needed grows like** $1/d^2$)
>
> By [Theorem 1](#thm-gap-se), a difference $d > 0$ between the mean scores of two choices of settings is at least two [standard errors](https://morrison-lab.github.io/sds/estimation.html#def-SE) of the difference between their [sample means](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-mean) exactly when the number of [seeds](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed) for each choice, $n$, is at least four times the [sum](https://morrison-lab.github.io/mds/algebra-sums.html#def-summation) of the [variances](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $\Var{U}$ and $\Var{V}$, divided by $d^2$:
>
> $$n \ge \frac{4 \paren{\Var{U} + \Var{V}}}{d^2}.
> \tag{5}$$

> **NOTE:**
>
> *Proof*. By [Solution 5](#sol-seeds-needed).

> **NOTE:**
>
> **Example 2 (Seeds for comparing widths 32 and 64)**
>
> Show code
>
> ``` python
> import math
>
> sum_var = (wide_scores.var() + narrow_scores.var()).item()
> seeds_needed = math.ceil(4 * sum_var / mean_gap**2)
> print(f"seeds needed for each width: {seeds_needed}")
> ```
>
>     seeds needed for each width: 14
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def plot_seeds_needed():
> >     n_seeds = torch.arange(2, 2 * seeds_needed + 1)
> >     fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
> >     ax.plot(n_seeds, 2 * (sum_var / n_seeds).sqrt(), label="two standard errors")
> >     ax.axhline(mean_gap, linestyle="--", color="gray", label="difference seen")
> >     ax.plot(10, 2 * gap_se, "o", color="black", label="ten seeds")
> >     ax.set_xlabel("seeds for each width")
> >     ax.set_ylabel("difference in accuracy")
> >     ax.set_ylim(bottom=0)
> >     ax.legend()
> >
> >
> > plot_seeds_needed()
> > plt.show()
> > ```
> >
> > [![Two standard errors of the difference in mean accuracy between widths 32 and 64, against the number of seeds for each width. The curve falls steeply at first and then flattens. It crosses a dashed horizontal line, the difference seen with ten seeds, only to the right of a dot that marks ten seeds.](dl-experiments_files/figure-html/unnamed-chunk-11-3.png)](dl-experiments_files/figure-html/unnamed-chunk-11-3.png "Figure 2: Two standard errors of the difference in mean accuracy between widths 32 and 64, for each number of seeds. The dashed line marks the difference that ten seeds showed in Solution 4. ")
> >
> > Figure 2: Two [standard errors](https://morrison-lab.github.io/sds/estimation.html#def-SE) of the difference in mean [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) between [widths](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width) 32 and 64, for each number of [seeds](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed). The dashed line marks the difference that ten seeds showed in [Solution 4](#sol-one-seed).
>
> In [Solution 4](#sol-one-seed), the two mean [accuracies](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) differ by 0.0072. Take that as the true difference, and the [sample variances](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-variance) of those ten runs of each [width](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width) as the true ones. Then [Corollary 1](#cor-seeds-needed) says that each width would need 14 [seeds](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed). [Figure 2](#fig-seeds-needed) shows why: only from there on is the difference at least two [standard errors](https://morrison-lab.github.io/sds/estimation.html#def-SE).

# 3 Comparing settings fairly

## 3.1 Two widths

> **NOTE:**
>
> **Exercise 6 (A fair comparison)** A classmate wants to know whether a network of [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 512 classifies the digits better than one of width 8. They train one of each with [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.1. What could make that comparison unfair?

> **NOTE:**
>
> *Solution 6*. Nothing says that one [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) is best for both [widths](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width). If 0.1 suits [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 512 and is too small for width 8, the comparison measures how well each width suits 0.1, as well as the width itself. A fair comparison tunes the learning rate for each width on its own, and compares each width at its own best rate. One run of each has the problem of [Solution 4](#sol-one-seed) too, so each setting gets several seeds.

## 3.2 A sweep for each width

> **NOTE:**
>
> **Exercise 7 (A learning-rate sweep)** For each [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width), 8 and 512, train with each [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) in 0.003, 0.01, 0.03, 0.1, 0.3, 1 and 3, and with seeds 0, 1 and 2. How much higher is width 512’s mean validation [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) than width 8’s, when each width uses the learning rate that suits it best?

> **NOTE:**
>
> *Solution 7*.
>
> Show code
>
> ``` python
> rates = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3]
> sweep = pd.DataFrame(
>     [
>         {"width": width, "lr": lr, "seed": seed, "accuracy": train_and_score(width, lr, seed)[-1]}
>         for width in [8, 512]
>         for lr in rates
>         for seed in range(3)
>     ]
> )
> mean_accuracy = sweep.groupby(["width", "lr"])["accuracy"].mean().unstack("width")
> best_rate = mean_accuracy.idxmax()
> best_accuracy = mean_accuracy.max()
> best_rate_8, best_rate_512 = best_rate[8], best_rate[512]
> edge_accuracy_512 = mean_accuracy.loc[3, 512]
> gap_at_01 = mean_accuracy.loc[0.1, 512] - mean_accuracy.loc[0.1, 8]
> gap_at_best = best_accuracy[512] - best_accuracy[8]
> print(mean_accuracy.round(3))
> ```
>
>     width    8      512
>     lr                 
>     0.003  0.166  0.410
>     0.010  0.237  0.679
>     0.030  0.299  0.875
>     0.100  0.719  0.903
>     0.300  0.879  0.929
>     1.000  0.808  0.949
>     3.000  0.091  0.091
>
> Show code
>
> ``` python
> print("best rate for each width:", best_rate.to_dict())
> ```
>
>     best rate for each width: {8: 0.3, 512: 1.0}
>
> Show code
>
> ``` python
> print(f"width 512 minus width 8, both at rate 0.1:        {gap_at_01:.3f}")
> ```
>
>     width 512 minus width 8, both at rate 0.1:        0.184
>
> Show code
>
> ``` python
> print(f"width 512 minus width 8, each at its best rate:   {gap_at_best:.3f}")
> ```
>
>     width 512 minus width 8, each at its best rate:   0.071
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.5))
> > for width, marker in [(8, "o"), (512, "s")]:
> >     runs = sweep[sweep["width"] == width]
> >     ax.scatter(runs["lr"], runs["accuracy"], marker=marker, alpha=0.5, label=f"width {width}");
> >     ax.plot(mean_accuracy.index, mean_accuracy[width]);
> > ax.set_xscale("log");
> > ax.set_xlabel("learning rate");
> > ax.set_ylabel("validation accuracy");
> > ax.legend();
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Validation accuracy against learning rate on a logarithmic axis from 0.003 to 3, for widths 8 and 512, with one dot per run and a line through the means of three seeds. Both curves rise with the learning rate and then fall to about 0.1 at learning rate 3. The width-512 curve rises earlier and peaks at learning rate 1, near 0.95; the width-8 curve peaks at 0.3, near 0.88.](dl-experiments_files/figure-html/unnamed-chunk-14-5.png)](dl-experiments_files/figure-html/unnamed-chunk-14-5.png "Figure 3: Final validation accuracy of each run in the sweep, and the mean over the three seeds at each learning rate.")
> >
> > Figure 3: Final validation [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) of each run in the sweep, and the mean over the three seeds at each [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate).
>
> [Width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 8 does best with [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.3, and width 512 with 1. At learning rate 0.1, width 512’s mean [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) is higher by 0.184. With each width at its own best rate, width 512’s mean accuracy is higher by 0.071, 8 times the seed-to-seed standard deviation of [Solution 2](#sol-seed-spread). So the wider network does classify better, by 38% of what the comparison at one rate said.

## 3.3 Three roles

> **NOTE:**
>
> **Definition 1 (Scientific hyperparameter)** A **scientific hyperparameter** of an experiment is a [hyperparameter](https://morrison-lab.github.io/lds/chapters/model-selection.html#sec-hyperparameters) whose effect on the model’s performance the experiment is meant to measure [\[2\]](#ref-godbole2023playbook).

> **NOTE:**
>
> **Example 3 (The width in the sweep)**
>
> In [Solution 7](#sol-rate-sweep), the [width](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width) is the [scientific hyperparameter](#def-scientific-hyperparameter): the sweep asks whether width 512 classifies the digits better than width 8.

> **NOTE:**
>
> **Definition 2 (Nuisance hyperparameter)** A **nuisance hyperparameter** of an experiment is a [hyperparameter](https://morrison-lab.github.io/lds/chapters/model-selection.html#sec-hyperparameters) that the experiment tunes for each value of its [scientific hyperparameters](#def-scientific-hyperparameter), so that those values are compared fairly [\[2\]](#ref-godbole2023playbook).

> **NOTE:**
>
> **Example 4 (The learning rate in the sweep)**
>
> In [Solution 7](#sol-rate-sweep), the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) is a [nuisance hyperparameter](#def-nuisance-hyperparameter). The sweep tunes it for each [width](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width), 8 and 512, and compares the [widths](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width) at their own best rates.

> **NOTE:**
>
> **Definition 3 (Fixed hyperparameter)** A **fixed hyperparameter** of an experiment is a [hyperparameter](https://morrison-lab.github.io/lds/chapters/model-selection.html#sec-hyperparameters) that keeps one value throughout the experiment [\[2\]](#ref-godbole2023playbook). The experiment’s conclusions hold for that value, and may not hold for others.

> **NOTE:**
>
> **Example 5 (What the sweep held fixed)**
>
> In [Solution 7](#sol-rate-sweep), the [fixed hyperparameters](#def-fixed-hyperparameter) include the [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) size of 50, the 20 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch), the single [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) and the choice of [SGD](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-sgd). So the sweep shows that [width](https://morrison-lab.github.io/lds/chapters/neural-nets-representation.html#def-width) 512 beats width 8 after 20 epochs of SGD with [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) of 50. It does not show it for 5 epochs, or for [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam).

> **NOTE:**
>
> *Remark 1* (A role belongs to an experiment). One [hyperparameter](https://morrison-lab.github.io/lds/chapters/model-selection.html#sec-hyperparameters) can play a different role in each experiment [\[2\]](#ref-godbole2023playbook). The [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) is a [nuisance hyperparameter](#def-nuisance-hyperparameter) in [Solution 7](#sol-rate-sweep). An experiment that asks whether [learning-rate warmup](../chapters/optimization.llms.md#def-warmup) helps makes the [warmup](../chapters/optimization.llms.md#def-warmup)’s length a [scientific hyperparameter](#def-scientific-hyperparameter), and still tunes the learning rate as a nuisance. An experiment that cannot afford to tune the learning rate makes it a [fixed hyperparameter](#def-fixed-hyperparameter), and its conclusions then come with that caveat [\[2\]](#ref-godbole2023playbook).

# 4 Laying out a sweep

## 4.1 Spacing the rates

> **NOTE:**
>
> **Exercise 8 (Spacing the rates)** Each [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) in [Exercise 7](#exr-rate-sweep) is about 3 times the one before it. What would go wrong with seven rates spread evenly from 0.003 to 3?

> **NOTE:**
>
> *Solution 8*.
>
> Show code
>
> ``` python
> import numpy as np
>
> even_rates = np.linspace(0.003, 3, 7)
> print("evenly spaced rates:", even_rates.round(4))
> ```
>
>     evenly spaced rates: [0.003  0.5025 1.002  1.5015 2.001  2.5005 3.    ]
>
> Evenly spread rates go up by 0.4995 at each step, so the second is already 0.5025. Nothing between 0.003 and 0.5025 would be tried, and that interval holds [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 8’s best [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate), 0.3, and every rate at which width 512 was still improving in [Figure 3](#fig-rate-sweep). Good [learning rates](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) can differ by factors of 10 or more, so a sweep spaces them by a constant factor: evenly on a log scale. Random search draws a learning rate the same way, uniform on its logarithm ([lds](https://morrison-lab.github.io/lds/chapters/ml-experimentation.html#tuning)).

## 4.2 The edge of the sweep

> **NOTE:**
>
> **Exercise 9 (The edge of the sweep)** Suppose the sweep in [Solution 7](#sol-rate-sweep) had stopped at [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 1. What would its result for [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 512 leave unknown?

> **NOTE:**
>
> *Solution 9*. [Width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 512’s best [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) would then be the largest one tried. A larger rate might do better still, and the sweep could not say. When the best value sits at the edge of the range searched, the range is suspect, and the next step is to extend it in that direction [\[2\]](#ref-godbole2023playbook). The actual sweep went one step further, to 3, where width 512’s mean validation [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) drops to 0.091, about the 0.1 that guessing a digit at random would score. So the rate that suits width 512 best lies between 0.3 and 3, and a finer sweep in that range could pin it down.

# 5 How long to train

## 5.1 More epochs

> **NOTE:**
>
> **Exercise 10 (More epochs)** Would [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 512, at the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) that suited it best in [Solution 7](#sol-rate-sweep), reach a higher validation [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) with 100 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of training instead of 20?

> **NOTE:**
>
> *Solution 10*.
>
> Show code
>
> ``` python
> long_run = train_and_score(512, best_rate[512], 0, n_epochs=100)
> at_20, best_long = long_run[19], max(long_run)
> best_epoch = long_run.index(best_long) + 1
> print(f"accuracy after 20 epochs:  {at_20:.3f}")
> ```
>
>     accuracy after 20 epochs:  0.948
>
> Show code
>
> ``` python
> print(f"accuracy after 100 epochs: {long_run[-1]:.3f}")
> ```
>
>     accuracy after 100 epochs: 0.954
>
> Show code
>
> ``` python
> print(f"highest accuracy: {best_long:.3f}, at epoch {best_epoch}")
> ```
>
>     highest accuracy: 0.958, at epoch 31
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3))
> > ax.plot(range(1, 101), long_run);
> > ax.axvline(20, linestyle="--", color="gray");
> > ax.set_xlabel("epoch");
> > ax.set_ylabel("validation accuracy");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Validation accuracy against epoch, from 1 to 100, for width 512 at its best learning rate. The curve climbs to about 0.95 by epoch 20 and stays within about one percentage point of that for the remaining 80 epochs.](dl-experiments_files/figure-html/unnamed-chunk-18-7.png)](dl-experiments_files/figure-html/unnamed-chunk-18-7.png "Figure 4: Validation accuracy after each epoch of one 100-epoch run of width 512 at learning rate 1; the dashed line marks epoch 20.")
> >
> > Figure 4: Validation [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) after each [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of one 100-epoch run of [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 512 at [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 1; the dashed line marks epoch 20.
>
> Hardly. After 20 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) the validation [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) is 0.948. Its highest value over 100 epochs is 0.958, at [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) 31, less above the 20-epoch value than the seed alone moved [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 64 in [Solution 2](#sol-seed-spread). With the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) the sweep tuned for 20 epochs, training 5 times as long buys nothing that this experiment can detect.

> **NOTE:**
>
> **Definition 4 (Compute-bound)** Training is **compute-bound** when how long we are willing to train limits the model’s performance, rather than the amount of data or anything else [\[2\]](#ref-godbole2023playbook). Then training longer, with the [hyperparameters](https://morrison-lab.github.io/lds/chapters/model-selection.html#sec-hyperparameters) tuned for the longer run, improves the validation performance.

> **NOTE:**
>
> **Example 6 (A slow rate is not the problem)**
>
> Show code
>
> ``` python
> slow_run = train_and_score(512, 0.03, 0, n_epochs=100)
> long_rates = [0.1, 0.3, 1]
> long_scores = [train_and_score(512, lr, 0, n_epochs=100)[-1] for lr in long_rates]
> best_long_tuned = max(long_scores)
> print(f"rate 0.03, after 20 epochs:  {slow_run[19]:.3f}")
> ```
>
>     rate 0.03, after 20 epochs:  0.880
>
> Show code
>
> ``` python
> print(f"rate 0.03, after 100 epochs: {slow_run[-1]:.3f}")
> ```
>
>     rate 0.03, after 100 epochs: 0.914
>
> Show code
>
> ``` python
> for lr, score in zip(long_rates, long_scores):
>     print(f"rate {lr}, after 100 epochs: {score:.3f}")
> ```
>
>     rate 0.1, after 100 epochs: 0.946
>     rate 0.3, after 100 epochs: 0.944
>     rate 1, after 100 epochs: 0.954
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3))
> > ax.plot(range(1, 101), long_run, label=f"learning rate {best_rate[512]}");
> > ax.plot(range(1, 101), slow_run, "--", label="learning rate 0.03");
> > ax.axvline(20, linestyle=":", color="gray");
> > ax.set_xlabel("epoch");
> > ax.set_ylabel("validation accuracy");
> > ax.legend();
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Validation accuracy against epoch, from 1 to 100, for width 512 at learning rates 0.03 and the best rate from the sweep. The best-rate curve is flat near 0.95 after epoch 20. The 0.03 curve starts lower, rises slowly from about 0.88 at epoch 20 to about 0.91 at epoch 100, below the other curve from epoch 20 on.](dl-experiments_files/figure-html/unnamed-chunk-21-9.png)](dl-experiments_files/figure-html/unnamed-chunk-21-9.png "Figure 5: Validation accuracy after each epoch of 100-epoch runs of width 512 at two learning rates; the dotted line marks epoch 20. ")
> >
> > Figure 5: Validation [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) after each [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of 100-epoch runs of [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 512 at two [learning rates](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate); the dotted line marks epoch 20.
>
> At [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.03, [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) 512’s validation [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) rises from 0.880 after 20 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) to 0.914 after 100. That run alone would suggest that 20 epochs hold the model back. But at its best learning rate the network gets 0.948 in 20 epochs, more than the slow run gets in 100. Tuned for 100 epochs instead, over [learning rates](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.1, 0.3 and 1, the best 100-epoch run reaches 0.954, less above the 20-epoch run than the seed alone moved width 64 in [Solution 2](#sol-seed-spread). Longer training does not help, so training this network on these 500 images is not [compute-bound](#def-compute-bound). Something other than training time limits it.

> **NOTE:**
>
> *Remark 2* (Spending a fixed budget). The sweep in [Solution 7](#sol-rate-sweep) trained 42 networks for 20 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) each, 840 epochs in all. One 100-epoch run of one network takes as many epochs as 5 of those trials. Here, where training is not [compute-bound](#def-compute-bound), the extra 80 epochs in [Solution 10](#sol-longer) gained less than a change of seed moves the score, and the same 80 epochs would have paid for 4 more trials of the same [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width), such as more seeds or more [learning rates](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate). When training is compute-bound, Godbole et al. [\[2\]](#ref-godbole2023playbook) still advise against making every trial as long as the budget allows. They tune in rounds, starting with many short runs to find good settings and ending with a few long runs at the best of them.

# 6 Running it again

## 6.1 Where the randomness comes from

> **NOTE:**
>
> **Exercise 11 (Where the randomness comes from)** List every random draw that a run of `train_and_score()` depends on.

> **NOTE:**
>
> *Solution 11*.
>
> - **The starting weights.** `torch.manual_seed(seed)` seeds PyTorch’s global random number generator, and each `nn.Linear` draws its starting weights and biases from it.
> - **The order of the [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch).** `shuffler`, a generator of its own seeded with `seed`, draws a new order of the training images in each [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch).
> - **The split.** `order`, drawn once outside the function from a generator seeded with 481, decides which images are for training and which for validation. Every run shares it, so the runs differ in their seeds and settings but not in their data.
>
> A network with [dropout](../chapters/regularization.llms.md#def-dropout) would draw one more random mask at each step, from the global generator.

## 6.2 The same run twice

> **NOTE:**
>
> **Exercise 12 (The same run twice)** Does calling `train_and_score(64, 0.1, 0)` twice give the same validation [accuracies](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy)?

> **NOTE:**
>
> *Solution 12*.
>
> Show code
>
> ``` python
> first, second = train_and_score(64, 0.1, 0), train_and_score(64, 0.1, 0)
> print("same accuracies in both runs:", first == second)
> ```
>
>     same accuracies in both runs: True
>
> Show code
>
> ``` python
> print("PyTorch version:", torch.__version__)
> ```
>
>     PyTorch version: 2.16.0+cu132
>
> Yes: all 20 validation [accuracies](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) agree, because each call reseeds both generators of [Solution 11](#sol-random-draws) before it draws anything. That holds on one machine, with one version of each library. The output ends with the PyTorch version that rendered this page.

> **NOTE:**
>
> *Remark 3* (Seeds are not enough). PyTorch’s documentation warns that completely reproducible results are not guaranteed across PyTorch releases or platforms, or between a CPU and a GPU, even with identical seeds [\[3\]](#ref-pytorch_randomness). Some GPU operations are nondeterministic, and `torch.use_deterministic_algorithms(True)` makes PyTorch choose deterministic ones, often more slowly, or raise an error where it has none [\[3\]](#ref-pytorch_randomness). So record more than the seed: the [hyperparameters](https://morrison-lab.github.io/lds/chapters/model-selection.html#sec-hyperparameters), the versions of the code, the data and the libraries, and the trained weights themselves. [lds’s section on tracking runs](https://morrison-lab.github.io/lds/chapters/ml-experimentation.html#tracking-runs) gives the habits that make a result traceable a month later.

## 6.3 Further reading

> **NOTE:**
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) covers choosing hyperparameters in section 8.5 [\[4, Sec. 8.5\]](#ref-prince2023understanding).
> - The [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) [\[2\]](#ref-godbole2023playbook) is the source of the names scientific, nuisance, and fixed hyperparameters, and covers choosing a batch size and a starting configuration as well.
> - [Chapter 19](https://d2l.ai/chapter_hyperparameter-optimization/index.html) of Zhang et al. [\[5\]](#ref-zhang2023dive) covers search methods that stop poor settings early.
> - *Deep Learning*’s [chapter 11](https://www.deeplearningbook.org/contents/guidelines.html) covers manual and automatic hyperparameter search, and how to find out why a network does not learn [\[6, Secs. 11.4, 11.5\]](#ref-goodfellow2016deep).

# 7 References

\[1\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[2\]

V. Godbole, G. E. Dahl, J. Gilmer, C. J. Shallue, and Z. Nado, “Deep learning tuning playbook.” GitHub repository, 2023. Available: <https://github.com/google-research/tuning_playbook>

\[3\]

PyTorch Contributors, “Reproducibility.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/notes/randomness.html>

\[4\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[5\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

\[6\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

Back to top
