# Machine Learning Review

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-25

The order of topics in these notes follows Brian Hutchinson’s CSCI 481/581, used with his permission; his [machine learning](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-machine-learning) review module is condensed here into a page that links to lds. The exercises are new.

# 1 Welcome

## 1.1 Plan for this lecture

[Deep learning](../chapters/course-overview.llms.md#def-deep-learning) reuses the pieces of supervised learning from DATA 371 and DATA 471, which the [DATA 471 notes](https://morrison-lab.github.io/lds/) cover in full. This lecture reviews three of them on the handwritten digits from the [course overview](../chapters/course-overview.llms.md), then shows where each one reappears in deep learning:

1.  the parts of a learning problem: a set of candidate rules, the [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) that pick one out, and a [loss function](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function);
2.  why models are trained on a smooth loss rather than on their [error rate](https://morrison-lab.github.io/lds/chapters/first-model.html#def-error-rate);
3.  why a model is judged on data it was not fit to.

## 1.2 The digits again

The exercises here use the 1,797 handwritten digits that the course overview loads from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/80) [\[1\]](#ref-alpaydin1998optdigits), from the same local copy, [`data/optdigits-test.csv`](data/optdigits-test.csv). They also use two of its [features](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature), each an average of an 8 by 8 image’s pixels, with rows and columns counted from 0:

- [center ink](../chapters/course-overview.llms.md#sol-zero-or-one), over rows 2 to 5 and columns 3 and 4;
- [left ink](../chapters/course-overview.llms.md#sol-three-or-eight), over rows 2 to 5 and columns 0 to 2.

Show code

``` python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

digits = pd.read_csv("data/optdigits-test.csv", header=None)
pixels = digits.iloc[:, :64].to_numpy()
labels = digits[64].to_numpy()
images = pixels.reshape(-1, 8, 8)

center_ink = images[:, 2:6, 3:5].mean(axis=(1, 2))
left_ink = images[:, 2:6, 0:3].mean(axis=(1, 2))
print(
    f"shape of images: {images.shape}\n"
    f"center ink of the first five: {center_ink[:5].round(2)}\n"
    f"left ink of the first five: {left_ink[:5].round(2)}"
)
```

    shape of images: (1797, 8, 8)
    center ink of the first five: [ 0.38 15.88 11.38  8.25  9.12]
    left ink of the first five: [5.17 2.25 3.58 0.42 4.  ]

# 2 The parts of a learning problem

## 2.1 Candidate rules and their parameter

> **NOTE:**
>
> **Exercise 1 (What the 0-or-1 rule chose among)** The course overview’s [rule for 0 or 1](../chapters/course-overview.llms.md#exr-zero-one-cutoff) calls an image a 1 when its center ink is above a cutoff, and found its cutoff by trying every value from 0 to 16 in steps of 0.5. What set of rules did that search choose among?

> **NOTE:**
>
> *Solution 1*. Every rule of the form “a 1 when the center ink is above $\param$, and a 0 otherwise”, one rule for each number $\param$. The number $\param$ that picks one rule out of this set is the rule’s one [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter). A deep network picks one function out of a much larger set, with many [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) instead of one.

## 2.2 The loss

> **NOTE:**
>
> **Exercise 2 (How the 0-or-1 rule chose)** By what criterion did the search of [Exercise 1](#exr-cutoff-choice) pick one cutoff over another?

> **NOTE:**
>
> *Solution 2*. It kept the cutoff that got the fewest images wrong. Counting mistakes uses the 0-1 [loss function](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function): 1 for a wrong label and 0 for a right one. Its average over the images is the rule’s [error rate](https://morrison-lab.github.io/lds/chapters/first-model.html#def-error-rate), which is the rule’s [empirical risk](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-empirical-risk) under that loss. Choosing the [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) with the lowest empirical risk is [empirical risk minimization](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-empirical-risk-minimization), and deep networks are fit the same way.

> **NOTE:**
>
> **Exercise 3 (Comparing three cutoffs)**
>
> Show code
>
> ``` python
> is_01 = (labels == 0) | (labels == 1)
> ink_01 = center_ink[is_01]
> is_one = labels[is_01] == 1
>
> three_cutoffs = pd.DataFrame({"cutoff": [4, 7, 10]})
> three_cutoffs["zeros_missed"] = [
>     np.sum((ink_01 > c) & ~is_one) for c in three_cutoffs["cutoff"]
> ]
> three_cutoffs["ones_missed"] = [
>     np.sum((ink_01 <= c) & is_one) for c in three_cutoffs["cutoff"]
> ]
> ```
>
> [Table 1](#tbl-three-cutoffs) counts the mistakes of three members of the set in [Solution 1](#sol-cutoff-choice).
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` downlit
> > knitr::kable(
> >   py$three_cutoffs,
> >   col.names = c("Cutoff", "0s labeled as 1", "1s labeled as 0")
> > )
> > ```
> >
> > | Cutoff | 0s labeled as 1 | 1s labeled as 0 |
> > |-------:|----------------:|----------------:|
> > |      4 |              19 |               0 |
> > |      7 |               2 |               7 |
> > |     10 |               0 |              22 |
> >
> > Table 1: Mistakes of three cutoffs on the 360 images of 0s and 1s.
>
> Which of these three cutoffs has the lowest [empirical risk](https://morrison-lab.github.io/lds/chapters/first-model.html#def-empirical-risk) under the 0-1 [loss function](https://morrison-lab.github.io/pds/loss-risk.html#def-loss-function)?

> **NOTE:**
>
> *Solution 3*.
>
> Show code
>
> ``` python
> three_cutoffs["mistakes"] = (
>     three_cutoffs["zeros_missed"] + three_cutoffs["ones_missed"]
> )
> three_cutoffs["risk"] = three_cutoffs["mistakes"] / len(ink_01)
> ```
>
> The cutoff 7. Its [empirical risk](https://morrison-lab.github.io/lds/chapters/first-model.html#def-empirical-risk) is its number of mistakes divided by the number of images: 9 / 360 = 0.025, against 0.053 for the cutoff 4 and 0.061 for the cutoff 10. So [empirical risk minimization](https://morrison-lab.github.io/lds/chapters/first-model.html#def-empirical-risk-minimization) over these three picks it.
>
> The low cutoff mislabels 0s whose center ink is above 4, and the high cutoff mislabels 1s whose center ink is 10 or less.

# 3 Losses to train on

## 3.1 The error rate

> **NOTE:**
>
> **Exercise 4 (The error rate against the cutoff)** Among the 0s and 1s, plot the [error rate](https://morrison-lab.github.io/lds/chapters/first-model.html#def-error-rate) of the 0-or-1 rule against its cutoff $\param$, for every $\param$ from 0 to 16 in steps of 0.01.

> **NOTE:**
>
> *Solution 4*.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > cutoffs = np.arange(0, 16.005, 0.01)
> > error_rate = np.array([np.mean((ink_01 > c) != is_one) for c in cutoffs])
> >
> > fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
> > ax.plot(cutoffs, error_rate)
> > ax.set_xlabel(r"cutoff $\theta$ on center ink")
> > ax.set_ylabel("error rate")
> > plt.show()
> > ```
> >
> > [![A staircase line of error rate against cutoff, from 0 to 16. Between its steps the line is flat. It falls in steps from the low cutoffs to a low, bumpy stretch at middle cutoffs, where it touches its lowest level on several short separate pieces, then climbs in steps toward the high cutoffs.](ml-review_files/figure-html/unnamed-chunk-7-1.png)](ml-review_files/figure-html/unnamed-chunk-7-1.png "Figure 1: The error rate of the 0-or-1 rule among the 360 images of 0s and 1s, against the cutoff.")
> >
> > Figure 1: The [error rate](https://morrison-lab.github.io/lds/chapters/first-model.html#def-error-rate) of the 0-or-1 rule among the 360 images of 0s and 1s, against the cutoff.

> **NOTE:**
>
> **Exercise 5 (Fitting by following the error rate)** Could [gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#the-algorithm) find the best cutoff by following the slope of the curve in [Figure 1](#fig-error-rate-curve)?

> **NOTE:**
>
> *Solution 5*.
>
> Show code
>
> ``` python
> lowest = error_rate == error_rate.min()
> best_cutoffs = cutoffs[lowest]
> # A new stretch of lowest error starts wherever `lowest` turns from False to True.
> n_stretches = np.sum(np.diff(lowest.astype(int)) == 1) + int(lowest[0])
> ink_values = np.unique(ink_01)
> n_ink_values = len(ink_values)
>
> print(
>     f"lowest error rate: {error_rate.min():.3f}\n"
>     f"cutoffs that reach it: {best_cutoffs.min():.2f} to {best_cutoffs.max():.2f}, "
>     f"in {n_stretches} stretches\n"
>     f"values that the center ink takes: {n_ink_values}"
> )
> ```
>
>     lowest error rate: 0.022
>     cutoffs that reach it: 5.63 to 6.49, in 3 stretches
>     values that the center ink takes: 99
>
> No. The curve in [Figure 1](#fig-error-rate-curve) is a staircase. The [error rate](https://morrison-lab.github.io/lds/chapters/first-model.html#def-error-rate) changes only where $\param$ crosses one of the 99 values that the center ink takes, and it is flat everywhere in between, so its slope is 0 wherever the slope exists. Gradient descent would never move.
>
> The grid of cutoffs in steps of 0.01 reaches the lowest error rate, 2.2% (8 of the 360 images), on 3 separate stretches between 5.63 and 6.49, and it found them by trying each cutoff in turn. That works for one [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), but a network has thousands of weights, and trying every combination of their values is out of reach.

## 3.2 A smooth loss

> **NOTE:**
>
> **Exercise 6 (The log loss against the cutoff)**
>
> Swap the 0-or-1 rule for a soft version. It gives an image with [center ink](../chapters/course-overview.llms.md#sol-zero-or-one) $\predvar$ the [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $\hprob$ of being a 1:
>
> $$\hprob = \sigmoidf{\predvar - \param},$$
>
> where $\param$ is the [cutoff](https://morrison-lab.github.io/lds/chapters/metrics.html#def-threshold) of [Exercise 4](#exr-error-rate-curve), and $\sigmoid$ is the [logistic function](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#exm-logistic-function), $\sigmoidf{\predvar - \param} = 1 / (1 + \expf{\param - \predvar})$.
>
> Plot the mean [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss) of this rule on the images of 0s and 1s against $\param$, over the cutoffs of [Exercise 4](#exr-error-rate-curve).

> **NOTE:**
>
> *Solution 6*.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def mean_log_loss(c):
> >     """Mean log loss of the soft 0-or-1 rule with cutoff `c`."""
> >     p = 1 / (1 + np.exp(-(ink_01 - c)))
> >     return -np.mean(np.where(is_one, np.log(p), np.log(1 - p)))
> >
> > log_loss = np.array([mean_log_loss(c) for c in cutoffs])
> >
> > fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
> > ax.plot(cutoffs, log_loss)
> > ax.set_xlabel(r"cutoff $\theta$ on center ink")
> > ax.set_ylabel("mean log loss")
> > plt.show()
> > ```
> >
> > [![A smooth U-shaped curve of mean log loss against cutoff, from 0 to 16. It is high at both ends, falls steadily to a single lowest point at a middle cutoff, and rises steadily after it.](ml-review_files/figure-html/unnamed-chunk-9-3.png)](ml-review_files/figure-html/unnamed-chunk-9-3.png "Figure 2: The mean log loss of the soft 0-or-1 rule among the images of 0s and 1s, against the cutoff.")
> >
> > Figure 2: The mean [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss) of the soft 0-or-1 rule among the images of 0s and 1s, against the cutoff.

> **NOTE:**
>
> **Exercise 7 (Fitting by following the log loss)** Could [gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#the-algorithm) find the best cutoff by following the slope of the curve in [Figure 2](#fig-log-loss-curve)?

> **NOTE:**
>
> *Solution 7*.
>
> Show code
>
> ``` python
> c_log = cutoffs[log_loss.argmin()]
> error_at_c_log = np.mean((ink_01 > c_log) != is_one)
> print(
>     f"cutoff with the lowest log loss: {c_log:.2f}\n"
>     f"mean log loss there: {log_loss.min():.3f}\n"
>     f"error rate there: {error_at_c_log:.3f}"
> )
> ```
>
>     cutoff with the lowest log loss: 6.60
>     mean log loss there: 0.054
>     error rate there: 0.031
>
> Yes. The curve in [Figure 2](#fig-log-loss-curve) is smooth, with one lowest point. Its slope is nonzero at every other cutoff, so a small enough step against the slope always goes downhill, and gradient descent has a direction to follow.
>
> The lowest [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss) is at $\param$ = 6.60. The hard rule with that cutoff gets 11 of the 360 images of 0s and 1s wrong, against 8 for the best cutoffs in [Solution 5](#sol-train-on-errors). Minimizing the log loss does not minimize the [error rate](https://morrison-lab.github.io/lds/chapters/first-model.html#def-error-rate), but, unlike the error rate, it can be minimized by gradient descent.
>
> Deep networks are trained the same way: on a smooth loss such as the log loss, which is also called [cross-entropy](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss), while their error rate or [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) is what gets reported.

# 4 Judging a model

## 4.1 Held-out data

> **NOTE:**
>
> **Exercise 8 (The digit-average rule on new images)** The course overview’s [digit-average rule](../chapters/course-overview.llms.md#sol-two-features-ten-digits) labels an image with the digit whose average (center ink, left ink) is nearest, and it was scored on the same images the averages came from. Split the 1,797 images at random into two halves, a [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) and a [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set). Compute the digit averages from the training set only. What share of each set does the rule get right?

> **NOTE:**
>
> *Solution 8*.
>
> Show code
>
> ``` python
> rng = np.random.default_rng(481)
> order = rng.permutation(len(labels))
> train, test = order[: len(labels) // 2], order[len(labels) // 2 :]
> hand_features = np.column_stack([center_ink, left_ink])
>
> def accuracy(predicted, actual):
>     return np.mean(predicted == actual)
>
> def nearest(points, references):
>     """Index of the nearest row of `references` to each row of `points`."""
>     distances = ((points[:, None, :] - references[None, :, :]) ** 2).sum(axis=2)
>     return distances.argmin(axis=1)
>
> means = np.array(
>     [hand_features[train][labels[train] == k].mean(axis=0) for k in range(10)]
> )
> acc_mean_train = accuracy(nearest(hand_features[train], means), labels[train])
> acc_mean_test = accuracy(nearest(hand_features[test], means), labels[test])
> print(
>     f"training set: {len(train)} images, {acc_mean_train:.3f} right\n"
>     f"test set: {len(test)} images, {acc_mean_test:.3f} right"
> )
> ```
>
>     training set: 898 images, 0.468 right
>     test set: 899 images, 0.485 right
>
> The rule gets 46.8% of the [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) right and 48.5% of the [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set). The two shares are close: ten digit averages, twenty numbers in all, leave the rule little room to fit the training set’s quirks, so its [training error](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-error) says roughly what its [test error](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-error) will be.
>
> Show code
>
> ``` python
> def test_minus_train(seed):
>     """Test accuracy minus training accuracy of the digit-average rule."""
>     order = np.random.default_rng(seed).permutation(len(labels))
>     fit, held_out = order[: len(labels) // 2], order[len(labels) // 2 :]
>     means = np.array(
>         [hand_features[fit][labels[fit] == k].mean(axis=0) for k in range(10)]
>     )
>     acc_fit = accuracy(nearest(hand_features[fit], means), labels[fit])
>     predicted = nearest(hand_features[held_out], means)
>     return accuracy(predicted, labels[held_out]) - acc_fit
>
> gaps = np.array([test_minus_train(seed) for seed in range(200)])
> print(f"test share higher in {np.mean(gaps > 0):.1%} of splits")
> ```
>
>     test share higher in 43.5% of splits
>
> Show code
>
> ``` python
> print(f"average distance between the shares: {np.mean(np.abs(gaps)):.3f}")
> ```
>
>     average distance between the shares: 0.019
>
> The [test set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set)’s share is higher here by the luck of this split: over 200 other random splits, it is the higher of the two in 43.5%, and the two shares differ by 1.9 percentage points on average.

> **NOTE:**
>
> **Exercise 9 (A rule that memorizes)** Now make the rule far more flexible: label each image with the digit of the training image nearest to it in (center ink, left ink). This is [one-nearest-neighbor](https://morrison-lab.github.io/lds/chapters/non-parametric-models.html#k-nearest-neighbors) classification. Using the split from [Solution 8](#sol-held-out-averages), what share of the [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) and of the [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set) does it get right?

> **NOTE:**
>
> *Solution 9*.
>
> Show code
>
> ``` python
> train_features = hand_features[train]
> acc_nn_train = accuracy(
>     labels[train][nearest(train_features, train_features)], labels[train]
> )
> acc_nn_test = accuracy(
>     labels[train][nearest(hand_features[test], train_features)], labels[test]
> )
> print(
>     f"training set: {acc_nn_train:.3f} right\n"
>     f"test set: {acc_nn_test:.3f} right"
> )
> ```
>
>     training set: 0.964 right
>     test set: 0.415 right
>
> The rule gets 96.4% of the [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) right, but only 41.5% of the [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set), worse than the 48.5% of the digit-average rule in [Solution 8](#sol-held-out-averages). On the training set, each image’s nearest neighbor is usually itself, so the rule mostly recalls labels it has already seen. It falls short of 100% only where images of different digits share both [feature](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature) values.
>
> This rule has learned the training images themselves rather than what the digits look like, which the DATA 471 notes call [overfitting](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-overfitting). Deep networks are flexible enough to memorize their training sets too, even when the labels are assigned at random [\[2\]](#ref-zhang2017rethinking), so these notes judge every network on images it was not trained on.

## 4.2 The number of neighbors

> **NOTE:**
>
> **Exercise 10 (When every image votes)**
>
> Show code
>
> ``` python
> voters, validation = train[:600], train[600:]
>
> def vote(points, k):
>     """The digit most common among the `k` voters nearest to each point."""
>     offsets = points[:, None, :] - hand_features[voters][None, :, :]
>     order_by_distance = (offsets**2).sum(axis=2).argsort(axis=1, kind="stable")
>     ballots = labels[voters][order_by_distance[:, :k]]
>     # A tie goes to the smaller digit.
>     return np.array([np.bincount(b, minlength=10).argmax() for b in ballots])
>
> ks = np.array([1, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 600])
> acc_voters = np.array(
>     [accuracy(vote(hand_features[voters], k), labels[voters]) for k in ks]
> )
> acc_validation = np.array(
>     [accuracy(vote(hand_features[validation], k), labels[validation]) for k in ks]
> )
> ```
>
> Suppose that in the rule of [Exercise 9](#exr-nearest-image), the $k$ nearest images vote instead, and the digit with the most votes is the [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable). In [Figure 3](#fig-neighbor-count), 600 images of the [training set](https://morrison-lab.github.io/lds/chapters/first-model.html#def-training-set) vote, and the other 298 are a [validation set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set).
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(
> >     figsize=(6, 2.1), layout="constrained", subplot_kw={"ylim": (0, 1.02)}
> > )
> > ax.plot(ks, acc_voters, marker="o", label="images that vote")
> > ax.plot(ks, acc_validation, marker="s", linestyle="--", label="validation set")
> > ax.set_xscale("log")
> > ax.set_xticks([1, 3, 10, 30, 100, 600], labels=["1", "3", "10", "30", "100", "600"])
> > ax.set_xlabel("number of neighbors that vote, $k$")
> > ax.set_ylabel("accuracy")
> > ax.legend()
> > plt.show()
> > ```
> >
> > [![Two lines of accuracy against the number of neighbors, from 1 to 600 on a log scale. The line for the images that vote starts near 1 and falls all the way. The validation line starts below one half, rises a little, stays nearly flat just above one half from 10 to 50 neighbors, and falls to about one tenth at 600. The two lines are far apart at 1 neighbor and close together from 10 on.](ml-review_files/figure-html/unnamed-chunk-16-5.png)](ml-review_files/figure-html/unnamed-chunk-16-5.png "Figure 3: The accuracy of the voting rule on the 600 images that vote and on the validation set, for 13 values of k from 1 to 600. ")
> >
> > Figure 3: The [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) of the voting rule on the 600 images that vote and on the [validation set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set), for 13 values of $k$ from 1 to 600.
>
> Why is the rule so poor on both sets at $k = 600$?

> **NOTE:**
>
> *Solution 10*. All 600 images vote on every image, so every image gets the same [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable): 6, the commonest digit among the 600. That label is right for 11.8% of the images that vote and 8.1% of the [validation set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set). The rule is too rigid to fit even the images that vote, which is [underfitting](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-underfitting).
>
> At $k = 1$ the rule is the one in [Exercise 9](#exr-nearest-image). The best values on the validation set lie between these two ends. The DATA 471 notes show the same pattern on another [dataset](https://morrison-lab.github.io/sds/model-validation.html#def-data-set), in [error against the number of neighbors](https://morrison-lab.github.io/lds/chapters/non-parametric-models.html#fig-knn-error-vs-k). The number $k$ is a [hyperparameter](https://morrison-lab.github.io/lds/chapters/model-selection.html#def-hyperparameter): it is set before the rule is fit, not fit with it.

# 5 What carries over

## 5.1 From one cutoff to a deep network

> **NOTE:**
>
> | Piece | On this page | In a deep network |
> |----|----|----|
> | Candidate rules | Cutoff rules on one [feature](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature) | Networks of one architecture |
> | [Parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) | The cutoff $\param$ | The weights of every layer |
> | Training loss | [Log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss) of the soft rule | [Cross-entropy](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss), the log loss of a [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#sec-multiclass) output |
> | Fitting | A search over a grid of cutoffs | [Stochastic gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#sec-sgd) on minibatches of the loss |
> | Settings | The [hyperparameter](https://morrison-lab.github.io/lds/chapters/model-selection.html#def-hyperparameter) $k$, the number of neighbors | The number of [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) and the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) |
> | Judging | [Accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) on a [held-out](https://morrison-lab.github.io/sds/model-validation.html#def-held-out-set) [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set) | Accuracy on held-out images |
>
> Table 2: Each piece of a learning problem on this page, and its counterpart in a deep network.

The math these pieces rest on, derivatives and gradients, matrices, and probability, is reviewed in the DATA 471 notes’ [math prerequisites](https://morrison-lab.github.io/lds/chapters/math-prereqs.html) and [probability](https://morrison-lab.github.io/lds/chapters/probability.html) chapters.

> **NOTE:**
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) reviews supervised learning in chapter 2, loss functions in chapter 5, and measuring performance in chapter 8 [\[3, Ch. 2, 5, 8\]](#ref-prince2023understanding).
> - Zhang et al. [\[4, Secs. 3.6, 4.6\]](#ref-zhang2023dive) cover generalization for [regression](https://d2l.ai/chapter_linear-regression/generalization.html) and for [classification](https://d2l.ai/chapter_linear-classification/generalization-classification.html).
> - Chapter 5 of *Deep Learning*, [Machine Learning Basics](https://www.deeplearningbook.org/contents/ml.html), reviews these pieces at more length [\[5, Ch. 5\]](#ref-goodfellow2016deep).

# References

\[1\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[2\]

C. Zhang, S. Bengio, M. Hardt, B. Recht, and O. Vinyals, “Understanding deep learning requires rethinking generalization,” in *International conference on learning representations*, 2017. Available: <https://arxiv.org/abs/1611.03530>

\[3\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[4\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

\[5\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

Back to top
