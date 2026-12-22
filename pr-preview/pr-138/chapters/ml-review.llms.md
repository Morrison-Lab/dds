# Machine Learning Review

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-22

Show code

``` downlit
# The Python chunks on this page import these; reticulate provisions them.
# Attaching reticulate gives the inline R its `py` object.
library(reticulate)
py_require(c("numpy", "pandas", "matplotlib"))
```

The order of topics in these notes follows Brian Hutchinson’s CSCI 481/581, used with his permission; his [machine learning](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-machine-learning) review module is condensed here into a page that links to lds. The exercises are new.

# 1 Welcome

## 1.1 Plan for this lecture

[Deep learning](../chapters/course-overview.llms.md#def-deep-learning) reuses the pieces of supervised learning from DATA 371 and DATA 471, which [lds](https://morrison-lab.github.io/lds/) covers in full. This lecture reviews three of them on the handwritten digits from the [course overview](../chapters/course-overview.llms.md), then shows where each one reappears in deep learning:

1.  the parts of a learning problem: a set of candidate rules, the [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) that pick one out, and a [loss function](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function);
2.  why models are trained on a smooth loss rather than on their [error rate](https://morrison-lab.github.io/lds/chapters/metrics.html#def-error-rate);
3.  why a model is chosen and judged on data it was not fit to.

## 1.2 The digits again

The exercises here use the 1,797 handwritten digits that the course overview loads from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/80) [\[1\]](#ref-alpaydin1998optdigits), from the same local copy, [`data/optdigits-test.csv`](data/optdigits-test.csv). They also use two of its [features](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-feature), each an average of an 8 by 8 image’s pixels, with rows and columns counted from 0:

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
print(images.shape, center_ink[:5].round(2), left_ink[:5].round(2))
```

    (1797, 8, 8) [ 0.38 15.88 11.38  8.25  9.12] [5.17 2.25 3.58 0.42 4.  ]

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
> *Solution 2*. It kept the cutoff that got the fewest images wrong. Counting mistakes uses the 0-1 [loss function](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function): 1 for a wrong label and 0 for a right one. Its average over the images is the rule’s [error rate](https://morrison-lab.github.io/lds/chapters/metrics.html#def-error-rate), which is the rule’s [empirical risk](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-empirical-risk) under that loss. Choosing the [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) with the lowest empirical risk is [empirical risk minimization](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-empirical-risk-minimization), and deep networks are fit the same way.

> **NOTE:**
>
> **Example 1 (Three cutoffs and their empirical risks)** [Table 1](#tbl-three-cutoffs) counts the mistakes of three members of the set in [Solution 1](#sol-cutoff-choice).
>
> Show code
>
> ``` python
> is_01 = (labels == 0) | (labels == 1)
> ink_01 = center_ink[is_01]
> is_one = labels[is_01] == 1
>
> three_cutoffs = pd.DataFrame({"cutoff": [4, 7, 10]})
> three_cutoffs["zeros_called_1"] = [
>     np.sum((ink_01 > c) & ~is_one) for c in three_cutoffs["cutoff"]
> ]
> three_cutoffs["ones_called_0"] = [
>     np.sum((ink_01 <= c) & is_one) for c in three_cutoffs["cutoff"]
> ]
> three_cutoffs["risk"] = (
>     three_cutoffs["zeros_called_1"] + three_cutoffs["ones_called_0"]
> ) / len(ink_01)
> ```
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` downlit
> > knitr::kable(
> >   py$three_cutoffs,
> >   digits = 3,
> >   col.names = c("Cutoff", "0s called 1", "1s called 0", "Empirical risk")
> > )
> > ```
> >
> > | Cutoff | 0s called 1 | 1s called 0 | Empirical risk |
> > |-------:|------------:|------------:|---------------:|
> > |      4 |          19 |           0 |          0.053 |
> > |      7 |           2 |           7 |          0.025 |
> > |     10 |           0 |          22 |          0.061 |
> >
> > Table 1: Mistakes and [empirical risk](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-empirical-risk) of three cutoffs on the 360 images of 0s and 1s, under the 0-1 [loss function](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function).
>
> A low cutoff calls 0s with a little center ink 1s, and a high cutoff calls 1s with less center ink 0s. The cutoff 7 has the lowest [empirical risk](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-empirical-risk) of the three, so [empirical risk minimization](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-empirical-risk-minimization) over these three cutoffs picks it.

# 3 Losses to train on

## 3.1 The error rate

> **NOTE:**
>
> **Exercise 3 (The error rate against the cutoff)** Among the 0s and 1s, plot the [error rate](https://morrison-lab.github.io/lds/chapters/metrics.html#def-error-rate) of the 0-or-1 rule against its cutoff $\param$, for every $\param$ from 0 to 16 in steps of 0.01.

> **NOTE:**
>
> *Solution 3*.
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
> > [![A staircase line of error rate against cutoff, from 0 to 16. Between its steps the line is flat. It falls in steps from the low cutoffs to a low, bumpy stretch at middle cutoffs, where it touches its lowest level on several short separate pieces, then climbs in steps toward the high cutoffs.](ml-review_files/figure-html/unnamed-chunk-6-1.png)](ml-review_files/figure-html/unnamed-chunk-6-1.png "Figure 1: The error rate of the 0-or-1 rule among the 360 images of 0s and 1s, against the cutoff.")
> >
> > Figure 1: The [error rate](https://morrison-lab.github.io/lds/chapters/metrics.html#def-error-rate) of the 0-or-1 rule among the 360 images of 0s and 1s, against the cutoff.

> **NOTE:**
>
> **Exercise 4 (Fitting by following the error rate)** Could [gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#the-algorithm) find the best cutoff by following the slope of the curve in [Figure 1](#fig-error-rate-curve)?

> **NOTE:**
>
> *Solution 4*.
>
> Show code
>
> ``` python
> lowest = error_rate == error_rate.min()
> best_cutoffs = cutoffs[lowest]
> # A new stretch of lowest error starts wherever `lowest` turns from False to True.
> n_stretches = np.sum(np.diff(lowest.astype(int)) == 1) + int(lowest[0])
> print(error_rate.min(), best_cutoffs.min(), best_cutoffs.max(), n_stretches)
> ```
>
>     0.022222222222222223 5.63 6.49 3
>
> Show code
>
> ``` python
> print(len(np.unique(ink_01)))
> ```
>
>     99
>
> No. The curve in [Figure 1](#fig-error-rate-curve) is a staircase. The [error rate](https://morrison-lab.github.io/lds/chapters/metrics.html#def-error-rate) changes only where $\param$ crosses one of the 99 values that the center ink takes, and it is flat everywhere in between, so its slope is 0 wherever the slope exists. Gradient descent would never move.
>
> The grid of cutoffs in steps of 0.01 reaches the lowest error rate, 2.2% (8 of the 360 images), on 3 separate stretches between 5.63 and 6.49, and it found them by trying each cutoff in turn. That works for one [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), but a network has thousands of weights, and trying every combination of their values is out of reach.

## 3.2 A smooth loss

> **NOTE:**
>
> **Exercise 5 (The log loss against the cutoff)** Swap the 0-or-1 rule for a soft version, which gives each image a probability of being a 1:
>
> $$\hprob = \sigmoidf{\predvar - \param},$$
>
> where
>
> - $\predvar$ is the image’s [center ink](../chapters/course-overview.llms.md#sol-zero-or-one),
> - $\param$ is the cutoff, the rule’s one [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter),
> - $\sigmoid$ is the [logistic function](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#exm-logistic-function), $\sigmoidf{z} = 1 / (1 + \expf{-z})$,
> - and $\hprob$ is the probability the rule gives that the image is a 1.
>
> Among the 0s and 1s, plot the mean [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#def-log-loss) of this rule against $\param$, over the cutoffs of [Exercise 3](#exr-error-rate-curve).

> **NOTE:**
>
> *Solution 5*.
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
> > [![A smooth U-shaped curve of mean log loss against cutoff, from 0 to 16. It is high at both ends, falls steadily to a single lowest point at a middle cutoff, and rises steadily after it.](ml-review_files/figure-html/unnamed-chunk-8-3.png)](ml-review_files/figure-html/unnamed-chunk-8-3.png "Figure 2: The mean log loss of the soft 0-or-1 rule among the images of 0s and 1s, against the cutoff.")
> >
> > Figure 2: The mean [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#def-log-loss) of the soft 0-or-1 rule among the images of 0s and 1s, against the cutoff.

> **NOTE:**
>
> **Exercise 6 (Two mistakes under the log loss)**  
>
> Show code
>
> ``` python
> # Of the 1s that the cutoff 8 calls 0s,
> # take the ones with the least and the most center ink.
> missed = np.flatnonzero(is_01)[is_one & (ink_01 <= 8)]
> faint = missed[center_ink[missed].argmin()]
> near = missed[center_ink[missed].argmax()]
> faint_ink, near_ink = center_ink[faint], center_ink[near]
> ```
>
> The 0-or-1 rule with cutoff 8 calls both images in [Figure 3](#fig-two-mistakes) 0s, and both are 1s. Their center inks are 4.125 and 7.5.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def show_digit(ax, i):
> >     """Draw image `i` in `ax`, titled with its center ink."""
> >     ax.imshow(images[i], cmap="gray_r", vmin=0, vmax=16)
> >     ax.set(title=f"center ink {center_ink[i]}", xticks=[], yticks=[])
> >
> > fig, axes = plt.subplots(1, 2, figsize=(4, 2.3), layout="constrained")
> > show_digit(axes[0], faint)
> > show_digit(axes[1], near)
> > plt.show()
> > ```
> >
> > [![Two 8 by 8 grayscale images of handwritten 1s side by side. In the left one, the stroke fills only one of the two center columns. In the right one, the other center column holds gray ink too.](ml-review_files/figure-html/unnamed-chunk-10-5.png)](ml-review_files/figure-html/unnamed-chunk-10-5.png "Figure 3: Two images of 1s whose center ink is below 8. ")
> >
> > Figure 3: Two images of 1s whose center ink is below 8.
>
> Both mistakes count the same in the [error rate](https://morrison-lab.github.io/lds/chapters/first-model.html#def-error-rate). Which one has the larger [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss) under the soft rule of [Exercise 5](#exr-log-loss-curve), with $\param = 8$?

> **NOTE:**
>
> *Solution 6*. The left image, the one with less [center ink](../chapters/course-overview.llms.md#sol-zero-or-one).
>
> Show code
>
> ``` python
> def soft_rule(ink, c):
>     """Probability that an image with center ink `ink` is a 1."""
>     return 1 / (1 + np.exp(-(ink - c)))
>
> p_faint, p_near = soft_rule(faint_ink, 8), soft_rule(near_ink, 8)
> loss_faint, loss_near = -np.log(p_faint), -np.log(p_near)
> print(p_faint, loss_faint)
> ```
>
>     0.020332353342658753 3.895541900901097
>
> Show code
>
> ``` python
> print(p_near, loss_near)
> ```
>
>     0.3775406687981454 0.9740769841801068
>
> The soft rule gives it a [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) of only 0.020 of being a 1, against 0.378 for the right image. The [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss) of an image is $-\log$ of the probability given to its true [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable), so it is 3.90 for the left image and 0.97 for the right one.
>
> The log loss grows with how sure the rule was of the wrong label, and the 0-1 [loss function](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) is 1 for both. A small move of $\param$ changes both probabilities a little, so it changes the log loss a little, even when no label changes.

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
> print(c_log, log_loss.min(), error_at_c_log)
> ```
>
>     6.6000000000000005 0.053815807670509946 0.030555555555555555
>
> Yes. The curve in [Figure 2](#fig-log-loss-curve) is smooth, with one lowest point. Its slope is nonzero at every other cutoff, so a small enough step against the slope always goes downhill, and gradient descent has a direction to follow.
>
> The lowest [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#def-log-loss) is at $\param$ = 6.60. The hard rule with that cutoff gets 11 of the 360 images of 0s and 1s wrong, against 8 for the best cutoffs in [Solution 4](#sol-train-on-errors). Minimizing the log loss does not minimize the [error rate](https://morrison-lab.github.io/lds/chapters/metrics.html#def-error-rate), but, unlike the error rate, it can be minimized by gradient descent.
>
> Deep networks are trained the same way: on a smooth loss such as the log loss, which is also called [cross-entropy](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#def-log-loss), while their error rate or [accuracy](https://morrison-lab.github.io/lds/chapters/metrics.html#def-accuracy) is what gets reported.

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
> print(len(train), len(test), round(acc_mean_train, 3), round(acc_mean_test, 3))
> ```
>
>     898 899 0.468 0.485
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
> print(np.mean(gaps > 0), np.mean(np.abs(gaps)).round(3))
> ```
>
>     0.435 0.019
>
> The [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set)’s share is higher here by the luck of this split: over 200 other random splits, it is the higher of the two in 44%, and the two shares differ by 1.9 percentage points on average.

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
> print(round(acc_nn_train, 3), round(acc_nn_test, 3))
> ```
>
>     0.964 0.415
>
> The rule gets 96.4% of the [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) right, but only 41.5% of the [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set), worse than the 48.5% of the digit-average rule in [Solution 8](#sol-held-out-averages). On the training set, each image’s nearest neighbor is usually itself, so the rule mostly recalls labels it has already seen. It falls short of 100% only where images of different digits share both [feature](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-feature) values.
>
> This rule has learned the training images themselves rather than what the digits look like, which lds calls [overfitting](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-overfitting). Deep networks are flexible enough to memorize their training sets too, even when the labels are assigned at random [\[2\]](#ref-zhang2017rethinking), so these notes judge every network on images it was not trained on.

## 4.2 Between memorizing and guessing

> **NOTE:**
>
> **Exercise 10 (Letting more neighbors vote)** Change the rule of [Exercise 9](#exr-nearest-image) so that the $k$ nearest images vote, and the digit with the most votes is the [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable). Split the [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) of [Solution 8](#sol-held-out-averages) again: 600 images that vote, and a [validation set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set) of the other 298. Plot the rule’s [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) on each of these two sets against $k$, for 13 values of $k$ from 1 to 600.

> **NOTE:**
>
> *Solution 10*.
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
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(
> >     figsize=(6, 3), layout="constrained", subplot_kw={"ylim": (0, 1.02)}
> > )
> > ax.plot(ks, acc_voters, marker="o", label="images that vote")
> > ax.plot(ks, acc_validation, marker="s", linestyle="--", label="validation set")
> > ax.set_xscale("log")
> > ax.set_xticks([1, 3, 10, 30, 100, 300], labels=["1", "3", "10", "30", "100", "300"])
> > ax.set_xlabel("number of neighbors that vote, $k$")
> > ax.set_ylabel("accuracy")
> > ax.legend()
> > plt.show()
> > ```
> >
> > [![Two lines of accuracy against the number of neighbors, from 1 to 600 on a log scale. The line for the images that vote starts near 1 and falls all the way. The validation line starts below one half, rises to a peak at 30 neighbors, and falls to about one tenth at 600. The two lines are far apart at 1 neighbor and close together from 10 on.](ml-review_files/figure-html/unnamed-chunk-19-7.png)](ml-review_files/figure-html/unnamed-chunk-19-7.png "Figure 4: The accuracy of the voting rule on the 600 images that vote and on the validation set. ")
> >
> > Figure 4: The [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) of the voting rule on the 600 images that vote and on the [validation set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set).
>
> The two ends of [Figure 4](#fig-neighbor-count) fail in opposite ways:
>
> - With $k = 1$, the rule recalls the images that vote, 97.7% of them, and gets only 44.0% of the [validation set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set) right. This gap is the [overfitting](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-overfitting) that [Solution 9](#sol-nearest-image) found.
> - With $k = 600$, every image gets the same [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable), the commonest digit among the 600, and the rule is right for 11.8% and 8.1%. It is too rigid to fit even the images that vote, which is [underfitting](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-underfitting).

> **NOTE:**
>
> **Exercise 11 (Choosing the number of neighbors)** Which $k$ in [Figure 4](#fig-neighbor-count) would you use to [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable) new images?

> **NOTE:**
>
> *Solution 11*.
>
> Show code
>
> ``` python
> best_k = ks[acc_validation.argmax()]
> acc_best_test = accuracy(vote(hand_features[test], best_k), labels[test])
> print(best_k, round(acc_validation.max(), 3), round(acc_best_test, 3))
> ```
>
>     30 0.544 0.513
>
> $k = 30$, which has the highest [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) on the [validation set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set). The images that vote cannot make this choice: their accuracy is highest at $k = 1$, the rule that memorizes them.
>
> The [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set) took no part in choosing $k$, so it is the set to report. The rule with $k = 30$ gets 51.3% of the test set right, against 48.5% for the digit-average rule of [Solution 8](#sol-held-out-averages).
>
> The number of neighbors is a [hyperparameter](https://morrison-lab.github.io/lds/chapters/model-selection.html#def-hyperparameter): it is set before the rule sees the images that vote, not computed from them. A [deep network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) has many, such as its number of [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) and its [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate), and they are chosen on a validation set too.

# 5 What carries over

## 5.1 From one cutoff to a deep network

> **NOTE:**
>
> | Piece | On this page | In a deep network |
> |----|----|----|
> | Candidate rules | Cutoff rules on one [feature](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-feature) | Networks of one architecture |
> | [Parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) | The cutoff $\param$ | The weights of every layer |
> | Training loss | [Log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#def-log-loss) of the soft rule | [Cross-entropy](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#def-log-loss), the log loss of a [softmax](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#sec-multiclass) output |
> | Fitting | A search over a grid of cutoffs | [Stochastic gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#sec-sgd) on minibatches of the loss |
> | Choosing settings | The number of neighbors $k$, on a [validation set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set) | The [widths](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) of the layers and the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate), on a [validation set](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set) |
> | Judging | [Accuracy](https://morrison-lab.github.io/lds/chapters/metrics.html#def-accuracy) of the digit-average and nearest-neighbor rules on a held-out [test set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set) | Accuracy on held-out images |
>
> Table 2: Each piece of a learning problem on this page, and its counterpart in a deep network.

The math these pieces rest on, derivatives and gradients, matrices, and probability, is reviewed in lds’s [math prerequisites](https://morrison-lab.github.io/lds/chapters/math-prereqs.html) and [probability](https://morrison-lab.github.io/lds/chapters/probability.html) chapters.

> **NOTE:**
>
> Chapter 5 of *Deep Learning*, [Machine Learning Basics](https://www.deeplearningbook.org/contents/ml.html), reviews these pieces at more length [\[3, Ch. 5\]](#ref-goodfellow2016deep).

# References

\[1\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[2\]

C. Zhang, S. Bengio, M. Hardt, B. Recht, and O. Vinyals, “Understanding deep learning requires rethinking generalization,” in *International conference on learning representations*, 2017. Available: <https://arxiv.org/abs/1611.03530>

\[3\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

Back to top
