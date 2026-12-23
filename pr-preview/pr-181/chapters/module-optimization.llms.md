# Module 3: Optimization and Regularization

Published

Last modified: 2026-12-23

Module 3 covers [training deep networks](../chapters/training-deep-networks.llms.md) faster and making them generalize better. Module 3 follows Chapters 7 and 8 of *Deep Learning* [\[1\]](#ref-goodfellow2016deep), in the book’s Part II. The notes take optimization first, because the [regularization](https://morrison-lab.github.io/lds/chapters/bias-variance.html#def-regularization) lecture builds on it, so the optimization lecture, on Chapter 8, comes before the regularization lecture, on Chapter 7.

The book’s main chapters for this module (the tables also link sections of other chapters where a lecture section draws on them):

- Chapter 7, [Regularization for Deep Learning](https://www.deeplearningbook.org/contents/regularization.html)
- Chapter 8, [Optimization for Training Deep Models](https://www.deeplearningbook.org/contents/optimization.html)

> **NOTE:**
>
> Recorded talks that walk through these chapters:
>
> - Chapter 7: [talk by Sargur Srihari](https://youtu.be/J0RopuRtVkQ), University at Buffalo course CSE 676; covers Sections 7.1 to 7.4
> - Chapter 8: [talk by Ian Goodfellow](https://www.youtube.com/watch?v=Xogn6veSyxA), reading group organized by Taro-Shigenori Chiba; covers the end of the chapter, then Chapter 9
>
> More talks on the book are in the [Deep Learning Book Companion Videos](https://www.youtube.com/playlist?list=PLsXu9MHQGs8df5A4PzQGw-kfviylC-R9b) playlist of [Alena Kruchkova’s Deep Learning Book Club](https://www.youtube.com/@AlenaKruchkova/playlists) on YouTube.

# 1 Optimization

Lecture page: [Optimization](../chapters/optimization.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Minibatches](../chapters/optimization.llms.md#minibatches) | [8.1 How Learning Differs from Pure Optimization](https://www.deeplearningbook.org/contents/optimization.html); [8.3 Basic Algorithms](https://www.deeplearningbook.org/contents/optimization.html) |
| [Momentum and Adam](../chapters/optimization.llms.md#momentum-and-adam) | [8.3 Basic Algorithms](https://www.deeplearningbook.org/contents/optimization.html); [8.5 Algorithms with Adaptive Learning Rates](https://www.deeplearningbook.org/contents/optimization.html) |
| [Changing the learning rate](../chapters/optimization.llms.md#changing-the-learning-rate) | [8.3 Basic Algorithms](https://www.deeplearningbook.org/contents/optimization.html) |
| [Starting weights](../chapters/optimization.llms.md#starting-weights) | [8.4 Parameter Initialization Strategies](https://www.deeplearningbook.org/contents/optimization.html) |

# 2 Loading Data in Minibatches

Lecture page: [Loading Data in Minibatches](../chapters/data-loading.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Examples on request](../chapters/data-loading.llms.md#examples-on-request) | Not in the book |
| [Minibatches of examples](../chapters/data-loading.llms.md#minibatches-of-examples) | [8.1 How Learning Differs from Pure Optimization](https://www.deeplearningbook.org/contents/optimization.html) |
| [One training function](../chapters/data-loading.llms.md#one-training-function) | Not in the book |

# 3 Regularization

Lecture page: [Regularization](../chapters/regularization.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Stopping early](../chapters/regularization.llms.md#stopping-early) | [7.8 Early Stopping](https://www.deeplearningbook.org/contents/regularization.html) |
| [Weight decay](../chapters/regularization.llms.md#weight-decay) | [7.1 Parameter Norm Penalties](https://www.deeplearningbook.org/contents/regularization.html) |
| [Penalizing the hidden units](../chapters/regularization.llms.md#penalizing-the-hidden-units) | [7.10 Sparse Representations](https://www.deeplearningbook.org/contents/regularization.html) |
| [Switching off units at random](../chapters/regularization.llms.md#switching-off-units-at-random) | [7.12 Dropout](https://www.deeplearningbook.org/contents/regularization.html) |
| [Dropping connections at random](../chapters/regularization.llms.md#dropping-connections-at-random) | [7.12 Dropout](https://www.deeplearningbook.org/contents/regularization.html) |
| [Transformed training images](../chapters/regularization.llms.md#transformed-training-images) | [7.4 Dataset Augmentation](https://www.deeplearningbook.org/contents/regularization.html) |

# 4 Normalization and residual connections

Lecture page: [Normalization and residual connections](../chapters/normalization.llms.md)

| Lecture section | Book section |
|:---|:---|
| [A deep network](../chapters/normalization.llms.md#a-deep-network) | [8.2 Challenges in Neural Network Optimization](https://www.deeplearningbook.org/contents/optimization.html) |
| [Batch normalization](../chapters/normalization.llms.md#batch-normalization) | [8.7 Optimization Strategies and Meta-Algorithms](https://www.deeplearningbook.org/contents/optimization.html) |
| [Layer normalization](../chapters/normalization.llms.md#layer-normalization) | Not in the book |
| [Residual connections](../chapters/normalization.llms.md#residual-connections) | [6.4 Architecture Design](https://www.deeplearningbook.org/contents/mlp.html) |

# References

\[1\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

Back to top
