# Module 2: Deep Feedforward Networks

Published

Last modified: 2026-12-22

Module 2 builds [feedforward networks](../chapters/feedforward-networks.llms.md#def-feedforward-network) and the back-propagation [algorithm](https://morrison-lab.github.io/mcs/chapters/expressions-algorithms.html#def-algorithm) that [trains](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) them. Module 2 follows Chapter 6 of *Deep Learning* [\[1\]](#ref-goodfellow2016deep), the first chapter of the book’s Part II, “Modern Practical Deep Networks”.

The book’s main chapters for this module (the tables also link sections of other chapters where a lecture section draws on them):

- Chapter 6, [Deep Feedforward Networks](https://www.deeplearningbook.org/contents/mlp.html)

> **NOTE:**
>
> Recorded talks that walk through these chapters:
>
> - Chapter 6: [talk by Ian Goodfellow](https://www.youtube.com/watch?v=FW4vJfr7qmc), Google reading group organized by Chintan Kaur
>
> More talks on the book are in the [Deep Learning Book Companion Videos](https://www.youtube.com/playlist?list=PLsXu9MHQGs8df5A4PzQGw-kfviylC-R9b) playlist of [Alena Kruchkova’s Deep Learning Book Club](https://www.youtube.com/@AlenaKruchkova/playlists) on YouTube.

# 1 Feedforward Networks

Lecture page: [Feedforward Networks](../chapters/feedforward-networks.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Layers](../chapters/feedforward-networks.llms.md#layers) | [6.1 Example: Learning XOR](https://www.deeplearningbook.org/contents/mlp.html); [6.3 Hidden Units](https://www.deeplearningbook.org/contents/mlp.html) |
| [Representational power](../chapters/feedforward-networks.llms.md#representational-power) | [6.4 Architecture Design](https://www.deeplearningbook.org/contents/mlp.html) |
| [Output units and losses](../chapters/feedforward-networks.llms.md#output-units-and-losses) | [6.2 Gradient-Based Learning](https://www.deeplearningbook.org/contents/mlp.html) |
| [Training a network](../chapters/feedforward-networks.llms.md#training-a-network) | [6.2 Gradient-Based Learning](https://www.deeplearningbook.org/contents/mlp.html) |

# 2 Backpropagation

Lecture page: [Backpropagation](../chapters/backpropagation.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Recording a computation](../chapters/backpropagation.llms.md#recording-a-computation) | [6.5 Back-Propagation and Other Differentiation Algorithms](https://www.deeplearningbook.org/contents/mlp.html) |
| [The backward pass](../chapters/backpropagation.llms.md#the-backward-pass) | [6.5 Back-Propagation and Other Differentiation Algorithms](https://www.deeplearningbook.org/contents/mlp.html) |
| [Cost](../chapters/backpropagation.llms.md#cost) | [6.5 Back-Propagation and Other Differentiation Algorithms](https://www.deeplearningbook.org/contents/mlp.html) |
| [Gradients in deep networks](../chapters/backpropagation.llms.md#gradients-in-deep-networks) | [8.2 Challenges in Neural Network Optimization](https://www.deeplearningbook.org/contents/optimization.html) |

# 3 Training Deep Networks

Lecture page: [Training Deep Networks](../chapters/training-deep-networks.llms.md)

| Lecture section | Book section |
|:---|:---|
| [What depth costs](../chapters/training-deep-networks.llms.md#sec-depth-cost) | [8.2 Challenges in Neural Network Optimization](https://www.deeplearningbook.org/contents/optimization.html) |
| [Measuring it](../chapters/training-deep-networks.llms.md#sec-vanishing-experiment) | [8.2 Challenges in Neural Network Optimization](https://www.deeplearningbook.org/contents/optimization.html) |
| [Exploding gradients](../chapters/training-deep-networks.llms.md#sec-exploding-gradients) | [8.2 Challenges in Neural Network Optimization](https://www.deeplearningbook.org/contents/optimization.html) |
| [Choosing the hidden non-linearity](../chapters/training-deep-networks.llms.md#sec-choosing-nonlinearity) | [6.3 Hidden Units](https://www.deeplearningbook.org/contents/mlp.html) |
| [Residual connections](../chapters/training-deep-networks.llms.md#sec-residual-connections) | [6.4 Architecture Design](https://www.deeplearningbook.org/contents/mlp.html) |
| [Gradients with respect to the input](../chapters/training-deep-networks.llms.md#gradients-with-respect-to-the-input) | [6.5 Back-Propagation and Other Differentiation Algorithms](https://www.deeplearningbook.org/contents/mlp.html) |

# References

\[1\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

Back to top
