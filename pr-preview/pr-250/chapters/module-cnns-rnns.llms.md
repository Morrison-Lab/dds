# Module 4: Convolutional and Recurrent Networks

Published

Last modified: 2026-12-22

Module 4 covers [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) built for grids, such as images, and for [sequences](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence), such as text. Module 4 follows Chapters 9 and 10 of *Deep Learning* [\[1\]](#ref-goodfellow2016deep), in the book’s Part II, and the [language models](../chapters/language-models.llms.md#def-language-model) of the book’s Section 12.4.

The book’s main chapters for this module (the tables also link sections of other chapters where a lecture section draws on them):

- Chapter 9, [Convolutional Networks](https://www.deeplearningbook.org/contents/convnets.html)
- Chapter 10, [Sequence Modeling: Recurrent and Recursive Nets](https://www.deeplearningbook.org/contents/rnn.html)

> **NOTE:**
>
> Recorded talks that walk through these chapters:
>
> - Chapter 9: [talk by Ian Goodfellow](https://www.youtube.com/watch?v=Xogn6veSyxA), reading group organized by Taro-Shigenori Chiba; starts with the end of Chapter 8
> - Chapter 10: [talk by Ian Goodfellow](https://www.youtube.com/watch?v=ZVN14xYm7JA), Deep Learning Book Club
>
> More talks on the book are in the [Deep Learning Book Companion Videos](https://www.youtube.com/playlist?list=PLsXu9MHQGs8df5A4PzQGw-kfviylC-R9b) playlist of [Alena Kruchkova’s Deep Learning Book Club](https://www.youtube.com/@AlenaKruchkova/playlists) on YouTube.

# 1 Convolutional networks

Lecture page: [Convolutional networks](../chapters/cnns.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Convolution and pooling in PyTorch](../chapters/cnns.llms.md#convolution-and-pooling-in-pytorch) | [9.1 The Convolution Operation](https://www.deeplearningbook.org/contents/convnets.html); [9.3 Pooling](https://www.deeplearningbook.org/contents/convnets.html); [9.5 Variants of the Basic Convolution Function](https://www.deeplearningbook.org/contents/convnets.html) |
| [What one output can see](../chapters/cnns.llms.md#what-one-output-can-see) | [9.2 Motivation](https://www.deeplearningbook.org/contents/convnets.html) |
| [Shifted digits](../chapters/cnns.llms.md#shifted-digits) | [9.2 Motivation](https://www.deeplearningbook.org/contents/convnets.html) |
| [Architectures](../chapters/cnns.llms.md#architectures) | [9.5 Variants of the Basic Convolution Function](https://www.deeplearningbook.org/contents/convnets.html); [9.6 Structured Outputs](https://www.deeplearningbook.org/contents/convnets.html); [9.11 Convolutional Networks and the History of Deep Learning](https://www.deeplearningbook.org/contents/convnets.html) |
| [Starting from another task](../chapters/cnns.llms.md#starting-from-another-task) | [15.2 Transfer Learning and Domain Adaptation](https://www.deeplearningbook.org/contents/representation.html) |

# 2 Recurrent networks

Lecture page: [Recurrent networks](../chapters/rnns.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Recurrent layers in PyTorch](../chapters/rnns.llms.md#recurrent-layers-in-pytorch) | [10.2 Recurrent Neural Networks](https://www.deeplearningbook.org/contents/rnn.html) |
| [Large gradients](../chapters/rnns.llms.md#large-gradients) | [10.7 The Challenge of Long-Term Dependencies](https://www.deeplearningbook.org/contents/rnn.html); [10.11 Optimization for Long-Term Dependencies](https://www.deeplearningbook.org/contents/rnn.html) |
| [Backpropagation through time](../chapters/rnns.llms.md#backpropagation-through-time) | [10.2 Recurrent Neural Networks](https://www.deeplearningbook.org/contents/rnn.html) |
| [Deep recurrent networks](../chapters/rnns.llms.md#deep-recurrent-networks) | [10.5 Deep Recurrent Networks](https://www.deeplearningbook.org/contents/rnn.html) |
| [Gated layers](../chapters/rnns.llms.md#gated-layers) | [10.10 The Long Short-Term Memory and Other Gated RNNs](https://www.deeplearningbook.org/contents/rnn.html) |
| [Symbols as vectors](../chapters/rnns.llms.md#symbols-as-vectors) | [12.4.2 Neural Language Models](https://www.deeplearningbook.org/contents/applications.html) |

# 3 Language models

Lecture page: [Language models](../chapters/language-models.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Counting](../chapters/language-models.llms.md#counting) | [12.4.1 n-grams](https://www.deeplearningbook.org/contents/applications.html) |
| [Scoring a language model](../chapters/language-models.llms.md#scoring-a-language-model) | [12.4 Natural Language Processing](https://www.deeplearningbook.org/contents/applications.html); [12.4.1 n-grams](https://www.deeplearningbook.org/contents/applications.html) |
| [A recurrent language model](../chapters/language-models.llms.md#a-recurrent-language-model) | [10.2 Recurrent Neural Networks](https://www.deeplearningbook.org/contents/rnn.html); [12.4.2 Neural Language Models](https://www.deeplearningbook.org/contents/applications.html) |
| [Generating text](../chapters/language-models.llms.md#generating-text) | [10.2 Recurrent Neural Networks](https://www.deeplearningbook.org/contents/rnn.html) |

# References

\[1\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

Back to top
