# Module 5: Practical Methodology and Applications

Published

Last modified: 2026-12-09

Module 5 covers running experiments, attention and Transformers, and the applications of [deep learning](../chapters/course-overview.llms.md#def-deep-learning) and their ethics. Module 5 follows Chapters 11 and 12 of *Deep Learning* [\[1\]](#ref-goodfellow2016deep), the last two chapters of the book’s Part II. Transformers, [large language models](../chapters/applications.llms.md#def-large-language-model) and the ethics of deep learning came after the book or fall outside it, so their sections are marked “Not in the book”.

The book’s main chapters for this module (the tables also link sections of other chapters where a lecture section draws on them):

- Chapter 11, [Practical Methodology](https://www.deeplearningbook.org/contents/guidelines.html)
- Chapter 12, [Applications](https://www.deeplearningbook.org/contents/applications.html)

> **NOTE:**
>
> Recorded talks that walk through these chapters:
>
> - Chapter 11: [talk](https://www.youtube.com/watch?v=ccyClyHAIdI), reading group organized by Taro-Shigenori Chiba
> - Chapter 12: [talk by Sargur Srihari](https://youtu.be/uaLFSRUKMNs), University at Buffalo course CSE 676; natural language processing overview, Sections 12.4.1 and 12.4.2
> - Chapter 12: [talk by Sargur Srihari](https://youtu.be/O3HgwPlrC9s), University at Buffalo course CSE 676; neural machine translation, attention and transformers, Sections 12.4.5 to 12.4.7
>
> More talks on the book are in the [Deep Learning Book Companion Videos](https://www.youtube.com/playlist?list=PLsXu9MHQGs8df5A4PzQGw-kfviylC-R9b) playlist of [Alena Kruchkova’s Deep Learning Book Club](https://www.youtube.com/@AlenaKruchkova/playlists) on YouTube.

# 1 Running Deep Learning Experiments

Lecture page: [Running Deep Learning Experiments](../chapters/dl-experiments.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Settings and seeds](../chapters/dl-experiments.llms.md#settings-and-seeds) | [11.4 Selecting Hyperparameters](https://www.deeplearningbook.org/contents/guidelines.html) |
| [Comparing settings fairly](../chapters/dl-experiments.llms.md#comparing-settings-fairly) | [5.3 Hyperparameters and Validation Sets](https://www.deeplearningbook.org/contents/ml.html); [11.4 Selecting Hyperparameters](https://www.deeplearningbook.org/contents/guidelines.html) |
| [Laying out a sweep](../chapters/dl-experiments.llms.md#laying-out-a-sweep) | [11.4 Selecting Hyperparameters](https://www.deeplearningbook.org/contents/guidelines.html) |
| [How long to train](../chapters/dl-experiments.llms.md#how-long-to-train) | [7.8 Early Stopping](https://www.deeplearningbook.org/contents/regularization.html); [11.4 Selecting Hyperparameters](https://www.deeplearningbook.org/contents/guidelines.html) |
| [Running it again](../chapters/dl-experiments.llms.md#running-it-again) | Not in the book |

# 2 Attention and Transformers: Overview

Lecture page: [Attention and Transformers: Overview](../chapters/attention-overview.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Language models](../chapters/attention-overview.llms.md#language-models) | [12.4.1 n-grams](https://www.deeplearningbook.org/contents/applications.html) |
| [Word embeddings](../chapters/attention-overview.llms.md#word-embeddings) | [12.4.2 Neural Language Models](https://www.deeplearningbook.org/contents/applications.html) |
| [Contextualizing by proximity](../chapters/attention-overview.llms.md#contextualizing-by-proximity) | Not in the book |
| [Attention](../chapters/attention-overview.llms.md#sec-attention) | [12.4.5.1 Using an Attention Mechanism and Aligning Pieces of Data](https://www.deeplearningbook.org/contents/applications.html) |
| [Multi-head attention](../chapters/attention-overview.llms.md#multi-head-attention) | Not in the book |
| [The transformer block](../chapters/attention-overview.llms.md#the-transformer-block) | Not in the book |
| [From blocks to large language models](../chapters/attention-overview.llms.md#from-blocks-to-large-language-models) | Not in the book |
| [Transformers beyond language](../chapters/attention-overview.llms.md#transformers-beyond-language) | Not in the book |
| [Attention in code](../chapters/attention-overview.llms.md#attention-in-code) | [12.4.5.1 Using an Attention Mechanism and Aligning Pieces of Data](https://www.deeplearningbook.org/contents/applications.html) |

# 3 Attention and Transformers

Lecture page: [Attention and Transformers](../chapters/attention-transformers.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Weighted averages](../chapters/attention-transformers.llms.md#weighted-averages) | [12.4.5.1 Using an Attention Mechanism and Aligning Pieces of Data](https://www.deeplearningbook.org/contents/applications.html) |
| [Within one sequence](../chapters/attention-transformers.llms.md#within-one-sequence) | Not in the book |
| [Stacking](../chapters/attention-transformers.llms.md#stacking) | Not in the book |
| [A Transformer language model](../chapters/attention-transformers.llms.md#a-transformer-language-model) | Not in the book |
| [Targets from text](../chapters/attention-transformers.llms.md#targets-from-text) | Not in the book |

# 4 Applications and Current Topics

Lecture page: [Applications and Current Topics](../chapters/applications.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Large language models](../chapters/applications.llms.md#large-language-models) | [12.1 Large-Scale Deep Learning](https://www.deeplearningbook.org/contents/applications.html); [12.4 Natural Language Processing](https://www.deeplearningbook.org/contents/applications.html) |
| [Adapting a large model](../chapters/applications.llms.md#adapting-a-large-model) | [15.2 Transfer Learning and Domain Adaptation](https://www.deeplearningbook.org/contents/representation.html) |
| [Speech](../chapters/applications.llms.md#speech) | [12.3 Speech Recognition](https://www.deeplearningbook.org/contents/applications.html) |
| [Vision](../chapters/applications.llms.md#vision) | [12.2 Computer Vision](https://www.deeplearningbook.org/contents/applications.html) |

# 5 Ethics of Deep Learning

Lecture page: [Ethics of Deep Learning](../chapters/ethics.llms.md)

| Lecture section | Book section |
|:---|:---|
| [Who the errors fall on](../chapters/ethics.llms.md#who-the-errors-fall-on) | Not in the book |
| [What a network remembers](../chapters/ethics.llms.md#what-a-network-remembers) | Not in the book |
| [What training costs](../chapters/ethics.llms.md#what-training-costs) | Not in the book |
| [Documenting a model](../chapters/ethics.llms.md#documenting-a-model) | Not in the book |

# References

\[1\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

Back to top
