# Attention and Transformers: Overview

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2027-01-01

This page is a reading overview of the [Attention and Transformers](../chapters/attention-transformers.llms.md) lecture, not a lecture of its own. That lecture defines [scaled dot-product attention](../chapters/attention-transformers.llms.md#def-attention), [multi-head attention](../chapters/attention-transformers.llms.md#def-multi-head-attention) and [positional encoding](../chapters/attention-transformers.llms.md#def-positional-encoding), and holds an exercise and its solution for each step, so this page links to them rather than repeating them.

> **NOTE:**
>
> Adapted from Logan Sizemore’s Spring 2025 lectures on attention and transformers.

The [models](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) in [Neural Networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html) take a fixed-length [feature vector](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature-vector) and produce an output. Language does not arrive that way: a sentence is a [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence), its length varies, and what a word means depends on the words around it. This chapter builds the mechanism that handles all three — attention — and then assembles it into the [transformer block](../chapters/attention-transformers.llms.md#def-transformer-block), the building block of modern [language models](../chapters/language-models.llms.md#def-language-model) [\[1\]](#ref-wikipedia_transformer_deep_learning_architecture).

# 1 Language models

## 1.1 Next-token prediction

- A *[language model](../chapters/language-models.llms.md#def-language-model)* assigns [probabilities](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) to [sequences](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence) of words

- In practice language modeling is almost always posed as **next-token [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction)**: given the tokens so far, give a distribution over what comes next

  - “Mary had a little \_\_\_\_” $\rightarrow$ `lamb`

> **NOTE:**
>
> **Definition 1 (Token)** A **token** is one symbol of the vocabulary that a [language model](../chapters/language-models.llms.md#def-language-model) reads and [predicts](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction). A token is usually a word or a fragment of a word, so that a fixed vocabulary can spell any [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input).

> **NOTE:**
>
> **Example 1 (Characters as tokens)** The [language model](../chapters/language-models.llms.md#def-language-model) of the [Attention and Transformers](../chapters/attention-transformers.llms.md) lecture reads Shakespeare’s text one character at a time. Its [tokens](#def-token) are the distinct characters of that text, so it reads the word `lamb` as four tokens.

> **NOTE:**
>
> Sanderson explains how a [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) [predicts](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) the next word, [from the start](https://www.youtube.com/watch?v=wjZofJX0v4M) [\[2, Ch. 5\]](#ref-sanderson2017nn).

## 1.2 N-gram models

- The earliest [language models](../chapters/language-models.llms.md#def-language-model) estimate next-token [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) from counts

- An $n$-gram [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) conditions on the previous $n-1$ [token](#def-token)s only:

$$\condPr{w_t}{w_1, \dots, w_{t-1}} \approx \condPr{w_t}{w_{t-n+1}, \dots, w_{t-1}} \tag{1}$$

- For a bigram ($n=2$) model the approximation is a table of transition probabilities, one [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) per vocabulary item

- Two problems follow immediately:

  - **The table grows too large.** A vocabulary of $V$ tokens needs $V^n$ entries, almost all of which are never observed

  - **The context is too short.** With $n=2$, generation degenerates — “the river flows to the sea and the river flows to the sea and …” — because the model cannot see that it has already produced this text

- Enlarging $n$ trades the second problem for the first. Instead, we want a representation that can look arbitrarily far back without needing $V^n$

> **NOTE:**
>
> GeeksforGeeks explains $n$-gram language models [\[3\]](#ref-gfg2026ngram).

# 2 Word embeddings

## 2.1 A token as a vector

- Rather than treating a [token](#def-token) as an index into a table, represent it as a vector in $\reals^d$:

$$\text{"lamp"} \;\longmapsto\; \tp{\sbmat{0.6 & 0.1 & 0.8 & 0.3 & 0.5}}$$

- Such a vector is a *word [embedding](../chapters/rnns.llms.md#def-embedding)*. The [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) learns it rather than a person designing it. The geometry it learns carries meaning: tokens used in similar contexts are close to one another

- That geometry supports analogy arithmetic. For word vectors trained on 783 million words, Mikolov et al. [\[4, pp. 9–10\]](#ref-mikolov2013efficient) report in their Table 8 that the vector nearest to $\text{Paris} - \text{France} + \text{Italy}$ is the vector for `Rome`: the offset from `France` to `Paris` points in roughly the same [direction](https://morrison-lab.github.io/vcods/vector-calculus-gradients.html#def-direction) as the offset from `Italy` to `Rome`

## 2.2 Why a static embedding is not enough

- A fixed lookup gives each word form exactly one vector, so every sense of a homonym has to share it:

  - “the *bat* flew out of the cave” and “the *bat* was made of ash” get the same vector, somewhere between the two senses and correct for neither

- Figurative use has the same problem without the homonymy. In “she is a real **shark**”, the word names an animal but describes a person, and the animal’s vector says nothing about that

- So we want a vector for this [token](#def-token) *in this sentence*. We build it by moving the static [embedding](../chapters/rnns.llms.md#def-embedding) towards the other tokens present

> **NOTE:**
>
> **Definition 2 (Contextualized embedding)** A **contextualized embedding** of a [token](#def-token) in a [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence) is a [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) for that token that depends on the other tokens of the sequence, not only on the token itself. A static word [embedding](../chapters/rnns.llms.md#def-embedding) gives every copy of a word the same vector; a contextualized embedding can give each copy its own [\[5, Sec. 3\]](#ref-peters2018deep).

> **NOTE:**
>
> **Example 2 (A window average of `bat`)**
>
> Give each [token](#def-token) the average of its own [embedding](../chapters/rnns.llms.md#def-embedding) and the embeddings of the token on each side. In “the bat flew”, the [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) for `bat` is the [average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) of the [embeddings](../chapters/rnns.llms.md#def-embedding) of `the`, `bat`, and `flew`. In “the bat was”, it is the average of the embeddings of `the`, `bat`, and `was`. The static embedding of `bat` is the same in both sentences, but the two [averages](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) differ whenever `flew` and `was` have different embeddings, so this average is a [contextualized embedding](#def-contextualized-embedding). It is a hand-built one: ELMo, the [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) of Peters et al. [\[5\]](#ref-peters2018deep), computes the vector with a trained [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) that reads the whole sentence, where this average takes a fixed share of the token on each side.

> **NOTE:**
>
> - The first lecture of Stanford’s Natural Language Processing with [Deep Learning](../chapters/course-overview.llms.md#def-deep-learning) course (CS224N) introduces word [embeddings](../chapters/rnns.llms.md#def-embedding), [from 23:33](https://www.youtube.com/watch?v=rmVRLeJRkl4&t=1413s) [\[6, Lecture 1\]](#ref-manning2021cs224n).
> - Starmer explains [word embeddings](https://www.youtube.com/watch?v=viZrOnJclY0) [\[7\]](#ref-starmer2023wordembedding).

> **NOTE:**
>
> Sanderson explains word [embeddings](../chapters/rnns.llms.md#def-embedding), [from 12:27](https://www.youtube.com/watch?v=wjZofJX0v4M&t=747s) [\[2, Ch. 5\]](#ref-sanderson2017nn).

> **NOTE:**
>
> GeeksforGeeks explains [word embeddings](https://www.geeksforgeeks.org/nlp/word-embeddings-in-nlp/) [\[8\]](#ref-gfg2026wordembedding).

# 3 Contextualizing by proximity

- The simplest way to build such a vector is to [average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) each [token](#def-token)’s [embedding](../chapters/rnns.llms.md#def-embedding) with its neighbors in a fixed window:

$$\vecf{c}_t = \frac{1}{2k+1}\sum_{j=t-k}^{t+k} \vx_j$$

- Neighbors often carry the needed information. In “the pitcher threw a fastball”, the word immediately after `pitcher` tells us it is a person rather than a jug

- But the window [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) tokens by *position*, when we want to weight them by *relevance*. In “the crane by the lake”, the token that disambiguates `crane` is `lake`, three positions away, while the two tokens in between contribute nothing

- Attention, the subject of [the next section](#sec-attention), replaces the fixed positional weights with weights the [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) computes from the content of the tokens themselves [\[9\]](#ref-wikipedia_attention_machine_learning)

# 4 Attention

This section and the next two summarize the [Attention and Transformers](../chapters/attention-transformers.llms.md) lecture, which defines each term below and works through each step as an exercise.

Take a sentence of $T$ [token](#def-token)s with [embeddings](../chapters/rnns.llms.md#def-embedding) $\vx_1, \dots, \vx_T$, each in $\reals^d$, and build the contextualized embedding for position $i$.

## 4.1 Step 1: score every pair

- We need a number saying how relevant [token](#def-token) $j$ is to token $i$. The [inner product](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-inner-product) gives this number:

$$\attnscore_{ij} = \dprod{\vx_i}{\vx_j} \tag{2}$$

- The sign of the inner product depends on the [projection](https://morrison-lab.github.io/lads/linear-algebra-direct-sums.html#def-projection) of $\vx_j$ onto $\vx_i$:

  - **Positive projection:** $\attnscore_{ij} > 0$.

  - **[Orthogonal vectors](https://morrison-lab.github.io/lads/linear-algebra-orthogonality.html#def-orthogonal-vectors):** $\attnscore_{ij} = 0$.

  - **Negative projection:** $\attnscore_{ij} < 0$.

- So a large $\attnscore_{ij}$ means that the two tokens point the same way in [embedding](../chapters/rnns.llms.md#def-embedding) space.

- In “the crane by the lake”, $\attnscore_{\texttt{crane},\texttt{lake}}$ should come out largest of the scores of `crane` against the other tokens

> **NOTE:**
>
> Starmer explains [cosine similarity](https://www.youtube.com/watch?v=e9U0QAFbfLI) [\[10\]](#ref-starmer2023cosine), the [inner product](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-inner-product) with the lengths divided out.

## 4.2 Step 2: turn the scores into weights

- We want [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) that are non-negative and sum to one, so that the result is a weighted *[average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean)* rather than an arbitrary combination. The [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) gives such weights:

$$\attnweight_{ij} = \frac{\expf{\attnscore_{ij}}}{\sumto{k}{T} \expf{\attnscore_{ik}}} \tag{3}$$

- The [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) $\attnweight_{i\cdot}$ holds the weights of [scaled dot-product attention](../chapters/attention-transformers.llms.md#def-attention) for [token](#def-token) $i$: how much of each other token it reads

> **NOTE:**
>
> GeeksforGeeks explains [the softmax function](https://www.geeksforgeeks.org/deep-learning/the-role-of-softmax-in-neural-networks-detailed-explanation-and-applications/) [\[11\]](#ref-gfg2025softmax).

## 4.3 Step 3: take the weighted sum

$$\vecf{c}_i = \sumto{j}{T} \attnweight_{ij}\, \vx_j$$

- Attention pulls each [token](#def-token) towards the tokens it scored highly against: `crane` moves towards `lake`

## 4.4 Queries, keys and values

- [Scaled dot-product attention](../chapters/attention-transformers.llms.md#def-attention) names the three roles a [token](#def-token) plays in those steps:

  - The token doing the asking supplies the [query](../chapters/attention-transformers.llms.md#def-query).

  - The tokens being compared against supply the [keys](../chapters/attention-transformers.llms.md#def-key).

  - The vectors that get averaged are the [values](../chapters/attention-transformers.llms.md#def-value).

- The [definition of scaled dot-product attention](../chapters/attention-transformers.llms.md#def-attention) writes steps 1 to 3 as one [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) [expression](https://morrison-lab.github.io/mcs/chapters/expressions-algorithms.html#def-expression). It also divides each score by $\sqrt{d_k}$ before the [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax), where $d_k$ is the number of entries in each query. The solution to the exercise [Why divide by](../chapters/attention-transformers.llms.md#exr-dot-variance) $\sqrt{d_k}$? derives the division by $\sqrt{d_k}$

## 4.5 Where are the trainable parameters?

- Steps 1 to 3 have none. Every quantity is a fixed function of the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) [embeddings](../chapters/rnns.llms.md#def-embedding), so there is nothing for [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) to learn

- [Self-attention](../chapters/attention-transformers.llms.md#def-self-attention) adds [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) by [multiplying](https://morrison-lab.github.io/lads/linear-algebra-matrix-multiplication.html#def-matrix-mult) the [embeddings](../chapters/rnns.llms.md#def-embedding) by three learned [matrices](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix), one each for the [queries](../chapters/attention-transformers.llms.md#def-query), the [keys](../chapters/attention-transformers.llms.md#def-key) and the [values](../chapters/attention-transformers.llms.md#def-value)

- The [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) learns *what to compare* (the [queries](../chapters/attention-transformers.llms.md#def-query) and [keys](../chapters/attention-transformers.llms.md#def-key)) separately from *what to pass along* (the [values](../chapters/attention-transformers.llms.md#def-value)). That separation is why [self-attention](../chapters/attention-transformers.llms.md#def-self-attention) uses three [matrices](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) rather than one

> **NOTE:**
>
> - Sanderson draws the attention pattern, [from 4:29](https://www.youtube.com/watch?v=eMlx5fFNoYc&t=269s) [\[2, Ch. 6\]](#ref-sanderson2017nn).
> - Starmer explains [attention](https://www.youtube.com/watch?v=PSs6nxngL6k) [\[12\]](#ref-starmer2023attention).

> **NOTE:**
>
> - The CS224N lecture on [self-attention](../chapters/attention-transformers.llms.md#def-self-attention) and transformers explains self-attention, [from 16:22](https://www.youtube.com/watch?v=ptuGllU5SQQ&t=982s) [\[6, Lecture 9\]](#ref-manning2021cs224n).
> - Starmer works through [the matrix math of attention](https://www.youtube.com/watch?v=KphmOJnLAdI) [\[13\]](#ref-starmer2024transformermatrix).

> **NOTE:**
>
> GeeksforGeeks explains [self-attention](https://www.geeksforgeeks.org/nlp/self-attention-in-nlp/) [\[14\]](#ref-gfg2026selfattention).

# 5 Multi-head attention

- One [self-attention](../chapters/attention-transformers.llms.md#def-self-attention) computation learns one notion of relevance. But `crane` relates to `lake` for a different reason than a verb relates to its subject, and a single attention distribution, the weights $\attnweight_{i1}, \dots, \attnweight_{iT}$, has to [average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) those notions together

- So [multi-head attention](../chapters/attention-transformers.llms.md#def-multi-head-attention) runs several [heads](../chapters/attention-transformers.llms.md#def-attention-head) side by side, each with its own [query](../chapters/attention-transformers.llms.md#def-query), [key](../chapters/attention-transformers.llms.md#def-key) and [value](../chapters/attention-transformers.llms.md#def-value) [matrices](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix). Each head can then learn a different kind of relationship

- In a trained [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) the heads are interpretable often enough to be worth looking at. In the BERT model that Clark et al. [\[15\]](#ref-clark2019bert) studied:

  - four heads put more than half of their attention on the previous [token](#def-token) [\[15, Sec. 3.1\]](#ref-clark2019bert);

  - one head attends from the direct object of a verb to the verb itself [\[15, Sec. 4.2\]](#ref-clark2019bert);

  - one head often attends from a mention of an entity to an earlier mention of it [\[15, Sec. 4.3\]](#ref-clark2019bert).

- Each of $h$ heads usually works in $d/h$ [dimensions](https://morrison-lab.github.io/lads/linear-algebra-bases.html#def-dimension) rather than $d$. The computation for all $h$ heads is then close to that for one head in $d$ dimensions [\[16, Sec. 3.2.2\]](#ref-vaswani2017attention). The exercise [Do more heads cost more?](../chapters/attention-transformers.llms.md#exr-heads-cost) counts the [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter)

> **NOTE:**
>
> - Sanderson explains multiple heads, [from 19:19](https://www.youtube.com/watch?v=eMlx5fFNoYc&t=1159s) [\[2, Ch. 6\]](#ref-sanderson2017nn).
> - The CS224N lecture explains multi-headed attention, [from 42:57](https://www.youtube.com/watch?v=ptuGllU5SQQ&t=2577s) [\[6, Lecture 9\]](#ref-manning2021cs224n).

> **NOTE:**
>
> GeeksforGeeks explains [multi-head attention](https://www.geeksforgeeks.org/nlp/multi-head-attention-mechanism/) [\[17\]](#ref-gfg2026multihead).

# 6 The transformer block

## 6.1 Attention and a feedforward network

- A **[transformer block](../chapters/attention-transformers.llms.md#def-transformer-block)** has two steps:

  - [Multi-head attention](../chapters/attention-transformers.llms.md#def-multi-head-attention) mixes information *across* positions.

  - A [feedforward network](../chapters/feedforward-networks.llms.md#def-feedforward-network) with [ReLU](../chapters/feedforward-networks.llms.md#def-relu) as its [activation function](../chapters/feedforward-networks.llms.md#def-activation-function) [\[16, Sec. 3.3\]](#ref-vaswani2017attention) then transforms the [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) at each position separately.

- Each step has a [residual connection](../chapters/training-deep-networks.llms.md#def-residual-connection) and a [layer normalization](../chapters/normalization.llms.md#def-layer-norm)

- The residual connections make [depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) trainable, for the same reason as in [Training Deep Networks](../chapters/training-deep-networks.llms.md#sec-residual-connections): they give the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) a path to the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) that does not pass through the sublayer’s [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter)

- The transformer is the T in Generative Pre-trained Transformer (GPT)

## 6.2 Position

- Attention is [permutation-equivariant](../chapters/attention-transformers.llms.md#def-permutation-equivariance): when the [token](#def-token)s are reordered, each token’s output moves with it, unchanged. The mechanism has no notion of order

- Ignoring order is a serious problem for language, where “the owl saw the cat” and “the cat saw the owl” use the same [token](#def-token)s. The standard fix adds a *[positional encoding](../chapters/attention-transformers.llms.md#def-positional-encoding)* to each [embedding](../chapters/rnns.llms.md#def-embedding) before the first block. Then a token’s vector carries where it sits as well as what it is

> **NOTE:**
>
> - The CS224N lecture on [self-attention](../chapters/attention-transformers.llms.md#def-self-attention) builds the transformer, [from 36:18](https://www.youtube.com/watch?v=ptuGllU5SQQ&t=2178s) [\[6, Lecture 9\]](#ref-manning2021cs224n).
> - Starmer explains [the transformer](https://www.youtube.com/watch?v=zxQyTK8quyY) [\[18\]](#ref-starmer2023transformer).

> **NOTE:**
>
> The first lecture of Stanford’s Transformers and [Large Language Models](../chapters/applications.llms.md#def-large-language-model) course (CME 295) goes from tokenization and [embeddings](../chapters/rnns.llms.md#def-embedding) through attention to the [full transformer](https://www.youtube.com/watch?v=114i2Kz-LZA) [\[19, Lecture 1\]](#ref-amidi2026cme295).

> **NOTE:**
>
> GeeksforGeeks explains:
>
> - [the transformer](https://www.geeksforgeeks.org/machine-learning/getting-started-with-transformers/) [\[20\]](#ref-gfg2026transformer)
> - [layer normalization](https://www.geeksforgeeks.org/deep-learning/what-is-layer-normalization/) [\[21\]](#ref-gfg2026layernorm)
> - [positional encoding](https://www.geeksforgeeks.org/nlp/positional-encoding-in-transformers/) [\[22\]](#ref-gfg2026positional)

> **NOTE:**
>
> The University of Washington’s [Machine Learning](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-machine-learning) course (CSE 446) slides cover [attention](https://courses.cs.washington.edu/courses/cse446/26sp/schedule/lectures/22-attention.pdf) and [transformers](https://courses.cs.washington.edu/courses/cse446/26sp/schedule/lectures/23-transformers.pdf) [\[23, Lectures 22 and 23\]](#ref-jaques2026cse446).

# 7 From blocks to large language models

- [Transformer blocks](../chapters/attention-transformers.llms.md#def-transformer-block) take a [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence) of [vectors](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) and return a sequence of vectors of the same [shape](../chapters/pytorch-basics.llms.md#def-shape). They therefore stack, with each one reading the output of the one before it

- A stack of them is the main body of a [large language model](../chapters/applications.llms.md#def-large-language-model). To [predict](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) the next [token](#def-token), we take the final-layer vector at the last position and pass it through one more linear [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) with a [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax), producing a distribution over the whole vocabulary

- [Training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) is next-token [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) on very large quantities of text, most of it collected from the web. The [models](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) are large: GPT-3 has 175 billion trainable [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) [\[24\]](#ref-brown2020gpt3). Parameter counts for later commercial models are mostly undisclosed, so read any figure you meet for them as an unverified estimate, and check where it came from before repeating it

- The model learns more than language from that corpus. It also absorbs the information in the text, the copyrighted material in the text, and the [historical bias](https://morrison-lab.github.io/lds/chapters/ethics.html#def-historical-bias) that the text records, which [Ethics and Fairness](https://morrison-lab.github.io/lds/chapters/ethics.html) covers

> **NOTE:**
>
> Starmer explains [decoder-only transformers](https://www.youtube.com/watch?v=bQ5BoolX9Ag) [\[25\]](#ref-starmer2023decoderonly), the kind behind ChatGPT.

> **NOTE:**
>
> GeeksforGeeks [introduces large language models](https://www.geeksforgeeks.org/artificial-intelligence/large-language-model-llm/) [\[26\]](#ref-gfg2026llm).

# 8 Transformers beyond language

- Nothing in the attention mechanism is specific to words. It needs a set of vectors and a reason to compare them, which many kinds of data supply:

  - **Images**, cut into patches, each patch embedded as a token

  - **Audio**, as a [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence) of [spectrogram](../chapters/applications.llms.md#def-spectrogram) frames

  - **Proteins**, as a sequence of amino-acid residues

- As a result, one architecture now does work that used to need a different [model family](https://morrison-lab.github.io/sds/model-validation.html#def-model-family) per modality

> **NOTE:**
>
> GeeksforGeeks explains [the vision transformer](https://www.geeksforgeeks.org/deep-learning/vision-transformer-vit-architecture/) [\[27\]](#ref-gfg2025vit), which embeds image patches as tokens.

# 9 Attention in code

This section computes [scaled dot-product attention](../chapters/attention-transformers.llms.md#def-attention) for the sentence of the [Attention](#sec-attention) section.

> **NOTE:**
>
> **Exercise 1 (Where does `crane` look?)** Give the five [tokens](#def-token) of “the crane by the lake” these three-dimensional [embeddings](../chapters/rnns.llms.md#def-embedding), chosen by hand so that `crane` and `lake` point in a similar [direction](https://morrison-lab.github.io/vcods/vector-calculus-gradients.html#def-direction):
>
> | Token   | Embedding         |
> |---------|-------------------|
> | `the`   | $(0.1, 0.9, 0.0)$ |
> | `crane` | $(0.8, 0.1, 0.4)$ |
> | `by`    | $(0.0, 1.0, 0.1)$ |
> | `the`   | $(0.1, 0.9, 0.0)$ |
> | `lake`  | $(0.7, 0.2, 0.5)$ |
>
> Let $\mX$ be the [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) whose rows are these five embeddings, in order. Use $\mX$ as the queries, the keys and the values of [scaled dot-product attention](../chapters/attention-transformers.llms.md#def-attention). Which token gets the largest of the [weights](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight) that `crane` puts on the other four tokens?
>
> > **TIP:**
> >
> > Compute the row of attention weights for `crane`, the second row of $\mX$.

> **NOTE:**
>
> *Solution 1*.
>
> ## Python
>
> Show code
>
> ``` python
> import numpy as np
>
>
> def softmax_rows(scores):
>     shifted = scores - scores.max(axis=1, keepdims=True)
>     weights = np.exp(shifted)
>     return weights / weights.sum(axis=1, keepdims=True)
>
>
> def attention(queries, keys, values):
>     scores = queries @ keys.T / np.sqrt(keys.shape[1])
>     weights = softmax_rows(scores)
>     return weights @ values, weights
>
>
> # "the crane by the lake": token 1 (crane) and token 4 (lake) point the same way.
> # Hand-picked 3-dimensional embeddings keep the arithmetic checkable by eye;
> # a trained model learns embeddings with hundreds of dimensions.
> x = np.array([[0.1, 0.9, 0.0],     # the
>               [0.8, 0.1, 0.4],     # crane
>               [0.0, 1.0, 0.1],     # by
>               [0.1, 0.9, 0.0],     # the
>               [0.7, 0.2, 0.5]])    # lake
>
> context, weights = attention(x, x, x)
> print(np.round(weights[1], 3))
> ```
>
>     [0.171 0.247 0.168 0.171 0.243]
>
> Show code
>
> ``` python
> print(np.round(context[1], 3))
> ```
>
>     [0.402 0.549 0.237]
>
> ## R
>
> Show code
>
> ``` downlit
> softmax_rows <- function(scores) {
>   shifted <- sweep(scores, 1, apply(scores, 1, max))
>   weights <- exp(shifted)
>   sweep(weights, 1, rowSums(weights), FUN = "/")
> }
>
> attention <- function(queries, keys, values) {
>   scores <- queries %*% t(keys) / sqrt(ncol(keys))
>   weights <- softmax_rows(scores)
>   list(context = weights %*% values, weights = weights)
> }
>
> # "the crane by the lake": token 2 (crane) and token 5 (lake) point the same way.
> # Hand-picked 3-dimensional embeddings keep the arithmetic checkable by eye;
> # a trained model learns embeddings with hundreds of dimensions.
> x <- rbind(
>   c(0.1, 0.9, 0.0),    # the
>   c(0.8, 0.1, 0.4),    # crane
>   c(0.0, 1.0, 0.1),    # by
>   c(0.1, 0.9, 0.0),    # the
>   c(0.7, 0.2, 0.5)     # lake
> )
>
> result <- attention(x, x, x)
> crane_weights <- result$weights[2, ]
> print(round(crane_weights, 3))
> ```
>
>     [1] 0.171 0.247 0.168 0.171 0.243
>
> Show code
>
> ``` downlit
> print(round(result$context[2, ], 3))
> ```
>
>     [1] 0.402 0.549 0.237
>
> `lake` gets the largest of the other [weights](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight), 0.243, against 0.171 for each `the` and 0.168 for `by`. `crane`’s weight on itself, 0.247, is larger still, since in this example none of the five [embeddings](../chapters/rnns.llms.md#def-embedding) has a larger [inner product](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-inner-product) with `crane`’s embedding than that embedding itself, and the [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) gives the largest score the largest weight. The two copies of `the` get the same weight, because a static embedding gives every copy of a word the same [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector).
>
> [Figure 1](#fig-crane-weights) shows all five rows of weights. In the rows for `crane` and `lake`, the two largest weights are the ones on `crane` and `lake`. In the other three rows, the three largest weights are the ones on `the`, `by`, and `the`.
>
> > **NOTE:**
> >
> > Code: draw the attention weights as a heat map
> >
> > ``` python
> > import matplotlib.pyplot as plt
> >
> > tokens = ["the", "crane", "by", "the", "lake"]
> > fig, ax = plt.subplots(figsize=(5, 4.2))
> > image = ax.imshow(weights, cmap="Blues", vmin=0.1, vmax=0.32)
> > for query, row in enumerate(weights):
> >     for key, weight in enumerate(row):
> >         label = ax.text(key, query, f"{weight:.2f}", ha="center", va="center")
> > positions = [0, 1, 2, 3, 4]
> > ticks = ax.set_xticks(positions, tokens)
> > ticks = ax.set_yticks(positions, tokens)
> > label = ax.set_xlabel("Key token")
> > label = ax.set_ylabel("Query token")
> > bar = fig.colorbar(image, label="Attention weight")
> > fig.tight_layout()
> > plt.show()
> > ```
> >
> > [![Heat map with five rows, one per query token, and five columns, one per key token, for the sentence "the crane by the lake". Each cell shows its weight. In the rows for crane and lake, the darkest cells are the ones for crane and lake. In the other three rows, the darkest cells are the ones for the, by, and the.](attention-overview_files/figure-html/unnamed-chunk-4-1.png)](attention-overview_files/figure-html/unnamed-chunk-4-1.png "Figure 1: Each cell shows a weight that scaled dot-product attention computes for “the crane by the lake”.  Each row holds the weights that one query puts on the five keys,   and adds up to 1.")
> >
> > Figure 1: Each cell shows a [weight](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight) that [scaled dot-product attention](../chapters/attention-transformers.llms.md#def-attention) computes for “the crane by the lake”. Each row holds the weights that one [query](../chapters/attention-transformers.llms.md#def-query) puts on the five [keys](../chapters/attention-transformers.llms.md#def-key), and adds up to 1.
>
> The function `softmax_rows` subtracts each [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row)’s maximum before exponentiating. That subtraction changes nothing mathematically, because the constant cancels between numerator and denominator. Without it, a score of a few hundred overflows to `Inf`, and the whole row becomes `NaN`. Every [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) used in practice does this subtraction.

# 10 Further reading

- [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), chapter 12, on Transformers for text and images [\[28, Ch. 12\]](#ref-prince2023understanding)

- Zhang et al. [\[29\]](#ref-zhang2023dive), [chapter 11](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html), on attention and Transformers, with code

- Vaswani et al. [\[16\]](#ref-vaswani2017attention) — the paper the [transformer block](../chapters/attention-transformers.llms.md#def-transformer-block) comes from

- Lin et al. [\[30\]](#ref-lin2022transformers) — a survey of the variants that followed, free on [arXiv:2106.04554](https://arxiv.org/abs/2106.04554)

- Amidi and Amidi [\[19\]](#ref-amidi2026cme295) — Stanford’s course on transformers and [large language models](../chapters/applications.llms.md#def-large-language-model), whose first lecture, [Transformers](https://www.youtube.com/watch?v=114i2Kz-LZA) (1 h 44 min), goes from tokenization and [embeddings](../chapters/rnns.llms.md#def-embedding) through attention to the full transformer; [its syllabus](https://cme295.stanford.edu/syllabus/) lists what each later lecture covers

- Starmer [\[31\]](#ref-starmer2025nnguide), on word embeddings, attention and transformers, illustrated, with PyTorch tutorials

> **NOTE:**
>
> Andrew Ng’s lectures for DeepLearning.AI introduce attention for [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence) [models](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model): the intuition [\[32\]](#ref-ng2018attentionintuition); and the model itself [\[33\]](#ref-ng2018attentionmodel).

# References

\[1\]

Wikipedia contributors, “Transformer (deep learning architecture) — Wikipedia, the free encyclopedia.” 2026. Available: <https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)>

\[2\]

G. Sanderson, “Neural networks.” 3Blue1Brown, video series on YouTube; chapters 5 and 6 added in 2024, 2017. Available: <https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi>

\[3\]

GeeksforGeeks, “N-gram language modelling with NLTK.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/nlp/n-gram-language-modelling-with-nltk/>

\[4\]

T. Mikolov, K. Chen, G. Corrado, and J. Dean, “Efficient estimation of word representations in vector space,” *arXiv preprint*, 2013, doi: [10.48550/arXiv.1301.3781](https://doi.org/10.48550/arXiv.1301.3781).

\[5\]

M. E. Peters *et al.*, “Deep contextualized word representations,” in *Proceedings of the 2018 conference of the north american chapter of the association for computational linguistics: Human language technologies, volume 1 (long papers)*, 2018, pp. 2227–2237. doi: [10.18653/v1/N18-1202](https://doi.org/10.18653/v1/N18-1202).

\[6\]

C. Manning *et al.*, “CS224N: Natural language processing with deep learning, winter 2021.” Stanford Online, lecture videos on YouTube, 2021. Available: <https://www.youtube.com/playlist?list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ>

\[7\]

J. Starmer, “Word embedding and Word2Vec, clearly explained.” StatQuest, video on YouTube, 2023. Available: <https://www.youtube.com/watch?v=viZrOnJclY0>

\[8\]

GeeksforGeeks, “Word embeddings in NLP.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/nlp/word-embeddings-in-nlp/>

\[9\]

Wikipedia contributors, “Attention (machine learning) — Wikipedia, the free encyclopedia.” 2026. Available: <https://en.wikipedia.org/wiki/Attention_(machine_learning)>

\[10\]

J. Starmer, “Cosine similarity, clearly explained.” StatQuest, video on YouTube, 2023. Available: <https://www.youtube.com/watch?v=e9U0QAFbfLI>

\[11\]

GeeksforGeeks, “Softmax activation function in neural networks.” GeeksforGeeks, tutorial article, 2025. Available: <https://www.geeksforgeeks.org/deep-learning/the-role-of-softmax-in-neural-networks-detailed-explanation-and-applications/>

\[12\]

J. Starmer, “Attention for neural networks, clearly explained.” StatQuest, video on YouTube, 2023. Available: <https://www.youtube.com/watch?v=PSs6nxngL6k>

\[13\]

J. Starmer, “The matrix math behind transformer neural networks, one step at a time.” StatQuest, video on YouTube, 2024. Available: <https://www.youtube.com/watch?v=KphmOJnLAdI>

\[14\]

GeeksforGeeks, “Self - attention in NLP.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/nlp/self-attention-in-nlp/>

\[15\]

K. Clark, U. Khandelwal, O. Levy, and C. D. Manning, “What does BERT look at? An analysis of BERT’s attention,” in *Proceedings of the 2019 ACL workshop BlackboxNLP: Analyzing and interpreting neural networks for NLP*, 2019, pp. 276–286. doi: [10.18653/v1/W19-4828](https://doi.org/10.18653/v1/W19-4828).

\[16\]

A. Vaswani *et al.*, “Attention is all you need,” in *Advances in neural information processing systems*, 2017. Available: <https://arxiv.org/abs/1706.03762>

\[17\]

GeeksforGeeks, “Multi-head attention mechanism.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/nlp/multi-head-attention-mechanism/>

\[18\]

J. Starmer, “Transformer neural networks, ChatGPT’s foundation, clearly explained.” StatQuest, video on YouTube, 2023. Available: <https://www.youtube.com/watch?v=zxQyTK8quyY>

\[19\]

A. Amidi and S. Amidi, “CME 295: Transformers and large language models, autumn 2026.” Stanford University, course webpage with lecture slides and recorded lectures, 2026. Available: <https://cme295.stanford.edu/>

\[20\]

GeeksforGeeks, “Transformers in machine learning.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/machine-learning/getting-started-with-transformers/>

\[21\]

GeeksforGeeks, “What is layer normalization?” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/deep-learning/what-is-layer-normalization/>

\[22\]

GeeksforGeeks, “Positional encoding in transformers.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/nlp/positional-encoding-in-transformers/>

\[23\]

N. Jaques, “CSE 446/546: Machine learning, lecture slides.” University of Washington, 2026. Accessed: Oct. 12, 2026. \[Online\]. Available: <https://courses.cs.washington.edu/courses/cse446/26sp/schedule/lectures/>

\[24\]

T. B. Brown *et al.*, “Language models are few-shot learners,” in *Advances in neural information processing systems*, 2020, pp. 1877–1901. Available: <https://arxiv.org/abs/2005.14165>

\[25\]

J. Starmer, “Decoder-only transformers, ChatGPTs specific transformer, clearly explained.” StatQuest, video on YouTube, 2023. Available: <https://www.youtube.com/watch?v=bQ5BoolX9Ag>

\[26\]

GeeksforGeeks, “Introduction to large language model (LLM).” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/artificial-intelligence/large-language-model-llm/>

\[27\]

GeeksforGeeks, “Vision transformer (ViT) architecture.” GeeksforGeeks, tutorial article, 2025. Available: <https://www.geeksforgeeks.org/deep-learning/vision-transformer-vit-architecture/>

\[28\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[29\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

\[30\]

T. Lin, Y. Wang, X. Liu, and X. Qiu, “A survey of transformers,” *AI Open*, vol. 3, pp. 111–132, 2022, doi: [10.1016/j.aiopen.2022.10.001](https://doi.org/10.1016/j.aiopen.2022.10.001).

\[31\]

J. Starmer, *The StatQuest illustrated guide to neural networks and AI: With hands-on examples in PyTorch*. Independently published, 2025. Available: <https://statquest.org/statquest-store/>

\[32\]

A. Ng, “Attention model intuition.” DeepLearning.AI, Deep Learning Specialization, Course 5; video on YouTube, 2018. Available: <https://www.youtube.com/watch?v=SysgYptB198>

\[33\]

A. Ng, “Attention model.” DeepLearning.AI, Deep Learning Specialization, Course 5; video on YouTube, 2018. Available: <https://www.youtube.com/watch?v=quoGRI-1l0A>

Back to top
