# Attention and Transformers: Overview

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-11-29

Show code

``` downlit
# The Python chunks on this page import numpy; reticulate provisions it.
library(reticulate)
py_require("numpy")
```

This page is a reading overview of the [Attention and Transformers](../chapters/attention-transformers.llms.md) lecture, not a lecture of its own. That lecture defines [scaled dot-product attention](../chapters/attention-transformers.llms.md#def-attention), [multi-head attention](../chapters/attention-transformers.llms.md#def-multi-head-attention) and [positional encoding](../chapters/attention-transformers.llms.md#def-positional-encoding), and holds an exercise and its solution for each step, so this page links to them rather than repeating them.

> **NOTE:**
>
> Adapted from Logan Sizemore’s Spring 2025 lectures on attention and transformers.

The [models](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) in [Neural Networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html) take a fixed-length [feature vector](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature-vector) and produce an output. Language does not arrive that way: a sentence is a [sequence](https://morrison-lab.github.io/mcs/functions.html#def-sequence), its length varies, and what a word means depends on the words around it. This chapter builds the mechanism that handles all three — attention — and then assembles it into the [transformer block](../chapters/attention-transformers.llms.md#def-transformer-block), the building block of modern [language models](../chapters/language-models.llms.md#def-language-model) [\[1\]](#ref-wikipedia_transformer_deep_learning_architecture).

# 1 Language models

## 1.1 Next-token prediction

- A *[language model](../chapters/language-models.llms.md#def-language-model)* assigns [probabilities](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) to [sequences](https://morrison-lab.github.io/mcs/functions.html#def-sequence) of words

- In practice language modeling is almost always posed as **next-token [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction)**: given the tokens so far, give a distribution over what comes next

  - “Mary had a little \_\_\_\_” $\rightarrow$ `lamb`

> **NOTE:**
>
> **Definition 1 (Token)** A **token** is one symbol of the vocabulary that a [language model](../chapters/language-models.llms.md#def-language-model) reads and [predicts](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction). A token is usually a word or a fragment of a word, so that a fixed vocabulary can spell any [input](https://morrison-lab.github.io/pds/expectation.html#def-input).

> **NOTE:**
>
> **Example 1 (Characters as tokens)** The [language model](../chapters/language-models.llms.md#def-language-model) of the [Attention and Transformers](../chapters/attention-transformers.llms.md) lecture reads Shakespeare’s text one character at a time. Its [tokens](#def-token) are the distinct characters of that text, so it reads the word `lamb` as four tokens.

> **NOTE:**
>
> Sanderson explains how a [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) [predicts](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) the next word, [from the start](https://www.youtube.com/watch?v=wjZofJX0v4M) [\[2, Ch. 5\]](#ref-sanderson2017nn).

## 1.2 N-gram models

- The earliest [language models](../chapters/language-models.llms.md#def-language-model) estimate next-token [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) from counts

- An $n$-gram [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) conditions on the previous $n-1$ [token](#def-token)s only:

$$P(w_t \mid w_1, \dots, w_{t-1}) \approx P(w_t \mid w_{t-n+1}, \dots, w_{t-1})$$

- For a bigram ($n=2$) model the approximation is a table of transition probabilities, one [row](https://morrison-lab.github.io/mds/linear-algebra-matrices.html#def-matrix-row) per vocabulary item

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

$$\text{"lamp"} \;\longmapsto\; \begin{bmatrix} 0.6 & 0.1 & 0.8 & 0.3 & 0.5 \end{bmatrix}^\top$$

- Such a vector is a *word [embedding](../chapters/rnns.llms.md#def-embedding)*. The [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) learns it rather than a person designing it. The geometry it learns carries meaning: tokens used in similar contexts are close to one another

- That geometry makes the analogy arithmetic work: the vector offset from `Paris` to `France` points in roughly the same [direction](https://morrison-lab.github.io/mds/vector-calculus-gradients.html#def-direction) as the offset from `Rome` to `Italy`

## 2.2 Why a static embedding is not enough

- A fixed lookup gives each word form exactly one vector, so every sense of a homonym has to share it:

  - “the *bat* flew out of the cave” and “the *bat* was made of ash” get the same vector, somewhere between the two senses and correct for neither

- Figurative use has the same problem without the homonymy. In “she is a real **shark**”, the word names an animal but describes a person, and the animal’s vector says nothing about that

- So we want a *contextualized* [embedding](../chapters/rnns.llms.md#def-embedding): a vector for this [token](#def-token) *in this sentence*. We build it by moving the static embedding towards the other tokens present

> **NOTE:**
>
> - The first lecture of Stanford’s Natural Language Processing with [Deep Learning](../chapters/course-overview.llms.md#def-deep-learning) course (CS224N) introduces word [embeddings](../chapters/rnns.llms.md#def-embedding), [from 23:33](https://www.youtube.com/watch?v=rmVRLeJRkl4&t=1413s) [\[4\]](#ref-manning2021cs224n), Lecture 1.
> - Starmer explains [word embeddings](https://www.youtube.com/watch?v=viZrOnJclY0) [\[5\]](#ref-starmer2023wordembedding).

> **NOTE:**
>
> Sanderson explains word [embeddings](../chapters/rnns.llms.md#def-embedding), [from 12:27](https://www.youtube.com/watch?v=wjZofJX0v4M&t=747s) [\[2, Ch. 5\]](#ref-sanderson2017nn).

> **NOTE:**
>
> GeeksforGeeks explains [word embeddings](https://www.geeksforgeeks.org/nlp/word-embeddings-in-nlp/) [\[6\]](#ref-gfg2026wordembedding).

# 3 Contextualizing by proximity

- The simplest way to build such a vector is to [average](https://morrison-lab.github.io/mds/linear-algebra-vectors.html#def-mean) each [token](#def-token)’s [embedding](../chapters/rnns.llms.md#def-embedding) with its neighbors in a fixed window:

$$\vecf{c}_t = \frac{1}{2k+1}\sum_{j=t-k}^{t+k} \vx_j$$

- Neighbors often carry the needed information. In “the pitcher threw a fastball”, the word immediately after `pitcher` tells us it is a person rather than a jug

- But the window [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) tokens by *position*, when we want to weight them by *relevance*. In “the crane by the lake”, the token that disambiguates `crane` is `lake`, three positions away, while the two tokens in between contribute nothing

- Attention, the subject of [the next section](#sec-attention), replaces the fixed positional weights with weights the [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) computes from the content of the tokens themselves [\[7\]](#ref-wikipedia_attention_machine_learning)

# 4 Attention

This section and the next two summarize the [Attention and Transformers](../chapters/attention-transformers.llms.md) lecture, which defines each term below and works through each step as an exercise.

Take a sentence of $T$ [token](#def-token)s with [embeddings](../chapters/rnns.llms.md#def-embedding) $\vx_1, \dots, \vx_T$, each in $\reals^d$, and build the contextualized embedding for position $i$.

## 4.1 Step 1: score every pair

- We need a number saying how relevant [token](#def-token) $j$ is to token $i$. The [inner product](https://morrison-lab.github.io/mds/linear-algebra-inner-products.html#def-inner-product) gives this number:

$$s_{ij} = \dprod{\vx_i}{\vx_j} \tag{1}$$

- The sign of the inner product depends on the [projection](https://morrison-lab.github.io/mds/linear-algebra-direct-sums.html#def-projection) of $\vx_j$ onto $\vx_i$:

  - **Positive projection:** $s_{ij} > 0$.

  - **[Orthogonal vectors](https://morrison-lab.github.io/mds/linear-algebra-vectors.html#def-orthogonal-vectors):** $s_{ij} = 0$.

  - **Negative projection:** $s_{ij} < 0$.

- So a large $s_{ij}$ means that the two tokens point the same way in [embedding](../chapters/rnns.llms.md#def-embedding) space.

- In “the crane by the lake”, $s_{\texttt{crane},\texttt{lake}}$ should come out largest of the scores of `crane` against the other tokens

> **NOTE:**
>
> Starmer explains [cosine similarity](https://www.youtube.com/watch?v=e9U0QAFbfLI) [\[8\]](#ref-starmer2023cosine), the [inner product](https://morrison-lab.github.io/mds/linear-algebra-inner-products.html#def-inner-product) with the lengths divided out.

## 4.2 Step 2: turn the scores into weights

- We want [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) that are non-negative and sum to one, so that the result is a weighted *[average](https://morrison-lab.github.io/mds/linear-algebra-vectors.html#def-mean)* rather than an arbitrary combination. The [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) gives such weights:

$$\attnweight_{ij} = \frac{\expf{s_{ij}}}{\sumto{k}{T} \expf{s_{ik}}}$$

- The [row](https://morrison-lab.github.io/mds/linear-algebra-matrices.html#def-matrix-row) $\attnweight_{i\cdot}$ holds the weights of [scaled dot-product attention](../chapters/attention-transformers.llms.md#def-attention) for [token](#def-token) $i$: how much of each other token it reads

> **NOTE:**
>
> GeeksforGeeks explains [the softmax function](https://www.geeksforgeeks.org/deep-learning/the-role-of-softmax-in-neural-networks-detailed-explanation-and-applications/) [\[9\]](#ref-gfg2025softmax).

## 4.3 Step 3: take the weighted sum

$$\vecf{c}_i = \sumto{j}{T} \attnweight_{ij}\, \vx_j$$

- Attention pulls each [token](#def-token) towards the tokens it scored highly against, and away from the ones it did not. `crane` moves towards `lake`

## 4.4 Queries, keys and values

- [Scaled dot-product attention](../chapters/attention-transformers.llms.md#def-attention) names the three roles a [token](#def-token) plays in those steps:

  - The token doing the asking supplies the query.

  - The tokens being compared against supply the keys.

  - The vectors that get averaged are the values.

- Written with all $T$ tokens stacked into the [rows of](https://morrison-lab.github.io/mds/linear-algebra-matrices.html#def-matrix-row) $\matr{Q}$, $\matr{K}$ and $\matr{V}$, the whole computation is one expression:

$$\operatorname{Attention}\paren{\matr{Q}, \matr{K}, \matr{V}} = \operatorname{softmax}\paren{\frac{\matr{Q}\tp{\matr{K}}}{\sqrt{d_k}}} \matr{V}$$

- The $\sqrt{d_k}$ in the denominator does not appear in the score of [Equation 1](#eq-attention-score), and it matters. With $d_k$ large, the entries of $\matr{Q}\tp{\matr{K}}$ have [standard deviation](https://morrison-lab.github.io/pds/variance-covariance.html#def-sd) growing like $\sqrt{d_k}$. The [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) of a vector with a few very large entries is nearly one-hot, and its [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression.html#def-gradient) is then nearly zero. Dividing by $\sqrt{d_k}$ keeps the scores in a range where the softmax still has a usable gradient

## 4.5 Where are the trainable parameters?

- Steps 1 to 3 have none. Every quantity is a fixed function of the [input](https://morrison-lab.github.io/pds/expectation.html#def-input) [embeddings](../chapters/rnns.llms.md#def-embedding), so there is nothing for [gradient descent](https://morrison-lab.github.io/mds/optimization-gradient-descent.html#def-gradient-descent) to learn

- We fix the missing [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) by giving the query, key and value roles their own linear [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer):

$$\matr{Q} = \mX \matr{W}^Q, \qquad \matr{K} = \mX \matr{W}^K, \qquad \matr{V} = \mX \matr{W}^V$$

- Now $\matr{W}^Q, \matr{W}^K, \matr{W}^V$ are the [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter). The [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) learns *what to compare* (the query and key [projections](https://morrison-lab.github.io/mds/linear-algebra-direct-sums.html#def-projection)) separately from *what to pass along* (the value projection). That separation is why we use three [matrices](https://morrison-lab.github.io/mds/linear-algebra-matrices.html#def-matrix) rather than one

- Together, the projections and the three steps form one **[self-attention](../chapters/attention-transformers.llms.md#def-self-attention) block**. The block is “self” attention because the queries, keys and values all come from the same [sequence](https://morrison-lab.github.io/mcs/functions.html#def-sequence)

> **NOTE:**
>
> - Sanderson draws the attention pattern, [from 4:29](https://www.youtube.com/watch?v=eMlx5fFNoYc&t=269s) [\[2, Ch. 6\]](#ref-sanderson2017nn).
> - Starmer explains [attention](https://www.youtube.com/watch?v=PSs6nxngL6k) [\[10\]](#ref-starmer2023attention).

> **NOTE:**
>
> - The CS224N lecture on [self-attention](../chapters/attention-transformers.llms.md#def-self-attention) and transformers explains self-attention, [from 16:22](https://www.youtube.com/watch?v=ptuGllU5SQQ&t=982s) [\[4\]](#ref-manning2021cs224n), Lecture 9.
> - Starmer works through [the matrix math of attention](https://www.youtube.com/watch?v=KphmOJnLAdI) [\[11\]](#ref-starmer2024transformermatrix).

> **NOTE:**
>
> GeeksforGeeks explains [self-attention](https://www.geeksforgeeks.org/nlp/self-attention-in-nlp/) [\[12\]](#ref-gfg2026selfattention).

# 5 Multi-head attention

- One block learns one notion of relevance. But `crane` relates to `lake` for a different reason than a verb relates to its subject, and a single attention distribution has to [average](https://morrison-lab.github.io/mds/linear-algebra-vectors.html#def-mean) those notions together

- So we run $h$ blocks in parallel, each with its own $\matr{W}^Q_m, \matr{W}^K_m, \matr{W}^V_m$, and concatenate their outputs:

$$\operatorname{MultiHead}\paren{\mX} = \begin{bmatrix} \operatorname{head}_1 & \cdots & \operatorname{head}_h \end{bmatrix} \matr{W}^O$$

- Each head of [multi-head attention](../chapters/attention-transformers.llms.md#def-multi-head-attention) learns a different kind of relationship. In a trained [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) the heads are interpretable often enough to be worth looking at: some track syntactic dependencies, some track coreference, and some attend almost entirely to the previous [token](#def-token)

- In practice we give each head $d/h$ [dimensions](https://morrison-lab.github.io/mds/linear-algebra-bases.html#def-dimension) rather than $d$. Then [multi-head attention](../chapters/attention-transformers.llms.md#def-multi-head-attention) costs about the same as single-head attention on the full [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width)

> **NOTE:**
>
> - Sanderson explains multiple heads, [from 19:19](https://www.youtube.com/watch?v=eMlx5fFNoYc&t=1159s) [\[2, Ch. 6\]](#ref-sanderson2017nn).
> - The CS224N lecture explains multi-headed attention, [from 42:57](https://www.youtube.com/watch?v=ptuGllU5SQQ&t=2577s) [\[4\]](#ref-manning2021cs224n), Lecture 9.

> **NOTE:**
>
> GeeksforGeeks explains [multi-head attention](https://www.geeksforgeeks.org/nlp/multi-head-attention-mechanism/) [\[13\]](#ref-gfg2026multihead).

# 6 The transformer block

## 6.1 Attention and a feedforward network

- [Multi-head attention](../chapters/attention-transformers.llms.md#def-multi-head-attention) mixes information *across* positions. It does no per-position processing at all, so we pair it with a [feedforward network](../chapters/feedforward-networks.llms.md#def-feedforward-network) (FFN) that processes each position separately:

$$\operatorname{FFN}\paren{\vz} = \max\paren{0,\, \vz \matr{W}_1 + \vecf{b}_1} \matr{W}_2 + \vecf{b}_2$$

- We wrap both sublayers in a [residual connection](https://morrison-lab.github.io/lds/chapters/backpropagation.html#def-residual-connection) and a [layer normalization](../chapters/normalization.llms.md#def-layer-norm) — the “Add & Norm” of the original diagram:

$$\vz = \operatorname{LayerNorm}\paren{\vx + \operatorname{MultiHead}\paren{\vx}}$$ $$\vy = \operatorname{LayerNorm}\paren{\vz + \operatorname{FFN}\paren{\vz}}$$

- The residual connections make [depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) trainable, for the same reason as in [Backpropagation](https://morrison-lab.github.io/lds/chapters/backpropagation.html#sec-residual-connections): they give the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression.html#def-gradient) a path to the [input](https://morrison-lab.github.io/pds/expectation.html#def-input) that does not pass through the sublayer’s [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter)

- That whole assembly is one **[transformer block](../chapters/attention-transformers.llms.md#def-transformer-block)**, the T in Generative Pre-trained Transformer (GPT)

## 6.2 Position

- Attention is [permutation-equivariant](../chapters/attention-transformers.llms.md#def-permutation-equivariance): permute the [rows of](https://morrison-lab.github.io/mds/linear-algebra-matrices.html#def-matrix-row) $\mX$ and every $\vecf{c}_i$ is permuted with them, unchanged. The mechanism has no notion of order

- Ignoring order is a serious problem for language, where “the owl saw the cat” and “the cat saw the owl” use the same [token](#def-token)s. The standard fix adds a *[positional encoding](../chapters/attention-transformers.llms.md#def-positional-encoding)* to each [embedding](../chapters/rnns.llms.md#def-embedding) before the first block. Then a token’s vector carries where it sits as well as what it is

> **NOTE:**
>
> - The CS224N lecture on [self-attention](../chapters/attention-transformers.llms.md#def-self-attention) builds the transformer, [from 36:18](https://www.youtube.com/watch?v=ptuGllU5SQQ&t=2178s) [\[4\]](#ref-manning2021cs224n), Lecture 9.
> - Starmer explains [the transformer](https://www.youtube.com/watch?v=zxQyTK8quyY) [\[14\]](#ref-starmer2023transformer).

> **NOTE:**
>
> The first lecture of Stanford’s Transformers and [Large Language Models](../chapters/applications.llms.md#def-large-language-model) course (CME 295) goes from tokenization and [embeddings](../chapters/rnns.llms.md#def-embedding) through attention to the [full transformer](https://www.youtube.com/watch?v=114i2Kz-LZA) [\[15\]](#ref-amidi2026cme295), Lecture 1.

> **NOTE:**
>
> GeeksforGeeks explains:
>
> - [the transformer](https://www.geeksforgeeks.org/machine-learning/getting-started-with-transformers/) [\[16\]](#ref-gfg2026transformer)
> - [layer normalization](https://www.geeksforgeeks.org/deep-learning/what-is-layer-normalization/) [\[17\]](#ref-gfg2026layernorm)
> - [positional encoding](https://www.geeksforgeeks.org/nlp/positional-encoding-in-transformers/) [\[18\]](#ref-gfg2026positional)

> **NOTE:**
>
> The University of Washington’s [Machine Learning](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-machine-learning) course (CSE 446) slides cover [attention](https://courses.cs.washington.edu/courses/cse446/26sp/schedule/lectures/22-attention.pdf) and [transformers](https://courses.cs.washington.edu/courses/cse446/26sp/schedule/lectures/23-transformers.pdf) [\[19\]](#ref-jaques2026cse446), Lectures 22 and 23.

# 7 From blocks to large language models

- [Transformer blocks](../chapters/attention-transformers.llms.md#def-transformer-block) take a [sequence](https://morrison-lab.github.io/mcs/functions.html#def-sequence) of vectors and return a sequence of vectors of the same [shape](../chapters/pytorch-basics.llms.md#def-shape), so they stack:

$$\mX \;\rightarrow\; \text{block} \;\rightarrow\; \text{block} \;\rightarrow\; \cdots \;\rightarrow\; \text{block} \;\rightarrow\; \matr{H}$$

- A stack of them is the main body of a [large language model](../chapters/applications.llms.md#def-large-language-model). To [predict](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) the next [token](#def-token), we take the final-layer vector at the last position and pass it through one more linear [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) with a [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax), producing a distribution over the whole vocabulary

- [Training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) is next-token [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) on very large quantities of text, most of it collected from the web. The [models](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) are large: GPT-3 has 175 billion trainable [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) [\[20\]](#ref-brown2020gpt3). Parameter counts for later commercial models are mostly undisclosed, so read any figure you meet for them as an unverified estimate, and check where it came from before repeating it

- The model learns more than language from that corpus. It also absorbs the information in the text, the copyrighted material in the text, and the [biases](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-intercept-term) in the text. We take up this point in [Ethics and Fairness](https://morrison-lab.github.io/lds/chapters/ethics.html)

> **NOTE:**
>
> Starmer explains [decoder-only transformers](https://www.youtube.com/watch?v=bQ5BoolX9Ag) [\[21\]](#ref-starmer2023decoderonly), the kind behind ChatGPT.

> **NOTE:**
>
> GeeksforGeeks [introduces large language models](https://www.geeksforgeeks.org/artificial-intelligence/large-language-model-llm/) [\[22\]](#ref-gfg2026llm).

# 8 Transformers beyond language

- Nothing in the attention mechanism is specific to words. It needs a set of vectors and a reason to compare them, which many kinds of data supply:

  - **Images**, cut into patches, each patch embedded as a token

  - **Audio**, as a [sequence](https://morrison-lab.github.io/mcs/functions.html#def-sequence) of [spectrogram](../chapters/applications.llms.md#def-spectrogram) frames

  - **Proteins**, as a sequence of amino-acid residues

- As a result, one architecture now does work that used to need a different [model family](https://morrison-lab.github.io/sds/model-validation.html#def-model-family) per modality

> **NOTE:**
>
> GeeksforGeeks explains [the vision transformer](https://www.geeksforgeeks.org/deep-learning/vision-transformer-vit-architecture/) [\[23\]](#ref-gfg2025vit), which embeds image patches as tokens.

# 9 Attention in code

The code in this section computes [scaled dot-product attention](../chapters/attention-transformers.llms.md#def-attention) for a four-token sentence with a three-dimensional [embedding](../chapters/rnns.llms.md#def-embedding), and prints the attention distribution for the first [token](#def-token). We chose the embeddings so that the first and last tokens point in a similar [direction](https://morrison-lab.github.io/mds/vector-calculus-gradients.html#def-direction) (the `crane`/`lake` case). The [weight](https://morrison-lab.github.io/mds/linear-algebra-vectors.html#def-weight) the first token puts on the last should then be the largest of its weights on the other three tokens.

## Python

Show code

``` python
import numpy as np


def softmax_rows(scores):
    shifted = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def attention(queries, keys, values):
    scores = queries @ keys.T / np.sqrt(keys.shape[1])
    weights = softmax_rows(scores)
    return weights @ values, weights


# "the crane by the lake": token 0 and token 3 point the same way.
# Hand-picked 3-dimensional embeddings keep the arithmetic checkable by eye;
# a trained model learns embeddings with hundreds of dimensions.
x = np.array([[0.8, 0.1, 0.4],     # crane
              [0.0, 1.0, 0.1],     # by
              [0.1, 0.9, 0.0],     # the
              [0.7, 0.2, 0.5]])    # lake

context, weights = attention(x, x, x)
print(np.round(weights[0], 3))
```

    [0.298 0.203 0.206 0.293]

Show code

``` python
print(np.round(context[0], 3))
```

    [0.464 0.476 0.286]

## R

Show code

``` downlit
softmax_rows <- function(scores) {
  shifted <- sweep(scores, 1, apply(scores, 1, max))
  weights <- exp(shifted)
  sweep(weights, 1, rowSums(weights), FUN = "/")
}

attention <- function(queries, keys, values) {
  scores <- queries %*% t(keys) / sqrt(ncol(keys))
  weights <- softmax_rows(scores)
  list(context = weights %*% values, weights = weights)
}

# "the crane by the lake": token 1 and token 4 point the same way.
# Hand-picked 3-dimensional embeddings keep the arithmetic checkable by eye;
# a trained model learns embeddings with hundreds of dimensions.
x <- rbind(
  c(0.8, 0.1, 0.4),    # crane
  c(0.0, 1.0, 0.1),    # by
  c(0.1, 0.9, 0.0),    # the
  c(0.7, 0.2, 0.5)     # lake
)

result <- attention(x, x, x)
print(round(result$weights[1, ], 3))
```

    [1] 0.298 0.203 0.206 0.293

Show code

``` downlit
print(round(result$context[1, ], 3))
```

    [1] 0.464 0.476 0.286

The function `softmax_rows` subtracts each [row](https://morrison-lab.github.io/mds/linear-algebra-matrices.html#def-matrix-row)’s maximum before exponentiating. That subtraction changes nothing mathematically, because the constant cancels between numerator and denominator. Without it, a score of a few hundred overflows to `Inf`, and the whole row becomes `NaN`. Every [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) used in practice does this subtraction.

# 10 Further reading

- Vaswani et al. [\[24\]](#ref-vaswani2017attention) — the paper the [transformer block](../chapters/attention-transformers.llms.md#def-transformer-block) comes from

- Lin et al. [\[25\]](#ref-lin2022transformers) — a survey of the variants that followed, free on [arXiv:2106.04554](https://arxiv.org/abs/2106.04554)

- Amidi and Amidi [\[15\]](#ref-amidi2026cme295) — Stanford’s course on transformers and [large language models](../chapters/applications.llms.md#def-large-language-model), whose first lecture, [Transformers](https://www.youtube.com/watch?v=114i2Kz-LZA) (1 h 44 min), goes from tokenization and [embeddings](../chapters/rnns.llms.md#def-embedding) through attention to the full transformer; [its syllabus](https://cme295.stanford.edu/syllabus/) lists what each later lecture covers

- Starmer [\[26\]](#ref-starmer2025nnguide), on word embeddings, attention and transformers, illustrated, with PyTorch tutorials

> **NOTE:**
>
> Andrew Ng’s lectures for DeepLearning.AI introduce attention for [sequence](https://morrison-lab.github.io/mcs/functions.html#def-sequence) [models](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model): the intuition [\[27\]](#ref-ng2018attentionintuition); and the model itself [\[28\]](#ref-ng2018attentionmodel).

# References

\[1\]

Wikipedia contributors, “Transformer (deep learning architecture) — Wikipedia, the free encyclopedia.” 2026. Available: <https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)>

\[2\]

G. Sanderson, “Neural networks.” 3Blue1Brown, video series on YouTube; chapters 5 and 6 added in 2024, 2017. Available: <https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi>

\[3\]

GeeksforGeeks, “N-gram language modelling with NLTK.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/nlp/n-gram-language-modelling-with-nltk/>

\[4\]

C. Manning *et al.*, “CS224N: Natural language processing with deep learning, winter 2021.” Stanford Online, lecture videos on YouTube, 2021. Available: <https://www.youtube.com/playlist?list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ>

\[5\]

J. Starmer, “Word embedding and Word2Vec, clearly explained.” StatQuest, video on YouTube, 2023. Available: <https://www.youtube.com/watch?v=viZrOnJclY0>

\[6\]

GeeksforGeeks, “Word embeddings in NLP.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/nlp/word-embeddings-in-nlp/>

\[7\]

Wikipedia contributors, “Attention (machine learning) — Wikipedia, the free encyclopedia.” 2026. Available: <https://en.wikipedia.org/wiki/Attention_(machine_learning)>

\[8\]

J. Starmer, “Cosine similarity, clearly explained.” StatQuest, video on YouTube, 2023. Available: <https://www.youtube.com/watch?v=e9U0QAFbfLI>

\[9\]

GeeksforGeeks, “Softmax activation function in neural networks.” GeeksforGeeks, tutorial article, 2025. Available: <https://www.geeksforgeeks.org/deep-learning/the-role-of-softmax-in-neural-networks-detailed-explanation-and-applications/>

\[10\]

J. Starmer, “Attention for neural networks, clearly explained.” StatQuest, video on YouTube, 2023. Available: <https://www.youtube.com/watch?v=PSs6nxngL6k>

\[11\]

J. Starmer, “The matrix math behind transformer neural networks, one step at a time.” StatQuest, video on YouTube, 2024. Available: <https://www.youtube.com/watch?v=KphmOJnLAdI>

\[12\]

GeeksforGeeks, “Self - attention in NLP.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/nlp/self-attention-in-nlp/>

\[13\]

GeeksforGeeks, “Multi-head attention mechanism.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/nlp/multi-head-attention-mechanism/>

\[14\]

J. Starmer, “Transformer neural networks, ChatGPT’s foundation, clearly explained.” StatQuest, video on YouTube, 2023. Available: <https://www.youtube.com/watch?v=zxQyTK8quyY>

\[15\]

A. Amidi and S. Amidi, “CME 295: Transformers and large language models, autumn 2026.” Stanford University, course webpage with lecture slides and recorded lectures, 2026. Available: <https://cme295.stanford.edu/>

\[16\]

GeeksforGeeks, “Transformers in machine learning.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/machine-learning/getting-started-with-transformers/>

\[17\]

GeeksforGeeks, “What is layer normalization?” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/deep-learning/what-is-layer-normalization/>

\[18\]

GeeksforGeeks, “Positional encoding in transformers.” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/nlp/positional-encoding-in-transformers/>

\[19\]

N. Jaques, “CSE 446/546: Machine learning, lecture slides.” University of Washington, 2026. Accessed: Oct. 12, 2026. \[Online\]. Available: <https://courses.cs.washington.edu/courses/cse446/26sp/schedule/lectures/>

\[20\]

T. B. Brown *et al.*, “Language models are few-shot learners,” in *Advances in neural information processing systems*, 2020, pp. 1877–1901. Available: <https://arxiv.org/abs/2005.14165>

\[21\]

J. Starmer, “Decoder-only transformers, ChatGPTs specific transformer, clearly explained.” StatQuest, video on YouTube, 2023. Available: <https://www.youtube.com/watch?v=bQ5BoolX9Ag>

\[22\]

GeeksforGeeks, “Introduction to large language model (LLM).” GeeksforGeeks, tutorial article, 2026. Available: <https://www.geeksforgeeks.org/artificial-intelligence/large-language-model-llm/>

\[23\]

GeeksforGeeks, “Vision transformer (ViT) architecture.” GeeksforGeeks, tutorial article, 2025. Available: <https://www.geeksforgeeks.org/deep-learning/vision-transformer-vit-architecture/>

\[24\]

A. Vaswani *et al.*, “Attention is all you need,” in *Advances in neural information processing systems*, 2017. Available: <https://arxiv.org/abs/1706.03762>

\[25\]

T. Lin, Y. Wang, X. Liu, and X. Qiu, “A survey of transformers,” *AI Open*, vol. 3, pp. 111–132, 2022, doi: [10.1016/j.aiopen.2022.10.001](https://doi.org/10.1016/j.aiopen.2022.10.001).

\[26\]

J. Starmer, *The StatQuest illustrated guide to neural networks and AI: With hands-on examples in PyTorch*. Independently published, 2025. Available: <https://statquest.org/statquest-store/>

\[27\]

A. Ng, “Attention model intuition.” DeepLearning.AI, Deep Learning Specialization, Course 5; video on YouTube, 2018. Available: <https://www.youtube.com/watch?v=SysgYptB198>

\[28\]

A. Ng, “Attention model.” DeepLearning.AI, Deep Learning Specialization, Course 5; video on YouTube, 2018. Available: <https://www.youtube.com/watch?v=quoGRI-1l0A>

Back to top
