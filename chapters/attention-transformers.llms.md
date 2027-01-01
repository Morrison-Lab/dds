# Attention and Transformers

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-25

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers his module on attention and Transformers. The exercises are new.

# 1 Welcome

## 1.1 Plan for this lecture

The [language models chapter](../chapters/language-models.llms.md) predicted each next character with a [GRU](../chapters/rnns.llms.md#def-gru), which carries everything it knows about the earlier characters in one [hidden state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state). This lecture builds a network that looks back at every earlier character directly:

1.  a weighted average whose weights the network computes from the inputs;
2.  that average applied within one sequence, and the order information it loses;
3.  several such averages side by side;
4.  a block that stacks them with the layers of the earlier chapters;
5.  a [language model](../chapters/language-models.llms.md#def-language-model) built from those blocks, trained on the same text as the [GRU](../chapters/rnns.llms.md#def-gru).

The [overview chapter](../chapters/attention-overview.llms.md) builds the same weighted averages from word vectors, with little code.

## 1.2 The text

Show code

``` python
import math

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

text = open("data/shakespeare.txt").read()
chars = sorted(set(text))
n_chars = len(chars)
index = {ch: i for i, ch in enumerate(chars)}
ids = torch.tensor([index[ch] for ch in text])
n_train = 90_000
train_ids, val_ids = ids[:n_train], ids[n_train:]
print(n_chars, len(text))
```

    61 100000

Show code

``` python
print(text[:60])
```

    First Citizen:
    Before we proceed any further, hear me speak.

The exercises use the text of the [language models chapter](../chapters/language-models.llms.md), a local copy, [`data/shakespeare.txt`](data/shakespeare.txt), of the first 100,000 characters of the [tiny Shakespeare text](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) [\[1\]](#ref-karpathy2015charrnn). `ids` numbers each of its 61 distinct characters by its place in the sorted list `chars`. The first 90,000 characters are for training, and the rest for validation.

# 2 Weighted averages

## 2.1 A weighted average

> **NOTE:**
>
> **Exercise 1 (A weighted average chosen by the input)** Take the query $\vq = (1, 0)$ and three keys with one value each:
>
> | Key      | Value |
> |----------|------:|
> | $(2, 0)$ |    10 |
> | $(0, 2)$ |    20 |
> | $(1, 1)$ |    30 |
>
> What weighted average of the values do you get when the weights are the [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) of the keys’ [dot products](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-dot-product) with $\vq$?
>
> > **TIP:**
> >
> > Score each key by its dot product with $\vq$, then take the softmax of the three scores.

> **NOTE:**
>
> *Solution 1*.
>
> Show code
>
> ``` python
> q = torch.tensor([1.0, 0.0])
> keys = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
> values = torch.tensor([10.0, 20.0, 30.0])
> scores = keys @ q
> weights = torch.softmax(scores, dim=0)
> average = weights @ values
> weight_list = weights.tolist()
> score_list = scores.tolist()
> print(scores, weights, average)
> ```
>
>     tensor([2., 0., 1.]) tensor([0.6652, 0.0900, 0.2447]) tensor(15.7949)
>
> The scores are 2, 0 and 1. The [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) turns them into the weights 0.665, 0.090 and 0.245, which sum to 1. The weighted average of the values is 15.79. The first key points the same way as the query, so its value gets the largest weight, and the second key is at right angles to the query, so its value gets the smallest.

> **NOTE:**
>
> **Definition 1 (Query)** In an attention step, a **query** is the [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) $\attnquery$ that a [weighted average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weighted-average) is computed for. Each item the query can read is scored by a [dot product](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-dot-product) with $\attnquery$, and the [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) of those scores gives the [weights](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight) of the average [\[2, Sec. 3.2\]](#ref-vaswani2017attention).

> **NOTE:**
>
> **Example 1 (The query of a weighted average)** In [Exercise 1](#exr-weights) the [query](#def-query) is $\attnquery = (1, 0)$. It scores each item by how far the item points along the first axis, and [Figure 1](#fig-query-scores) shows the three scores: 2, 0, and 1.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(3.4, 3.4))
> > ax.annotate("", xy=(1, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="black", lw=2))
> > ax.text(0.5, -0.25, "query", ha="center")
> > for key, score in zip(keys.tolist(), score_list):
> >     ax.annotate("", xy=key, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="tab:blue"))
> >     ax.text(key[0] + 0.08, key[1] + 0.08, f"score {score:.0f}", color="tab:blue")
> > ax.set_xlim(-0.3, 3.3);
> > ax.set_ylim(-0.4, 2.5);
> > ax.set_aspect("equal");
> > plt.show()
> > ```
> >
> > [![Arrows from the origin: the query (1, 0) in black, and the three items (2, 0), (0, 2) and (1, 1) in blue, each labeled with its score against the query, 2, 0 and 1.](attention-transformers_files/figure-html/unnamed-chunk-4-1.png)](attention-transformers_files/figure-html/unnamed-chunk-4-1.png "Figure 1: The query (1, 0) and the three items of Exercise 1, each labeled with its score against the query.")
> >
> > Figure 1: The [query](#def-query) $(1, 0)$ and the three items of [Exercise 1](#exr-weights), each labeled with its score against the query.

> **NOTE:**
>
> **Definition 2 (Key)** In an attention step, a **key** is the [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) $\attnkey$ of an item that is compared with a [query](#def-query): the item’s score is the [dot product](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-dot-product) $\dprod{\attnquery}{\attnkey}$ [\[2, Sec. 3.2\]](#ref-vaswani2017attention).

> **NOTE:**
>
> **Example 2 (Keys that agree and disagree with the query)** In [Exercise 1](#exr-weights) the [key](#def-key) $(2, 0)$ points the same way as the [query](#def-query) $(1, 0)$ and scores 2. The key $(0, 2)$ is at [right angles](https://morrison-lab.github.io/lads/linear-algebra-angles.html#def-angle) to it and scores 0. [Figure 2](#fig-key-angles) shows each key’s [projection](https://morrison-lab.github.io/lads/linear-algebra-direct-sums.html#def-projection) onto the query’s direction, which is the key’s score divided by the query’s [length](https://morrison-lab.github.io/lads/linear-algebra-orthogonality.html#def-euclidean-norm), 1.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(3.4, 3.4))
> > for key in keys.tolist():
> >     ax.annotate("", xy=key, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="tab:blue"))
> >     ax.plot([key[0], key[0]], [key[1], 0], "--", color="gray", lw=1)
> >     ax.text(key[0] + 0.08, key[1] + 0.08, f"key {tuple(int(v) for v in key)}", color="tab:blue")
> > ax.annotate("", xy=(1, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="black", lw=2))
> > ax.text(0.5, -0.25, "query", ha="center")
> > ax.plot([0.12, 0.12, 0], [0, 0.12, 0.12], color="black", lw=1)
> > ax.set_xlim(-0.3, 3.3);
> > ax.set_ylim(-0.4, 2.5);
> > ax.set_aspect("equal");
> > plt.show()
> > ```
> >
> > [![The query (1, 0) along the horizontal axis, with the key (2, 0) lying on top of it and the key (0, 2) pointing straight up, marked with a right-angle square at the origin. A dashed line drops from the key (1, 1) to the point (1, 0) on the query's line.](attention-transformers_files/figure-html/unnamed-chunk-5-3.png)](attention-transformers_files/figure-html/unnamed-chunk-5-3.png "Figure 2: The keys of Exercise 1, with dashed line segments dropping each one onto the query’s direction. The key (0, 2) makes a right angle with the query, so its projection, and its score, is 0.")
> >
> > Figure 2: The [keys](#def-key) of [Exercise 1](#exr-weights), with dashed [line segments](https://morrison-lab.github.io/mds/algebra-convexity.html#def-line-segment) dropping each one onto the [query](#def-query)’s direction. The key $(0, 2)$ makes a [right angle](https://morrison-lab.github.io/lads/linear-algebra-angles.html#def-angle) with the query, so its [projection](https://morrison-lab.github.io/lads/linear-algebra-direct-sums.html#def-projection), and its score, is 0.

> **NOTE:**
>
> **Definition 3 (Value)**
>
> In an attention step, a **value** is the [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) $\attnvalue$ of an item that goes into the [query](#def-query)’s [weighted average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weighted-average), with the weight that the score of the item’s [key](#def-key) earns [\[2, Sec. 3.2\]](#ref-vaswani2017attention). An item’s key decides how much it is read, and its value decides what is read.

> **NOTE:**
>
> **Example 3 (Values weighted by their keys’ scores)** In [Exercise 1](#exr-weights) the [values](#def-value) are [vectors](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) with one entry each: 10, 20, and 30. The value 10 belongs to the highest-scoring [key](#def-key), so it gets the largest weight, 0.665, and the [weighted average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weighted-average) is 15.79, as [Figure 3](#fig-value-weights) shows. Changing the values to other numbers would change the average but not the [weights](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight).
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(4, 2.8))
> > ax.bar(values.tolist(), weight_list, width=4, color="tab:blue")
> > ax.axvline(average.item(), color="black", ls="--")
> > ax.text(average.item() + 0.5, max(weight_list) * 0.9, "weighted average")
> > ax.set_xlabel("value");
> > ax.set_ylabel("weight");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Bar chart of the weight each of the values 10, 20 and 30 gets: the bar for 10 is tallest, the bar for 20 shortest. A dashed vertical line marks the weighted average, between 10 and 20.](attention-transformers_files/figure-html/unnamed-chunk-6-5.png)](attention-transformers_files/figure-html/unnamed-chunk-6-5.png "Figure 3: The weight each value of Exercise 1 gets, and the weighted average they give.")
> >
> > Figure 3: The weight each value of [Exercise 1](#exr-weights) gets, and the [weighted average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weighted-average) they give.

> **NOTE:**
>
> **Definition 4 (Scaled dot-product attention)** **Scaled dot-product attention** takes $m$ [queries](#def-query), the rows of an $m \times d_k$ matrix $\matr{Q}$, and $n$ [keys](#def-key) and $n$ [values](#def-value), the rows of an $n \times d_k$ matrix $\matr{K}$ and an $n \times d_v$ matrix $\matr{V}$. It returns the $m \times d_v$ matrix
>
> $$\attentionf{\matr{Q}, \matr{K}, \matr{V}}
> \eqdef
> \softmaxf{\frac{\matr{Q} \tp{\matr{K}}}{\sqrt{d_k}}} \matr{V},
> \tag{1}$$
>
> with the [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) taken across each row [\[2, Sec. 3.2.1\]](#ref-vaswani2017attention). Row $i$ of the softmax holds weights $\attnweight_{i1}, \dots, \attnweight_{in}$, which are positive and sum to 1, so row $i$ of the output is a weighted average of the rows of $\matr{V}$. Bahdanau et al. [\[3\]](#ref-bahdanau2015neural) scored each key with a small network instead of a [dot product](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-dot-product). Vaswani et al. [\[2, Sec. 3.2.1\]](#ref-vaswani2017attention) call that form additive attention.

> **NOTE:**
>
> **Example 4 (Attention in PyTorch)**
>
> Show code
>
> ``` python
> torch_output = F.scaled_dot_product_attention(
>     q.reshape(1, 2), keys, values.reshape(3, 1)
> )
> by_hand = torch.softmax(keys @ q / math.sqrt(2), dim=0) @ values
> print(torch_output, by_hand)
> ```
>
>     tensor([[17.0802]]) tensor(17.0802)
>
> The query and keys of [Exercise 1](#exr-weights) have $d_k = 2$, so [scaled dot-product attention](#def-attention) divides the scores by $\sqrt{2}$ before the [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax). `F.scaled_dot_product_attention` [\[4\]](#ref-pytorch_sdpa) returns 17.08, the same as the formula computed by hand. The scaled scores are closer together, so the average is nearer the plain mean of the values, 20, than the unscaled average of [Solution 1](#sol-weights), 15.79.

## 2.2 Scaling the scores

> **NOTE:**
>
> **Exercise 2 (Why divide by** $\sqrt{d_k}$?)
>
> Let the [query](#def-query) $\attnquery$ and the [key](#def-key) $\attnkey$ be [random vectors](https://morrison-lab.github.io/pds/random-vectors.html#def-random-vector) in $\reals^{d_k}$. Their entries are [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt), and each has a [standard Gaussian distribution](https://morrison-lab.github.io/pds/random-variables.html#def-std-normal).
>
> How does the [variance of](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $\dprod{\attnquery}{\attnkey}$ depend on $d_k$?

> **NOTE:**
>
> *Solution 2*.
>
> Since $q_j$ and $k_j$ are independent, each term $q_j k_j$ has mean $\E{q_j k_j} = \E{q_j} \E{k_j} = 0$. Its variance is
>
> $$\begin{aligned}
> \Var{q_j k_j}
> &= \E{q_j^2 k_j^2} - \paren{\E{q_j k_j}}^2 \\
> &= \E{q_j^2} \E{k_j^2} - 0 && \text{(independence)} \\
> &= 1 \cdot 1 && \text{(mean 0 and variance 1)} \\
> &= 1.
> \end{aligned}$$
>
> The $d_k$ terms are independent, so their variances add:
>
> $$\begin{aligned}
> \Var{\dprod{\attnquery}{\attnkey}}
> &= \Var{\sumto{j}{d_k} q_j k_j} && \text{(dot product)} \\
> &= \sumto{j}{d_k} \Var{q_j k_j} && \text{(independent terms)} \\
> &= d_k. && \text{(each variance is 1)}
> \end{aligned}
> \tag{2}$$
>
> Vaswani et al. [\[2, Sec. 3.2.1\]](#ref-vaswani2017attention), footnote 4 give the same argument.
>
> Show code
>
> ``` python
> generator = torch.Generator().manual_seed(0)
> dims = [4, 64, 1024]
> dot_vars = []
> for d in dims:
>     q_draws = torch.randn(10_000, d, generator=generator)
>     k_draws = torch.randn(10_000, d, generator=generator)
>     dot_vars.append((q_draws * k_draws).sum(dim=1).var().item())
> print(dot_vars)
> ```
>
>     [3.969802141189575, 64.14726257324219, 1031.2110595703125]
>
> The variance grows in proportion to $d_k$. From 10,000 draws, the sample variances for $d_k = 4$, 64 and 1024 are 4.0, 64.1 and 1031. Dividing a quantity by a constant $c$ divides its variance by $c^2$, so dividing the [dot product](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-dot-product) by $\sqrt{d_k}$ gives variance $d_k / d_k = 1$, whatever $d_k$ is.

> **NOTE:**
>
> *Remark 1* (What the scaling prevents).
>
> Show code
>
> ``` python
> d_k, n_keys = 512, 64
> q_draws = torch.randn(1_000, 1, d_k, generator=generator)
> k_draws = torch.randn(1_000, n_keys, d_k, generator=generator)
> raw_scores = (q_draws @ k_draws.transpose(1, 2)).squeeze(1)
> top_raw = torch.softmax(raw_scores, dim=1).max(dim=1).values.mean().item()
> top_scaled = torch.softmax(raw_scores / math.sqrt(d_k), dim=1).max(dim=1).values.mean().item()
> print(top_raw, top_scaled)
> ```
>
>     0.9229199290275574 0.10691015422344208
>
> With $d_k = 512$ and 64 keys drawn as in [Exercise 2](#exr-dot-variance), the unscaled [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) gives its largest weight an average of 0.92, so each query mostly copies one value. After dividing by $\sqrt{d_k}$, the largest weight averages 0.11. Vaswani et al. [\[2, Sec. 3.2.1\]](#ref-vaswani2017attention) suggest why the scaling helps: where one weight is near 1, the softmax’s [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is near 0, and training slows.

## 2.3 Attending to another sequence

> **NOTE:**
>
> **Exercise 3 (Where should a translator look?)** A recurrent network reads a French sentence and keeps a [hidden state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) for each French word. A second recurrent network then writes the English sentence one word at a time. Which of the French hidden states should the second network use when it writes each English word?

> **NOTE:**
>
> *Solution 3*. All of them, weighted by how relevant each French word is to the English word being written. Earlier translation networks passed only the last French [hidden state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) to the second network, so one vector had to hold the whole sentence. Bahdanau et al. [\[3, Sec. 3.1\]](#ref-bahdanau2015neural) let the second network compute weights over every French hidden state at each step instead, and translation of long sentences improved [\[3, Sec. 5.1\]](#ref-bahdanau2015neural).

> **NOTE:**
>
> **Definition 5 (Cross-attention (encoder-decoder attention))** **Cross-attention** is [scaled dot-product attention](#def-attention) whose queries are computed from one sequence, and whose keys and values are computed from another. Vaswani et al. [\[2, Sec. 3.2.3\]](#ref-vaswani2017attention) call it **encoder-decoder attention**, since its queries come from the network that writes the output and its keys and values from the network that read the input.

> **NOTE:**
>
> **Example 5 (Three queries and five keys)**
>
> Show code
>
> ``` python
> _ = torch.manual_seed(0)
> cross = nn.MultiheadAttention(embed_dim=8, num_heads=1, batch_first=True)
> writer = torch.randn(1, 3, 8)
> reader = torch.randn(1, 5, 8)
> cross_out, cross_weights = cross(writer, reader, reader)
> print(cross_out.shape, cross_weights.shape)
> ```
>
>     torch.Size([1, 3, 8]) torch.Size([1, 3, 5])
>
> Show code
>
> ``` python
> print(cross_weights.sum(dim=2))
> ```
>
>     tensor([[1.0000, 1.0000, 1.0000]], grad_fn=<SumBackward1>)
>
> `nn.MultiheadAttention` [\[5\]](#ref-pytorch_multiheadattention) takes the queries’ sequence first, then the keys’ and the values’. Here the queries come from a sequence of 3 vectors and the keys and values from a different sequence of 5, so the [cross-attention](#def-cross-attention) output has one row for each of the 3 queries, and the weights form a $3 \times 5$ matrix whose rows each sum to 1.

# 3 Within one sequence

## 3.1 One step from any position

> **NOTE:**
>
> **Exercise 4 (How far does information travel?)** A [GRU](../chapters/rnns.llms.md#def-gru) [language model](../chapters/language-models.llms.md#def-language-model) reads 64 characters. How many times does it apply its recurrent update between reading the first character and predicting the character after the 64th?

> **NOTE:**
>
> *Solution 4*. 63 times, once for each of characters 2 to 64. Whatever the network keeps about the first character has to survive all 63 updates, and the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of the loss with respect to that character has to pass back through all of them in training, where it can [vanish](../chapters/backpropagation.llms.md#def-vanishing-gradient). Attention can connect the last position to the first in one step, if the queries come from the same sequence as the keys.

> **NOTE:**
>
> **Definition 6 (Self-attention)**
>
> **Self-attention** is [scaled dot-product attention](#def-attention) whose queries, keys and values all come from the same sequence. For a sequence of $n$ vectors in $\reals^d$, the rows of an $n \times d$ matrix $\matr{X}$, it computes
>
> $$\matr{Q} = \matr{X} \mnnwt_Q,
> \qquad
> \matr{K} = \matr{X} \mnnwt_K,
> \qquad
> \matr{V} = \matr{X} \mnnwt_V,
> \tag{3}$$
>
> and returns $\attentionf{\matr{Q}, \matr{K}, \matr{V}}$, where the matrices $\mnnwt_Q$, $\mnnwt_K$, and $\mnnwt_V$, of size $d \times d_k$, $d \times d_k$, and $d \times d_v$, are [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) learned in training [\[2, Sec. 3.2.3\]](#ref-vaswani2017attention), [\[6\]](#ref-wikipedia_attention_machine_learning). Each position’s output is a weighted average over every position of the sequence, itself included.

> **NOTE:**
>
> **Example 6 (Self-attention over “First Citizen”)**
>
> Show code
>
> ``` python
> _ = torch.manual_seed(0)
> embed = nn.Embedding(n_chars, 8)
> attend = nn.MultiheadAttention(embed_dim=8, num_heads=1, batch_first=True)
> line = ids[:13].unsqueeze(0)
> n_line = line.shape[1]
> with torch.no_grad():
>     x = embed(line)
>     self_out, self_weights = attend(x, x, x)
> print(repr(text[:13]))
> ```
>
>     'First Citizen'
>
> Show code
>
> ``` python
> print(self_out.shape, self_weights.shape)
> ```
>
>     torch.Size([1, 13, 8]) torch.Size([1, 13, 13])
>
> The first line of the text begins with the 13 characters `"First Citizen"`. An [embedding layer](../chapters/rnns.llms.md#def-embedding) turns each into a vector of 8 numbers, and passing the same [tensor](../chapters/pytorch-basics.llms.md#def-tensor) as queries, keys and values makes `nn.MultiheadAttention` compute [self-attention](#def-self-attention), followed by a linear layer. The weights form a $13 \times 13$ matrix: one row of weights over all 13 characters for each character.

## 3.2 Order

> **NOTE:**
>
> **Exercise 5 (Reading backwards)** Feed the 13 characters of [Example 6](#exm-self-attention) to the same [self-attention](#def-self-attention) layer in reverse order. How do its outputs change?

> **NOTE:**
>
> *Solution 5*.
>
> Show code
>
> ``` python
> with torch.no_grad():
>     x_reversed = embed(line.flip(1))
>     reversed_out, _ = attend(x_reversed, x_reversed, x_reversed)
> reverse_gap = (reversed_out - self_out.flip(1)).abs().max().item()
> print(reverse_gap)
> ```
>
>     1.1920928955078125e-07
>
> The outputs come out in reverse order and are otherwise unchanged: the largest difference between the new outputs and the old ones reversed is 1e-07, a rounding error. Each character’s output is a weighted average whose weights depend on the vectors and not on where they sit, so [self-attention](#def-self-attention) on its own cannot tell `"First Citizen"` from `"nezitiC tsriF"`.

> **NOTE:**
>
> **Definition 7 (Permutation equivariance)** A function $f$ from sequences of vectors to sequences of vectors of the same length is **permutation equivariant** when reordering its input reorders its output the same way: $f(\pi(\matr{X})) = \pi(f(\matr{X}))$ for every sequence $\matr{X}$ and every reordering $\pi$ of its positions [\[7, Sec. 2\]](#ref-zaheer2017deep). [Self-attention](#def-self-attention) is permutation equivariant, as [Solution 5](#sol-reverse) found for one reordering.

> **NOTE:**
>
> **Example 7 (A GRU is not permutation equivariant)**
>
> Show code
>
> ``` python
> _ = torch.manual_seed(0)
> gru = nn.GRU(8, 8, batch_first=True)
> with torch.no_grad():
>     gru_out, _ = gru(x)
>     gru_reversed, _ = gru(x_reversed)
> gru_gap = (gru_reversed - gru_out.flip(1)).abs().max().item()
> print(gru_gap)
> ```
>
>     0.5011376142501831
>
> A [GRU](../chapters/rnns.llms.md#def-gru) layer given the same 13 vectors forwards and backwards does not just reverse its outputs: the largest difference between the two is 0.50, against 1e-07 for [self-attention](#def-self-attention) in [Solution 5](#sol-reverse). Each [hidden state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) depends on the vectors before it, so the GRU is not [permutation equivariant](#def-permutation-equivariance).

## 3.3 Positions

> **NOTE:**
>
> **Exercise 6 (Telling positions apart)** How could we change the input vectors of [Example 6](#exm-self-attention) so that the same character at two different positions gets two different vectors?

> **NOTE:**
>
> *Solution 6*. Add to each character’s vector a second vector that depends only on the character’s position. The letter `i` at positions 2, 8 and 10 of `"First Citizen"` then enters the layer as three different vectors, and reordering the characters changes the inputs as well as their order.

> **NOTE:**
>
> **Definition 8 (Positional encoding)** A **positional encoding** is a vector $\vp_t \in \reals^d$ added to the [embedding](../chapters/rnns.llms.md#def-embedding) of the symbol at position $t$, before the first [self-attention](#def-self-attention) layer. Vaswani et al. [\[2, Sec. 3.5\]](#ref-vaswani2017attention) fix $\vp_t$ as sines and cosines of $t$ at different frequencies; Radford et al. [\[8, Sec. 4.1\]](#ref-radford2018improving) learn $\vp_t$ instead, as row $t$ of a second embedding matrix. These notes learn them.

> **NOTE:**
>
> **Example 8 (Order matters once positions are added)**
>
> Show code
>
> ``` python
> _ = torch.manual_seed(0)
> position = nn.Embedding(13, 8)
> where = torch.arange(13)
> with torch.no_grad():
>     x_pos = embed(line) + position(where)
>     x_pos_reversed = embed(line.flip(1)) + position(where)
>     pos_out, _ = attend(x_pos, x_pos, x_pos)
>     pos_reversed, _ = attend(x_pos_reversed, x_pos_reversed, x_pos_reversed)
> pos_gap = (pos_reversed - pos_out.flip(1)).abs().max().item()
> print(pos_gap)
> ```
>
>     0.8557267785072327
>
> With a learnable (here untrained) [positional encoding](#def-positional-encoding) added to each character’s vector, the outputs for the reversed line are no longer the old outputs reversed: the largest difference is 0.86, against 1e-07 without it.

> **NOTE:**
>
> **Exercise 7 (Adding the position itself)** Suppose that we skip the learned [positional encoding](#def-positional-encoding), and add the number $t$ to every entry of the [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) of the character at position $t$. In a [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence) of 10,000 characters, how many times larger is the largest number added than a typical entry of the vectors that `embed` makes in [Example 6](#exm-self-attention)?

> **NOTE:**
>
> *Solution 7*.
>
> Show code
>
> ``` python
> typical_entry = embed.weight.abs().mean().item()
> largest_added = 10_000 - 1    # positions count from 0
> times_larger = largest_added / typical_entry
> print(typical_entry, times_larger)
> ```
>
>     0.7879250049591064 12690.294047107885
>
> The entries of `embed` are 0.8 on average, ignoring their signs, and the last position adds 9,999 to each entry. This added number is about 13,000 times as large as a typical entry. Far along the [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence), the number for the position is far larger than the entries of the character’s [embedding](../chapters/rnns.llms.md#def-embedding). We want numbers that stay small, however long the sequence is.

> **NOTE:**
>
> **Definition 9 (Sinusoidal positional encoding)** A **sinusoidal positional encoding** is a [positional encoding](#def-positional-encoding) $\vp_t \in \reals^d$, for an even $d$. For $i = 0, 1, \dots, d / 2 - 1$, it has the entries [\[2, Sec. 3.5\]](#ref-vaswani2017attention)
>
> $$p_{t, 2i} = \sinf{\frac{t}{10000^{2i / d}}},
> \qquad
> p_{t, 2i + 1} = \cosf{\frac{t}{10000^{2i / d}}}.$$
>
> The [angles](https://morrison-lab.github.io/lads/linear-algebra-angles.html#def-angle) are in [radians](https://morrison-lab.github.io/mds/algebra-trigonometry.html#def-radian), and positions and entries both count from 0. Each $i$ gives one pair of entries, and a larger $i$ gives a pair that changes more slowly with $t$. None of the entries is learned. Vaswani et al. [denote](https://morrison-lab.github.io/mcs/chapters/expressions-algorithms.html#def-denotes) $p_{t, 2i}$ by $PE_{(pos, 2i)}$ and $d$ by $d_{\text{model}}$.

> **NOTE:**
>
> **Example 9 (Fast entries and slow entries)**
>
> Show code
>
> ``` python
> width = 32
> where_100 = torch.arange(100).unsqueeze(1)
> pair = torch.arange(width // 2)
> angle = where_100 / 10_000 ** (2 * pair / width)
> encoding = torch.zeros(100, width)
> encoding[:, 0::2] = angle.sin()
> encoding[:, 1::2] = angle.cos()
> last_pair_change = (encoding[-1, -2:] - encoding[0, -2:]).abs().max().item()
> print(encoding.shape, last_pair_change)
> ```
>
>     torch.Size([100, 32]) 0.017604058608412743
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(8, 2.4))
> > image = ax.imshow(encoding.T, cmap="viridis", vmin=-1, vmax=1, aspect="auto");
> > ax.set_xlabel("position t");
> > ax.set_ylabel("entry");
> > fig.colorbar(image, label="value");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![A heat map with 100 positions across and 32 entries down. The top rows alternate between -1 and 1 every few positions. The stripes get wider further down, and each of the bottom rows has almost one color from left to right, alternating between about 0 and about 1.](attention-transformers_files/figure-html/unnamed-chunk-18-7.png)](attention-transformers_files/figure-html/unnamed-chunk-18-7.png "Figure 4: The sinusoidal positional encoding of the first 100 positions, with d = 32. Read \vp_t from top to bottom, above position t.")
> >
> > Figure 4: The [sinusoidal positional encoding](#def-sinusoidal-encoding) of the first 100 positions, with $d = 32$. Read $\vp_t$ from top to bottom, above position $t$.
>
> Every entry lies between $-1$ and $1$, however large $t$ is. Entries 0 and 1 repeat about every 6 positions, since $2 \pi \approx 6.3$, and the last two entries change by less than 0.02 over all 100 positions.

## 3.4 Not looking ahead

> **NOTE:**
>
> **Exercise 8 (Peeking at the answer)** A [language model](../chapters/language-models.llms.md#def-language-model) trained with [teacher forcing](../chapters/language-models.llms.md#def-teacher-forcing) predicts the next character at every position of a window at once. Suppose its [self-attention](#def-self-attention) lets position $t$ attend to position $t + 1$. What stops the model from reaching a training loss near 0?

> **NOTE:**
>
> *Solution 8*. Nothing stops it. The character it must predict at position $t$ is the input at position $t + 1$, so the model can learn to copy it. That model is useless for generating text, where the next character does not exist yet. The weights on every key after the query have to be 0.

> **NOTE:**
>
> **Definition 10 (Causal mask)** A **causal mask** sets the score of key $j$ for query $i$ to $-\infty$ whenever $j > i$, before the [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) in [self-attention](#def-self-attention). The softmax then gives those keys weight 0, so each position attends only to itself and the positions before it [\[2, Sec. 3.2.3\]](#ref-vaswani2017attention).

> **NOTE:**
>
> **Example 10 (Masked weights for five characters)**
>
> Show code
>
> ``` python
> mask = nn.Transformer.generate_square_subsequent_mask(5)
> with torch.no_grad():
>     x5 = embed(line[:, :5])
>     _, masked_weights = attend(x5, x5, x5, attn_mask=mask)
> print(mask)
> ```
>
>     tensor([[0., -inf, -inf, -inf, -inf],
>             [0., 0., -inf, -inf, -inf],
>             [0., 0., 0., -inf, -inf],
>             [0., 0., 0., 0., -inf],
>             [0., 0., 0., 0., 0.]])
>
> Show code
>
> ``` python
> print(masked_weights[0].numpy().round(2))
> ```
>
>     [[1.   0.   0.   0.   0.  ]
>      [0.41 0.59 0.   0.   0.  ]
>      [0.27 0.17 0.56 0.   0.  ]
>      [0.22 0.09 0.31 0.38 0.  ]
>      [0.17 0.51 0.1  0.15 0.08]]
>
> `nn.Transformer.generate_square_subsequent_mask(5)` builds the [causal mask](#def-causal-mask) for 5 positions, with $-\infty$ above the diagonal and 0 elsewhere, and `attn_mask` adds it to the scores. In the weights for `"First"`, row 1 puts all its weight on `"F"`, and every entry above the diagonal is 0.

# 4 Stacking

## 4.1 Several heads

> **NOTE:**
>
> **Exercise 9 (Two things to look at)** A [self-attention](#def-self-attention) layer gives each query one row of weights over the positions. Can that one row put more than 0.9 of its weight on the previous character and also more than 0.9 on the first character of the current word?

> **NOTE:**
>
> *Solution 9*. No, unless the two are the same position. The weights in a row are positive and sum to 1, so 0.9 on one position leaves at most 0.1 for every other position. Looking at both needs two rows of weights for each query, each computed from its own query and key matrices.

> **NOTE:**
>
> **Definition 11 (Attention head)** An **attention head** is [scaled dot-product attention](#def-attention) applied to [queries](#def-query), [keys](#def-key), and [values](#def-value) that its own three [matrices](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) $\mnnwt_Q$, $\mnnwt_K$, and $\mnnwt_V$ compute from the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) [\[2, Sec. 3.2.2\]](#ref-vaswani2017attention). Each matrix has $d$ [rows](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) and $d_h$ [columns](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-column). Here $d$ is the [dimension](https://morrison-lab.github.io/lads/linear-algebra-bases.html#def-dimension) of each [input vector](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature-vector), which we call the [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) of the input. And $d_h$ is the dimension of each query, key, and value of the head, which we call the width of the head.

> **NOTE:**
>
> **Example 11 (The weights of one head)**
>
> Take [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) of [width](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-width) $d = 64$ and a [head](#def-attention-head) of width $d_h = 16$. Each of $\mnnwt_Q$, $\mnnwt_K$, and $\mnnwt_V$ is a $64 \times 16$ [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix), so the head has $3 \times 64 \times 16 = 3{,}072$ [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter). Its [queries](#def-query), [keys](#def-key), and [values](#def-value) each have 16 entries per position, against the input’s 64.

> **NOTE:**
>
> **Definition 12 (Multi-head attention)**
>
> **Multi-head attention** with $h$ [heads](#def-attention-head) runs $h$ copies of [scaled dot-product attention](#def-attention) side by side, head $i$ with its own [matrices](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) $\mnnwt_Q^{(i)}$, $\mnnwt_K^{(i)}$, and $\mnnwt_V^{(i)}$ of size $d \times d / h$ [\[9\]](#ref-wikipedia_multi_head_attention). It joins the $h$ outputs, each $n \times d / h$, into one $n \times d$ matrix, and multiplies that by a $d \times d$ matrix $\mnnwt_O$ of [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) [\[2, Sec. 3.2.2\]](#ref-vaswani2017attention). Each head can weight the positions in its own way.

> **NOTE:**
>
> **Example 12 (Counting the parameters)**
>
> Show code
>
> ``` python
> def n_params(module):
>     return sum(p.numel() for p in module.parameters())
>
>
> heads4 = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
> print([(name, tuple(p.shape)) for name, p in heads4.named_parameters()])
> ```
>
>     [('in_proj_weight', (192, 64)), ('in_proj_bias', (192,)), ('out_proj.weight', (64, 64)), ('out_proj.bias', (64,))]
>
> Show code
>
> ``` python
> print(n_params(heads4))
> ```
>
>     16640
>
> `nn.MultiheadAttention(64, 4)` is [multi-head attention](#def-multi-head-attention) with $d = 64$ and 4 heads. It stores the three projections of all heads in one $192 \times 64$ matrix with 192 biases, and $\mnnwt_O$ as a $64 \times 64$ linear [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) with 64 biases. That is $3 \times 64^2 + 192 + 64^2 + 64 = 16,640$ [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter).

> **NOTE:**
>
> **Exercise 10 (Do more heads cost more?)** Does `nn.MultiheadAttention(64, num_heads)` have more [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) with 16 heads than with 1?

> **NOTE:**
>
> *Solution 10*.
>
> Show code
>
> ``` python
> head_counts = {str(h): n_params(nn.MultiheadAttention(64, h)) for h in [1, 16]}
> print(head_counts)
> ```
>
>     {'1': 16640, '16': 16640}
>
> No. It has 16,640 with 1 head, and 16,640 with 16. The count is the same as with 4 heads in [Example 12](#exm-multi-head-attention), because each of $h$ heads projects to $d / h$ columns, so the projections always have $d$ columns in all.

## 4.2 The block

> **NOTE:**
>
> **Exercise 11 (Mixing, then transforming)** [Self-attention](#def-self-attention) applies no nonlinear function to each position’s vector on its own. Which layer from the [feedforward networks chapter](../chapters/feedforward-networks.llms.md) could then apply a nonlinear function to each position’s vector?

> **NOTE:**
>
> *Solution 11*. An [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network), applied to each position’s vector separately, with the same weights at every position. The [self-attention](#def-self-attention) mixes information across positions, and the MLP transforms each position’s vector on its own.

> **NOTE:**
>
> **Definition 13 (Transformer block)** A **Transformer block** is a [function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) that turns an $n \times d$ [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) $\matr{H}$ into another $n \times d$ matrix $\transformerblockf{\matr{H}}$ in two steps, each wrapped in a [residual connection](../chapters/training-deep-networks.llms.md#def-residual-connection):
>
> $$\begin{aligned}
> \matr{H}' &= \matr{H} + \multiheadf{\layernormf{\matr{H}}}, \\
> \transformerblockf{\matr{H}} &= \matr{H}' + \ffnf{\layernormf{\matr{H}'}},
> \end{aligned}
> \tag{4}$$
>
> where $\multihead$ is [multi-head attention](#def-multi-head-attention), $\layernorm$ is [layer normalization](../chapters/normalization.llms.md#def-layer-norm) of each [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row), and $\ffn$ is a [feedforward network](../chapters/feedforward-networks.llms.md#def-feedforward-network) (also called an [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network)) with one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer), applied to each row. Vaswani et al. [\[2, Secs. 3.1, 3.3\]](#ref-vaswani2017attention) build each step this way, but normalize after each sum instead of before each step. The order here is the Pre-LN Transformer of Xiong et al. [\[10, Sec. 3\]](#ref-xiong2020layer), which they find trains without a warm-up of the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate).

> **NOTE:**
>
> **Example 13 (One block in PyTorch)**
>
> Show code
>
> ``` python
> block = nn.TransformerEncoderLayer(
>     d_model=64, nhead=4, dim_feedforward=256,
>     dropout=0.0, batch_first=True, norm_first=True,
> )
> block_parts = {
>     "attention": n_params(block.self_attn),
>     "mlp": n_params(block.linear1) + n_params(block.linear2),
>     "norms": n_params(block.norm1) + n_params(block.norm2),
> }
> print(block_parts, n_params(block))
> ```
>
>     {'attention': 16640, 'mlp': 33088, 'norms': 256} 49984
>
> Show code
>
> ``` python
> print(block(torch.randn(1, 10, 64)).shape)
> ```
>
>     torch.Size([1, 10, 64])
>
> `nn.TransformerEncoderLayer` [\[11\]](#ref-pytorch_transformerencoderlayer) with `norm_first=True` is the [Transformer block](#def-transformer-block) above, with a [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) of 256 [units](../chapters/feedforward-networks.llms.md#def-unit) in its [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network). Its 49,984 [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) are 16,640 in the attention, 33,088 in the [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) and 256 in the two [layer normalization](../chapters/normalization.llms.md#def-layer-norm) layers. A sequence of 10 vectors of 64 numbers comes out as 10 vectors of 64 numbers.

# 5 A Transformer language model

## 5.1 The networks

Show code

``` python
seq_len = 64
batch_size = 32


class CharTransformer(nn.Module):
    # Embeds each character and its position, applies `n_blocks` causal
    # Transformer blocks, and returns logits over the next character.

    def __init__(self, d_model=64, n_heads=4, n_blocks=2):
        super().__init__()
        self.embed = nn.Embedding(n_chars, d_model)
        self.position = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model, n_heads, dim_feedforward=4 * d_model,
                dropout=0.0, batch_first=True, norm_first=True,
            )
            for _ in range(n_blocks)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, n_chars)

    def forward(self, x):
        n = x.shape[1]
        h = self.embed(x) + self.position(torch.arange(n))
        mask = nn.Transformer.generate_square_subsequent_mask(n)
        for block in self.blocks:
            h = block(h, src_mask=mask, is_causal=True)
        return self.out(self.norm(h))


class CharGRU(nn.Module):
    # The GRU language model of the language models chapter.

    def __init__(self, embed_size=16, hidden_size=128):
        super().__init__()
        self.embed = nn.Embedding(n_chars, embed_size)
        self.recurrent = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, n_chars)

    def forward(self, x):
        states, _ = self.recurrent(self.embed(x))
        return self.out(states)


def train_lm(net, n_steps, lr, seed=0):
    # Adam on random windows of the training text, with gradient clipping to 1.
    # Each window's targets are the same window moved one character on.
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    net.train()
    for step in range(n_steps):
        starts = torch.randint(0, n_train - seq_len - 1, (batch_size,), generator=generator)
        x = torch.stack([train_ids[s:s + seq_len] for s in starts])
        y = torch.stack([train_ids[s + 1:s + seq_len + 1] for s in starts])
        loss = F.cross_entropy(net(x).reshape(-1, n_chars), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        _ = nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()


def val_perplexity(net):
    # Perplexity on the validation text, read in windows of `seq_len` characters.
    n = (len(val_ids) - 1) // seq_len * seq_len
    x = val_ids[:n].reshape(-1, seq_len)
    y = val_ids[1:n + 1].reshape(-1, seq_len)
    net.eval()
    with torch.no_grad():
        loss = F.cross_entropy(net(x).reshape(-1, n_chars), y.reshape(-1))
    return math.exp(loss.item())


_ = torch.manual_seed(1)
transformer = CharTransformer()
_ = torch.manual_seed(1)
gru_lm = CharGRU()
print(n_params(transformer), n_params(gru_lm))
```

    112061 64909

`CharTransformer` adds a learned [positional encoding](#def-positional-encoding) to each character’s [embedding](../chapters/rnns.llms.md#def-embedding), applies two [Transformer blocks](#def-transformer-block) with 4 heads and a [causal mask](#def-causal-mask), and maps each position’s vector to [logits](../chapters/feedforward-networks.llms.md#def-logits) over the next character. `CharGRU` is the [GRU](../chapters/rnns.llms.md#def-gru) model of the [language models chapter](../chapters/language-models.llms.md). The two have 112,061 and 64,909 [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter). `train_lm()` runs [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam) on batches of 32 windows of 64 characters, with [gradient clipping](../chapters/training-deep-networks.llms.md#def-gradient-clipping) to 1. `val_perplexity()` reads the validation text in windows of 64 characters, the longest the positional encoding covers, and returns the [perplexity](../chapters/language-models.llms.md#def-perplexity).

## 5.2 Training both

> **NOTE:**
>
> **Exercise 12 (A Transformer against a GRU)** Train `transformer` and `gru_lm` with `train_lm()` for 1,500 steps each, at [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.005. Which has the lower [perplexity](../chapters/language-models.llms.md#def-perplexity) on the validation text?

> **NOTE:**
>
> *Solution 12*.
>
> Show code
>
> ``` python
> train_lm(transformer, 1500, lr=0.005)
> train_lm(gru_lm, 1500, lr=0.005)
> transformer_ppl = val_perplexity(transformer)
> gru_ppl = val_perplexity(gru_lm)
> print(transformer_ppl, gru_ppl)
> ```
>
>     5.078182333358948 5.448328173785684
>
> The Transformer. Its validation [perplexity](../chapters/language-models.llms.md#def-perplexity) is 5.08, against 5.45 for the [GRU](../chapters/rnns.llms.md#def-gru), after the same number of steps on the same windows. The Transformer also has about 1.7 times as many [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), so this comparison does not separate the architecture from the size.

## 5.3 Inside the first block

> **NOTE:**
>
> **Exercise 13 (What the heads look at)** Plot the attention weights of each head of the first block of the trained `transformer`, for the first 32 characters of the validation text.

> **NOTE:**
>
> *Solution 13*.
>
> Show code
>
> ``` python
> first = transformer.blocks[0]
> window = val_ids[:32].unsqueeze(0)
> _ = transformer.eval()
> with torch.no_grad():
>     h = transformer.embed(window) + transformer.position(torch.arange(32))
>     normed = first.norm1(h)
>     _, head_weights = first.self_attn(
>         normed, normed, normed,
>         attn_mask=nn.Transformer.generate_square_subsequent_mask(32),
>         need_weights=True, average_attn_weights=False,
>     )
> head_weights = head_weights[0]
> previous_share = [head_weights[i].diagonal(-1).mean().item() for i in range(4)]
> previous_text = ", ".join(f"{share:.2f}" for share in previous_share)
> n_previous_heads = sum(share > 0.9 for share in previous_share)
> print(previous_share)
> ```
>
>     [0.16548001766204834, 0.03492312133312225, 0.9533673524856567, 0.9868413209915161]
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > labels = [repr(ch)[1:-1] for ch in text[n_train:n_train + 32]]
> > fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
> > for i, ax in enumerate(axes):
> >     ax.imshow(head_weights[i], cmap="viridis", vmin=0, vmax=1);
> >     ax.set_title(f"head {i + 1}");
> >     ax.set_xticks(range(32), labels, fontsize=5);
> >     ax.set_yticks(range(32), labels, fontsize=5);
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Four heat maps, one per attention head, each 32 by 32, with the query position down the side and the key position across. Every map is dark above the diagonal. The heads differ in where along and below the diagonal their weight sits.](attention-transformers_files/figure-html/unnamed-chunk-29-1.png)](attention-transformers_files/figure-html/unnamed-chunk-29-1.png "Figure 5: The weights of the four heads of the first block over the first 32 validation characters. Row i shows the weights that the query at character i puts on each character j.")
> >
> > Figure 5: The weights of the four heads of the first block over the first 32 validation characters. Row $i$ shows the weights that the query at character $i$ puts on each character $j$.
>
> Every map is 0 above the diagonal, from the [causal mask](#def-causal-mask). The heads differ. The average weight that each query puts on the character just before it is 0.17, 0.03, 0.95, 0.99 for heads 1 to 4. Of the four heads, 2 put more than 0.9 of their weight there, so those heads pass each position information about the character before it. No one taught the network to do that; training on the next character found it.

# 6 Targets from text

## 6.1 Two objectives

> **NOTE:**
>
> **Exercise 14 (Who labelled the text?)** Nobody labelled the Shakespeare text. Where did the targets in `train_lm()` come from?

> **NOTE:**
>
> *Solution 14*. From the text itself. Each window’s targets are the same window moved one character on, so any text at all gives as many targets as it has characters.

> **NOTE:**
>
> **Definition 14 (Pretraining)** **Pretraining** trains a network on unlabelled data, using targets that come from the data itself. Radford et al. [\[8, Sec. 3.1\]](#ref-radford2018improving) pretrain a Transformer with a [causal mask](#def-causal-mask) to predict each next token. Devlin et al. [\[12, Sec. 3.1\]](#ref-devlin2019bert) pretrain one without a [causal mask](#def-causal-mask) to predict tokens hidden from its input, choosing 15% of the positions at random. Both then [fine-tune](../chapters/cnns.llms.md#def-fine-tuning) the pretrained network on tasks with labels.

> **NOTE:**
>
> **Example 14 (Hiding characters)**
>
> Show code
>
> ``` python
> generator = torch.Generator().manual_seed(2)
> first_line = text[:text.index("\n")]
> hidden = torch.rand(len(first_line), generator=generator) < 0.15
> masked_line = "".join("_" if h else ch for ch, h in zip(first_line, hidden.tolist()))
> print(first_line)
> ```
>
>     First Citizen:
>
> Show code
>
> ``` python
> print(masked_line)
> ```
>
>     First C_t_zen:
>
> Hiding each character with probability 0.15 turns the first line of the text into the input “First C_t_zen:”. A network [pretrained](#def-pretraining) in the second way learns to fill each gap from the characters on both sides of it. The `train_lm()` of this lecture uses the objective of the first way, on 90,000 characters rather than the billions of tokens of real [language models](../chapters/language-models.llms.md#def-language-model).

## 6.2 Further reading

> **NOTE:**
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) covers [self-attention](#def-self-attention), encoders, decoders, and Transformers for images in chapter 12 [\[13, Ch. 12\]](#ref-prince2023understanding).
> - [Chapter 11](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html) of Zhang et al. [\[14\]](#ref-zhang2023dive) starts from averages weighted by similarity and ends with pretrained Transformers.
> - [CS224N](https://web.stanford.edu/class/cs224n/) covers Transformers and pretraining in its third and fourth weeks [\[15\]](#ref-yang2026cs224n).
> - The draft of Jurafsky and Martin [\[16\]](#ref-jurafsky2026slp) has chapters on Transformers and on the [language model](../chapters/language-models.llms.md#def-language-model)s built from them.
> - Bahdanau et al. [\[3\]](#ref-bahdanau2015neural) introduced attention for translation.
> - Vaswani et al. [\[2\]](#ref-vaswani2017attention) introduced the Transformer.

# 7 References

\[1\]

A. Karpathy, “Char-rnn: Multi-layer recurrent neural networks for character-level language models.” GitHub repository, 2015. Available: <https://github.com/karpathy/char-rnn>

\[2\]

A. Vaswani *et al.*, “Attention is all you need,” in *Advances in neural information processing systems*, 2017. Available: <https://arxiv.org/abs/1706.03762>

\[3\]

D. Bahdanau, K. Cho, and Y. Bengio, “Neural machine translation by jointly learning to align and translate,” in *International conference on learning representations*, 2015. Available: <https://arxiv.org/abs/1409.0473>

\[4\]

PyTorch Contributors, “Torch.nn.functional.scaled_dot_product_attention.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html>

\[5\]

PyTorch Contributors, “Torch.nn.MultiheadAttention.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html>

\[6\]

Wikipedia contributors, “Attention (machine learning) — Wikipedia, the free encyclopedia.” 2026. Available: <https://en.wikipedia.org/wiki/Attention_(machine_learning)>

\[7\]

M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Poczos, R. Salakhutdinov, and A. J. Smola, “Deep sets,” in *Advances in neural information processing systems*, 2017. Available: <https://arxiv.org/abs/1703.06114>

\[8\]

A. Radford, K. Narasimhan, T. Salimans, and I. Sutskever, “Improving language understanding by generative pre-training.” OpenAI technical report, 2018. Available: <https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf>

\[9\]

Wikipedia contributors, “Attention (machine learning) — Wikipedia, the free encyclopedia.” 2026. Available: <https://en.wikipedia.org/wiki/Multi-head_attention>

\[10\]

R. Xiong *et al.*, “On layer normalization in the transformer architecture,” in *Proceedings of the 37th international conference on machine learning*, in Proceedings of machine learning research, vol. 119. 2020, pp. 10524–10533. Available: <https://arxiv.org/abs/2002.04745>

\[11\]

PyTorch Contributors, “Torch.nn.TransformerEncoderLayer.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html>

\[12\]

J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for language understanding,” in *Proceedings of the 2019 conference of the north American chapter of the association for computational linguistics: Human language technologies*, 2019, pp. 4171–4186. doi: [10.18653/v1/N19-1423](https://doi.org/10.18653/v1/N19-1423).

\[13\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[14\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

\[15\]

D. Yang and Y. Choi, “CS224N: Natural language processing with deep learning, winter 2026.” Stanford University, course website, 2026. Available: <https://web.stanford.edu/class/cs224n/>

\[16\]

D. Jurafsky and J. H. Martin, “Speech and language processing.” Draft of the 3rd edition, August 19, 2026, 2026. Available: <https://web.stanford.edu/~jurafsky/slp3/>

Back to top
