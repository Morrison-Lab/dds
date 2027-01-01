# Language models

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2027-01-01

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers the part of his module on recurrent networks that deals with language modeling. The exercises are new.

# 1 Welcome

## 1.1 Plan for this lecture

The [recurrent networks chapter](../chapters/rnns.llms.md) [classified](https://morrison-lab.github.io/lds/chapters/learning-with-and-without-labels.html#def-classification) whole [sequences](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence). The topic here is [predicting](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) text one character at a time:

1.  the [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) of a string;
2.  [models](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) that count which character follows which;
3.  a score for a model on [held-out](https://morrison-lab.github.io/lds/chapters/generalization.html#def-validation-set) text;
4.  a recurrent network that predicts each next character;
5.  ways to write new text.

## 1.2 The text

Show code

``` python
import math
import re
from collections import Counter

import matplotlib.pyplot as plt
import torch
from torch import nn

text = open("data/shakespeare.txt").read()
chars = sorted(set(text))
n_chars = len(chars)
index = {ch: i for i, ch in enumerate(chars)}
ids = torch.tensor([index[ch] for ch in text])
n_train = 90_000
train_ids, val_ids = ids[:n_train], ids[n_train:]


def decode(t):
    return "".join(chars[i] for i in t.tolist())


print("distinct characters:", n_chars)
```

    distinct characters: 61

Show code

``` python
print("characters:", len(text))
```

    characters: 100000

Show code

``` python
print(text[:120])
```

    First Citizen:
    Before we proceed any further, hear me speak.

    All:
    Speak, speak.

    First Citizen:
    You are all resolved ra

The exercises use a local copy, [`data/shakespeare.txt`](data/shakespeare.txt), of the first 100,000 characters of the [tiny Shakespeare text](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt). Karpathy [\[1\]](#ref-karpathy2015charrnn) collected that text from Shakespeare’s plays. `tools/get-shakespeare.py` rebuilds the copy. The script keeps only the first 100,000 characters, the opening of *Coriolanus*, and changes nothing else. The copy has 61 distinct characters, counting capitals, punctuation, the space and the line break separately. `ids` numbers each character by its place in the sorted list `chars`. The first 90,000 characters are for training, and the remaining 10,000 are the [validation set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-validation-set).

> **NOTE:**
>
> Text can be split into characters, into words, or into pieces of words called subwords [\[2, Ch. 2\]](#ref-jurafsky2026slp).
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) covers tokens in section 12.1, and has a notebook on [tokenization](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap12/12_3_Tokenization.ipynb) [\[3, Sec. 12.1\]](#ref-prince2023understanding).
> - [Section 15.6](https://d2l.ai/chapter_natural-language-processing-pretraining/subword-embedding.html) of Zhang et al. [\[4\]](#ref-zhang2023dive) builds byte pair encoding step by step.
> - [CS224N](https://web.stanford.edu/class/cs224n/) has a guest lecture on tokenization and multilingual models [\[5\]](#ref-yang2026cs224n).

# 2 Counting

## 2.1 The probability of a string

> **NOTE:**
>
> **Definition 1 (Language model)** A **language model** gives, for each position $t$ in a sequence of symbols $x_1, \dots, x_n$, a probability distribution $\condPr{X_t = x}{x_1, \dots, x_{t-1}}$ over the symbol $x$ at that position, given the symbols before it [\[6, Sec. 12.4\]](#ref-goodfellow2016deep). The symbols, often called tokens, can be characters or words; these notes use characters.

> **NOTE:**
>
> **Example 1 (A uniform language model)**
>
> The simplest [language model](#def-language-model) for this text gives each of the 61 characters probability $1 / 61$ at every position, whatever came before.

> **NOTE:**
>
> **Exercise 1 (The probability of a word)** Let $X_1, X_2, X_3$ be the next three characters of a text. Use the [chain rule of probability](https://morrison-lab.github.io/pds/probability-basics.html#thm-chain-rule-events) to write $\Prf{X_1 = \texttt{t}, X_2 = \texttt{h}, X_3 = \texttt{e}}$ as a product of three probabilities, each about one character.

> **NOTE:**
>
> *Solution 1*. The [chain rule of probability](https://morrison-lab.github.io/pds/probability-basics.html#thm-chain-rule-events) conditions each character on the ones before it:
>
> $$\begin{aligned}
> &\Prf{X_1 = \texttt{t}, X_2 = \texttt{h}, X_3 = \texttt{e}} \\
> &\quad = \Prf{X_1 = \texttt{t}}
> \condPr{X_2 = \texttt{h}}{X_1 = \texttt{t}}
> \condPr{X_3 = \texttt{e}}{X_1 = \texttt{t}, X_2 = \texttt{h}}.
> \end{aligned}$$
>
> Each factor is the probability of one character given the characters before it. A model that gives these conditional probabilities for every string of earlier characters gives the probability of every string.

> **NOTE:**
>
> **Theorem 1 (The probability of a sequence is the product of its next-symbol probabilities)**
>
> A [language model](#def-language-model) gives a [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence) $x_1, \dots, x_n$ the product of its next-symbol [probabilities](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) as its probability:
>
> $$\Prf{X_1 = x_1, \dots, X_n = x_n} = \prodto{t}{n} \condPr{X_t = x_t}{x_1, \dots, x_{t-1}}.
> \tag{1}$$

> **NOTE:**
>
> *Proof*. By the [chain rule of probability](https://morrison-lab.github.io/pds/probability-basics.html#thm-chain-rule-events), as in [Solution 1](#sol-chain) for three symbols.

> **NOTE:**
>
> **Example 2 (The uniform model and a word)**
>
> Show code
>
> ``` python
> uniform_the = (1 / n_chars) ** 3
> print(f"probability of 'the': {uniform_the:.2g}")
> ```
>
>     probability of 'the': 4.4e-06
>
> The uniform [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) of [Example 1](#exm-language-model) gives `"the"` [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $(1 / 61)^3$, or 1 in 226,981, the same as any other string of three characters, such as `"qzx"`.

## 2.2 Counting pairs

> **NOTE:**
>
> **Exercise 2 (What follows a q)** In the training text, what share of the `q`s are followed by a `u`?

> **NOTE:**
>
> *Solution 2*.
>
> Show code
>
> ``` python
> after_q = train_ids[1:][train_ids[:-1] == index["q"]]
> n_q = len(after_q)
> share_u = (after_q == index["u"]).float().mean().item()
> print("number of q's:", n_q)
> ```
>
>     number of q's: 32
>
> Show code
>
> ``` python
> print("next characters:", decode(after_q))
> ```
>
>     next characters: uuuuuuuuuuuuuuuuuuuuuuuuuuuuuuuu
>
> 100% of the 32 `q`s in the training text are followed by a `u`. So the share of `q`s followed by `u` estimates $\condPr{X_t = \texttt{u}}{X_{t-1} = \texttt{q}}$ as 1.00.

> **NOTE:**
>
> **Definition 2 (Bigram model)** A **bigram model** is a [language model](#def-language-model) in which the distribution of each symbol depends only on the symbol before it [\[6, Sec. 12.4.1\]](#ref-goodfellow2016deep). Counting in a training text estimates it as
>
> $$\Est{\Pr}\paren{X_t = b \given X_{t-1} = a} = \frac{N(a, b)}{N(a)},$$
>
> where $N(a, b)$ counts how often $a$ is followed by $b$, and $N(a)$ counts how often $a$ is followed by any symbol [\[2, Sec. 3.1.2\]](#ref-jurafsky2026slp).

> **NOTE:**
>
> **Example 3 (A bigram model of the training text)**
>
> Show code
>
> ``` python
> pair_counts = torch.zeros(n_chars, n_chars)
> _ = pair_counts.index_put_(
>     (train_ids[:-1], train_ids[1:]), torch.ones(n_train - 1), accumulate=True
> )
> row_totals = pair_counts.sum(dim=1, keepdim=True)
> counted = pair_counts / row_totals
> after_t = counted[index["t"]]
> top_after_t = chars[after_t.argmax().item()]
> p_top_after_t = after_t.max().item()
> p_u_after_q = counted[index["q"], index["u"]].item()
> print(f"most likely after t: {top_after_t!r}, probability {p_top_after_t:.2f}")
> ```
>
>     most likely after t: 'h', probability 0.33
>
> Show code
>
> ``` python
> print(f"probability of u after q: {p_u_after_q:.2f}")
> ```
>
>     probability of u after q: 1.00
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > shown = " abcdefghijklmnopqrstuvwxyz"
> > shown_ids = [index[ch] for ch in shown]
> > shown_p = counted[shown_ids][:, shown_ids]
> > fig, ax = plt.subplots(figsize=(5.5, 5))
> > image = ax.imshow(shown_p, cmap="viridis", vmin=0, vmax=1);
> > labels = ["space"] + list(shown[1:])
> > ax.set_xticks(range(27), labels, fontsize=7);
> > ax.set_yticks(range(27), labels, fontsize=7);
> > ax.tick_params(axis="x", labelrotation=90);
> > ax.set_xlabel("next character");
> > ax.set_ylabel("character before it");
> > fig.colorbar(image, ax=ax, label="probability");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![A 27 by 27 heat map of the probability of the next character, with the character before it down the side and the next character across, for the space and the letters a to z. Most cells are near 0. The brightest cells are u after q and e after z, both close to 1.](language-models_files/figure-html/unnamed-chunk-6-1.png)](language-models_files/figure-html/unnamed-chunk-6-1.png "Figure 1: The bigram model’s probability of each next character, for the space and the lowercase letters. ")
> >
> > Figure 1: The [bigram model](#def-bigram-model)’s [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) of each next character, for the space and the lowercase letters.
>
> Row $a$ of `pair_counts` holds $N(a, b)$ for every $b$. So row $a$ of `counted` is the [bigram model](#def-bigram-model)’s distribution of the character after $a$. Its most likely character after `t` is h, with probability 0.33. It gives a `u` after a `q` probability 1.00, the share found in [Solution 2](#sol-after-q). [Figure 1](#fig-bigram-model) shows the [rows](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) and [columns](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-column) for the space and the lowercase letters.

## 2.3 Pairs never seen

> **NOTE:**
>
> **Exercise 3 (Pairs the training text never shows)** At how many positions in the validation text is a character followed by one that never follows it in the training text?

> **NOTE:**
>
> *Solution 3*.
>
> Show code
>
> ``` python
> seen = pair_counts > 0
> n_unseen = (~seen[val_ids[:-1], val_ids[1:]]).sum().item()
> print(n_unseen)
> ```
>
>     12
>
> At 12 of the 9,999 positions after the first, the pair of characters never occurs in the training text. The counting estimate of [Example 3](#exm-bigram-model) gives each of those 12 pairs probability 0, and so the whole validation text probability 0.

> **NOTE:**
>
> **Definition 3 (Add-one smoothing (Laplace smoothing))** **Add-one smoothing** (also called **Laplace smoothing**) adds 1 to every count before estimating a [bigram model](#def-bigram-model). With $K$ possible symbols, the estimate becomes
>
> $$\Est{\Pr}\paren{X_t = b \given X_{t-1} = a} = \frac{N(a, b) + 1}{N(a) + K},$$
>
> so every pair gets a probability above 0, including pairs the training text never shows [\[2, Sec. 3.6.1\]](#ref-jurafsky2026slp).

> **NOTE:**
>
> **Example 4 (The smoothed bigram model)**
>
> Show code
>
> ``` python
> bigram = (pair_counts + 1) / (row_totals + n_chars)
> p_u_after_q_smoothed = bigram[index["q"], index["u"]].item()
> p_unseen_min = bigram[~seen].min().item()
> print(f"probability of u after q: {p_u_after_q_smoothed:.2f}")
> ```
>
>     probability of u after q: 0.35
>
> Show code
>
> ``` python
> print(f"smallest probability of an unseen pair: {p_unseen_min:.1e}")
> ```
>
>     smallest probability of an unseen pair: 7.5e-05
>
> With [add-one smoothing](#def-add-one-smoothing), the [bigram model](#def-bigram-model) gives a `u` after a `q` probability 0.35 rather than 1.00. There are only 32 `q`s to count, so the 61 added ones are a large part of the row. The pairs the training text never shows now get probabilities of at least 1 in 13,317.

# 3 Scoring a language model

## 3.1 Average log probability

> **NOTE:**
>
> **Exercise 4 (Scoring held-out text)** For each validation character after the first, take the natural log of the probability the smoothed [bigram model](#def-bigram-model) of [Example 4](#exm-add-one-smoothing) gives it, given the character before it. What is the average of the negatives of these logs?

> **NOTE:**
>
> *Solution 4*.
>
> Show code
>
> ``` python
> bigram_log_probs = torch.log(bigram[val_ids[:-1], val_ids[1:]])
> bigram_nll = -bigram_log_probs.mean().item()
> uniform_nll = math.log(n_chars)
> print(f"bigram average:  {bigram_nll:.2f}")
> ```
>
>     bigram average:  2.38
>
> Show code
>
> ``` python
> print(f"uniform average: {uniform_nll:.2f}")
> ```
>
>     uniform average: 4.11
>
> The average is 2.38. The uniform model of [Example 1](#exm-language-model) gives every character probability $1 / 61$, so its average is $\log 61 = 4.11$. The lower average means the [bigram model](#def-bigram-model) gives the validation text higher probability. This average is the [cross-entropy loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-cross-entropy-loss) of the model’s predictions of the validation characters.

> **NOTE:**
>
> **Definition 4 (Perplexity)**
>
> The **[perplexity](https://morrison-lab.github.io/itds/entropy.html#def-perplexity)** of a [language model](#def-language-model) on a [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence) $x_1, \dots, x_n$ is the [exponential](https://morrison-lab.github.io/mds/algebra-exponentials.html#def-exponential-function) of the average negative [log](https://morrison-lab.github.io/mds/algebra-exponentials.html#def-logarithm) [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) per symbol [\[2, Sec. 3.3\]](#ref-jurafsky2026slp), [\[7\]](#ref-wiktionary_perplexity):
>
> $$\perplexity \eqdef \expf{-\avgtof{t}{n}{\logf{\condPr{X_t = x_t}{x_1, \dots, x_{t-1}}}}}.
> \tag{2}$$
>
> The DATA 471 notes define it for any classifier in [the same way](https://morrison-lab.github.io/lds/chapters/sequence-metrics.html#eq-perplexity), and show that [the base of the logs does not change it](https://morrison-lab.github.io/lds/chapters/sequence-metrics.html#prp-perplexity-base).

> **NOTE:**
>
> **Example 5 (Perplexity of the two counting models)**
>
> Show code
>
> ``` python
> bigram_ppl = math.exp(bigram_nll)
> uniform_ppl = math.exp(uniform_nll)
> print(f"bigram perplexity:  {bigram_ppl:.1f}")
> ```
>
>     bigram perplexity:  10.8
>
> Show code
>
> ``` python
> print(f"uniform perplexity: {uniform_ppl:.1f}")
> ```
>
>     uniform perplexity: 61.0
>
> On the validation text after its first character, the uniform model of [Example 1](#exm-language-model) has [perplexity](#def-perplexity) 61.0, the number of distinct characters. The smoothed [bigram model](#def-bigram-model) has perplexity 10.8: on average the bigram model is as unsure of the next character as a model choosing evenly among about 11 characters.

> **NOTE:**
>
> **Exercise 5 (Perplexity and the probability of the sequence)**
>
> Let $p$ be the [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) that a [language model](#def-language-model) gives the whole [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence) $x_1, \dots, x_n$.
>
> What is the [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model)’s [perplexity](#def-perplexity) on the sequence, in terms of $p$ and $n$?

> **NOTE:**
>
> *Solution 5*.
>
> Let $p_t = \condPr{X_t = x_t}{x_1, \dots, x_{t-1}}$. By [Theorem 1](#thm-sequence-probability), $p$ is the product of the $p_t$, so:
>
> $$\begin{aligned}
> \perplexity
> &= \expf{-\avgtof{t}{n}{\logf{p_t}}}
> && \text{(definition)}\\
> &= \expf{-\frac{1}{n} \logf{\prodto{t}{n} p_t}}
> && \text{(sum of logs)}\\
> &= \expf{-\frac{1}{n} \logf{p}}
> && \text{(product of the } p_t \text{)}\\
> &= \paren{\expf{\logf{p}}}^{-\frac{1}{n}}
> && \text{(} \e{ab} = (\e{a})^b \text{)}\\
> &= p^{-\frac{1}{n}}
> && \text{(exp undoes log)}
> \end{aligned}
> \tag{3}$$

> **NOTE:**
>
> **Theorem 2 (Perplexity is the probability of the sequence to the power** $-1/n$)
>
> If a [language model](#def-language-model) gives a [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence) of $n$ symbols [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $p$, then its [perplexity](#def-perplexity) on that sequence is $p$ to the [power](https://morrison-lab.github.io/mds/algebra-basics.html#def-power) $-1/n$:
>
> $$\perplexity = p^{-\frac{1}{n}}.
> \tag{4}$$

> **NOTE:**
>
> *Proof*. By [Solution 5](#sol-perplexity-root).

> **NOTE:**
>
> **Example 6 (The perplexity of the uniform model)**
>
> The uniform [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) of [Example 1](#exm-language-model) gives a string of $n$ characters [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $(1 / 61)^n$. So its [perplexity](#def-perplexity) is
>
> $$\paren{(1 / 61)^n}^{-\frac{1}{n}} = 61,
> \tag{5}$$
>
> the number of characters, whatever the string.

> **NOTE:**
>
> *Remark 1* (Comparing two perplexities). A [perplexity](#def-perplexity) belongs to a [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) and a text together. Of two [language models](#def-language-model) that use the same symbols and are scored on the same text, the one with the lower perplexity gives that text the higher [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability), by [Theorem 2](#thm-perplexity-root). Perplexities are comparable only between models with the same set of possible symbols [\[2, Sec. 3.3\]](#ref-jurafsky2026slp). So the perplexity of a model of characters says nothing about whether it beats a model of words.

## 3.2 Longer contexts

> **NOTE:**
>
> **Exercise 6 (Reading more than one earlier character)** A [bigram model](#def-bigram-model) looks at one earlier character. Count instead how often each character follows each run of $m$ characters in the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) text, adding 1 to every count. Which $m$ from 0 to 5 gives the lowest [perplexity](#def-perplexity) on the validation text?

> **NOTE:**
>
> *Solution 6*.
>
> Show code
>
> ``` python
> def count_runs(m):
>     # Counts each run of `m` training characters,
>     # and each run with its next character.
>     run_counts, next_counts = Counter(), Counter()
>     for i in range(m, n_train):
>         run_counts[text[i - m:i]] += 1
>         next_counts[text[i - m:i + 1]] += 1
>     return run_counts, next_counts
>
>
> def score_runs(m):
>     # Perplexity on each validation character after the first,
>     # and the share of them that never follow their run in the training text.
>     run_counts, next_counts = count_runs(m)
>     positions = range(n_train + 1, len(text))
>     n_next = [next_counts[text[i - m:i + 1]] for i in positions]
>     n_run = [run_counts[text[i - m:i]] for i in positions]
>     log_p = [math.log((a + 1) / (b + n_chars)) for a, b in zip(n_next, n_run)]
>     unseen = [a == 0 for a in n_next]
>     return math.exp(-sum(log_p) / len(log_p)), sum(unseen) / len(unseen)
>
>
> run_lengths = list(range(6))
> run_ppls, unseen_shares = zip(*[score_runs(m) for m in run_lengths])
> best_m = run_ppls.index(min(run_ppls))
> for m in run_lengths:
>     print(f"m = {m}: perplexity {run_ppls[m]:.1f}, unseen {unseen_shares[m]:.1%}")
> ```
>
>     m = 0: perplexity 27.7, unseen 0.0%
>     m = 1: perplexity 10.8, unseen 0.1%
>     m = 2: perplexity 7.9, unseen 1.6%
>     m = 3: perplexity 9.5, unseen 8.5%
>     m = 4: perplexity 15.0, unseen 22.8%
>     m = 5: perplexity 22.7, unseen 40.0%
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(5, 3.2))
> > ax.plot(run_lengths, run_ppls, marker="o");
> > ax.set_xlabel("earlier characters used, m");
> > ax.set_ylabel("validation perplexity");
> > ax.set_ylim(bottom=0);
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![A line graph of validation perplexity against the number of earlier characters used, from 0 to 5. The line falls from 0 to 2 characters, where it is lowest, and rises from there to 5.](language-models_files/figure-html/unnamed-chunk-15-3.png)](language-models_files/figure-html/unnamed-chunk-15-3.png "Figure 2: Perplexity on the validation text of six counting models, by the number of earlier characters each one uses.")
> >
> > Figure 2: [Perplexity](#def-perplexity) on the validation text of six counting [models](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model), by the number of earlier characters each one uses.
>
> With [add-one smoothing](#def-add-one-smoothing), two earlier characters give the lowest [perplexity](#def-perplexity), 7.9. A longer run says more about the next character, but the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) text shows most long runs only a few times, and the added ones then outweigh the counts. With $m = 5$, 40% of the validation characters never follow their run in the training text, against 1.6% with $m = 2$. Each of those characters has a count of 0, so its smoothed [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) is at most $1 / 61$, no more than the uniform [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) gives it.

> **NOTE:**
>
> **Definition 5 (**$n$-gram model) An $n$-gram model is a [language model](#def-language-model) in which the [distribution](https://morrison-lab.github.io/pds/random-variables.html#def-distribution) of each symbol depends only on the $n - 1$ symbols before it [\[6, Sec. 12.4.1\]](#ref-goodfellow2016deep). Counting in a training text estimates it as
>
> $$\Est{\Pr}\paren{X_t = b \given x_{t-n+1}, \dots, x_{t-1}} = \frac{N(x_{t-n+1}, \dots, x_{t-1}, b)}{N(x_{t-n+1}, \dots, x_{t-1})},$$
>
> where the numerator counts how often the $n - 1$ symbols are followed by $b$, and the denominator counts how often they are followed by any symbol [\[2, Sec. 3.1.2\]](#ref-jurafsky2026slp). With $n = 2$ it is the [bigram model](#def-bigram-model), and with $n = 3$ it is called a trigram model.

> **NOTE:**
>
> **Example 7 (A trigram model of the training text)**
>
> Show code
>
> ``` python
> pair_runs, triples = count_runs(2)
> n_th, n_the = pair_runs["th"], triples["the"]
> p_e_after_th = n_the / n_th
> n_pairs_seen, n_pairs_possible = len(pair_runs), n_chars ** 2
> print(f"th: {n_th}, the: {n_the}, share: {p_e_after_th:.2f}")
> ```
>
>     th: 1839, the: 1060, share: 0.58
>
> Show code
>
> ``` python
> print(f"pairs seen: {n_pairs_seen} of {n_pairs_possible}")
> ```
>
>     pairs seen: 940 of 3721
>
> Using two earlier characters makes an $n$-gram model with $n = 3$. The [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) text follows `th` with some character 1,839 times, and 1,060 of those times the character is `e`. So before smoothing the model gives `e` after `th` [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) 0.58. Its table needs a [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) for each of the $61^2$, or 3,721, possible [pairs](https://morrison-lab.github.io/mcs/chapters/cartesian-products.html#def-ordered-pair) of earlier characters, and the training text shows only 940 of them.

> **NOTE:**
>
> - [Section 9.3](https://d2l.ai/chapter_recurrent-neural-networks/language-model.html) of Zhang et al. [\[4\]](#ref-zhang2023dive) covers [language model](#def-language-model)s that count words, and [perplexity](#def-perplexity).
> - *Deep Learning*’s [section 12.4](https://www.deeplearningbook.org/contents/applications.html) covers language models that count words, and neural ones [\[6, Sec. 12.4\]](#ref-goodfellow2016deep).

# 4 A recurrent language model

## 4.1 The network

Show code

``` python
seq_len = 64
batch_size = 32
lm_lr = 0.005


class CharModel(nn.Module):
    # Embeds each character, reads the sequence with a GRU,
    # and returns logits over the next character at every position.

    def __init__(self, embed_size=16, hidden_size=128):
        super().__init__()
        self.embed = nn.Embedding(n_chars, embed_size)
        self.recurrent = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, n_chars)

    def forward(self, x, state=None):
        states, state = self.recurrent(self.embed(x), state)
        return self.out(states), state


def make_lm(seed=1):
    torch.manual_seed(seed)
    return CharModel()


def train_lm(net, n_steps, seed=0):
    # Adam on random windows of the training text, with gradient clipping to 1.
    # Each window's targets are the same window moved one character on.
    optimizer = torch.optim.Adam(net.parameters(), lr=lm_lr)
    generator = torch.Generator().manual_seed(seed)
    net.train()
    for step in range(n_steps):
        starts = torch.randint(
            0, n_train - seq_len - 1, (batch_size,), generator=generator
        )
        x = torch.stack([train_ids[s:s + seq_len] for s in starts])
        y = torch.stack([train_ids[s + 1:s + seq_len + 1] for s in starts])
        logits, _ = net(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, n_chars), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        _ = nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()


def lm_log_probs(net):
    # Natural log of the probability `net` gives each validation character
    # after the first, given all the validation characters before it.
    net.eval()
    with torch.no_grad():
        logits, _ = net(val_ids[:-1].unsqueeze(0))
    log_p = torch.log_softmax(logits[0], dim=1)
    return log_p[torch.arange(len(val_ids) - 1), val_ids[1:]]


print(make_lm())
```

    CharModel(
      (embed): Embedding(61, 16)
      (recurrent): GRU(16, 128, batch_first=True)
      (out): Linear(in_features=128, out_features=61, bias=True)
    )

`CharModel` reads a sequence of character indices with an [embedding layer](../chapters/rnns.llms.md#def-embedding) and a [GRU](../chapters/rnns.llms.md#def-gru) layer, and maps the [hidden state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) at each position to [logits](../chapters/feedforward-networks.llms.md#def-logits) over the next character. `train_lm()` runs [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam) with [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.005 on batches of 32 windows of 64 characters, with [gradient clipping](../chapters/training-deep-networks.llms.md#def-gradient-clipping) to 1. `lm_log_probs()` returns the log of the probability the network gives each validation character, given the validation characters before it.

## 4.2 Predicting every next character

> **NOTE:**
>
> **Exercise 7 (A recurrent language model)** Train `make_lm()` for 400 steps with `train_lm()`. Is its [perplexity](#def-perplexity) on the validation text lower than the [bigram model](#def-bigram-model)’s?

> **NOTE:**
>
> *Solution 7*.
>
> Show code
>
> ``` python
> lm = make_lm()
> untrained_ppl = math.exp(-lm_log_probs(lm).mean().item())
> train_lm(lm, 400)
> gru_ppl = math.exp(-lm_log_probs(lm).mean().item())
> print(f"perplexity before training: {untrained_ppl:.1f}")
> ```
>
>     perplexity before training: 62.1
>
> Show code
>
> ``` python
> print(f"perplexity after training:  {gru_ppl:.1f}")
> ```
>
>     perplexity after training:  5.2
>
> Yes. After training, the network’s [perplexity](#def-perplexity) on the validation text is 5.2, against 10.8 for the [bigram model](#def-bigram-model) and 7.9 for the best add-one counting [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) of [Solution 6](#sol-longer-contexts). Before training it was 62.1, close to the 61 of the uniform model. The best counting model sees 2 earlier characters. The network’s [hidden state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) can carry information from every earlier character.

## 4.3 Inputs and targets

> **NOTE:**
>
> **Exercise 8 (What the network is asked to predict)** `train_lm()` asks the network, at each position of a window, for the character that comes next in the text. For a window holding the first 20 characters of the text, what are the 20 targets?

> **NOTE:**
>
> *Solution 8*.
>
> Show code
>
> ``` python
> window_x = decode(train_ids[0:20])
> window_y = decode(train_ids[1:21])
> print(repr(window_x))
> ```
>
>     'First Citizen:\nBefor'
>
> Show code
>
> ``` python
> print(repr(window_y))
> ```
>
>     'irst Citizen:\nBefore'
>
> The targets are characters 2 to 21 of the text: the window moved one character on. The second printed line is the target for each character of the first.

> **NOTE:**
>
> **Definition 6 (Teacher forcing)** **Teacher forcing** trains a recurrent [language model](#def-language-model) on a text by feeding it the true text as input, and asking it at each position for the next symbol of the same text [\[6, Sec. 10.2.1\]](#ref-goodfellow2016deep). The targets are the inputs moved one position on. The model never reads its own predictions during training.

> **NOTE:**
>
> **Example 8 (The loss on one window)**
>
> Show code
>
> ``` python
> x = train_ids[0:seq_len].unsqueeze(0)
> y = train_ids[1:seq_len + 1].unsqueeze(0)
> logits, _ = lm(x)
> window_loss = nn.functional.cross_entropy(
>     logits.reshape(-1, n_chars), y.reshape(-1)
> ).item()
> print("logits:", tuple(logits.shape))
> ```
>
>     logits: (1, 64, 61)
>
> Show code
>
> ``` python
> print("targets:", tuple(y.shape))
> ```
>
>     targets: (1, 64)
>
> Show code
>
> ``` python
> print(f"average loss: {window_loss:.2f}")
> ```
>
>     average loss: 1.25
>
> `train_lm()` uses [teacher forcing](#def-teacher-forcing). For one window of 64 characters, the network returns 64 rows of 61 [logits](../chapters/feedforward-networks.llms.md#def-logits), one row per position, and the [cross-entropy loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-cross-entropy-loss) compares each row with the true next character. For the first window of the text, the trained network’s average loss is 1.25.

# 5 Generating text

## 5.1 Sampling

> **NOTE:**
>
> **Exercise 9 (Writing new lines)**
>
> Show code
>
> ``` python
> def sample(net, prompt, n, temperature=1.0, seed=0):
>     # Feeds `prompt`, then draws `n` characters one at a time,
>     # feeding each one back in.
>     generator = torch.Generator().manual_seed(seed)
>     x = torch.tensor([[index[ch] for ch in prompt]])
>     drawn = []
>     net.eval()
>     with torch.no_grad():
>         logits, state = net(x)
>         for _ in range(n):
>             p = torch.softmax(logits[0, -1] / temperature, dim=0)
>             nxt = torch.multinomial(p, 1, generator=generator)
>             drawn.append(nxt.item())
>             logits, state = net(nxt.view(1, 1), state)
>     return prompt + decode(torch.tensor(drawn))
>
>
> print(sample(make_lm(), "MENENIUS:\n", 40))
> ```
>
>     MENENIUS:
>     xClm.&?;AfTRSGsIvewantsvqxEjtHWvjpyiHCnd
>
> `sample` draws each character from the network’s [distribution](https://morrison-lab.github.io/pds/random-variables.html#def-distribution) over the next character, given the prompt and the characters drawn so far; the untrained network above draws characters close to at random.
>
> Draw 1,000 characters from the trained network of [Solution 7](#sol-gru-lm) with `sample(lm, "MENENIUS:\n", 1000)`. What share of the drawn words occur somewhere in the training text?

> **NOTE:**
>
> *Solution 9*.
>
> Show code
>
> ``` python
> train_words = set(re.findall(r"[a-z]+", text[:n_train].lower()))
> prompt = "MENENIUS:\n"
>
>
> def real_word_share(s):
>     # Share of the words drawn after the prompt that occur in the training text.
>     words = re.findall(r"[a-z]+", s[len(prompt):].lower())
>     return sum(w in train_words for w in words) / len(words)
>
>
> drawn = sample(lm, prompt, 1000)
> drawn_share = real_word_share(drawn)
> print(drawn[:300])
> ```
>
>     MENENIUS:
>     Well. be prest I am neme
>     MENy seoplin a diseeals:
>     He'd that in thriery ssy every more.
>
>     VALERIA:
>     In with ank untemt the payy, what wisds,
>     The ay opatues my proves to the aween his
>
>     MENIUS:
>     Why with one ourther it Rome he'll
>     Than stable
>     Let matters yourselave for tiee ageise their noblie be
>
> Show code
>
> ``` python
> print(f"words in the training text: {drawn_share:.0%}")
> ```
>
>     words in the training text: 56%
>
> Counting a word as a run of letters, ignoring case, 56% of the drawn words occur in the training text. The rest do not occur there; many of them are not English words. Like the play, the draw puts names in capitals followed by a colon on lines of their own.

> **NOTE:**
>
> Karpathy [\[8\]](#ref-karpathy2015unreasonable) trains character-level recurrent language models on Shakespeare, Wikipedia and source code, and shows what they write.

## 5.2 The most likely character

> **NOTE:**
>
> **Exercise 10 (Taking the most likely character every time)** What does the trained [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) write after `"MENENIUS:\n"` if each step takes the most likely next character instead of drawing one?

> **NOTE:**
>
> *Solution 10*.
>
> Show code
>
> ``` python
> def most_likely_text(net, prompt, n):
>     # Feeds `prompt`, then `n` times takes the most likely next character
>     # and feeds it back in.
>     x = torch.tensor([[index[ch] for ch in prompt]])
>     taken = []
>     net.eval()
>     with torch.no_grad():
>         logits, state = net(x)
>         for _ in range(n):
>             nxt = logits[0, -1].argmax()
>             taken.append(nxt.item())
>             logits, state = net(nxt.view(1, 1), state)
>     return decode(torch.tensor(taken))
>
>
> def loop_length(s):
>     # The smallest shift that maps the string `s` onto itself.
>     return next(k for k in range(1, len(s) + 1) if s[k:] == s[:len(s) - k])
>
>
> likeliest = most_likely_text(lm, prompt, 1000)
> n_tail = 400
> loop = loop_length(likeliest[-n_tail:])
> print(likeliest[:300])
> ```
>
>     What he did the people the manted the people the manted
>     The senators and the people the manted the people the manted
>     The senators and the people the manted the people the manted
>     The senators and the people the manted the people the manted
>     The senators and the people the manted the people the manted
>
> Show code
>
> ``` python
> print(loop)
> ```
>
>     61
>
> The [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) gets stuck in a loop: the last 400 of its 1,000 characters repeat one passage of 61 characters over and over. Each step depends only on the network’s [state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) and the character just taken, and nothing is [random](https://morrison-lab.github.io/pds/notation.html#def-random). So when the state and the character are nearly the same as at an earlier step, the network tends to take the same characters again.

> **NOTE:**
>
> **Definition 7 (Greedy decoding)** **Greedy decoding** generates text from a [language model](#def-language-model) by taking the most likely next symbol at every step [\[2, Sec. 7.6.1\]](#ref-jurafsky2026slp). It draws nothing [at random](https://morrison-lab.github.io/pds/notation.html#def-random), so one [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) and one prompt always give the same text.

> **NOTE:**
>
> **Example 9 (Greedy decoding from the bigram model)**
>
> Show code
>
> ``` python
> greedy_bigram = "t"
> for _ in range(20):
>     greedy_bigram += chars[counted[index[greedy_bigram[-1]]].argmax().item()]
> bigram_loop = loop_length(greedy_bigram)
> print(repr(greedy_bigram))
> ```
>
>     'the the the the the t'
>
> With the [bigram model](#def-bigram-model) of [Example 3](#exm-bigram-model), [greedy decoding](#def-greedy-decoding) from `t` repeats 4 characters forever. That [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) looks only at the last character, so the text starts to loop as soon as any character comes back.

> **NOTE:**
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) has a notebook on [decoding strategies](https://github.com/udlbook/udlbook/blob/main/Notebooks/Chap12/12_4_Decoding_Strategies.ipynb) [\[3, Ch. 12\]](#ref-prince2023understanding).
> - [Section 10.8](https://d2l.ai/chapter_recurrent-modern/beam-search.html) of Zhang et al. [\[4\]](#ref-zhang2023dive) covers beam search, which keeps several candidate texts at each step instead of one.

## 5.3 Temperature

> **NOTE:**
>
> **Exercise 11 (Dividing the logits)** Let $\vz$ be the [logits](../chapters/feedforward-networks.llms.md#def-logits) that the trained [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) gives for the character after `"MENENIUS:\n"`. Of the [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax)es of $\vz / 0.5$, $\vz$ and $\vz / 2$, which gives the most likely character the most [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability)?

> **NOTE:**
>
> *Solution 11*.
>
> Show code
>
> ``` python
> with torch.no_grad():
>     z = lm(torch.tensor([[index[ch] for ch in prompt]]))[0][0, -1]
> divisors = [0.5, 1.0, 2.0]
> softened = [torch.softmax(z / d, dim=0) for d in divisors]
> top = z.argsort(descending=True)[:10]
> top_p = [p[top[0]].item() for p in softened]
> print("most likely character:", repr(chars[top[0].item()]))
> ```
>
>     most likely character: 'W'
>
> Show code
>
> ``` python
> for d, p in zip(divisors, top_p):
>     print(f"logits divided by {d}: probability {p:.2f}")
> ```
>
>     logits divided by 0.5: probability 0.20
>     logits divided by 1.0: probability 0.12
>     logits divided by 2.0: probability 0.07
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > top_labels = [repr(chars[i])[1:-1] for i in top.tolist()]
> > fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
> > for ax, p, d in zip(axes, softened, divisors):
> >     ax.bar(range(10), p[top].numpy());
> >     ax.set_xticks(range(10), top_labels);
> >     ax.set_title(f"logits divided by {d:g}");
> >     ax.set_xlabel("next character");
> > axes[0].set_ylabel("probability");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Three bar charts of the probabilities of the ten most likely next characters, for the logits divided by 0.5, by 1 and by 2. The bars fall from left to right in each chart. The first bar is tallest for the division by 0.5 and shortest for the division by 2, where the bars are closest to level.](language-models_files/figure-html/unnamed-chunk-31-5.png)](language-models_files/figure-html/unnamed-chunk-31-5.png "Figure 3: The network’s ten most likely characters after "MENENIUS:\n", with its logits divided by three numbers.")
> >
> > Figure 3: The [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)’s ten most likely characters after `"MENENIUS:\n"`, with its [logits](../chapters/feedforward-networks.llms.md#def-logits) divided by three numbers.
>
> Dividing by 0.5 gives the most likely character [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) 0.20, against 0.12 for $\vz$ itself and 0.07 for $\vz / 2$. Dividing by a number below 1 spreads the [logits](../chapters/feedforward-networks.llms.md#def-logits) apart, which moves probability to the largest; dividing by a number above 1 brings them together, which moves the probabilities toward $1 / 61$ each.

> **NOTE:**
>
> **Definition 8 (Temperature)**
>
> Let $\vz$ be the [vector](https://morrison-lab.github.io/lads/#def-vector) of a [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model)’s [logits](../chapters/feedforward-networks.llms.md#def-logits) for the next symbol. Sampling at **temperature** $T > 0$ draws symbol $i$ with [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $p_i(T)$, from the [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) of $\vz / T$ [\[9\]](#ref-wiktionary_temperature):
>
> $$p_i(T) \eqdef \softmaxf{\vz / T}_i.
> \tag{6}$$
>
> Hinton et al. [\[10, Sec. 2\]](#ref-hinton2015distilling) use this softmax with temperature $T$, and note that a higher $T$ gives a softer distribution. At $T = 1$ sampling uses the model’s own distribution.

> **NOTE:**
>
> **Example 10 (Drawing at three temperatures)**
>
> Show code
>
> ``` python
> temperatures = [0.5, 1.0, 1.5]
> draws = [sample(lm, prompt, 1000, temperature=t) for t in temperatures]
> shares = [real_word_share(d) for d in draws]
> for t, share in zip(temperatures, shares):
>     print(f"temperature {t}: {share:.0%} of the words are in the training text")
> ```
>
>     temperature 0.5: 88% of the words are in the training text
>     temperature 1.0: 56% of the words are in the training text
>     temperature 1.5: 34% of the words are in the training text
>
> Show code
>
> ``` python
> print(draws[0][:200])
> ```
>
>     MENENIUS:
>     What he show the eward the consers the discess,
>     We all the city the wars your actrems.
>
>     VOLUMNIA:
>     I will you are my tribunes, and and to the say
>     That him such as live the well his shall more
>
> Show code
>
> ``` python
> print(draws[2][:200])
> ```
>
>     MENENIUS:
>     Well. but you sevewayts?
>
>     LARTWerpyis no.
>     Yeeals you ar kaquince?
>     N uf ssy every more.
>     Of power in reveraus asd vat thibp syreants fores,
>     Throw.
>
>     FilutherI: &oos,
>     Nor shear enVybelight sood.
>
> | [Temperature](#def-temperature) | Share of drawn words found in the training text |
> |---:|---:|
> | 0.5 | 88% |
> | 1.0 | 56% |
> | 1.5 | 34% |
>
> At temperature 0.5 most of the network’s words are ones it has seen. At 1.5 most of its words are not in the training text, and the spelling breaks down.

## 5.4 The most and the least random draws

> **NOTE:**
>
> **Exercise 12 (Two symbols at temperature** $T$)
>
> At [temperature](#def-temperature) 1, symbol $i$ is $p_i(1) / p_j(1)$ times as likely as symbol $j$.
>
> How many times as likely as symbol $j$ is symbol $i$ at temperature $T$?

> **NOTE:**
>
> *Solution 12*.
>
> The two [softmax](https://morrison-lab.github.io/lds/chapters/multiclass-logistic-regression.html#def-softmax) probabilities have the same denominator, so their [ratio](https://morrison-lab.github.io/mds/algebra-sums.html#def-ratio) is the ratio of the [numerators](https://morrison-lab.github.io/mds/algebra-sums.html#def-numerator):
>
> $$\begin{aligned}
> \frac{p_i(T)}{p_j(T)}
> &= \frac{\e{z_i / T}}{\e{z_j / T}}
> && \text{(same denominator)}\\
> &= \paren{\frac{\e{z_i}}{\e{z_j}}}^{1/T}
> && \text{(} \e{ab} = (\e{a})^b \text{)}\\
> &= \paren{\frac{p_i(1)}{p_j(1)}}^{1/T}
> && \text{(first line, } T = 1 \text{)}
> \end{aligned}
> \tag{7}$$

> **NOTE:**
>
> **Theorem 3 (Temperature** $T$ raises the ratio of two probabilities to the power $1/T$)
>
> For any two symbols $i$ and $j$, [temperature](#def-temperature) $T > 0$ raises the [ratio](https://morrison-lab.github.io/mds/algebra-sums.html#def-ratio) of their two [probabilities](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) to the [power](https://morrison-lab.github.io/mds/algebra-basics.html#def-power) $1/T$:
>
> $$\frac{p_i(T)}{p_j(T)} = \paren{\frac{p_i(1)}{p_j(1)}}^{1/T}.
> \tag{8}$$

> **NOTE:**
>
> *Proof*. By [Solution 12](#sol-temperature-ratio).

> **NOTE:**
>
> **Example 11 (The two most likely characters)**
>
> Show code
>
> ``` python
> ratio_at_1 = (softened[1][top[0]] / softened[1][top[1]]).item()
> ratio_at_half = (softened[0][top[0]] / softened[0][top[1]]).item()
> print(f"ratio at temperature 1:   {ratio_at_1:.2f}")
> ```
>
>     ratio at temperature 1:   1.08
>
> Show code
>
> ``` python
> print(f"ratio at temperature 0.5: {ratio_at_half:.2f}")
> ```
>
>     ratio at temperature 0.5: 1.17
>
> After the prompt of [Solution 11](#sol-sharpen), the most likely character is 1.08 times as likely as the second. At [temperature](#def-temperature) 0.5, [Theorem 3](#thm-temperature-ratio) squares that ratio, to 1.17.

> **NOTE:**
>
> **Exercise 13 (A very low temperature)**
>
> Suppose that symbol $i$ is more likely than every other symbol.
>
> What does its [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $p_i(T)$ approach as the [temperature](#def-temperature) $T$ falls to 0?

> **NOTE:**
>
> *Solution 13*.
>
> The [sum](https://morrison-lab.github.io/mds/algebra-sums.html#def-summation) of all the [probabilities](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $p_j(T)$ is 1. Divide both sides by $p_i(T)$ and apply [Theorem 3](#thm-temperature-ratio):
>
> $$\begin{aligned}
> \frac{1}{p_i(T)}
> &= \sum_j \frac{p_j(T)}{p_i(T)}
> && \text{(divide by } p_i(T) \text{)}\\
> &= 1 + \sum_{j \ne i} \paren{\frac{p_j(1)}{p_i(1)}}^{1/T}
> && \text{(ratios at temperature } T \text{)}
> \end{aligned}
> \tag{9}$$
>
> Each [ratio](https://morrison-lab.github.io/mds/algebra-sums.html#def-ratio) in the last sum is below 1, and $1/T$ grows without [bound](https://morrison-lab.github.io/mcs/chapters/subsets.html#def-bound) as $T$ falls to 0, so each term goes to 0, and $1 / p_i(T)$ and $p_i(T)$ go to 1.

> **NOTE:**
>
> **Corollary 1 (The most likely symbol takes all the probability as the temperature falls to 0)**
>
> By [Theorem 3](#thm-temperature-ratio), if symbol $i$ is more likely than every other symbol, then symbol $i$ takes all the [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $p_i(T)$ as the [temperature](#def-temperature) $T$ falls to 0:
>
> $$\lim_{T \to 0^+} p_i(T) = 1.
> \tag{10}$$

> **NOTE:**
>
> *Proof*. By [Solution 13](#sol-temperature-zero).

> **NOTE:**
>
> **Example 12 (Cooling the network down)**
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def plot_temperatures(temps, n_shown=3):
> >     # The probabilities of the likeliest characters at each temperature.
> >     probs = torch.stack([torch.softmax(z / t, dim=0) for t in temps])
> >     fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
> >     for i in top[:n_shown].tolist():
> >         name = repr(chars[i])
> >         ax.plot(temps, probs[:, i], label=name);
> >     ax.set_xlabel("temperature, T");
> >     ax.set_ylabel("probability");
> >     return ax, probs
> >
> >
> > cool_temps = torch.linspace(0.01, 1, 200)
> > ax, cool_probs = plot_temperatures(cool_temps)
> > _ = ax.legend(title="next character")
> > plt.show()
> > ```
> >
> > [![Line graph of the probabilities of the three most likely next characters against temperature, from 0.01 to 1. At temperature 1 the three lines are close together near the bottom. As the temperature falls to 0, the line of the most likely character rises to 1 and the other two fall to 0.](language-models_files/figure-html/unnamed-chunk-37-7.png)](language-models_files/figure-html/unnamed-chunk-37-7.png "Figure 4: Probabilities of the network’s three most likely characters after the prompt, at temperatures from 0.01 to 1.")
> >
> > Figure 4: [Probabilities](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) of the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)’s three most likely characters after the prompt, at [temperatures](#def-temperature) from 0.01 to 1.
>
> In [Figure 4](#fig-temperature-zero), the most likely character has nearly all the [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) at the lowest [temperature](#def-temperature). Sampling then nearly always takes the same character as [greedy decoding](#def-greedy-decoding) [\[2, Sec. 7.6.3\]](#ref-jurafsky2026slp).

> **NOTE:**
>
> **Exercise 14 (A very high temperature)**
>
> There are $K$ possible symbols.
>
> What does the [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $p_i(T)$ of symbol $i$ approach as the [temperature](#def-temperature) $T$ grows?

> **NOTE:**
>
> *Solution 14*.
>
> By [Equation 9](#eq-temperature-inverse), which holds for every symbol $i$, $1 / p_i(T)$ is 1 plus $K - 1$ [ratios](https://morrison-lab.github.io/mds/algebra-sums.html#def-ratio), each raised to the [power](https://morrison-lab.github.io/mds/algebra-basics.html#def-power) $1/T$. As $T$ grows, $1/T$ goes to 0, so each of those powers goes to 1. So $1 / p_i(T)$ goes to $1 + (K - 1) = K$, and $p_i(T)$ goes to $1/K$.

> **NOTE:**
>
> **Corollary 2 (As the temperature grows, the** $K$ symbols become equally likely)
>
> By [Theorem 3](#thm-temperature-ratio), the $K$ symbols become equally likely as the [temperature](#def-temperature) $T$ grows. Each symbol $i$ has the [limit](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-limit)
>
> $$\lim_{T \to \infty} p_i(T) = \frac{1}{K}.
> \tag{11}$$

> **NOTE:**
>
> *Proof*. By [Solution 14](#sol-temperature-infinity).

> **NOTE:**
>
> **Example 13 (Heating the network up)**
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > hot_temps = torch.linspace(1, 50, 200)
> > ax, hot_probs = plot_temperatures(hot_temps)
> > ax.axhline(1 / n_chars, color="gray", linestyle="dashed", label="1 / K");
> > ax.set_ylim(bottom=0);
> > _ = ax.legend(title="next character")
> > plt.show()
> > ```
> >
> > [![Line graph of the probabilities of the three most likely next characters against temperature, from 1 to 50, with a dashed horizontal line at one over the number of characters. All three lines fall toward the dashed line as the temperature grows.](language-models_files/figure-html/unnamed-chunk-39-9.png)](language-models_files/figure-html/unnamed-chunk-39-9.png "Figure 5: Probabilities of the network’s three most likely characters after the prompt, at temperatures from 1 to 50. Dashes mark the value 1/K.")
> >
> > Figure 5: [Probabilities](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) of the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)’s three most likely characters after the prompt, at [temperatures](#def-temperature) from 1 to 50. Dashes mark the value $1/K$.
>
> This text has $K = 61$ characters. In [Figure 5](#fig-temperature-infinity), the three [probabilities](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) fall toward $1 / 61$.

# 6 References

\[1\]

A. Karpathy, “Char-rnn: Multi-layer recurrent neural networks for character-level language models.” GitHub repository, 2015. Available: <https://github.com/karpathy/char-rnn>

\[2\]

D. Jurafsky and J. H. Martin, “Speech and language processing.” Draft of the 3rd edition, August 19, 2026, 2026. Available: <https://web.stanford.edu/~jurafsky/slp3/>

\[3\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[4\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

\[5\]

D. Yang and Y. Choi, “CS224N: Natural language processing with deep learning, winter 2026.” Stanford University, course website, 2026. Available: <https://web.stanford.edu/class/cs224n/>

\[6\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

\[7\]

Wiktionary contributors, “Perplexity — Wiktionary, the free dictionary.” 2026. Available: <https://en.wiktionary.org/wiki/perplexity>

\[8\]

A. Karpathy, “The unreasonable effectiveness of recurrent neural networks.” Blog post, 2015. Available: <https://karpathy.github.io/2015/05/21/rnn-effectiveness/>

\[9\]

Wiktionary contributors, “Temperature — Wiktionary, the free dictionary.” 2026. Available: <https://en.wiktionary.org/wiki/temperature>

\[10\]

G. Hinton, O. Vinyals, and J. Dean, “Distilling the knowledge in a neural network.” 2015. Available: <https://arxiv.org/abs/1503.02531>

Back to top
