# Recurrent networks

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-31

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers the part of his module on recurrent networks that deals with training them, and with turning symbols into vectors. The section on [backpropagation through time](#def-bptt) moved here from the DATA 471 notes; the other exercises are new.

# 1 Welcome

## 1.1 Plan for this lecture

The DATA 471 notes defined [recurrent layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer), and defined the [LSTM](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-lstm) layer that keeps a memory with [gates](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-gate). This lecture trains these layers in PyTorch:

1.  the [shape](../chapters/pytorch-basics.llms.md#def-shape)s that `nn.RNN` takes and returns;
2.  reading a digit one row at a time, then one pixel at a time;
3.  capping the size of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient);
4.  why [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) can [vanish or explode](#thm-jacobian-bound) over long sequences;
5.  [LSTM](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-lstm) layers and a lighter gated layer;
6.  turning symbols such as letters into vectors that a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) can learn.

## 1.2 The digits as sequences

Show code

``` python
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

_ = torch.manual_seed(481)
digits = pd.read_csv("data/optdigits-test.csv", header=None)
pixels = torch.tensor(digits.iloc[:, :64].to_numpy(), dtype=torch.float32) / 16
y = torch.tensor(digits[64].to_numpy())
n_train = 1200
order = torch.randperm(len(pixels))
x_train, y_train = pixels[order[:n_train]], y[order[:n_train]]
x_test, y_test = pixels[order[n_train:]], y[order[n_train:]]
loss_fn = nn.CrossEntropyLoss()
LR = 0.01
BATCH_SIZE = 32


class Reader(nn.Module):
    # Reads each image as a sequence of `step_size` pixels at a time,
    # with the recurrent layer `layer`, and classifies it from the last state.

    def __init__(self, layer, step_size, hidden_size=32):
        super().__init__()
        self.step_size = step_size
        self.recurrent = layer(step_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, 10)

    def forward(self, images):
        sequence = images.reshape(len(images), -1, self.step_size)
        states, _ = self.recurrent(sequence)
        return self.out(states[:, -1])


def make_reader(layer, step_size, seed=1):
    torch.manual_seed(seed)
    return Reader(layer, step_size)


def train(net, n_epochs=10, lr=LR, batch_size=BATCH_SIZE, seed=0, max_norm=math.inf):
    # Adam on the training digits; returns the gradient norm before each step.
    # A finite `max_norm` rescales any larger gradient to that norm.
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    norms = []
    for epoch in range(n_epochs):
        net.train()
        shuffled = torch.randperm(n_train, generator=generator)
        for start in range(0, n_train, batch_size):
            batch = shuffled[start:start + batch_size]
            optimizer.zero_grad()
            loss_fn(net(x_train[batch]), y_train[batch]).backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(), max_norm)
            norms.append(norm.item())
            optimizer.step()
    return norms


def accuracy(net):
    # Fraction of the test digits that `net` classifies correctly.
    net.eval()
    with torch.no_grad():
        return (net(x_test).argmax(dim=1) == y_test).float().mean().item()


print(make_reader(nn.RNN, 8))
```

    Reader(
      (recurrent): RNN(8, 32, batch_first=True)
      (out): Linear(in_features=32, out_features=10, bias=True)
    )

The exercises use the UCI optical digits [\[1\]](#ref-alpaydin1998optdigits), in [`data/optdigits-test.csv`](data/optdigits-test.csv), split as in the [feedforward networks chapter](../chapters/feedforward-networks.llms.md), with 1,200 training images. `Reader` reads each image as a sequence, `step_size` pixels at a time, and classifies it with a linear layer on the last [hidden state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state). With `step_size=8`, each step reads one row of the image. `train()` runs [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam) with [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.01 and batch size 32.

# 2 Recurrent layers in PyTorch

## 2.1 What a recurrent layer returns

> **NOTE:**
>
> **Exercise 1 (What `nn.RNN` returns)** `nn.RNN(8, 32, batch_first=True)` is a [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) with inputs of length 8 and a [hidden state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) of length 32. It returns two [tensors](../chapters/pytorch-basics.llms.md#def-tensor). What are their [shapes](../chapters/pytorch-basics.llms.md#def-shape) for the first 16 training digits, each read as a sequence of 8 rows?

> **NOTE:**
>
> *Solution 1*.
>
> Show code
>
> ``` python
> recurrent = nn.RNN(8, 32, batch_first=True)
> rows = x_train[:16].reshape(16, 8, 8)
> states, last_state = recurrent(rows)
> same_last = torch.equal(states[:, -1], last_state[0])
> print(rows.shape, states.shape, last_state.shape, same_last)
> ```
>
>     torch.Size([16, 8, 8]) torch.Size([16, 8, 32]) torch.Size([1, 16, 32]) True
>
> With `batch_first=True`, the input has [shape](../chapters/pytorch-basics.llms.md#def-shape) $16 \times 8 \times 8$: 16 sequences of 8 steps, each step a row of 8 pixels. The first output holds the [hidden state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) after every step, with shape $16 \times 8 \times 32$. The second holds the hidden state after the last step only, with shape $1 \times 16 \times 32$. Its first dimension counts stacked layers times directions, here 1 layer read in 1 direction [\[2\]](#ref-pytorch_rnn). Its entries equal the last step of the first output. Without `batch_first=True`, PyTorch expects the steps first and the sequences second.

## 2.2 Row by row

> **NOTE:**
>
> **Exercise 2 (Reading a digit row by row)** Train `make_reader(nn.RNN, 8)` for 10 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) with `train()`. What fraction of the test digits does it classify correctly?

> **NOTE:**
>
> *Solution 2*.
>
> Show code
>
> ``` python
> row_rnn = make_reader(nn.RNN, 8)
> _ = train(row_rnn)
> row_acc = accuracy(row_rnn)
> print(row_acc)
> ```
>
>     0.9430485963821411
>
> It classifies 94.3% of the 597 test digits correctly, after reading each digit in 8 steps.

## 2.3 Pixel by pixel

> **NOTE:**
>
> **Exercise 3 (Reading a digit pixel by pixel)** `make_reader(nn.RNN, 1)` reads each digit one pixel at a time, in 64 steps. Train it for 20 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) with `train()`. What fraction of the test digits does it classify correctly?

> **NOTE:**
>
> *Solution 3*.
>
> Show code
>
> ``` python
> pixel_rnn = make_reader(nn.RNN, 1)
> rnn_norms = train(pixel_rnn, n_epochs=20)
> pixel_acc = accuracy(pixel_rnn)
> print(pixel_acc)
> ```
>
>     0.6130653023719788
>
> It classifies only 61.3% of the test digits correctly, against 94.3% for the row reader of [Solution 2](#sol-rows). Both see every pixel, and the pixel reader trains for twice as many [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch). What differs is the length of each sequence: 64 steps rather than 8. [Theorem 1](#thm-jacobian-bound) bounds how fast a [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) can shrink or grow over that many steps.

# 3 Large gradients

## 3.1 The size of the gradient

> **NOTE:**
>
> **Exercise 4 (The size of the gradient during training)** `train()` returned the [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) before each step of training the pixel reader in [Solution 3](#sol-pixels), as `rnn_norms`. How large does the gradient get?

> **NOTE:**
>
> *Solution 4*.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > _ = plt.figure(figsize=(7, 3))
> > _ = plt.semilogy(rnn_norms, linewidth=0.7)
> > _ = plt.xlabel("training step")
> > _ = plt.ylabel("gradient norm")
> > plt.tight_layout()
> > plt.show()
> > ```
> >
> > Show code
> >
> > ``` python
> > norms = np.array(rnn_norms)
> > median_norm = np.median(norms)
> > max_norm_seen = norms.max()
> > share_above_10 = np.mean(norms > 10)
> > last_steps = 100
> > late_median = np.median(norms[-last_steps:])
> > ```
> >
> > [![Gradient norm against training step, on a log scale, for the pixel-by-pixel recurrent network. The norms start below 1, then mostly stay between 1 and 10, with spikes above 10 now and then. A few of the spikes pass 50.](rnns_files/figure-html/unnamed-chunk-7-1.png)](rnns_files/figure-html/unnamed-chunk-7-1.png "Figure 1: The norm of the gradient before each training step of the pixel reader.")
> >
> > Figure 1: The [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) of the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) before each [training step](../chapters/pytorch-basics.llms.md#def-training-step) of the pixel reader.
>
> The median [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) is 2.6, but the largest is 96, 37 times the median. 2% of the steps have a norm above 10. Over the last 100 steps the median norm is 3.6, and the reader ends at 61.3% test [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy), 33.0 percentage points below the row reader of [Solution 2](#sol-rows).

## 3.2 Clipping

> **NOTE:**
>
> **Exercise 5 (Clipping the gradient)** `train(net, max_norm=1)` applies [gradient clipping](../chapters/training-deep-networks.llms.md#def-gradient-clipping): before each step, `nn.utils.clip_grad_norm_` rescales any [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) with [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) above 1 to norm 1 [\[3\]](#ref-pytorch_clip_grad_norm). Trained this way for 20 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch), does the pixel reader classify more test digits correctly than in [Solution 3](#sol-pixels)?

> **NOTE:**
>
> *Solution 5*.
>
> Show code
>
> ``` python
> clipped_rnn = make_reader(nn.RNN, 1)
> _ = train(clipped_rnn, n_epochs=20, max_norm=1)
> clipped_acc = accuracy(clipped_rnn)
> print(clipped_acc)
> ```
>
>     0.6448911428451538
>
> Show code
>
> ``` python
> # One run can favor either reader, so compare them on several initializations.
> # The two runs above used seed 1, so train only seeds 2 and 3 here.
> clip_rows = [
>     {"seed": 1, "clipping": "none", "accuracy": pixel_acc},
>     {"seed": 1, "clipping": "to 1", "accuracy": clipped_acc},
> ]
> for seed in [2, 3]:
>     for name, max_norm in [("none", math.inf), ("to 1", 1)]:
>         net = make_reader(nn.RNN, 1, seed=seed)
>         _ = train(net, n_epochs=20, max_norm=max_norm)
>         clip_rows.append({"seed": seed, "clipping": name, "accuracy": accuracy(net)})
> clip_runs = pd.DataFrame(clip_rows).pivot(index="seed", columns="clipping", values="accuracy")
> n_clip_ahead = int((clip_runs["to 1"] > clip_runs["none"]).sum())
> print(clip_runs.round(3))
> ```
>
>     clipping   none   to 1
>     seed                  
>     1         0.613  0.645
>     2         0.685  0.650
>     3         0.363  0.657
>
> With [gradient clipping](../chapters/training-deep-networks.llms.md#def-gradient-clipping), the pixel reader classifies 64.5% of the test digits correctly, against 61.3% without it. So in this run clipping helps. Over initialization [random seeds](https://morrison-lab.github.io/sds/model-validation.html#def-random-seed) 1 to 3, the clipped reader is ahead on 2 of the 3, with mean [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) 65.0% against 55.4% without clipping. Without clipping, the accuracies run from 36.3% to 68.5%, so one run cannot show which reader is better. [Training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) results differ between computers, so your accuracies may differ from the ones above. Clipping caps the size of each [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient), so no gradient [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam) sees can be as large as the spikes of [Figure 1](#fig-grad-norms). The reader is still 29.8 percentage points below the row reader of [Solution 2](#sol-rows).

# 4 Backpropagation through time

A [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) reuses its [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) at every step, and that reuse is also what makes the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) hard.

Each example in this section reuses the [toy recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#eq-toy-recurrence) of the DATA 471 notes, which reads the daily returns of the S&P 500 index from the `Smarket` data [\[4, Ch. 4\]](#ref-james2023introduction). The file [`data/smarket.csv`](data/smarket.csv) is a local copy of those data. The [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) has two [unit](../chapters/feedforward-networks.llms.md#def-unit)s, with $\hidwt = \begin{bmatrix} 0.5 & -0.4 \\ 0.3 & 0.6 \end{bmatrix}$ and $\vw_x = (1.0, -0.5)$. Its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) is each day’s return divided by the [standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) of all of them.

Code: the toy layer and its input

``` python
import numpy as np
import pandas as pd

smarket = pd.read_csv("data/smarket.csv")
today_py = smarket["Today"].to_numpy()
z_py = today_py / today_py.std(ddof=1)        # standardize by the full-data sd
W_h = np.array([[0.5, -0.4], [0.3, 0.6]])
w_x = np.array([1.0, -0.5])

def rnn_run(z, W_h, w_x):
    h = np.zeros(len(w_x))
    states = []
    for z_t in z:
        h = np.tanh(W_h @ h + w_x * z_t)
        states.append(h)
    return np.array(states)

print(z_py[:3].round(3))
```

    [ 0.844  0.908 -0.548]

> **NOTE:**
>
> **Exercise 6 (How the state depends on an earlier state)** Consider the [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#eq-recurrent-layer) of the [DATA 471 notes](https://morrison-lab.github.io/lds/) with $f = \tanh$ and write $\va_t = \matr{W}_x \vx_t + \hidwt \vhidval_{t-1} + \vecf{b}$. The Jacobian $\derivf{\vhidval_t}{\vhidval_{t-1}}$ is the $H \times H$ [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) whose entry $(i,j)$ is $\partial \hidvalof{t,i} / \partial \hidvalof{t-1,j}$.
>
> Find $\derivf{\vhidval_t}{\vhidval_{t-1}}$.

> **NOTE:**
>
> *Solution 6*. The derivative of $\tanh$ is $1 - \tanh^2$, so $\vhidval_t = \tanh(\va_t)$ has the [diagonal](https://morrison-lab.github.io/lads/linear-algebra-special-matrices.html#def-diagonal-matrix) Jacobian $\derivf{\vhidval_t}{\va_t} = \matr{D}_t$, where $\matr{D}_t = \diagf{1 - \hidvalof{t,1}^2, \dots, 1 - \hidvalof{t,H}^2}$. Also $\derivf{\va_t}{\vhidval_{t-1}} = \hidwt$. The chain rule multiplies the two:
>
> $$\derivf{\vhidval_t}{\vhidval_{t-1}} = \derivf{\vhidval_t}{\va_t}\,\derivf{\va_t}{\vhidval_{t-1}} = \matr{D}_t \hidwt. \tag{1}$$

> **NOTE:**
>
> **Exercise 7 (How the state depends on an earlier state (part 2))** Use the setup of [Exercise 6](#exr-state-jacobian).
>
> Find $\derivf{\vhidval_T}{\vhidval_k}$ for $k < T$.

> **NOTE:**
>
> *Solution 7*. Because $\vhidval_T$ depends on $\vhidval_k$ through $\vhidval_{T-1}, \dots, \vhidval_{k+1}$, the chain rule multiplies one factor for each step:
>
> $$\derivf{\vhidval_T}{\vhidval_k}
>   = \derivf{\vhidval_T}{\vhidval_{T-1}}\, \derivf{\vhidval_{T-1}}{\vhidval_{T-2}} \cdots \derivf{\vhidval_{k+1}}{\vhidval_k}
>   = \matr{D}_T \hidwt\, \matr{D}_{T-1} \hidwt \cdots \matr{D}_{k+1} \hidwt. \tag{2}$$
>
> It is a product of $T - k$ matrices, all built from the one matrix $\hidwt$.

> **NOTE:**
>
> **Lemma 1 (The Jacobian of a tanh recurrent layer’s state is a product of one factor** $\matr{D}_t \hidwt$ per step) For a [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) with $f = \tanh$ and $\va_t = \matr{W}_x \vx_t + \hidwt \vhidval_{t-1} + \vecf{b}$, let $\matr{D}_t = \diagf{1 - \hidvalof{t,1}^2, \dots, 1 - \hidvalof{t,H}^2}$. Then the Jacobian of the [state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) $\vhidval_t$ with respect to the previous state $\vhidval_{t-1}$ is $\matr{D}_t \hidwt$:
>
> $$\derivf{\vhidval_t}{\vhidval_{t-1}} = \matr{D}_t \hidwt, \tag{3}$$
>
> and for $k < T$, the Jacobian of $\vhidval_T$ with respect to $\vhidval_k$ is a [product](https://morrison-lab.github.io/lads/linear-algebra-matrix-multiplication.html#def-matrix-mult) of one factor $\matr{D}_t \hidwt$ per step:
>
> $$\derivf{\vhidval_T}{\vhidval_k} = \matr{D}_T \hidwt\, \matr{D}_{T-1} \hidwt \cdots \matr{D}_{k+1} \hidwt. \tag{4}$$

> **NOTE:**
>
> *Proof*. By [Solution 6](#sol-state-jacobian) and [Solution 7](#sol-state-jacobian-part2).

> **NOTE:**
>
> **Exercise 8 (Why the gradient vanishes or explodes)** Let $\norm{\cdot}$ denote the spectral [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) of a [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix), its largest [singular value](https://morrison-lab.github.io/lads/linear-algebra-decompositions.html#def-singular-values). Use [Lemma 1](#lem-state-jacobian).
>
> Bound $\norm{\matr{D}_t}$.

> **NOTE:**
>
> *Solution 8*. $\matr{D}_t$ is [diagonal](https://morrison-lab.github.io/lads/linear-algebra-special-matrices.html#def-diagonal-matrix) with entries $1 - \hidvalof{t,i}^2 \in (0, 1]$, so $\norm{\matr{D}_t} \le 1$.

> **NOTE:**
>
> **Exercise 9 (Why the gradient vanishes or explodes (part 1b))** Use the setup of [Exercise 8](#exr-jacobian-bound) and the bound on $\norm{\matr{D}_t}$ from [Solution 8](#sol-jacobian-bound).
>
> Find an upper bound on $\norm{\derivf{\vhidval_T}{\vhidval_k}}$ in terms of $\norm{\hidwt}$.

> **NOTE:**
>
> *Solution 9*. By [Lemma 1](#lem-state-jacobian), $\derivf{\vhidval_T}{\vhidval_k}$ is a [product](https://morrison-lab.github.io/lads/linear-algebra-matrix-multiplication.html#def-matrix-mult) of the factors $\matr{D}_t \hidwt$. The spectral [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) of a product is at most the product of the [norms](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm), so
>
> $$\norm{\derivf{\vhidval_T}{\vhidval_k}} \le \prod_{t=k+1}^{T} \norm{\matr{D}_t}\,\norm{\hidwt}. \tag{5}$$
>
> By [Solution 8](#sol-jacobian-bound), $\norm{\matr{D}_t} \le 1$, so each of the $T - k$ factors is at most $\norm{\hidwt}$:
>
> $$\norm{\derivf{\vhidval_T}{\vhidval_k}} \le \norm{\hidwt}^{T-k}. \tag{6}$$

> **NOTE:**
>
> **Exercise 10 (Why the gradient vanishes or explodes (part 2))** Use the setup of [Exercise 8](#exr-jacobian-bound) and the bound of [Solution 9](#sol-jacobian-bound-part1b).
>
> What does the bound say if $\norm{\hidwt} < 1$?

> **NOTE:**
>
> *Solution 10*. When $\norm{\hidwt} < 1$, the bound $\norm{\hidwt}^{T-k}$ shrinks exponentially in $T - k$. A change in $\vhidval_k$ then has an exponentially small effect on $\vhidval_T$, and so a [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) that depends on $\vhidval_T$ sends exponentially small [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) to the early steps. The [gradient vanishes](../chapters/backpropagation.llms.md#def-vanishing-gradient).

> **NOTE:**
>
> **Exercise 11 (Why the gradient vanishes or explodes (part 3))** Use the setup of [Exercise 8](#exr-jacobian-bound).
>
> If the activation were the identity, so that every $\matr{D}_t$ were the identity matrix, what would $\derivf{\vhidval_T}{\vhidval_k}$ be?

> **NOTE:**
>
> *Solution 11*. With the identity activation, $\derivf{\vhidval_T}{\vhidval_k} = \hidwt^{T-k}$.

> **NOTE:**
>
> **Exercise 12 (Why the gradient vanishes or explodes (part 4))** Use the setup of [Exercise 8](#exr-jacobian-bound).
>
> With the identity activation, what happens to the [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) of $\derivf{\vhidval_T}{\vhidval_k}$ if $\hidwt$ has an eigenvalue of absolute value greater than $1$?

> **NOTE:**
>
> *Solution 12*. If $\hidwt$ has an eigenvalue $\lambda$ with $\abs{\lambda} > 1$ and eigenvector $\vv$, then $\hidwt^{T-k}\vv = \lambda^{T-k}\vv$, which grows exponentially, so $\norm{\hidwt^{T-k}} \ge \abs{\lambda}^{T-k}$ and the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) can explode. With $\tanh$, the factors $\matr{D}_t$ shrink the product, and the bound of [Solution 9](#sol-jacobian-bound-part1b) does not rule out growth: it only limits it.

> **NOTE:**
>
> **Theorem 1 (The Jacobian of a tanh recurrent layer across** $T - k$ steps has norm at most $\norm{\hidwt}^{T-k}$) For a [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) with $f = \tanh$ and $k < T$,
>
> $$\norm{\derivf{\vhidval_T}{\vhidval_k}} \le \norm{\hidwt}^{T-k}, \tag{7}$$
>
> whatever the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input)s [\[5\]](#ref-bengio1994difficult), [\[6\]](#ref-pascanu2013difficulty). If the recurrent [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) have [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) below 1, $\norm{\hidwt} < 1$, the gradient of a loss $\loss$ at step $T$ with respect to earlier states vanishes exponentially in $T - k$.

> **NOTE:**
>
> *Proof*. By [Solution 8](#sol-jacobian-bound), [Solution 9](#sol-jacobian-bound-part1b) and [Solution 10](#sol-jacobian-bound-part2).

> **NOTE:**
>
> **Example 1 (Gradient norms over thirty trading days)**
>
> Take four hidden units, with $\hidwt = \rho \matr{Q}$ for a rotation matrix $\matr{Q}$, so that $\norm{\hidwt} = \rho$ exactly. Drive the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) with the $30$ [standardized](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-standardization) returns, with [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) $(0.5, -0.3, 0.4, 0.2)$ chosen for illustration. Compute $\norm{\derivf{\vhidval_m}{\vhidval_0}}$ for $m = 1, 5, 10, 20, 30$ and $\rho = 0.5, 0.9, 1, 1.5$, and compare it with the bound $\rho^m$.
>
> ``` python
> def rot(a):
>     return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
>
> Q4 = np.block([[rot(0.7), np.zeros((2, 2))], [np.zeros((2, 2)), rot(1.9)]])
> w_x4 = np.array([0.5, -0.3, 0.4, 0.2])
> lags = [1, 5, 10, 20, 30]
> rhos = [0.5, 0.9, 1.0, 1.5]
>
> def jacobian_norms(rho, z):
>     W, h, J, norms = rho * Q4, np.zeros(4), np.eye(4), []
>     for z_t in z:
>         h = np.tanh(W @ h + w_x4 * z_t)
>         J = np.diag(1 - h ** 2) @ W @ J      # d h_m / d h_0, one factor per step
>         norms.append(np.linalg.norm(J, 2))
>     return np.array(norms)
>
> norms_py = np.array([jacobian_norms(rho, z_py[:30])[[m - 1 for m in lags]] for rho in rhos])
> bound_py = np.array([[rho ** m for m in lags] for rho in rhos])
> fmt = {"float_kind": lambda v: f"{v:.1e}"}
> print(np.array2string(norms_py, formatter=fmt))
> ```
>
>     [[4.9e-01 2.6e-02 6.3e-04 3.1e-07 1.1e-10]
>      [8.7e-01 4.1e-01 1.8e-01 2.3e-02 8.7e-04]
>      [9.7e-01 6.3e-01 4.9e-01 1.7e-01 1.2e-02]
>      [1.5e+00 2.4e+00 4.9e+00 3.6e+00 1.1e+01]]
>
> ``` python
> print(np.array2string(bound_py, formatter=fmt))
> ```
>
>     [[5.0e-01 3.1e-02 9.8e-04 9.5e-07 9.3e-10]
>      [9.0e-01 5.9e-01 3.5e-01 1.2e-01 4.2e-02]
>      [1.0e+00 1.0e+00 1.0e+00 1.0e+00 1.0e+00]
>      [1.5e+00 7.6e+00 5.8e+01 3.3e+03 1.9e+05]]
>
> ``` python
> at30 = {str(rho): norms_py[i, -1] for i, rho in enumerate(rhos)}
> bound30 = bound_py[-1, -1]
> falls_at_one = bool(at30["1.0"] < 1)
> between = bool(1 < at30["1.5"] < bound30)
> ```
>
> In each table, the rows are $\rho$ and the columns are the lags. Every [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) is at most its bound. For $\rho = 0.5$ the norm falls to 1.1e-10 by lag $30$. Even for $\rho = 1$ it falls, to 1.2e-02, because the factors $\matr{D}_t$ shrink the product. For $\rho = 1.5$ the norm is 11 at lag $30$, above $1$ but below the bound 1.9e+05 that the identity [activation](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-activation) attains.

> **NOTE:**
>
> **Exercise 13 (The gradient for the shared weights)** Suppose the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) $\loss$ depends on the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) only through the last state $\vhidval_T$. Let $\vg_t = \derivf{\loss}{\va_t}$, with $\va_t$ as in [Exercise 6](#exr-state-jacobian).
>
> Express $\vg_t$ in terms of $\derivf{\loss}{\vhidval_t}$.

> **NOTE:**
>
> *Solution 13*. Since $\vhidval_t = \tanh(\va_t)$, the chain rule gives $\vg_t = \matr{D}_t\, \derivf{\loss}{\vhidval_t}$.

> **NOTE:**
>
> **Exercise 14 (The gradient for the shared weights (part 1b))** Use the setup of [Exercise 13](#exr-bptt-weight).
>
> Express $\derivf{\loss}{\vhidval_{t-1}}$ in terms of $\vg_t$.

> **NOTE:**
>
> *Solution 14*. Since $\va_t$ depends on $\vhidval_{t-1}$ through $\hidwt \vhidval_{t-1}$, the chain rule gives $\derivf{\loss}{\vhidval_{t-1}} = \tp{\hidwt}\, \vg_t$. Starting from $\derivf{\loss}{\vhidval_T}$, which the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) supplies, this rule and the rule of [Solution 13](#sol-bptt-weight) produce $\vg_T, \vg_{T-1}, \dots, \vg_1$ in turn.

> **NOTE:**
>
> **Exercise 15 (The gradient for the shared weights (part 2))** Use the setup of [Exercise 13](#exr-bptt-weight).
>
> The matrix $\hidwt$ is used at every step.
>
> Find $\derivf{\loss}{\hidwt}$.

> **NOTE:**
>
> *Solution 15*. The [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) depends on $\hidwt$ through each $\va_t$, and $(\va_t)_i = \sum_j (\hidwt)_{ij}\, \hidvalof{t-1,j} + \cdots$, so
>
> $$\derivf{\loss}{(\hidwt)_{ij}} = \sumto{t}{T} \derivf{\loss}{(\va_t)_i}\, \hidvalof{t-1,j} = \sumto{t}{T} (\vg_t)_i\, \hidvalof{t-1,j},
>   \qquad\text{that is,}\qquad
>   \derivf{\loss}{\hidwt} = \sumto{t}{T} \vg_t\, \tp{\vhidval_{t-1}}. \tag{8}$$
>
> Each step contributes one [outer product](https://morrison-lab.github.io/lads/linear-algebra-orthonormal-bases.html#def-outer-product), and the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is their sum.

> **NOTE:**
>
> **Theorem 2 (Backpropagation through time: the gradient for the shared weight matrix is a sum of one outer product per step)** Suppose the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) $\loss$ depends on a tanh [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) only through the last state $\vhidval_T$, and let $\vg_t = \derivf{\loss}{\va_t}$. Then
>
> $$\vg_t = \matr{D}_t\, \derivf{\loss}{\vhidval_t}, \qquad \derivf{\loss}{\vhidval_{t-1}} = \tp{\hidwt}\, \vg_t, \tag{9}$$
>
> and the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) for the [weight](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) shared across steps is
>
> $$\derivf{\loss}{\hidwt} = \sumto{t}{T} \vg_t\, \tp{\vhidval_{t-1}}. \tag{10}$$

> **NOTE:**
>
> *Proof*. By [Solution 13](#sol-bptt-weight), [Solution 14](#sol-bptt-weight-part1b) and [Solution 15](#sol-bptt-weight-part2).

> **NOTE:**
>
> **Example 2 (Checking the backward recursion on a small layer)**
>
> Take a tanh [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) with $H = 2$ [unit](../chapters/feedforward-networks.llms.md#def-unit)s and $T = 3$ steps, [scalar](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-scalar) [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input)s, and the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) $\loss = \sum_i \hidvalof{T,i}$. Compute $\derivf{\loss}{\hidwt}$ by the recursion of [Theorem 2](#thm-bptt), and compare it with a finite difference of the loss:
>
> ``` python
> import numpy as np
>
> rng_g = np.random.default_rng(571)
> Wh_g, Wx_g = rng_g.normal(size=(2, 2)) * 0.8, rng_g.normal(size=2)
> x_g = rng_g.normal(size=3)
>
> def forward_g(Wh):
>     h = [np.zeros(2)]
>     for x in x_g:
>         h.append(np.tanh(Wx_g * x + Wh @ h[-1]))
>     return h
>
> h_g = forward_g(Wh_g)
> dL_dh = np.ones(2)                      # dL/dh_T for L = sum(h_T)
> grad_g = np.zeros((2, 2))
> for t in range(3, 0, -1):
>     g = (1 - h_g[t] ** 2) * dL_dh      # g_t = D_t dL/dh_t
>     grad_g += np.outer(g, h_g[t - 1])
>     dL_dh = Wh_g.T @ g                 # dL/dh_{t-1}
>
> eps = 1e-6
> num_g = np.zeros((2, 2))
> for i in range(2):
>     for j in range(2):
>         d = np.zeros((2, 2)); d[i, j] = eps
>         num_g[i, j] = (forward_g(Wh_g + d)[-1].sum() - forward_g(Wh_g - d)[-1].sum()) / (2 * eps)
> print(np.max(np.abs(grad_g - num_g)))
> ```
>
>     4.551213572678847e-11
>
> The two [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) agree to the accuracy of the finite difference.

> **NOTE:**
>
> **Definition 1 (Backpropagation through time)** **Backpropagation through time** (BPTT) is [backpropagation](../chapters/backpropagation.llms.md#def-backpropagation) on the [unrolled](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-unrolling) [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) [\[7\]](#ref-wikipedia_backpropagation_through_time). It runs the forward pass over all $T$ steps, storing the states, then passes $\derivf{\loss}{\vhidval_t}$ backwards from $t = T$ to $t = 1$ by the rules of [Theorem 2](#thm-bptt), and adds each step’s contribution to the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of the shared [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter). The cost grows linearly in $T$ in both time and memory. As an extension beyond [Theorem 2](#thm-bptt), which assumes the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) depends only on the last state, a loss that also depends on the states at earlier steps adds the direct term $\derivf{\loss_t}{\vhidval_t}$ to $\derivf{\loss}{\vhidval_t}$ at each step.

> **NOTE:**
>
> **Example 3 (Checking BPTT against finite differences)**
>
> Take the [toy layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#eq-toy-recurrence) of the DATA 471 notes on the first $10$ days, and the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) $\loss = \hidvalof{10,1}$, the first coordinate of the last state. [Example 2](#exm-bptt-gradient-check) checked the recursion of [Theorem 2](#thm-bptt) on a random layer with three steps. This example runs the whole [algorithm](https://morrison-lab.github.io/mcs/chapters/expressions-algorithms.html#def-algorithm) of [Definition 1](#def-bptt) on real returns, over ten steps. Compute $\derivf{\loss}{\hidwt}$ by BPTT, and compare it with a central finite difference in each of the four entries of $\hidwt$.
>
> ``` python
> def last_state(z, W_h, w_x):
>     return rnn_run(z, W_h, w_x)[-1]
>
> def bptt_grad(z, W_h, w_x):
>     states = rnn_run(z, W_h, w_x)
>     prev = np.vstack([np.zeros(2), states[:-1]])   # h_{t-1} for each t
>     dL_dh = np.array([1.0, 0.0])                   # L = first coordinate of h_T
>     grad = np.zeros_like(W_h)
>     for t in range(len(z) - 1, -1, -1):
>         g = (1 - states[t] ** 2) * dL_dh           # g_t = D_t dL/dh_t
>         grad += np.outer(g, prev[t])               # one outer product per step
>         dL_dh = W_h.T @ g                          # dL/dh_{t-1}
>     return grad
>
> grad_bptt = bptt_grad(z_py[:10], W_h, w_x)
> grad_fd = np.zeros((2, 2))
> for i in range(2):
>     for j in range(2):
>         E_ij = np.zeros((2, 2))
>         E_ij[i, j] = 1e-6
>         grad_fd[i, j] = (last_state(z_py[:10], W_h + E_ij, w_x)[0]
>                          - last_state(z_py[:10], W_h - E_ij, w_x)[0]) / 2e-6
> print(grad_bptt.round(5))
> ```
>
>     [[ 0.39435 -0.19094]
>      [-0.13778 -0.01775]]
>
> ``` python
> bptt_fd_gap = np.abs(grad_bptt - grad_fd).max()
> print(bptt_fd_gap)
> ```
>
>     2.60640849181204e-11
>
> The two methods agree to 3e-11. BPTT needed one backward pass, whereas the finite differences needed two extra forward passes for each of the four entries of $\hidwt$.

> **NOTE:**
>
> **Definition 2 (Truncated backpropagation through time)** **Truncated backpropagation through time** (truncated BPTT) with truncation length $k \in \set{1, \dots, T}$ is [BPTT](#def-bptt) whose backward pass stops after $k$ steps [\[8\]](#ref-williams1990efficient). For a [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) $\loss$ that depends on a tanh [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) only through the last state $\vhidval_T$, it keeps the last $k$ terms of the [sum](https://morrison-lab.github.io/mds/algebra-sums.html#def-summation) in [Theorem 2](#thm-bptt), and uses
>
> $$\sum_{t=T-k+1}^{T} \oprod{\vg_t}{\vhidval_{t-1}} \tag{11}$$
>
> in place of $\derivf{\loss}{\hidwt}$.

> **NOTE:**
>
> **Example 4 (Truncating BPTT on the stock-market returns)**
>
> Take the [toy layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#eq-toy-recurrence) of the DATA 471 notes on the first $30$ days, and the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) $\loss = \hidvalof{30,1}$, the first coordinate of the last state. Compute [Equation 11](#eq-truncated-bptt) by [truncated BPTT](#def-truncated-bptt) for several truncation lengths $k$, and compare each result with the full [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) $\derivf{\loss}{\hidwt}$ that [BPTT](#def-bptt) computes, as in [Example 3](#exm-bptt).
>
> Show code
>
> ``` python
> z_month = z_py[:30]
> states = rnn_run(z_month, W_h, w_x)
> n_steps = len(z_month)
> prev = np.vstack([np.zeros(2), states[:-1]])   # h_{t-1} for each t
> grad_full = bptt_grad(z_month, W_h, w_x)
>
> w_h_norm = np.linalg.norm(W_h, 2)             # the 2-norm of W_h
> k_values = [1, 2, 3, 5, 10, 30]
> max_difference = {}
> for k in k_values:
>     dl_dh = np.array([1.0, 0.0])               # L = first coordinate of h_T
>     grad = np.zeros((2, 2))
>     for t in range(n_steps - 1, n_steps - 1 - k, -1):   # the last k steps only
>         g = (1 - states[t] ** 2) * dl_dh
>         grad += np.outer(g, prev[t])
>         dl_dh = W_h.T @ g
>     max_difference[str(k)] = np.abs(grad - grad_full).max()
>     print(k, f"{max_difference[str(k)]:.1e}", f"{w_h_norm ** k:.1e}")
> ```
>
>     1 9.9e-02 7.2e-01
>     2 2.0e-02 5.2e-01
>     3 3.3e-03 3.8e-01
>     5 7.1e-04 2.0e-01
>     10 6.4e-05 3.9e-02
>     30 0.0e+00 5.9e-05
>
> The largest [absolute difference](https://morrison-lab.github.io/mds/algebra-basics.html#def-absolute-value) in an entry falls from 0.099 at $k = 1$ to 6.4e-05 at $k = 10$, and it is 0 at $k = 30$, where [truncated BPTT](#def-truncated-bptt) computes the full [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient). The dropped term for step $t \le T - k$ passes the gradient back through $m = T - t \ge k$ steps of the recurrence, and by [Theorem 1](#thm-jacobian-bound) the [Jacobian matrix](https://morrison-lab.github.io/vcods/vector-calculus-derivative-rules.html#def-jacobian-matrix) of those $m$ steps has [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) at most $\norm{\hidwt}^m$, where here $\norm{\hidwt} = 0.72$. Since $\norm{\hidwt} < 1$, the dropped terms add up to at most $c\, \norm{\hidwt}^k$ for a number $c$ that does not depend on $k$, so the difference goes to $0$ at least geometrically in $k$. That bound holds whatever the [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input). On these returns, each printed difference is also smaller than $\norm{\hidwt}^k$, which the third column prints.

> **NOTE:**
>
> *Remark 1* (Truncated BPTT on long sequences). [BPTT](#def-bptt) stores every state of the forward pass, so the computer memory it needs grows with the length $T$ of the [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence). [Truncated BPTT](#def-truncated-bptt) needs the states of only the last $k$ steps for each [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient), so a long sequence can be split into chunks of $k$ steps. The forward pass carries the state from one chunk into the next, and the backward pass stays inside each chunk [\[8\]](#ref-williams1990efficient). The price is that a gradient computed this way cannot reach an [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) more than $k$ steps before the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function), so [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) a [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) with it gets no gradient signal from a dependency longer than $k$ steps.

> **NOTE:**
>
> *Remark 2* (Repairs for exploding gradients). When the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) explodes, [gradient clipping](../chapters/training-deep-networks.llms.md#def-gradient-clipping) rescales it before the update. Clipping does not help a [vanishing gradient](../chapters/backpropagation.llms.md#def-vanishing-gradient), which is too small to rescale usefully. Initializing $\hidwt$ near an orthogonal matrix keeps $\norm{\hidwt}$ near $1$ at the start of training, as the initializations of [Training Deep Networks](../chapters/training-deep-networks.llms.md#def-he-initialization) do for [fully connected layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-fully-connected). The more lasting fix changed the architecture, as the next section describes.

# 5 Deep recurrent networks

The examples in this section build on the [toy recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#eq-toy-recurrence) of the DATA 471 notes, whose code opens the [section on backpropagation through time](#backpropagation-through-time). Some of them also use a second [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer), which reads the toy [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer)’s [states](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) $\vhidval_t$. Its own state $\vhidval_t^{(2)}$ holds two numbers, starts from $\vhidval_0^{(2)} = \vzero$, and is updated each day by

$$\vhidval_t^{(2)} = \tanhf{\matr{V}_h \vhidval_{t-1}^{(2)} + \matr{V}_x \vhidval_t}, \qquad \matr{V}_h = \begin{bmatrix} 0.4 & 0.2 \\ -0.3 & 0.5 \end{bmatrix}, \quad \matr{V}_x = \begin{bmatrix} 0.8 & -0.6 \\ 0.5 & 0.7 \end{bmatrix}. \tag{12}$$

The two layers together form a [stacked recurrent network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stacked-rnn). These [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) are chosen for illustration; none has been [fitted](https://morrison-lab.github.io/lds/chapters/first-model.html#def-fitted-model).

Code: the second layer’s weights

``` python
v_h = np.array([[0.4, 0.2], [-0.3, 0.5]])
v_x = np.array([[0.8, -0.6], [0.5, 0.7]])
print(v_h, v_x, sep="\n")
```

    [[ 0.4  0.2]
     [-0.3  0.5]]
    [[ 0.8 -0.6]
     [ 0.5  0.7]]

> **NOTE:**
>
> **Exercise 16 (Other places to add depth)** A [stacked recurrent network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stacked-rnn) adds [depth](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) by putting whole [recurrent layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) on top of one another. Inside one time step, a [recurrent neural network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-rnn) with a single recurrent layer is shallow: each [map](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) on the way from the [input](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature-vector) $\vx_t$ to the [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) is a single [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) of [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter).
>
> > **TIP:**
> >
> > Follow one step of the [recurrent layer’s update](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#eq-recurrent-layer) from $\vx_t$ to the [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction), and list each [map](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) along the way.
>
> Name three [maps](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) in one time step of a [recurrent neural network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-rnn), from $\vx_t$ to the [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction), that could each be given [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer).

> **NOTE:**
>
> *Solution 16*. One time step passes through three [maps](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function), and each can be given [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) [\[9, Sec. 3.2\]](#ref-pascanu2014construct).
>
> The first place is before the recurrence. A [feedforward network](../chapters/feedforward-networks.llms.md#def-feedforward-network) with hidden layers can turn $\vx_t$ into new [features](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature) before the [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) reads them.
>
> The second place is the update itself. The step from $\vhidval_{t-1}$ and $\vx_t$ to $\vhidval_t$ can pass through hidden layers, so the [state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) goes through several nonlinear [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) from one time step to the next.
>
> The third place is after the recurrence. The [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) can be read from $\vhidval_t$ through hidden layers, instead of through the single layer $g(\matr{U}\vhidval_t)$ of the [recurrent layer’s definition](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer).

> **NOTE:**
>
> **Definition 3 (Deep input-to-hidden function (deep input))** A [recurrent neural network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-rnn) has a **deep input-to-hidden function**, or a **deep input**, when it passes each [input](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-feature-vector) $\vx_t$ through one or more [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer), which together form a [map](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) $\phi$, and feeds the [sequence](https://morrison-lab.github.io/mcs/chapters/functions.html#def-sequence)
>
> $$\phi\paren{\vx_1}, \dots, \phi\paren{\vx_T} \tag{13}$$
>
> to a [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) in place of $\vx_1, \dots, \vx_T$. The recurrent layer reads the output of the last of these hidden layers, and the same $\phi$ is used at every step. Pascanu et al. describe this deep input-to-hidden function without a formal definition [\[9, Sec. 3.2.1\]](#ref-pascanu2014construct).

> **NOTE:**
>
> **Example 5 (A deep input on the stock-market returns)**
>
> Take $\phi\paren{z_t} = \tanhf{\vw_x z_t}$, one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) of two [units](../chapters/feedforward-networks.llms.md#def-unit) with the [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) $\vw_x$ of the [toy layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#eq-toy-recurrence). Feed $\phi\paren{z_1}, \dots, \phi\paren{z_{30}}$ to the second [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer), [Equation 12](#eq-toy-second-layer), in place of the toy layer’s [states](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state). The result is a [recurrent neural network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-rnn) with a [deep input](#def-deep-input). Run it over the first $30$ days, and compare $\phi\paren{z_t}$ with the toy layer run with $\hidwt = \matr{0}$.
>
> Show code
>
> ``` python
> # phi(z_t) for each of the 30 days, one row per day
> phi = np.tanh(np.outer(z_py[:30], w_x))
>
> # the second layer reads phi(z_t) in place of the toy layer's states
> s = np.zeros(2)
> for u_t in phi:
>     s = np.tanh(v_h @ s + v_x @ u_t)
> deep_input_state = s
>
> # phi is the toy layer with its recurrent weights set to zero
> no_memory = rnn_run(z_py[:30], np.zeros((2, 2)), w_x)
> same_as_no_memory = bool(np.allclose(phi, no_memory))
> print(deep_input_state.round(3), same_as_no_memory)
> ```
>
>     [-0.443  0.398] True
>
> The [state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) on day $30$ is $(-0.443, 0.398)$. The comparison prints True: $\phi$ is the toy layer with no [memory](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state), so this [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) is the two-layer [stacked recurrent network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stacked-rnn) of [Equation 12](#eq-toy-second-layer) with $\hidwt = \matr{0}$ in its first layer. Each day’s $\phi\paren{z_t}$ depends on $z_t$ alone, and only the second layer carries information from one day to the next.

> **NOTE:**
>
> **Definition 4 (Deep-transition recurrent network (DT-RNN))** A **deep-transition recurrent network** (**DT-RNN**) [\[9, Sec. 3.3.1\]](#ref-pascanu2014construct) updates its [state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) by
>
> $$\vhidval_t = \psi\paren{\begin{bmatrix} \vhidval_{t-1} \\ \vx_t \end{bmatrix}},
>   \qquad \vhidval_0 = \vzero, \tag{14}$$
>
> where $\psi$ is a [feedforward network](../chapters/feedforward-networks.llms.md#def-feedforward-network) with at least one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer), in place of the single [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) of the [recurrent layer’s update](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#eq-recurrent-layer). The same $\psi$ is used at every step.

> **NOTE:**
>
> **Example 6 (A deep transition on the stock-market returns)**
>
> Take the [feedforward network](../chapters/feedforward-networks.llms.md#def-feedforward-network)
>
> $$\psi\paren{\begin{bmatrix} \vhidval \\ z \end{bmatrix}} = \tanhf{\matr{V}_x \tanhf{\hidwt \vhidval + \vw_x z}}, \tag{15}$$
>
> whose [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) is the update of the [toy layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#eq-toy-recurrence), and whose [output layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-output-layer) uses $\matr{V}_x$ from [Equation 12](#eq-toy-second-layer). Run the [deep-transition recurrent network](#def-deep-transition-rnn) of [Equation 14](#eq-deep-transition-rnn) with this $\psi$ over the first $30$ days, and count its [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter).
>
> Show code
>
> ``` python
> h = np.zeros(2)
> for z_t in z_py[:30]:
>     m = np.tanh(W_h @ h + w_x * z_t)   # the hidden layer of psi
>     h = np.tanh(v_x @ m)               # its output layer gives the new state
> dt_state = h
>
> n_dt = W_h.size + w_x.size + v_x.size
> print(n_dt, dt_state.round(3))
> ```
>
>     10 [-0.225 -0.377]
>
> The [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) has 10 weights, and its [state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) on day $30$ is $\vhidval_{30} = (-0.225, -0.377)$. It keeps one state, and that state passes through two $\tanh$ [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) from one day to the next, so the path from $\vhidval_1$ to $\vhidval_{30}$ crosses 58 $\tanh$ layers instead of the 29 of the toy layer. A longer path can make long dependencies harder to learn [\[9, Sec. 3.2.3\]](#ref-pascanu2014construct).

> **NOTE:**
>
> **Definition 5 (Deep-output recurrent network (DO-RNN))** A **deep-output recurrent network** (**DO-RNN**) reads its [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) at step $t$ from the [state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) $\vhidval_t$ of a [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer) as
>
> $$\predval_t = \chi\paren{\vhidval_t}, \tag{16}$$
>
> where $\chi$ is a [feedforward network](../chapters/feedforward-networks.llms.md#def-feedforward-network) with at least one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer), in place of the single [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) $g(\matr{U}\vhidval_t)$ [\[9, Sec. 3.3.2\]](#ref-pascanu2014construct).

> **NOTE:**
>
> **Example 7 (A deep output on the stock-market returns)**
>
> Read a [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) from each [state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) $\vhidval_t$ of the [toy layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#eq-toy-recurrence) through
>
> $$\chi\paren{\vhidval} = \dprod{\vw_y}{\tanhf{\matr{V}_x \vhidval}},
>   \qquad \vw_y = \begin{bmatrix} 1 \\ -1 \end{bmatrix}, \tag{17}$$
>
> a [feedforward network](../chapters/feedforward-networks.llms.md#def-feedforward-network) with one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) and a linear output. These [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) are chosen for illustration; none has been [fitted](https://morrison-lab.github.io/lds/chapters/first-model.html#def-fitted-model). Compute the predictions $\predval_1, \predval_2, \predval_3$ of the [deep-output recurrent network](#def-deep-output-rnn).
>
> Show code
>
> ``` python
> w_y = np.array([1.0, -1.0])
> states_3 = rnn_run(z_py[:3], W_h, w_x)
> hidden = np.tanh(states_3 @ v_x.T)     # the hidden layer of chi, one row per day
> deep_output = hidden @ w_y             # its linear output layer
> print(deep_output.round(3))
> ```
>
>     [ 0.593  0.627 -0.315]
>
> The predictions for the first three days are 0.593, 0.627 and -0.315. The recurrence is that of the toy [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer), so the states are those of the [DATA 471 notes’ hand computation](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#sol-recurrence-by-hand). Only the [map](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) from each state to its prediction has a hidden layer.

> **NOTE:**
>
> *Remark 3* (Names for deep recurrent networks). Pascanu et al. [\[9\]](#ref-pascanu2014construct) call the [stacked recurrent network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stacked-rnn) and the [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) of [Definition 4](#def-deep-transition-rnn) and [Definition 5](#def-deep-output-rnn) [deep](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-depth) [RNNs](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-rnn), and call one with both a deep transition and a deep output a DOT-RNN [\[9, Sec. 3.2.3\]](#ref-pascanu2014construct). Their sense of deep is wider than the linked one: they count a [map](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) with a single [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) as deep, while the DATA 471 notes call a whole network deep only when it has more than one hidden layer. Graves et al. [\[10\]](#ref-graves2013speech) use the name deep RNN for the stacked network alone. Stacking and a deep transition combine: each [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) of a stacked network can itself have a deep transition [\[9, Sec. 3.2.4\]](#ref-pascanu2014construct).

# 6 Gated layers

## 6.1 An LSTM

> **NOTE:**
>
> **Exercise 17 (An LSTM reading pixels)** `make_reader(nn.LSTM, 1)` reads the pixels with an [LSTM](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-lstm) layer instead, with no clipping. Trained for 20 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch), does it classify more test digits correctly than the pixel reader of [Solution 5](#sol-clipped)?

> **NOTE:**
>
> *Solution 17*.
>
> Show code
>
> ``` python
> pixel_lstm = make_reader(nn.LSTM, 1)
> lstm_norms = train(pixel_lstm, n_epochs=20)
> lstm_acc = accuracy(pixel_lstm)
> print(lstm_acc, max(lstm_norms))
> ```
>
>     0.8291457295417786 10.462657928466797
>
> Yes. The [LSTM](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-lstm) classifies 82.9% of the test digits correctly, against 64.5% for the clipped pixel reader. Its [cell state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-lstm) $\vecf{c}_t$ changes only by the [gates’](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-gate) products and sums, with no squashing activation between one step and the next. So a [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) can pass back along the cell state through many steps when the [forget gate](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-lstm) stays near 1 [\[11, Sec. 10.10.1\]](#ref-goodfellow2016deep). The LSTM’s largest gradient [norm](https://morrison-lab.github.io/lads/linear-algebra-inner-products.html#def-norm) during training was 10.5, smaller than the largest norm of the pixel reader of [Solution 3](#sol-pixels), 96.

## 6.2 Two gates instead of three

> **NOTE:**
>
> **Definition 6 (Gated recurrent unit (GRU))**
>
> A **gated recurrent unit** (GRU) layer keeps only a [hidden state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state) $\vhidval_t \in \reals^{H}$, with no separate [cell state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-lstm), and two [gates](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-gate) [\[12\]](#ref-cho2014gru). In the form PyTorch computes [\[13\]](#ref-pytorch_gru),
>
> $$\begin{aligned}
> \vupdategate_t &= \sigmoidf{\gateinwt{\updategate} \vx_t + \gatehidwt{\updategate} \vhidval_{t-1} + \gatebias{\updategate}}, &&\text{(update gate)} \\
> \vresetgate_t &= \sigmoidf{\gateinwt{\resetgate} \vx_t + \gatehidwt{\resetgate} \vhidval_{t-1} + \gatebias{\resetgate}}, &&\text{(reset gate)} \\
> \vcandval_t &= \tanhf{\gateinwt{\candval} \vx_t + \gatebias{\candval} + \vresetgate_t \odot \paren{\gatehidwt{\candval} \vhidval_{t-1} + \vecf{c}_u}}, &&\text{(candidate)} \\
> \vhidval_t &= \vupdategate_t \odot \vhidval_{t-1} + \paren{1 - \vupdategate_t} \odot \vcandval_t.
> \end{aligned} \tag{18}$$
>
> Here $\vecf{c}_u$ is a second bias vector, and PyTorch also adds one to $\gatehidwt{\updategate} \vhidval_{t-1}$ and to $\gatehidwt{\resetgate} \vhidval_{t-1}$. Cho et al. [\[12\]](#ref-cho2014gru) apply the reset gate before the matrix, writing $\gatehidwt{\candval} \paren{\vresetgate_t \odot \vhidval_{t-1}}$ in the candidate, and also put $\vupdategate_t$ on the old [state](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-hidden-state). Chung et al. [\[14\]](#ref-chung2014empirical) and the [DATA 471 notes](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#rem-gru) put $1 - \vupdategate_t$ on the old state instead, which swaps the meaning of $\vupdategate_t$ near 0 and near 1.

> **NOTE:**
>
> **Example 8 (Parameters of `nn.GRU` and `nn.LSTM`)**
>
> Show code
>
> ``` python
> def n_params(net):
>     return sum(p.numel() for p in net.parameters())
>
>
> gru_count = n_params(nn.GRU(1, 32))
> lstm_count = n_params(nn.LSTM(1, 32))
> print(gru_count, lstm_count)
> ```
>
>     3360 4480
>
> A [GRU](#def-gru) layer has three blocks of weights, for $\vecf{z}_t$, $\vecf{r}_t$ and $\vecf{u}_t$, where an [LSTM](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-lstm) layer has four. PyTorch gives each block two bias vectors, one added to $\matr{W} \vx_t$ and one to $\matr{U} \vhidval_{t-1}$ [\[13\]](#ref-pytorch_gru). So `nn.GRU(1, 32)` has $3 \times 32 \times (1 + 32 + 2) = 3360$ [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), and `nn.LSTM(1, 32)` has $4 \times 32 \times (1 + 32 + 2) = 4480$.

## 6.3 Comparing the readers

> **NOTE:**
>
> **Exercise 18 (A GRU reading pixels)** Train `make_reader(nn.GRU, 1)` for 20 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch). Does the [GRU](#def-gru) reader classify more test digits correctly than the [LSTM](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-lstm) reader of [Solution 17](#sol-lstm-pixels)?

> **NOTE:**
>
> *Solution 18*.
>
> Show code
>
> ``` python
> pixel_gru = make_reader(nn.GRU, 1)
> _ = train(pixel_gru, n_epochs=20)
> gru_acc = accuracy(pixel_gru)
> print(gru_acc)
> ```
>
>     0.839195966720581
>
> Show code
>
> ``` python
> gap_digits = round(abs(gru_acc - lstm_acc) * len(y_test))
> ```
>
> Show code
>
> ``` python
> # One run can favor either reader, so compare them on several initializations.
> # The two runs above used seed 1, so train only seeds 2 and 3 here.
> gated_rows = [
>     {"seed": 1, "layer": "LSTM", "accuracy": lstm_acc},
>     {"seed": 1, "layer": "GRU", "accuracy": gru_acc},
> ]
> for seed in [2, 3]:
>     for layer in [nn.LSTM, nn.GRU]:
>         net = make_reader(layer, 1, seed=seed)
>         _ = train(net, n_epochs=20)
>         gated_rows.append({"seed": seed, "layer": layer.__name__, "accuracy": accuracy(net)})
> gated_runs = pd.DataFrame(gated_rows).pivot(index="seed", columns="layer", values="accuracy")
> n_gru_ahead = int((gated_runs["GRU"] > gated_runs["LSTM"]).sum())
> print(gated_runs.round(3))
> ```
>
>     layer    GRU   LSTM
>     seed               
>     1      0.839  0.829
>     2      0.908  0.866
>     3      0.804  0.779
>
> | [Layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) reading the pixels | [Gradient clipping](../chapters/training-deep-networks.llms.md#def-gradient-clipping) | [Test](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-test-set) [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) |
> |:---|:---|---:|
> | `nn.RNN` | None | 61.3% |
> | `nn.RNN` | To 1 | 64.5% |
> | `nn.LSTM` | None | 82.9% |
> | `nn.GRU` | None | 83.9% |
>
> The [GRU](#def-gru) reader classifies 83.9% of the test digits correctly, 1.0 percentage points above the [LSTM](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-lstm) reader, with 75% as many [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) in its [recurrent layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-recurrent-layer). So in this run, yes: the two readers differ by 6 of the 597 test digits. Over initialization [random seeds](https://morrison-lab.github.io/sds/model-validation.html#def-random-seed) 1 to 3, the GRU reader is ahead on 3 of the 3, with mean accuracy 85.0% against 82.5% for the LSTM reader. Three runs are too few to settle which layer is better, and [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) results differ between computers. In the table’s runs, both gated readers beat the plain recurrent readers. On other tasks, Chung et al. [\[14\]](#ref-chung2014empirical) found neither gated layer consistently better than the other.

> **NOTE:**
>
> Two common designs join a pair of recurrent networks. A bidirectional network reads the input forward and backward. An encoder-decoder network reads one sequence and writes another, such as its translation.
>
> - The [DATA 471 notes](https://morrison-lab.github.io/lds/) define the [bidirectional recurrent network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-bidirectional-rnn), which reads a sequence in both directions.
> - Zhang et al. [\[15, Secs. 10.4, 10.6, 10.7\]](#ref-zhang2023dive) cover [bidirectional networks](https://d2l.ai/chapter_recurrent-modern/bi-rnn.html), the [encoder-decoder architecture](https://d2l.ai/chapter_recurrent-modern/encoder-decoder.html), and [machine translation](https://d2l.ai/chapter_recurrent-modern/seq2seq.html) with one.
> - *Deep Learning* covers [both designs](https://www.deeplearningbook.org/contents/rnn.html) [\[11, Secs. 10.3, 10.4\]](#ref-goodfellow2016deep).

# 7 Symbols as vectors

## 7.1 A one-hot vector times a matrix

> **NOTE:**
>
> **Exercise 19 (Multiplying a one-hot vector by a matrix)** A network that reads text needs each character as a vector. Number the 26 lowercase letters and the space from 0 to 26, so `"c"` is 2. Count vector entries and matrix rows from 0 as well. Let $\vecf{e}_2 \in \{0, 1\}^{27}$ be the [one-hot encoding](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-one-hot-encoding) of `"c"`, and let $\matr{E}$ be the $27 \times 4$ matrix printed below. What is $\tp{\vecf{e}_2} \matr{E}$?
>
> Show code
>
> ``` python
> alphabet = "abcdefghijklmnopqrstuvwxyz "
> _ = torch.manual_seed(2)
> E = torch.randn(len(alphabet), 4).round(decimals=2)
> print(E[:4])
> ```
>
>     tensor([[-1.0400,  0.9200, -1.3000, -1.1100],
>             [-1.2200,  1.1700, -1.0600, -0.1200],
>             [-0.9100,  0.3500, -0.5700, -0.2400],
>             [ 1.0100, -0.7500, -0.2200, -0.4300]])

> **NOTE:**
>
> *Solution 19*.
>
> Show code
>
> ``` python
> one_hot_c = nn.functional.one_hot(torch.tensor(alphabet.index("c")), len(alphabet)).float()
> product = one_hot_c @ E
> print(product, E[2], torch.equal(product, E[2]))
> ```
>
>     tensor([-0.9100,  0.3500, -0.5700, -0.2400]) tensor([-0.9100,  0.3500, -0.5700, -0.2400]) True
>
> Entry $j$ of $\tp{\vecf{e}_2} \matr{E}$ is $\sum_i (\vecf{e}_2)_i \matr{E}_{ij} = \matr{E}_{2j}$, since $(\vecf{e}_2)_i$ is 1 for $i = 2$ and 0 for every other $i$. So the product is row 2 of $\matr{E}$, the third row printed above. Multiplying by a [one-hot encoding](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-one-hot-encoding) only looks up a row. A network can skip multiplying by the 26 zeros and read the row directly.

> **NOTE:**
>
> **Definition 7 (Embedding layer)** An **embedding layer** maps each of $K$ symbols, such as characters or words, to a vector in $\reals^d$. Symbol $k$ maps to row $k$ of a $K \times d$ matrix $\matr{E}$ of [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), learned with the rest of the network [\[11, Sec. 12.4.2\]](#ref-goodfellow2016deep). Row $k$ is the vector that represents symbol $k$. The layer equals a linear layer with no bias applied to the [one-hot encoding](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-one-hot-encoding) of the symbol, computed by looking up the row.

> **NOTE:**
>
> **Example 9 (`nn.Embedding`)**
>
> Show code
>
> ``` python
> embed = nn.Embedding(len(alphabet), 4)
> word = torch.tensor([alphabet.index(ch) for ch in "deep"])
> vectors = embed(word)
> same_rows = torch.equal(vectors, embed.weight[word])
> print(word, vectors.shape, same_rows)
> ```
>
>     tensor([ 3,  4,  4, 15]) torch.Size([4, 4]) True
>
> `nn.Embedding(27, 4)` is an [embedding layer](#def-embedding) for the 27 characters, with a $27 \times 4$ matrix `weight` [\[16\]](#ref-pytorch_embedding). It takes a [tensor](../chapters/pytorch-basics.llms.md#def-tensor) of whole-number indices, here the indices of the letters of `"deep"`, and returns one row of `weight` for each. For the 4 letters the result has [shape](../chapters/pytorch-basics.llms.md#def-shape) $4 \times 4$. The two `"e"`s get the same vector. The returned rows equal the rows of `embed.weight` at those indices.

> **NOTE:**
>
> - Zhang et al. [\[15, Secs. 15.1, 15.4, 15.5, 15.7\]](#ref-zhang2023dive) train [word2vec](https://d2l.ai/chapter_natural-language-processing-pretraining/word2vec-pretraining.html), explain [GloVe](https://d2l.ai/chapter_natural-language-processing-pretraining/glove.html), and [compare words](https://d2l.ai/chapter_natural-language-processing-pretraining/similarity-analogy.html) with pretrained GloVe vectors.
> - [CS224N](https://web.stanford.edu/class/cs224n/)’s second lecture covers word vectors, with two sets of notes [\[17\]](#ref-yang2026cs224n).

## 7.2 Further reading

> **NOTE:**
>
> - Zhang et al. [\[15\]](#ref-zhang2023dive) cover [recurrent networks](https://d2l.ai/chapter_recurrent-neural-networks/index.html) in chapter 9 and [gated and deep ones](https://d2l.ai/chapter_recurrent-modern/index.html) in chapter 10.
> - [CS231n](https://cs231n.stanford.edu/schedule.html) covers recurrent networks and image captioning in lecture 7 [\[18, lecture 7\]](#ref-adeli2026cs231n).
> - *Deep Learning*’s [chapter 10](https://www.deeplearningbook.org/contents/rnn.html) covers recurrent networks, LSTMs, and [gradient clipping](../chapters/training-deep-networks.llms.md#def-gradient-clipping) [\[11, Ch. 10\]](#ref-goodfellow2016deep).
> - Cho et al. [\[12\]](#ref-cho2014gru) introduced the [GRU](#def-gru).
> - Chung et al. [\[14\]](#ref-chung2014empirical) compared the GRU with the LSTM.

# 8 References

\[1\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[2\]

PyTorch Contributors, “Torch.nn.RNN.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html>

\[3\]

PyTorch Contributors, “Torch.nn.utils.clip_grad_norm\_.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html>

\[4\]

G. James, D. Witten, T. Hastie, R. Tibshirani, and J. Taylor, *An introduction to statistical learning: With applications in Python*. Springer, 2023. doi: [10.1007/978-3-031-38747-0](https://doi.org/10.1007/978-3-031-38747-0).

\[5\]

Y. Bengio, P. Simard, and P. Frasconi, “Learning long-term dependencies with gradient descent is difficult,” *IEEE Transactions on Neural Networks*, vol. 5, no. 2, pp. 157–166, 1994, doi: [10.1109/72.279181](https://doi.org/10.1109/72.279181).

\[6\]

R. Pascanu, T. Mikolov, and Y. Bengio, “On the difficulty of training recurrent neural networks,” in *Proceedings of the 30th international conference on machine learning*, 2013, pp. 1310–1318. Available: <https://arxiv.org/abs/1211.5063>

\[7\]

Wikipedia contributors, “Backpropagation through time — Wikipedia, the free encyclopedia.” 2026. Available: <https://en.wikipedia.org/wiki/Backpropagation_through_time>

\[8\]

R. J. Williams and J. Peng, “An efficient gradient-based algorithm for on-line training of recurrent network trajectories,” *Neural Computation*, vol. 2, no. 4, pp. 490–501, 1990, doi: [10.1162/neco.1990.2.4.490](https://doi.org/10.1162/neco.1990.2.4.490).

\[9\]

R. Pascanu, C. Gulcehre, K. Cho, and Y. Bengio, “How to construct deep recurrent neural networks,” in *International conference on learning representations*, 2014. Available: <https://arxiv.org/abs/1312.6026>

\[10\]

A. Graves, A. Mohamed, and G. Hinton, “Speech recognition with deep recurrent neural networks,” in *2013 IEEE international conference on acoustics, speech and signal processing*, 2013, pp. 6645–6649. doi: [10.1109/ICASSP.2013.6638947](https://doi.org/10.1109/ICASSP.2013.6638947).

\[11\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

\[12\]

K. Cho *et al.*, “Learning phrase representations using RNN encoder–decoder for statistical machine translation,” in *Proceedings of the 2014 conference on empirical methods in natural language processing*, 2014, pp. 1724–1734. doi: [10.3115/v1/D14-1179](https://doi.org/10.3115/v1/D14-1179).

\[13\]

PyTorch Contributors, “Torch.nn.GRU.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html>

\[14\]

J. Chung, C. Gulcehre, K. Cho, and Y. Bengio, “Empirical evaluation of gated recurrent neural networks on sequence modeling.” 2014. Available: <https://arxiv.org/abs/1412.3555>

\[15\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

\[16\]

PyTorch Contributors, “Torch.nn.Embedding.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html>

\[17\]

D. Yang and Y. Choi, “CS224N: Natural language processing with deep learning, winter 2026.” Stanford University, course website, 2026. Available: <https://web.stanford.edu/class/cs224n/>

\[18\]

F.-F. Li and E. Adeli, “CS231n: Deep learning for computer vision, spring 2026.” Stanford University, course website, 2026. Available: <https://cs231n.stanford.edu/>

Back to top
