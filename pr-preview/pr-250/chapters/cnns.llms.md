# Convolutional networks

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2027-01-01

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers his module on convolutional networks. The exercises are new.

# 1 Welcome

## 1.1 Plan for this lecture

The DATA 471 notes built [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) by hand, with [padding](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-padding), [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride), [pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) and [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel). This lecture puts them to work in PyTorch:

1.  the [shapes](../chapters/pytorch-basics.llms.md#def-shape) that `nn.Conv2d` takes and returns;
2.  how much of the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) one output can see;
3.  what moving a digit by one pixel does to a [convolutional network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-cnn) and to an [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network);
4.  where well-known architectures keep their [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), and two kinds of layer that save weights;
5.  labeling every pixel of a picture, not only the picture as a whole;
6.  reusing a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) [trained](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) on one task to start another.

## 1.2 The digits as images

Show code

``` python
import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

_ = torch.manual_seed(481)
digits = pd.read_csv("data/optdigits-test.csv", header=None)
pixels = torch.tensor(digits.iloc[:, :64].to_numpy(), dtype=torch.float32) / 16
x = pixels.reshape(-1, 1, 8, 8)
y = torch.tensor(digits[64].to_numpy())
n_train = 1200
order = torch.randperm(len(x))
x_train, y_train = x[order[:n_train]], y[order[:n_train]]
x_test, y_test = x[order[n_train:]], y[order[n_train:]]
loss_fn = nn.CrossEntropyLoss()


def train(net, xs, ys, n_epochs=10, lr=0.05, batch_size=32, seed=0, params=None):
    # Minibatch SGD with momentum 0.9.
    # `params` picks the tensors to update; by default, all of them.
    if params is None:
        params = net.parameters()
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(n_epochs):
        net.train()
        shuffled = torch.randperm(len(xs), generator=generator)
        for start in range(0, len(xs), batch_size):
            batch = shuffled[start:start + batch_size]
            optimizer.zero_grad()
            loss_fn(net(xs[batch]), ys[batch]).backward()
            optimizer.step()
    return net


def accuracy(net, xs, ys):
    # Fraction of the images in `xs` that `net` classifies correctly.
    net.eval()
    with torch.no_grad():
        return (net(xs).argmax(dim=1) == ys).float().mean().item()


def make_cnn(n_classes=10, seed=1):
    # Two 3-by-3 convolutional layers, 2-by-2 max pooling, then a linear layer.
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 4 * 4, n_classes),
    )


def make_mlp(seed=1):
    # One hidden layer of 64 ReLU units, on the 64 pixels.
    torch.manual_seed(seed)
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))


def n_params(net):
    return sum(p.numel() for p in net.parameters())


print("training images:", tuple(x_train.shape))
```

    training images: (1200, 1, 8, 8)

Show code

``` python
print("test images:", tuple(x_test.shape))
```

    test images: (597, 1, 8, 8)

The exercises use the UCI optical digits [\[1\]](#ref-alpaydin1998optdigits), from the file [`data/optdigits-test.csv`](data/optdigits-test.csv), split as in the [feedforward networks chapter](../chapters/feedforward-networks.llms.md), with 1,200 training images, but keep each image as a grid: a [tensor](../chapters/pytorch-basics.llms.md#def-tensor) of [shape](../chapters/pytorch-basics.llms.md#def-shape) $1 \times 8 \times 8$, for one [channel](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) of 8 rows and 8 columns. `train()` runs minibatch stochastic [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) with [momentum](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-momentum) 0.9, [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.05 and batch size 32. `make_cnn()` builds a small convolutional network, with 3,818 [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter). `make_mlp()` builds an [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) with one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) of 64 [ReLU](../chapters/feedforward-networks.llms.md#def-relu) [units](../chapters/feedforward-networks.llms.md#def-unit), with 4,810 parameters.

> **NOTE:**
>
> Show code
>
> ``` python
> fig, axes = plt.subplots(1, 10, figsize=(8, 1.2), layout="constrained")
> for digit_class, ax in enumerate(axes):
>     ax.imshow(x_train[y_train == digit_class][0, 0], cmap="gray_r", vmin=0, vmax=1);
>     ax.set_title(str(digit_class));
>     ax.set_xticks([]);
>     ax.set_yticks([]);
> plt.show()
> ```
>
> [![Ten small grayscale images of handwritten digits in one row, one training image of each digit from 0 to 9, in order, drawn as dark ink on a white background at 8 by 8 pixel resolution.](cnns_files/figure-html/unnamed-chunk-3-1.png)](cnns_files/figure-html/unnamed-chunk-3-1.png "Figure 1: The first image of each digit in the training set. ")
>
> Figure 1: The first image of each digit in the [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set).

# 2 Convolution and pooling in PyTorch

## 2.1 The shape of the output

> **NOTE:**
>
> **Exercise 1 (The shape of a convolution’s output)** `nn.Conv2d(1, 8, 3, padding=1)` is a [convolutional layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) with 1 input [channel](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel), 8 output [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel), $3 \times 3$ [filters](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) and [padding](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-padding) 1. What [shape](../chapters/pytorch-basics.llms.md#def-shape) is its output for the first 32 training images?
>
> > **TIP:**
> >
> > The DATA 471 notes give the [output size of a convolution](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#thm-output-size).

> **NOTE:**
>
> *Solution 1*.
>
> Show code
>
> ``` python
> conv = nn.Conv2d(1, 8, 3, padding=1)
> conv_out = conv(x_train[:32])
> print("output shape:", tuple(conv_out.shape))
> ```
>
>     output shape: (32, 8, 8, 8)
>
> `conv_out` has [shape](../chapters/pytorch-basics.llms.md#def-shape) $32 \times 8 \times 8 \times 8$: 32 images, each with 8 [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) of 8 rows and 8 columns. With [padding](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-padding) 1 and [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) 1, each side is $\floor{(8 + 2 - 3) / 1} + 1 = 8$ pixels long, the same as the input’s. PyTorch orders the dimensions as images, channels, rows and columns [\[2\]](#ref-pytorch_conv2d).

## 2.2 Two kinds of pooling

> **NOTE:**
>
> **Exercise 2 (Max pooling and average pooling)** `nn.MaxPool2d(2)` and `nn.AvgPool2d(2)` are [pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer). Each turns an $8 \times 8$ [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) digit into a $4 \times 4$ image. A pixel is 0 where the paper is blank and 1 where the ink is darkest. Which of the two layers keeps the pen strokes darker?

> **NOTE:**
>
> *Solution 2*. [Max pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) does.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > one_digit = x_test[:1]
> > max_pooled = nn.MaxPool2d(2)(one_digit)
> > avg_pooled = nn.AvgPool2d(2)(one_digit)
> > n_darker = (max_pooled > avg_pooled).sum().item()
> > n_pooled = max_pooled.numel()
> >
> > panels = {
> >     "digit": one_digit,
> >     "max pooling": max_pooled,
> >     "average pooling": avg_pooled,
> > }
> > fig, axes = plt.subplots(1, 3, figsize=(6, 2.3), layout="constrained")
> > for ax, (name, image) in zip(axes, panels.items()):
> >     ax.imshow(image[0, 0], cmap="gray_r", vmin=0, vmax=1);
> >     ax.set_title(name);
> >     ax.set_xticks([]);
> >     ax.set_yticks([]);
> > plt.show()
> > ```
> >
> > [![Three grayscale images of one test digit side by side: the 8 by 8 original, its 4 by 4 max-pooled version and its 4 by 4 average-pooled version. No pixel of the average-pooled image is darker than the same pixel of the max-pooled image.](cnns_files/figure-html/unnamed-chunk-5-3.png)](cnns_files/figure-html/unnamed-chunk-5-3.png "Figure 2: One test digit before and after two kinds of pooling.")
> >
> > Figure 2: One [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) digit before and after two kinds of [pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling).
>
> The [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) of four numbers is never more than the largest of them, so no pixel is lighter after [max pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) than after [average pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling). For this digit, 11 of the 16 pixels are darker after max pooling, and the others are equal. A thin stroke covers only part of a $2 \times 2$ block. [Averaging](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) mixes the stroke with the blank pixels beside it.

## 2.3 Pooling with weights

> **NOTE:**
>
> **Exercise 3 (Average pooling as a convolution)** `nn.Conv2d(1, 1, 2, stride=2, bias=False)` is a [convolutional layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) with one $2 \times 2$ [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) that moves 2 pixels at a time. Which [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) make its output equal to that of `nn.AvgPool2d(2)`?

> **NOTE:**
>
> *Solution 3*. Each of the four [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) must be $\frac{1}{4}$. Each output of the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) is then a [sum](https://morrison-lab.github.io/mds/algebra-sums.html#def-summation) of four pixels, each times $\frac{1}{4}$. That sum is their [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean).
>
> Show code
>
> ``` python
> quarter_conv = nn.Conv2d(1, 1, 2, stride=2, bias=False)
> with torch.no_grad():
>     _ = quarter_conv.weight.fill_(1 / 4)
>     conv_pool_diff = quarter_conv(x_test) - nn.AvgPool2d(2)(x_test)
> conv_pool_gap = conv_pool_diff.abs().max().item()
> print("largest gap:", conv_pool_gap)
> ```
>
>     largest gap: 0.0
>
> The printed number is the largest gap between the outputs of the two layers on the [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) images. On one [channel](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel), [average pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) is therefore a [convolutional layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) whose weights are fixed. A layer with [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) 2 that learns its weights shrinks the image too. ResNets do most of their shrinking with such layers [\[3, Sec. 3.3\]](#ref-he2016resnet).

# 3 What one output can see

## 3.1 Two stacked layers

> **NOTE:**
>
> **Exercise 4 (What one output can see)** `two_convs` below stacks two `nn.Conv2d(1, 1, 3, padding=1)` layers. Which pixels of an $8 \times 8$ input can change the output in row 4, column 4? Count rows and columns from 0.
>
> Show code
>
> ``` python
> _ = torch.manual_seed(1)
> two_convs = nn.Sequential(
>     nn.Conv2d(1, 1, 3, padding=1),
>     nn.Conv2d(1, 1, 3, padding=1),
> )
> print(two_convs)
> ```
>
>     Sequential(
>       (0): Conv2d(1, 1, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
>       (1): Conv2d(1, 1, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
>     )

> **NOTE:**
>
> *Solution 4*.
>
> Show code
>
> ``` python
> blank = torch.zeros(1, 1, 8, 8, requires_grad=True)
> two_convs(blank)[0, 0, 4, 4].backward()
> reaches = (blank.grad[0, 0] != 0).int()
> rows_seen = reaches.any(dim=1).sum().item()
> cols_seen = reaches.any(dim=0).sum().item()
> print(reaches)
> ```
>
>     tensor([[0, 0, 0, 0, 0, 0, 0, 0],
>             [0, 0, 0, 0, 0, 0, 0, 0],
>             [0, 0, 1, 1, 1, 1, 1, 0],
>             [0, 0, 1, 1, 1, 1, 1, 0],
>             [0, 0, 1, 1, 1, 1, 1, 0],
>             [0, 0, 1, 1, 1, 1, 1, 0],
>             [0, 0, 1, 1, 1, 1, 1, 0],
>             [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)
>
> At $(4, 4)$, the second layer’s output reads a $3 \times 3$ block of the first layer’s output, rows and columns 3 to 5. Each of those 9 outputs of the first layer reads its own $3 \times 3$ block of the input, so together they read rows and columns 2 to 6. The [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of that one output with respect to the input, printed as 1 where it is not 0, is not 0 on a block of 5 rows by 5 columns. Every other pixel leaves the output unchanged.

> **NOTE:**
>
> **Definition 1 (Receptive field)** The **receptive field** of a [unit](../chapters/feedforward-networks.llms.md#def-unit) in a convolutional network is the set of input pixels whose values can change the unit’s value [\[4, Sec. 9.2\]](#ref-goodfellow2016deep).

> **NOTE:**
>
> **Example 1 (Receptive fields in `make_cnn()`)**
>
> Show code
>
> ``` python
> def field_size(layers, row, col):
>     # Rows and columns of the input that reach any channel of `layers` at (row, col),
>     # over 64 training images; one image can miss a pixel through a ReLU that is 0.
>     images = x_train[:64].clone().requires_grad_(True)
>     layers(images)[:, :, row, col].sum().backward()
>     reaches = (images.grad != 0).any(dim=0)[0]
>     return reaches.any(dim=1).sum().item(), reaches.any(dim=0).sum().item()
>
>
> conv_net = make_cnn()
> before_pool = field_size(conv_net[:4], row=4, col=4)
> after_pool = field_size(conv_net[:5], row=2, col=2)
> print("before pooling:", before_pool)
> ```
>
>     before pooling: (5, 5)
>
> Show code
>
> ``` python
> print("after pooling:", after_pool)
> ```
>
>     after pooling: (6, 6)
>
> `make_cnn()` stacks two $3 \times 3$ [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer), each followed by a [ReLU](../chapters/feedforward-networks.llms.md#def-relu), then $2 \times 2$ max [pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling). A [unit](../chapters/feedforward-networks.llms.md#def-unit) of the second [convolutional layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) has a [receptive field](#def-receptive-field) of 5 by 5 pixels. A unit after the pooling layer takes the largest of a $2 \times 2$ block of those [units](../chapters/feedforward-networks.llms.md#def-unit). Its receptive field is 6 by 6 pixels.

## 3.2 Many stacked layers

> **NOTE:**
>
> **Exercise 5 (The size of a receptive field)**
>
> Stack $L$ [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) with [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) 1, each with $k \times k$ [filters](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter). Away from the edges of the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input), the [receptive field](#def-receptive-field) of a [unit](../chapters/feedforward-networks.llms.md#def-unit) of the last layer fits in a square of pixels.
>
> How many pixels long are the sides of that square?

> **NOTE:**
>
> *Solution 5*.
>
> Let $r_\ell$ be the length of each side after $\ell$ [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer). A [unit](../chapters/feedforward-networks.llms.md#def-unit) of the first layer reads $k \times k$ pixels, so $r_1 = k$.
>
> A unit of layer $\ell$ reads a $k \times k$ block of units of layer $\ell - 1$. With [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) 1, neighboring units read squares that are 1 pixel apart. So the first of $k$ neighbors reads $r_{\ell - 1}$ columns, and each of the other $k - 1$ adds one more:
>
> $$r_\ell = r_{\ell - 1} + (k - 1).
> \tag{1}$$
>
> Apply [Equation 1](#eq-receptive-field-step) to each of the $L - 1$ layers after the first:
>
> $$\begin{aligned}
> r_L &= r_1 + (L - 1)(k - 1)
> && \text{(} L - 1 \text{ more layers)}\\
> &= 1 + (k - 1) + (L - 1)(k - 1)
> && \text{(} r_1 = k = 1 + (k - 1) \text{)}\\
> &= 1 + L(k - 1)
> && \text{(collect the terms in } k - 1 \text{)}
> \end{aligned}
> \tag{2}$$

> **NOTE:**
>
> **Theorem 1 (Each stride-1 layer adds** $k - 1$ pixels to the side of a receptive field)
>
> Stack $L$ [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) with [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) 1, each with $k \times k$ [filters](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter). Away from the edges of the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input), the [receptive field](#def-receptive-field) of a [unit](../chapters/feedforward-networks.llms.md#def-unit) of the last [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) fits in a square whose sides are $r_L$ pixels long:
>
> $$r_L = 1 + L(k - 1).
> \tag{3}$$

> **NOTE:**
>
> *Proof*. By [Solution 5](#sol-receptive-field-size).

> **NOTE:**
>
> **Example 2 (Receptive fields of one, two, and three layers)**
>
> With $3 \times 3$ [filters](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter), $k = 3$, so [Theorem 1](#thm-receptive-field-size) gives sides of $1 + 2L$ pixels: 3, 5, and 7 for one, two, and three [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer). [Figure 3](#fig-receptive-field-stacks) shows the pixels that a [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) reaches from the center output.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def pixels_seen(n_layers, side=9):
> >     # Which input pixels reach the center output of a stack of 3-by-3 layers.
> >     # Every weight is 1, so that no two paths cancel.
> >     layers = nn.Sequential(
> >         *[nn.Conv2d(1, 1, 3, padding=1, bias=False) for _ in range(n_layers)]
> >     )
> >     for layer in layers:
> >         _ = nn.init.ones_(layer.weight)
> >     image = torch.zeros(1, 1, side, side, requires_grad=True)
> >     layers(image)[0, 0, side // 2, side // 2].backward()
> >     return (image.grad[0, 0] != 0).float()
> >
> >
> > fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.5), layout="constrained")
> > for n_layers, ax in zip([1, 2, 3], axes):
> >     seen = pixels_seen(n_layers)
> >     ax.pcolormesh(seen, cmap="Blues", vmin=0, vmax=2, edgecolors="gray", linewidth=0.5);
> >     ax.plot(4.5, 4.5, "ko", markersize=4);
> >     ax.set_title(f"{n_layers} layer" + ("s" if n_layers > 1 else ""));
> >     ax.set_aspect("equal");
> >     ax.set_xticks([]);
> >     ax.set_yticks([]);
> > plt.show()
> > ```
> >
> > [![Three 9 by 9 grids of input pixels, for stacks of 1, 2, and 3 convolutional layers. The shaded pixels form a centered square 3, 5, and 7 pixels wide, and a dot marks the center pixel of each grid.](cnns_files/figure-html/unnamed-chunk-12-5.png)](cnns_files/figure-html/unnamed-chunk-12-5.png "Figure 3: The receptive field of one unit after 1, 2, and 3 convolutional layers with 3 \times 3 filters. The dot marks the position of the unit. The squares have the side lengths that Theorem 1 gives for k = 3. ")
> >
> > Figure 3: The [receptive field](#def-receptive-field) of one [unit](../chapters/feedforward-networks.llms.md#def-unit) after 1, 2, and 3 [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) with $3 \times 3$ [filters](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter). The dot marks the position of the unit. The squares have the side lengths that [Theorem 1](#thm-receptive-field-size) gives for $k = 3$.

> **NOTE:**
>
> *Remark 1* (Pooling and stride make a receptive field grow faster). [Pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) and [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) make the [receptive field](#def-receptive-field) grow faster than the squares in [Figure 3](#fig-receptive-field-stacks), since each step of a later layer then moves farther across the input [\[4, Sec. 9.2\]](#ref-goodfellow2016deep).

## 3.3 Small filters

> **NOTE:**
>
> **Exercise 6 (Two small filters or one large one)** Two stacked $3 \times 3$ [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) and one $5 \times 5$ layer have the same [receptive field](#def-receptive-field). Suppose every layer has $C$ input [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) and $C$ output channels. Which of the two designs has fewer weights, not counting biases?

> **NOTE:**
>
> *Solution 6*.
>
> A $k \times k$ layer from $C$ [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) to $C$ channels has one $k \times k \times C$ [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) per output [channel](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel), so $k^2 C^2$ weights. The two designs therefore have these numbers of weights:
>
> $$\begin{aligned}
> \text{two } 3 \times 3 \text{ layers:} && 2 \cd 3^2 C^2 &= 18 C^2\\
> \text{one } 5 \times 5 \text{ layer:} && 5^2 C^2 &= 25 C^2
> \end{aligned}
> \tag{4}$$
>
> The two small layers have fewer weights, 72% as many. They can also apply an [activation function](../chapters/feedforward-networks.llms.md#def-activation-function) between them, as `make_cnn()` does, so they can compute functions of the patch that one layer cannot. The VGG networks are built from stacks of $3 \times 3$ layers for these two reasons [\[5, Sec. 2.3\]](#ref-simonyan2015vgg).
>
> Show code
>
> ``` python
> channels = 16
> small = nn.Sequential(nn.Conv2d(channels, channels, 3), nn.Conv2d(channels, channels, 3))
> large = nn.Conv2d(channels, channels, 5)
> small_weights = sum(layer.weight.numel() for layer in small)
> large_weights = large.weight.numel()
> print("two small layers:", small_weights)
> ```
>
>     two small layers: 4608
>
> Show code
>
> ``` python
> print("one large layer:", large_weights)
> ```
>
>     one large layer: 6400
>
> For $C = 16$, PyTorch’s layers have 4,608 and 6,400 weights.

# 4 Shifted digits

## 4.1 Shifting the input of a convolution

> **NOTE:**
>
> **Exercise 7 (Moving the input of a convolution)** `shift_right()` below moves each image one pixel to the right, filling the left column with 0.
>
> Show code
>
> ``` python
> def shift_right(images):
>     # Move each image in a batch one pixel right; the left column becomes 0.
>     moved = torch.zeros_like(images)
>     moved[..., 1:] = images[..., :-1]
>     return moved
>
>
> print("top three rows:", x_test[0, 0, :3], sep="\n")
> ```
>
>     top three rows:
>     tensor([[0.0000, 0.0000, 0.4375, 0.8125, 0.1250, 0.0000, 0.0000, 0.0000],
>             [0.0000, 0.6875, 0.9375, 0.7500, 0.8125, 0.0000, 0.0000, 0.0000],
>             [0.0000, 0.7500, 0.4375, 0.0000, 1.0000, 0.2500, 0.0000, 0.0000]])
>
> Show code
>
> ``` python
> print("after the shift:", shift_right(x_test[:1])[0, 0, :3], sep="\n")
> ```
>
>     after the shift:
>     tensor([[0.0000, 0.0000, 0.0000, 0.4375, 0.8125, 0.1250, 0.0000, 0.0000],
>             [0.0000, 0.0000, 0.6875, 0.9375, 0.7500, 0.8125, 0.0000, 0.0000],
>             [0.0000, 0.0000, 0.7500, 0.4375, 0.0000, 1.0000, 0.2500, 0.0000]])
>
> Apply a [convolutional layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) to a test digit and to its shifted copy. How does the output for the shifted copy compare with the output for the original?

> **NOTE:**
>
> *Solution 7*.
>
> Show code
>
> ``` python
> digit = x_test[:1]
> with torch.no_grad():
>     out_of_shifted = conv(shift_right(digit))
>     shifted_out = shift_right(conv(digit))
> gap = (out_of_shifted - shifted_out).abs()
> gap_inside = gap[..., 1:].max().item()
> gap_first_col = gap[..., 0].max().item()
> last_col_blank = digit[..., 7].abs().max().item() == 0
> print("largest gap, columns 1 to 7:", gap_inside)
> ```
>
>     largest gap, columns 1 to 7: 0.0
>
> Show code
>
> ``` python
> print("largest gap, column 0:", round(gap_first_col, 2))
> ```
>
>     largest gap, column 0: 0.33
>
> `conv(shift_right(digit))` is `conv(digit)` shifted one pixel right. Each output pixel is the same [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) applied to the patch around it, so moving every patch moves every output. In columns 1 to 7 of every [channel](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) of `conv`, the two agree exactly. In column 0 they differ by up to 0.33. There `shift_right()` fills the shifted output with 0, while the layer applies its filter and bias to the new blank column. Column 7 agrees only because this digit’s last column is blank.

> **NOTE:**
>
> **Definition 2 (Translation equivariance)**
>
> Let $f$ be a [function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) that turns an image into an image, and let a shift $\tau$ move every pixel of an image by the same number of rows and the same number of columns. The function $f$ is **translation equivariant** if shifting its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) shifts its output by the same amount, for every image $X$ and every shift $\tau$ [\[4, Sec. 9.2\]](#ref-goodfellow2016deep):
>
> $$f(\tau(X)) = \tau(f(X)).
> \tag{5}$$

> **NOTE:**
>
> **Exercise 8 (Shifting the input of any convolution)**
>
> To leave the edges out, let an image $X$ have a pixel $X_{ij}$ for every pair of [integers](https://morrison-lab.github.io/mcs/chapters/sets.html#def-integers) $i$ and $j$. A shift $\tau$ by $s$ rows and $t$ columns gives the image with pixels $\tau(X)_{ij} = X_{i - s, j - t}$. A [convolution](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolution) with a $k \times k$ [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) $K$, [bias](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-offset) $b$, and [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) 1 gives:
>
> $$f(X)_{ij} = b + \sumto{u}{k} \sumto{v}{k} K_{uv} \, X_{i + u - 1, j + v - 1}.
> \tag{6}$$
>
> Show that $f$ is [translation equivariant](#def-equivariance).

> **NOTE:**
>
> *Solution 8*.
>
> Compare one pixel of the two images, with $f$ defined by [Equation 6](#eq-conv-all-integers):
>
> $$\begin{aligned}
> f(\tau(X))_{ij}
> &= b + \sumto{u}{k} \sumto{v}{k} K_{uv} \, \tau(X)_{i + u - 1, j + v - 1}
> && \text{(definition of } f \text{)}\\
> &= b + \sumto{u}{k} \sumto{v}{k} K_{uv} \, X_{i + u - 1 - s, j + v - 1 - t}
> && \text{(definition of } \tau \text{)}\\
> &= b + \sumto{u}{k} \sumto{v}{k} K_{uv} \, X_{(i - s) + u - 1, (j - t) + v - 1}
> && \text{(reorder)}\\
> &= f(X)_{i - s, j - t}
> && \text{(definition of } f \text{)}\\
> &= \tau(f(X))_{ij}
> && \text{(definition of } \tau \text{)}
> \end{aligned}
> \tag{7}$$
>
> The two images agree at every pixel, so $f$ is [translation equivariant](#def-equivariance).

> **NOTE:**
>
> **Theorem 2 (A convolution with stride 1 is translation equivariant)**
>
> Let $f$ be a [convolution](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolution) with [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) 1 on images with a pixel for every pair of [integers](https://morrison-lab.github.io/mcs/chapters/sets.html#def-integers). Then $f$ is [translation equivariant](#def-equivariance): for every image $X$ and every shift $\tau$,
>
> $$f(\tau(X)) = \tau(f(X)).
> \tag{8}$$

> **NOTE:**
>
> *Proof*. By [Solution 8](#sol-conv-equivariance).

> **NOTE:**
>
> *Remark 2* (Real images have edges). On an image with edges, [Equation 8](#eq-conv-equivariance) can fail for the outputs whose patch crosses an edge, as it did in column 0 of [Solution 7](#sol-shift-conv). There the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) reads [padding](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-padding) instead of pixels that moved.

> **NOTE:**
>
> **Example 3 (ReLU is equivariant)**
>
> Show code
>
> ``` python
> relu = nn.ReLU()
> with torch.no_grad():
>     maps = conv(digit)
>     shifted_maps = shift_right(maps)
>     relu_of_shifted = relu(shifted_maps)
>     relu_maps = relu(maps)
>     shifted_relu = shift_right(relu_maps)
> relu_gap = (relu_of_shifted - shifted_relu).abs().max().item()
> print("ReLU, largest gap:", relu_gap)
> ```
>
>     ReLU, largest gap: 0.0
>
> A [ReLU](../chapters/feedforward-networks.llms.md#def-relu) acts on each pixel separately, so it is [translation equivariant](#def-equivariance) with no edge effect. On the [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) of `conv` for a test digit, `relu(shift_right(maps))` and `shift_right(relu(maps))` agree exactly.

> **NOTE:**
>
> **Example 4 (Max pooling is not equivariant)** A $2 \times 2$ [max pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) layer is not translation equivariant. A shift of one input pixel is half an output pixel, and no whole-pixel shift of the [pooled](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) image matches a half-pixel shift. In [Figure 4](#fig-equivariance-pooling), shifting and then pooling gives a different image from pooling and then shifting.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > pool = nn.MaxPool2d(2)
> > pooled_digit = pool(digit)
> > moved_digit = shift_right(digit)
> > pooled_after_shift = pool(moved_digit)
> > shifted_after_pool = shift_right(pooled_digit)
> > pooled_panels = {
> >     "pool": pooled_digit,
> >     "shift, then pool": pooled_after_shift,
> >     "pool, then shift": shifted_after_pool,
> > }
> > fig, axes = plt.subplots(1, 3, figsize=(6, 2.3), layout="constrained")
> > for ax, name in zip(axes, pooled_panels):
> >     ax.imshow(pooled_panels[name][0, 0], cmap="gray_r", vmin=0, vmax=1);
> >     ax.set_title(name);
> >     ax.set_xticks([]);
> >     ax.set_yticks([]);
> > plt.show()
> > ```
> >
> > [![Three 4 by 4 grayscale images made from one test digit: the digit max-pooled, the digit shifted right and then max-pooled, and the digit max-pooled and then shifted right. The second image differs from the first and from the third.](cnns_files/figure-html/unnamed-chunk-18-7.png)](cnns_files/figure-html/unnamed-chunk-18-7.png "Figure 4: One test digit under 2 \times 2 max pooling and a shift of one pixel. The last two images differ, so max pooling is not translation equivariant.")
> >
> > Figure 4: One [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) digit under $2 \times 2$ [max pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) and a shift of one pixel. The last two images differ, so max pooling is not [translation equivariant](#def-equivariance).

## 4.2 A convolutional network and an MLP

> **NOTE:**
>
> **Exercise 9 (Shifted test digits)** Train `make_cnn()` and `make_mlp()` with `train()`. Which network loses more test [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) when every test digit is shifted one pixel right?
>
> Show code
>
> ``` python
> print(make_cnn(), make_mlp(), sep="\n")
> ```
>
>     Sequential(
>       (0): Conv2d(1, 8, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
>       (1): ReLU()
>       (2): Conv2d(8, 16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
>       (3): ReLU()
>       (4): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
>       (5): Flatten(start_dim=1, end_dim=-1)
>       (6): Linear(in_features=256, out_features=10, bias=True)
>     )
>     Sequential(
>       (0): Flatten(start_dim=1, end_dim=-1)
>       (1): Linear(in_features=64, out_features=64, bias=True)
>       (2): ReLU()
>       (3): Linear(in_features=64, out_features=10, bias=True)
>     )

> **NOTE:**
>
> *Solution 9*.
>
> Show code
>
> ``` python
> cnn = train(make_cnn(), x_train, y_train)
> mlp = train(make_mlp(), x_train, y_train)
> cnn_acc = accuracy(cnn, x_test, y_test)
> cnn_shift_acc = accuracy(cnn, shift_right(x_test), y_test)
> mlp_acc = accuracy(mlp, x_test, y_test)
> mlp_shift_acc = accuracy(mlp, shift_right(x_test), y_test)
> ```
>
> | Network | Test [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) | Shifted test accuracy |
> |:---|---:|---:|
> | Convolutional | 99.0% | 80.7% |
> | [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) | 96.1% | 44.4% |
>
> The MLP loses more: 51.8 percentage points, against 18.3 for the convolutional network. The MLP has a separate weight for each pixel. A stroke that moves to a new column meets weights trained on other strokes. The [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) are [translation equivariant](#def-equivariance). They find the same strokes one column over. The [pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) layer is not translation equivariant ([Example 3](#exm-equivariance)). The last linear layer has a separate weight for each pooled position, as the MLP has for each pixel.

# 5 Architectures

## 5.1 Four landmarks

> **NOTE:**
>
> *Remark 3* (Some convolutional networks that changed the field).
>
> - LeNet-5 read handwritten digits with three [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer), the first two each followed by subsampling, then a [fully connected](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-fully-connected) layer and an output layer [\[6, Sec. II.B\]](#ref-lecun1998gradient).
> - AlexNet won the 2012 ImageNet competition with 5 convolutional layers, [ReLU](../chapters/feedforward-networks.llms.md#def-relu) activations, [dropout](../chapters/regularization.llms.md#def-dropout) and training on GPUs [\[7, Sec. 3\]](#ref-krizhevsky2012imagenet).
> - VGG networks stacked $3 \times 3$ convolutional layers, up to 19 weight layers deep [\[5, Sec. 2.3\]](#ref-simonyan2015vgg), for the reasons in [Solution 6](#sol-two-small-filters).
> - ResNets added [residual connections](../chapters/training-deep-networks.llms.md#def-residual-connection) around pairs or triples of convolutional layers, and trained networks of more than 100 layers [\[3\]](#ref-he2016resnet). The [normalization chapter](../chapters/normalization.llms.md#rem-residual-block) used residual connections around single fully connected layers.

## 5.2 Counting parameters

> **NOTE:**
>
> **Exercise 10 (Where VGG-16 keeps its parameters)** VGG-16 reads photos of $224 \times 224$ pixels with 3 [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) [\[5, Sec. 2\]](#ref-simonyan2015vgg). Its 13 [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) have $3 \times 3$ [filters](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter), and come in groups of 2, 2, 3, 3, and 3 [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer). The layers of the five groups return 64, 128, 256, 512, and 512 channels. A [max pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) layer follows each group, and the last one returns 512 [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) of $7 \times 7$ pixels. Then come 3 [fully connected layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-fully-connected), with 4,096, 4,096, and 1,000 outputs.
>
> Show code
>
> ``` python
> def make_vgg_convs():
>     layers, n_in = [], 3
>     for width, n_convs in [(64, 2), (128, 2), (256, 3), (512, 3), (512, 3)]:
>         for _ in range(n_convs):
>             layers += [nn.Conv2d(n_in, width, 3, padding=1), nn.ReLU()]
>             n_in = width
>         layers.append(nn.MaxPool2d(2))
>     return nn.Sequential(*layers)
>
>
> # The meta device records each tensor's shape without storing its values.
> with torch.device("meta"):
>     photo = torch.empty(1, 3, 224, 224)
>     vgg_convs = make_vgg_convs()
>     vgg_maps = vgg_convs(photo)
>     vgg_dense = nn.Sequential(
>         nn.Flatten(),
>         nn.Linear(vgg_maps[0].numel(), 4096), nn.ReLU(),
>         nn.Linear(4096, 4096), nn.ReLU(),
>         nn.Linear(4096, 1000),
>     )
> print("shape after the last pooling layer:", tuple(vgg_maps.shape))
> ```
>
>     shape after the last pooling layer: (1, 512, 7, 7)
>
> Which have more [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), the convolutional layers or the fully connected ones?

> **NOTE:**
>
> *Solution 10*.
>
> Show code
>
> ``` python
> n_vgg_convs = n_params(vgg_convs)
> n_vgg_dense = n_params(vgg_dense)
> n_vgg = n_vgg_convs + n_vgg_dense
> n_vgg_first = n_params(vgg_dense[1])
> print("convolutional:", n_vgg_convs)
> ```
>
>     convolutional: 14714688
>
> Show code
>
> ``` python
> print("fully connected:", n_vgg_dense)
> ```
>
>     fully connected: 123642856
>
> Show code
>
> ``` python
> print("first fully connected:", n_vgg_first)
> ```
>
>     first fully connected: 102764544
>
> The 3 [fully connected layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-fully-connected) have more, with 123.6 million of the 138.4 million [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), or 89%. The 13 [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) share the other 14.7 million. The first [fully connected layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-fully-connected) alone has 102.8 million, because it has a separate weight for each pixel of each [feature map](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) and each of its 4,096 outputs.

## 5.3 Images of another size

> **NOTE:**
>
> **Exercise 11 (An image of another size)** `make_cnn()` was built for $8 \times 8$ images. Which of its [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) keeps it from reading a $12 \times 12$ image?

> **NOTE:**
>
> *Solution 11*. `nn.Linear`, the last [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer), does.
>
> Show code
>
> ``` python
> size_net = make_cnn()
> large_digit = nn.functional.pad(x_test[:1], (2, 2, 2, 2))
> with torch.no_grad():
>     large_maps = size_net[:5](large_digit)
>     print("input:", tuple(large_digit.shape))
>     print("feature maps:", tuple(large_maps.shape))
>     try:
>         size_net(large_digit)
>         size_error = None
>     except RuntimeError as error:
>         size_error = str(error)
> ```
>
>     input: (1, 1, 12, 12)
>     feature maps: (1, 16, 6, 6)
>
> Show code
>
> ``` python
> print("error:", size_error)
> ```
>
>     error: addmm: mat1 and mat2 shapes cannot be multiplied (1x576 and 256x10)
>
> `large_digit` is a [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) digit with a border of 2 blank pixels. The [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) and the [max pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) move the same small window over an image of any size, so they accept the larger digit and return larger [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map). `nn.Linear` has one [column of](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-column) [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) for each [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input), so it accepts only the number of inputs it was built for. A layer that turned each [feature map](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) into one number, such as its [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean), would give `nn.Linear` the same number of inputs for every image size.

> **NOTE:**
>
> **Definition 3 (Global average pooling (GAP))** **Global average pooling** (**GAP**) replaces each [feature map](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) by the [mean](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) of all its entries. It turns $C$ feature maps with any number of rows and columns into a [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) of $C$ numbers [\[8, Sec. 3.2\]](#ref-lin2014network).

> **NOTE:**
>
> **Example 5 (One network for two image sizes)**
>
> Show code
>
> ``` python
> gap_net = nn.Sequential(
>     *make_cnn()[:5],
>     nn.AdaptiveAvgPool2d(1),
>     nn.Flatten(),
>     nn.Linear(16, 10),
> )
> with torch.no_grad():
>     small_scores = gap_net(x_test[:1])
>     large_scores = gap_net(large_digit)
> print("scores, small digit:", tuple(small_scores.shape))
> ```
>
>     scores, small digit: (1, 10)
>
> Show code
>
> ``` python
> print("scores, large digit:", tuple(large_scores.shape))
> ```
>
>     scores, large digit: (1, 10)
>
> Show code
>
> ``` python
> flat_net = make_cnn()
> print("parameters, make_cnn():", n_params(flat_net))
> ```
>
>     parameters, make_cnn(): 3818
>
> Show code
>
> ``` python
> print("parameters, gap_net:", n_params(gap_net))
> ```
>
>     parameters, gap_net: 1418
>
> `gap_net` is `make_cnn()` with [global average pooling](#def-global-average-pooling) before its last [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer). PyTorch writes that [pooling](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) as `nn.AdaptiveAvgPool2d(1)`. It returns 10 scores for the $8 \times 8$ digit and for the $12 \times 12$ one. Its last layer reads 16 numbers, one for each [feature map](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map), so the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) has 1,418 [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) instead of 3,818. ResNets also put global average pooling before their one [fully connected layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-fully-connected) [\[3, Sec. 3.3\]](#ref-he2016resnet).

## 5.4 Filters of one pixel

> **NOTE:**
>
> **Exercise 12 (A filter of one pixel)** `nn.Conv2d(16, 4, 1)` is a [convolutional layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) with $1 \times 1$ [filters](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter), so each output pixel reads only one pixel of its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input). What does the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) compute at that pixel?

> **NOTE:**
>
> *Solution 12*. `nn.Conv2d(16, 4, 1)` applies one linear [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer), with 16 [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) and 4 outputs, to the pixel’s 16 [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel).
>
> Show code
>
> ``` python
> pixel_conv = nn.Conv2d(16, 4, 1)
> same_linear = nn.Linear(16, 4)
> with torch.no_grad():
>     _ = same_linear.weight.copy_(pixel_conv.weight[:, :, 0, 0])
>     _ = same_linear.bias.copy_(pixel_conv.bias)
>     maps_16 = make_cnn()[:4](x_test)
>     by_conv = pixel_conv(maps_16)
>     # nn.Linear acts on the last dimension, so move the channels there and back.
>     by_linear = same_linear(maps_16.movedim(1, -1)).movedim(-1, 1)
> one_by_one_gap = (by_conv - by_linear).abs().max().item()
> print("output shape:", tuple(by_conv.shape))
> ```
>
>     output shape: (597, 4, 8, 8)
>
> Show code
>
> ``` python
> print(f"largest gap: {one_by_one_gap:.1e}")
> ```
>
>     largest gap: 6.0e-08
>
> `same_linear` has the [weights](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) and [biases](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-offset) of `pixel_conv`. Applied to every pixel of the [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) of the [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) images, the two layers agree up to rounding error. The layer mixes the [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) at a pixel, and never mixes one pixel with its neighbors.

> **NOTE:**
>
> **Definition 4 (One-by-one convolution (**$1 \times 1$ convolution, pointwise convolution)) A **one-by-one convolution**, also called a $1 \times 1$ convolution or **pointwise convolution**, is a [convolutional layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) whose [filters](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) are one pixel high and one pixel wide. Each of its outputs is a [weighted sum](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weighted-sum) of the [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) of one pixel, plus a [bias](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-offset) if the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) has one [\[8, Sec. 3.1\]](#ref-lin2014network).

> **NOTE:**
>
> **Example 6 (Fewer channels for the costly layer)**
>
> Show code
>
> ``` python
> bottleneck = nn.Sequential(
>     nn.Conv2d(256, 64, 1, bias=False),
>     nn.Conv2d(64, 64, 3, padding=1, bias=False),
>     nn.Conv2d(64, 256, 1, bias=False),
> )
> plain_pair = nn.Sequential(
>     nn.Conv2d(256, 256, 3, padding=1, bias=False),
>     nn.Conv2d(256, 256, 3, padding=1, bias=False),
> )
> n_bottleneck, n_pair = n_params(bottleneck), n_params(plain_pair)
> print("bottleneck:", n_bottleneck)
> ```
>
>     bottleneck: 69632
>
> Show code
>
> ``` python
> print("plain pair:", n_pair)
> ```
>
>     plain pair: 1179648
>
> The deeper ResNets use blocks like `bottleneck` [\[3, Sec. 4.1\]](#ref-he2016resnet). A [one-by-one convolution](#def-one-by-one-convolution) cuts 256 [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) to 64, a $3 \times 3$ [convolutional layer](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) works on those 64, and another one-by-one convolution restores 256. `plain_pair` stacks two $3 \times 3$ [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) on all 256 channels instead. Both read and return 256 channels. Neither has [biases](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-offset). The bottleneck has 69,632 [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), and the pair has 1,179,648, about 17 times as many.

## 5.5 Labeling every pixel

### 5.5.1 An answer for each pixel

> **NOTE:**
>
> **Exercise 13 (One answer for each pixel)**
>
> `make_cnn()` returns 10 numbers for a picture, one for each digit that the picture could be. Two digits side by side make a picture of 8 rows and 16 columns. For each pixel, we want one of 11 answers: the digit that the pixel is part of if the pixel is dark, or “light” if it is not.
>
> If a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) returns one number for each answer at each pixel, how many numbers does it return for one such picture?

> **NOTE:**
>
> *Solution 13*.
>
> The [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) returns 11 numbers for each pixel: one for each of the ten digits, and one for light. The picture has $8 \times 16 = 128$ pixels, which makes $11 \times 128 = 1408$ numbers in all. They fit in a [tensor](../chapters/pytorch-basics.llms.md#def-tensor) of [shape](../chapters/pytorch-basics.llms.md#def-shape) $11 \times 8 \times 16$, with one [channel](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) for each answer.

> **NOTE:**
>
> **Definition 5 (Semantic segmentation)**
>
> **Semantic segmentation** is the [classification](https://morrison-lab.github.io/lds/chapters/learning-with-and-without-labels.html#def-classification) of every pixel of an image: it assigns each pixel the [class](https://morrison-lab.github.io/lds/chapters/first-model.html#def-class) of the object that the pixel belongs to [\[9, Sec. 14.9\]](#ref-zhang2023dive), [\[10\]](#ref-wikipedia_image_segmentation).

> **NOTE:**
>
> **Example 7 (Labeling the pixels of two digits)**
>
> Show code
>
> ``` python
> LIGHT = 10
>
>
> def pair_digits(images, classes, seed):
>     # Put a second digit, chosen at random, to the right of each digit,
>     # and label every pixel with its digit, or LIGHT if its value is under 0.5.
>     generator = torch.Generator().manual_seed(seed)
>     n_images = len(images)
>     right = torch.randperm(n_images, generator=generator)
>     pictures = torch.cat([images, images[right]], dim=3)
>     left_classes = classes.reshape(-1, 1, 1).expand(-1, 8, 8)
>     pixel_classes = torch.cat([left_classes, left_classes[right]], dim=2)
>     return pictures, torch.where(pictures[:, 0] >= 0.5, pixel_classes, LIGHT)
>
>
> pairs_train, labels_train = pair_digits(x_train, y_train, seed=0)
> pairs_test, labels_test = pair_digits(x_test, y_test, seed=1)
> light_share = (labels_test == LIGHT).float().mean().item()
> print("pictures:", tuple(pairs_train.shape))
> ```
>
>     pictures: (1200, 1, 8, 16)
>
> Show code
>
> ``` python
> print("labels:", tuple(labels_train.shape))
> ```
>
>     labels: (1200, 8, 16)
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def draw_labels(ax, labels):
> >     # Write each pixel's digit in its cell, and leave light pixels empty.
> >     ax.imshow(labels != LIGHT, cmap="Blues", vmin=0, vmax=3);
> >     style = {"ha": "center", "va": "center", "fontsize": 8}
> >     for row in range(labels.shape[0]):
> >         for column in range(labels.shape[1]):
> >             label = labels[row, column].item()
> >             if label != LIGHT:
> >                 ax.text(column, row, f"{label}", **style);
> >
> >
> > fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.2), layout="constrained")
> > axes[0].imshow(pairs_test[0, 0], cmap="gray_r", vmin=0, vmax=1);
> > axes[0].set_title("picture");
> > draw_labels(axes[1], labels_test[0])
> > axes[1].set_title("labels");
> > for ax in axes:
> >     ax.set_xticks([]);
> >     ax.set_yticks([]);
> > plt.show()
> > ```
> >
> > [![Two panels for one picture of two handwritten digits side by side, 8 rows by 16 columns. The left panel shows the picture in gray. The right panel shows its labels: each dark pixel holds the number of its digit, one number in the left half and one in the right half, and the light pixels are empty.](cnns_files/figure-html/unnamed-chunk-33-9.png)](cnns_files/figure-html/unnamed-chunk-33-9.png "Figure 5: A test picture and the label of each of its pixels.")
> >
> > Figure 5: A [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) picture and the [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable) of each of its pixels.
>
> `pair_digits()` puts two digits side by side and gives each pixel a [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable), as [semantic segmentation](#def-semantic-segmentation) needs. `pair_digits()` treats values of at least 0.5 as dark, and all others as light, pale gray included. [Figure 5](#fig-pixel-labels) shows one picture: each dark pixel holds its digit, and the light pixels are left empty. Of the pixels in the [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) pictures, 68% are light.

> **NOTE:**
>
> *Remark 4* (Reasons to shrink the grid first). To name the digit at a pixel, a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) has to see most of the digit, not only the pixels nearby. Shrinking the [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) makes each [receptive field](#def-receptive-field) grow faster ([Remark 1](#rem-receptive-field-growth)). But each pixel of the picture needs an answer, so the network then has to make its feature maps larger again.

### 5.5.2 Growing a grid

> **NOTE:**
>
> **Definition 6 (Upsampling)**
>
> **Upsampling** is an operation that turns a [feature map](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) into one with more rows and more columns [\[9, Sec. 14.10\]](#ref-zhang2023dive).

> **NOTE:**
>
> **Example 8 (Copying each number)**
>
> The simplest [upsampling](#def-upsampling) copies each number into a block of cells:
>
> $$\sbmat{5 & 7 \\ 0 & 2}
> \quad \text{becomes} \quad
> \sbmat{
> 5 & 5 & 7 & 7 \\
> 5 & 5 & 7 & 7 \\
> 0 & 0 & 2 & 2 \\
> 0 & 0 & 2 & 2
> }.
> \tag{9}$$
>
> This method is called nearest-neighbor upsampling. It has no [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) to learn.

> **NOTE:**
>
> **Exercise 14 (A strided convolution as a matrix)**
>
> The [DATA 471 notes](https://morrison-lab.github.io/lds/) write a [convolution](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolution) as a [matrix times the flattened image](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#exr-conv-as-matrix). Take a [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) of 5 numbers, $\vx$, in place of an image, and the [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) $(1, 2, 3)$ with [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) 2, no [padding](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-padding), and no [bias](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-offset).
>
> Which matrix $\matr{M}$ makes $\matr{M} \vx$ the [output](https://morrison-lab.github.io/mcs/chapters/functions.html#def-value)?

> **NOTE:**
>
> *Solution 14*.
>
> The [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) fits at two positions, 2 apart, so the [output](https://morrison-lab.github.io/mcs/chapters/functions.html#def-value) has 2 numbers. Each [row of](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) $\matr{M}$ holds the filter at one of those positions, with zeros elsewhere:
>
> $$\dims{\matr{M}}{2 \times 5}
> = \sbmat{
> 1 & 2 & 3 & 0 & 0 \\
> 0 & 0 & 1 & 2 & 3
> }.
> \tag{10}$$

> **NOTE:**
>
> **Exercise 15 (Multiplying by the transposed matrix)**
>
> The matrix $\matr{M}$ of [Equation 10](#eq-conv-matrix) turns 5 numbers into 2. Its [transpose](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-transpose) has 5 [rows](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) and 2 [columns](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-column), so it turns 2 numbers into 5.
>
> What is $\tprod{\matr{M}}{\vz}$ for $\vz = (2, 3)$?

> **NOTE:**
>
> *Solution 15*.
>
> Each [column of](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-column) $\tp{\matr{M}}$ holds one copy of the [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) $(1, 2, 3)$. So the product is 2 times the first copy plus 3 times the second:
>
> $$\begin{aligned}
> \dims{\tp{\matr{M}}}{5 \times 2} \, \dims{\vz}{2 \times 1}
> &= \sbmat{1 & 0 \\ 2 & 0 \\ 3 & 1 \\ 0 & 2 \\ 0 & 3} \sbmat{2 \\ 3}
> && \text{(transpose } \matr{M} \text{)}\\
> &= 2 \sbmat{1 \\ 2 \\ 3 \\ 0 \\ 0} + 3 \sbmat{0 \\ 0 \\ 1 \\ 2 \\ 3}
> && \text{(combine the columns)}\\
> &= \sbmat{2 \\ 4 \\ 6 \\ 0 \\ 0} + \sbmat{0 \\ 0 \\ 3 \\ 6 \\ 9}
> && \text{(multiply)}\\
> &= \sbmat{2 \\ 4 \\ 9 \\ 6 \\ 9}
> && \text{(add)}
> \end{aligned}
> \tag{11}$$
>
> The first number in $\vz$ multiplies a copy of the filter that starts in cell 1. The second multiplies a copy that starts 2 cells later. The copies overlap in cell 3, where the product is $6 + 3 = 9$.

> **NOTE:**
>
> **Definition 7 (Transposed convolution, fractionally strided convolution)**
>
> Let $X$ be a grid of numbers, $K$ a $k \times k$ [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter), and $s$ a [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride). The **transposed convolution** of $X$ with $K$ and [bias](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-offset) $b$ is the sum of $b$ and one copy of $K$ for each entry of $X$. The copy for $X_{ij}$ is multiplied by $X_{ij}$, and in the [output](https://morrison-lab.github.io/mcs/chapters/functions.html#def-value) it starts at [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) $(i - 1) s + 1$ and [column](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-column) $(j - 1) s + 1$. The output $Z$ has entries
>
> $$Z_{uv} = b + \sum_{i, j} X_{ij} \, K_{u - (i - 1) s, \, v - (j - 1) s},
> \tag{12}$$
>
> counting $K$ as 0 outside its $k \times k$ entries. It is also called a **fractionally strided convolution** [\[11, Sec. 4.2\]](#ref-dumoulin2016guide).

> **NOTE:**
>
> **Example 9 (Two copies of a filter)** PyTorch’s `conv_transpose1d()` computes a one-dimensional [transposed convolution](#def-transposed-convolution). It reads a [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) of numbers instead of a grid.
>
> Show code
>
> ``` python
> # One filter, from one channel to one channel.
> line_filter = torch.tensor([[[1.0, 2.0, 3.0]]])
> # One input with one channel.
> z = torch.tensor([[[2.0, 3.0]]])
> spread = nn.functional.conv_transpose1d(z, line_filter, stride=2)
> print(spread)
> ```
>
>     tensor([[[2., 4., 9., 6., 9.]]])
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def draw_copies():
> >     # One row of cells for each scaled copy of the filter, and one for the sum.
> >     copies = torch.zeros(3, 5)
> >     copies[0, 0:3] = z[0, 0, 0] * line_filter
> >     copies[1, 2:5] = z[0, 0, 1] * line_filter
> >     copies[2] = copies[0] + copies[1]
> >     used = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1], [2, 2, 2, 2, 2]])
> >     lines = {"edgecolors": "gray", "linewidth": 0.5}
> >     fig, ax = plt.subplots(figsize=(5, 2.2), layout="constrained")
> >     ax.pcolormesh(used, cmap="Blues", vmin=0, vmax=5, **lines)
> >     for row in range(3):
> >         for cell in range(5):
> >             if used[row, cell] > 0:
> >                 text = f"{copies[row, cell]:.0f}"
> >                 ax.text(cell + 0.5, row + 0.5, text, ha="center", va="center")
> >     ax.set_xticks([0.5, 1.5, 2.5, 3.5, 4.5], ["1", "2", "3", "4", "5"])
> >     ax.set_yticks([0.5, 1.5, 2.5], ["2 × filter", "3 × filter", "sum"])
> >     ax.set_xlabel("output cell")
> >     ax.invert_yaxis()
> >     plt.show()
> >
> >
> > draw_copies()
> > ```
> >
> > [![Three rows of five cells. The first row, 2 times the filter, holds 2, 4, and 6 in cells 1 to 3. The second row, 3 times the filter, holds 3, 6, and 9 in cells 3 to 5. The last row, their sum, holds 2, 4, 9, 6, and 9.](cnns_files/figure-html/unnamed-chunk-37-11.png)](cnns_files/figure-html/unnamed-chunk-37-11.png "Figure 6: Each number of the input (2, 3) multiplies its own copy of the filter (1, 2, 3). With stride 2, the second copy starts 2 cells after the first.")
> >
> > Figure 6: Each number of the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) $(2, 3)$ multiplies its own copy of the [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) $(1, 2, 3)$. With [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) 2, the second copy starts 2 cells after the first.
>
> [Figure 6](#fig-filter-copies) shows the two copies and their [sum](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-vector-addition), which is the product in [Equation 11](#eq-transpose-product). In general, a transposed convolution without a [bias](https://morrison-lab.github.io/lads/linear-algebra-affine-maps.html#def-affine-offset) multiplies by the [transpose](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-transpose) of the matrix of a [convolution](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolution) with the same [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) and [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) [\[11, Secs. 4.1, 4.2\]](#ref-dumoulin2016guide).

> **NOTE:**
>
> *Remark 5* (Not the inverse of a convolution).
>
> A [transposed convolution](#def-transposed-convolution) is sometimes called a deconvolution. That word also names the inverse of a [convolution](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolution), which is not what a transposed convolution computes [\[11, Sec. 4.2\]](#ref-dumoulin2016guide). If the transposed convolution undid the convolution of [Exercise 14](#exr-conv-matrix), then applying that convolution to the [output](https://morrison-lab.github.io/mcs/chapters/functions.html#def-value) $\tprod{\matr{M}}{\vz}$ would give back $\vz$. But in [Exercise 15](#exr-transpose-product), $\matr{M} \tprod{\matr{M}}{\vz}$ is not $\vz$: its first number is $1 \times 2 + 2 \times 4 + 3 \times 9 = 37$, not 2.

> **NOTE:**
>
> **Exercise 16 (Counting the rows of the output)**
>
> A grid with $n$ rows goes into a [transposed convolution](#def-transposed-convolution). The [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) is $k \times k$, and the [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) $s$ is at most $k$.
>
> How many rows does the [output](https://morrison-lab.github.io/mcs/chapters/functions.html#def-value) have?

> **NOTE:**
>
> *Solution 16*.
>
> Count to the last row of the last copy of the [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter). By [Definition 7](#def-transposed-convolution), the copies for row $n$ of the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) start at row $(n - 1) s + 1$ of the [output](https://morrison-lab.github.io/mcs/chapters/functions.html#def-value). Each copy has $k$ rows, so these copies end at row
>
> $$\begin{aligned}
> (n - 1) s + 1 + (k - 1)
> &= (n - 1) s + k
> && \text{(} 1 - 1 = 0 \text{)}
> \end{aligned}
> \tag{13}$$
>
> With $s \le k$, each copy starts no later than one row after the previous copy ends. So no row is left out, and the output has $(n - 1) s + k$ rows.

> **NOTE:**
>
> **Theorem 3 (A transposed convolution has** $(n - 1) s + k$ output rows)
>
> A [transposed convolution](#def-transposed-convolution) with a $k \times k$ [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) and [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) $s \le k$ turns $n$ rows into
>
> $$(n - 1) s + k
> \tag{14}$$
>
> rows, and the same holds for columns.

> **NOTE:**
>
> *Proof*. By [Solution 16](#sol-transposed-size). The columns follow by the same count.

> **NOTE:**
>
> **Example 10 (A filter as wide as the stride)**
>
> When $k = s$, the copies of the [filter](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) sit side by side without overlapping, and [Theorem 3](#thm-transposed-size) gives $(n - 1) s + s = n s$ rows.
>
> Show code
>
> ``` python
> grow_4 = nn.ConvTranspose2d(64, 16, 4, stride=4)
> small_maps = torch.zeros(1, 64, 2, 4)
> with torch.no_grad():
>     grown_shape = tuple(grow_4(small_maps).shape)
> print("input:", tuple(small_maps.shape))
> ```
>
>     input: (1, 64, 2, 4)
>
> Show code
>
> ``` python
> print("output:", grown_shape)
> ```
>
>     output: (1, 16, 8, 16)
>
> `grow_4` has $4 \times 4$ [filters](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-filter) and [stride](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-stride) 4, so it turns 2 rows into 8 and 4 columns into 16. It also turns 64 [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) into 16: each output channel adds up the [transposed convolutions](#def-transposed-convolution) of all 64 input channels, with its own filter for each.

### 5.5.3 Losing detail

> **NOTE:**
>
> **Exercise 17 (Undoing max pooling)**
>
> `max_pooled` is the $4 \times 4$ version of a digit from [Figure 2](#fig-pooling-compare). The [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) `nn.ConvTranspose2d(1, 1, 2, stride=2, bias=False)` turns it into an $8 \times 8$ picture. Suppose that its four [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) are all 1.
>
> Does the digit come back?

> **NOTE:**
>
> *Solution 17*. No: the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) brings back the size of the digit, but not its detail.
>
> Show code
>
> ``` python
> copy_grow = nn.ConvTranspose2d(1, 1, 2, stride=2, bias=False)
> nn.init.ones_(copy_grow.weight);
> grown_digit = copy_grow(max_pooled).detach()
> n_changed = (grown_digit != one_digit).sum().item()
> n_pixels = one_digit.numel()
> print(f"{n_changed} of {n_pixels} pixels differ from the digit")
> ```
>
>     33 of 64 pixels differ from the digit
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def show_three(pictures):
> >     # Draw three named pictures side by side.
> >     fig, axes = plt.subplots(1, 3, figsize=(6, 2.3), layout="constrained")
> >     for ax, name in zip(axes, pictures, strict=True):
> >         ax.imshow(pictures[name][0, 0], cmap="gray_r", vmin=0, vmax=1)
> >         ax.set_title(name)
> >         ax.set_xticks([])
> >         ax.set_yticks([])
> >     plt.show()
> >
> >
> > show_three(
> >     {"digit": one_digit, "max pooling": max_pooled, "grown back": grown_digit}
> > )
> > ```
> >
> > [![Three grayscale images side by side: the 8 by 8 test digit, its 4 by 4 max-pooled version, and the 8 by 8 picture grown back from it. The grown picture is made of 2 by 2 squares of one gray level, so its strokes are thicker and blockier than the digit's.](cnns_files/figure-html/unnamed-chunk-41-13.png)](cnns_files/figure-html/unnamed-chunk-41-13.png "Figure 7: One digit, its max-pooled version, and the picture that a transposed convolution grows back from it.")
> >
> > Figure 7: One digit, its [max-pooled](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-pooling) version, and the picture that a [transposed convolution](#def-transposed-convolution) grows back from it.
>
> With [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) of 1, the [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) copies each pixel into a $2 \times 2$ square, as in [Example 8](#exm-upsampling). So the strokes in [Figure 7](#fig-grow-digit) are thicker and blockier than the digit’s. No other weights would bring every picture back. Many different $8 \times 8$ pictures have the same $4 \times 4$ version, and the layer returns the same picture for each of them.

> **NOTE:**
>
> **Exercise 18 (Two kinds of mistakes)** `DownUp` shrinks its [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) to a quarter of the picture’s height and width, then grows them back with a [transposed convolution](#def-transposed-convolution).
>
> Show code
>
> ``` python
> class DownUp(nn.Module):
>     # Returns 11 numbers for each pixel of a picture.
>
>     def __init__(self, n_mix_in=16):
>         super().__init__()
>         self.first = nn.Conv2d(1, 16, 3, padding=1)
>         self.down = nn.Conv2d(16, 64, 4, stride=4)
>         self.middle = nn.Conv2d(64, 64, 3, padding=1)
>         self.up = nn.ConvTranspose2d(64, 16, 4, stride=4)
>         self.mix = nn.Conv2d(n_mix_in, 32, 3, padding=1)
>         self.answer = nn.Conv2d(32, 11, 1)
>
>     def shrink_and_grow(self, early):
>         small = self.down(early).relu()
>         small = self.middle(small).relu()
>         return self.up(small).relu()
>
>     def forward(self, x):
>         early = self.first(x).relu()
>         grown = self.shrink_and_grow(early)
>         mixed = self.mix(grown).relu()
>         return self.answer(mixed)
>
>
> down_up = DownUp()
> with torch.no_grad():
>     scores = down_up(pairs_test[:1])
> print("numbers for one picture:", tuple(scores.shape))
> ```
>
>     numbers for one picture: (1, 11, 8, 16)
>
> [Train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) this [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) to [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable) the pixels of `pairs_train`. It makes two kinds of mistakes on the [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) pictures:
>
> - it takes a dark pixel for a light one, or a light pixel for a dark one;
> - it sees that the pixel is dark, but names the wrong digit.
>
> Which kind is more common?

> **NOTE:**
>
> *Solution 18*. Mixing up dark and light is more common.
>
> Show code
>
> ``` python
> def train_labeler(make_net, seed, n_epochs=10):
>     # Adam on minibatches of 32 pictures, with every pixel's cross-entropy.
>     _ = torch.manual_seed(seed)
>     net = make_net()
>     weights = net.parameters()
>     optimizer = torch.optim.Adam(weights, lr=0.003)
>     n_pictures = len(pairs_train)
>     for _ in range(n_epochs):
>         for batch in torch.randperm(n_pictures).split(32):
>             optimizer.zero_grad()
>             scores = net(pairs_train[batch])
>             loss = loss_fn(scores, labels_train[batch])
>             loss.backward()
>             optimizer.step()
>     return net
>
>
> def find_mistakes(net):
>     # For each test pixel: are dark and light mixed up, or is the digit wrong?
>     with torch.no_grad():
>         guesses = net(pairs_test).argmax(dim=1)
>     shade_wrong = (guesses == LIGHT) != (labels_test == LIGHT)
>     digit_wrong = (guesses != labels_test) & ~shade_wrong
>     return shade_wrong, digit_wrong
>
>
> def mistake_rates(nets):
>     # Share of the test pixels with each kind of mistake, averaged over nets.
>     mistakes = [find_mistakes(net) for net in nets]
>     shade_rates = [shade.float().mean().item() for shade, _ in mistakes]
>     digit_rates = [digit.float().mean().item() for _, digit in mistakes]
>     return sum(shade_rates) / len(nets), sum(digit_rates) / len(nets)
>
>
> down_ups = [train_labeler(DownUp, seed) for seed in range(3)]
> down_up_shade, down_up_digit = mistake_rates(down_ups)
> print(f"dark or light wrong: {down_up_shade:.3f}")
> ```
>
>     dark or light wrong: 0.076
>
> Show code
>
> ``` python
> print(f"digit wrong: {down_up_digit:.3f}")
> ```
>
>     digit wrong: 0.027
>
> [Averaged](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) over three [random](https://morrison-lab.github.io/pds/notation.html#def-random) starts, the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) mixes up dark and light at 7.6% of the [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) pixels, and names the wrong digit at 2.7%. It usually knows which digit it sees, but not exactly where the strokes are. `down` turns each $4 \times 4$ square of pixels into 64 numbers, which is room enough for 16 pixels. But the network has to learn to store the strokes there and to draw them again, and this [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) did not teach it to do so exactly.

### 5.5.4 Keeping the detail

> **NOTE:**
>
> **Exercise 19 (Finding the lost detail)**
>
> `mix` in `DownUp` reads only [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) that were shrunk and grown back.
>
> Which earlier [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) of the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) made maps that still show where the strokes are?

> **NOTE:**
>
> *Solution 19*.
>
> `first` made 16 [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) before anything was shrunk. Each has one number per pixel of the picture, and so has each of the 16 that `up` returns. So the 32 can be stacked as [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel), and `mix` can read them together: the grown ones to tell which digit it is, and the early ones to tell where the strokes are.

> **NOTE:**
>
> **Definition 8 (U-Net)**
>
> A **U-Net** is a [convolutional network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-cnn) that shrinks its [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) one or more times and then [upsamples](#def-upsampling) them as many times. After it upsamples, it puts the larger feature maps together with the ones that it had before the matching shrinking, as extra [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) for its next [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) [\[12, Sec. 2\]](#ref-ronneberger2015unet), [\[13\]](#ref-wikipedia_u_net).

> **NOTE:**
>
> **Example 11 (Down once and up once)**
>
> Show code
>
> ``` python
> class UNet(DownUp):
>     # DownUp, except that `mix` also reads the feature maps of `first`.
>
>     def __init__(self):
>         super().__init__(n_mix_in=32)
>
>     def forward(self, x):
>         early = self.first(x).relu()
>         grown = self.shrink_and_grow(early)
>         both = torch.cat([grown, early], dim=1)
>         mixed = self.mix(both).relu()
>         return self.answer(mixed)
>
>
> u_net = UNet()
> n_down_up = n_params(down_up)
> n_unet = n_params(u_net)
> print("DownUp:", n_down_up)
> ```
>
>     DownUp: 74939
>
> Show code
>
> ``` python
> print("UNet:", n_unet)
> ```
>
>     UNet: 79547
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def draw_unet():
> >     # Boxes for the layers, solid arrows for the path through all of them,
> >     # and a dashed arrow for the connection that skips the small maps.
> >     spots = {
> >         "picture": (0, 1), "first": (1.2, 1), "down": (1.8, 0),
> >         "middle": (3, 0), "up": (4.2, 0), "mix": (4.8, 1),
> >         "answer": (6, 1), "11 numbers\nper pixel": (7.4, 1),
> >     }
> >     names = [*spots]
> >     fig, ax = plt.subplots(figsize=(7.5, 2.8), layout="constrained")
> >     for name in names:
> >         is_layer = name in names[1:-1]
> >         box = {"boxstyle": "round,pad=0.5", "ec": "black"}
> >         box["fc"] = "#dbe9f6" if is_layer else "white"
> >         ax.text(*spots[name], name, ha="center", va="center", bbox=box)
> >     arrow = {"arrowstyle": "->", "shrinkA": 24, "shrinkB": 24}
> >     wide_end = {**arrow, "shrinkB": 38}
> >     for start, end in zip(names[:-1], names[1:], strict=True):
> >         style = wide_end if end == names[-1] else arrow
> >         ax.annotate("", spots[end], spots[start], arrowprops=style)
> >     red = "#b2182b"
> >     skip = {**arrow, "linestyle": "--", "color": red}
> >     ax.annotate("", spots["mix"], spots["first"], arrowprops=skip)
> >     ax.text(3, 1.08, "early maps, full size", ha="center", color=red)
> >     ax.set_xlim(-0.5, 8.1)
> >     ax.set_ylim(-0.4, 1.4)
> >     ax.axis("off")
> >     plt.show()
> >
> >
> > draw_unet()
> > ```
> >
> > [![A diagram shaped like the letter U. At the top left, the picture goes into a box named first. An arrow leads down from first to a box named down, then right to a box named middle and a box named up, then up to a box named mix at the top right. From mix, arrows lead right to a box named answer and to the 11 numbers for each pixel. A dashed arrow runs straight across the top from first to mix.](cnns_files/figure-html/unnamed-chunk-49-15.png)](cnns_files/figure-html/unnamed-chunk-49-15.png "Figure 8: The layers of UNet. The solid arrows go down, across, and up, which gives the U-Net its name. The dashed arrow carries the early feature maps straight to mix.")
> >
> > Figure 8: The [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) of `UNet`. The solid arrows go down, across, and up, which gives the [U-Net](#def-unet) its name. The dashed arrow carries the early [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) straight to `mix`.
>
> `UNet` is a [U-Net](#def-unet) that shrinks and grows once ([Figure 8](#fig-unet)). It has 79,547 [parameters](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter), against 74,939 for `DownUp`. The extra ones are in `mix`, which now reads 32 [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel) instead of 16. The original U-Net shrinks and grows four times [\[12, Fig. 1\]](#ref-ronneberger2015unet).

> **NOTE:**
>
> *Remark 6* (Two kinds of skip connection).
>
> `UNet` has a connection from `first` to `mix` that skips the [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) between them. It is called a skip connection, which is also another name for a [residual connection](../chapters/training-deep-networks.llms.md#def-residual-connection). Despite the shared name, the two combine the earlier and the later values in different ways:
>
> - a residual connection adds them, so both must have the same number of [channels](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-channel);
> - a [U-Net](#def-unet) puts the earlier channels beside the later ones, and the next layer learns how to weigh them.
>
> One [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) can use both: residual connections between layers of one size, and a U-Net’s connections across the sizes.

> **NOTE:**
>
> **Exercise 20 (Fixing one kind of mistake)** [Train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) `UNet` the same way as `DownUp`.
>
> Which of the two kinds of mistakes in [Exercise 18](#exr-down-up) does `UNet` make less often?

> **NOTE:**
>
> *Solution 20*. `UNet` mixes up dark and light less often.
>
> Show code
>
> ``` python
> unets = [train_labeler(UNet, seed) for seed in range(3)]
> unet_shade, unet_digit = mistake_rates(unets)
> print(f"dark or light wrong: {unet_shade:.3f}")
> ```
>
>     dark or light wrong: 0.016
>
> Show code
>
> ``` python
> print(f"digit wrong: {unet_digit:.3f}")
> ```
>
>     digit wrong: 0.031
>
> [Table 1](#tbl-unet-compare) compares the two [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) on the [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) pixels, [averaged](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) over three [random](https://morrison-lab.github.io/pds/notation.html#def-random) starts.
>
> > **NOTE:**
> >
> > | Network  | Dark or light wrong | Digit wrong | All mistakes |
> > |:---------|--------------------:|------------:|-------------:|
> > | `DownUp` |                7.6% |        2.7% |        10.3% |
> > | `UNet`   |                1.6% |        3.1% |         4.7% |
> >
> > Table 1: Share of the test pixels with each kind of mistake, averaged over three random starts.
>
> Only the first kind of mistake gets rarer. The early [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) show `mix` where the strokes are. They do little to name the digit, since each of their [units](../chapters/feedforward-networks.llms.md#def-unit) sees only $3 \times 3$ pixels.

> **NOTE:**
>
> **Example 12 (The places of the mistakes)** [Figure 9](#fig-unet-compare) marks the wrong [labels](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable) of one `DownUp` and one `UNet` on three pictures.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def draw_mistakes(ax, net, index):
> >     # Mark each mislabeled pixel of one test picture.
> >     shade_wrong, digit_wrong = find_mistakes(net)
> >     ax.imshow(pairs_test[index, 0], cmap="gray_r", vmin=0, vmax=2)
> >     marks = [(shade_wrong, "x", "#b2182b"), (digit_wrong, "o", "#2166ac")]
> >     for wrong, marker, color in marks:
> >         rows, columns = torch.nonzero(wrong[index], as_tuple=True)
> >         ax.scatter(columns, rows, marker=marker, color=color, s=22)
> >     ax.set_xticks([])
> >     ax.set_yticks([])
> >
> >
> > def compare_mistakes(nets):
> >     # One row for each network, and one column for each of three pictures.
> >     fig, axes = plt.subplots(2, 3, figsize=(8, 2.9), layout="constrained")
> >     for row, name in zip(axes, nets, strict=True):
> >         row[0].set_ylabel(name)
> >         for index in range(3):
> >             draw_mistakes(row[index], nets[name], index)
> >     plt.show()
> >
> >
> > compare_mistakes({"DownUp": down_ups[0], "UNet": unets[0]})
> > ```
> >
> > [![Two rows of three test pictures, each of two digits side by side, with a mark on every pixel that a network labels wrong. The top row shows the mistakes of DownUp, and the bottom row those of UNet on the same pictures. Over the three pictures, DownUp has more crosses, for dark and light mixed up, than UNet, and they lie along the edges of the strokes.](cnns_files/figure-html/unnamed-chunk-52-17.png)](cnns_files/figure-html/unnamed-chunk-52-17.png "Figure 9: Mistakes of two networks on three test pictures: a red cross where dark and light are mixed up, and a blue circle for the wrong digit. ")
> >
> > Figure 9: Mistakes of two [networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) on three [test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) pictures: a red cross where dark and light are mixed up, and a blue circle for the wrong digit.
>
> The crosses of `DownUp` lie along the edges of the strokes, and `UNet` has fewer of them.

> **NOTE:**
>
> Books and courses say more about [semantic segmentation](#def-semantic-segmentation), and about object detection, which draws a box around each object in an image and labels the object.
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) covers layers that make a grid larger again in section 10.4 [\[14, Sec. 10.4\]](#ref-prince2023understanding).
> - Zhang et al. [\[9, Secs. 14.3, 14.9, 14.10, 14.12\]](#ref-zhang2023dive) cover [object detection](https://d2l.ai/chapter_computer-vision/bounding-box.html), [semantic segmentation](https://d2l.ai/chapter_computer-vision/semantic-segmentation-and-dataset.html), [transposed convolution](https://d2l.ai/chapter_computer-vision/transposed-conv.html), and [style transfer](https://d2l.ai/chapter_computer-vision/neural-style.html).
> - [CS231n](https://cs231n.stanford.edu/schedule.html) covers object detection and segmentation in lecture 9 [\[15, lecture 9\]](#ref-adeli2026cs231n).
> - *Deep Learning*’s [section 9.6](https://www.deeplearningbook.org/contents/convnets.html) covers networks whose output is a grid of labels [\[4, Sec. 9.6\]](#ref-goodfellow2016deep).

# 6 Starting from another task

## 6.1 Few labels

> **NOTE:**
>
> **Exercise 21 (Twenty labelled images)** Suppose we must classify the digits 5 to 9 but have labels for only 20 images of them. `draw_few()` draws 20 such training images at random, and relabels the digits 5 to 9 as classes 0 to 4.
>
> Show code
>
> ``` python
> n_few = 20
> n_draws = 10
> is_high = y_train >= 5
> x_high, y_high = x_train[is_high], y_train[is_high] - 5
> x_high_test = x_test[y_test >= 5]
> y_high_test = y_test[y_test >= 5] - 5
>
>
> def draw_few(draw):
>     # Draw `n_few` labelled training images of the digits 5 to 9.
>     generator = torch.Generator().manual_seed(draw)
>     chosen = torch.randperm(len(x_high), generator=generator)[:n_few]
>     return x_high[chosen], y_high[chosen]
>
>
> print("training images of 5 to 9:", len(x_high))
> ```
>
>     training images of 5 to 9: 602
>
> Show code
>
> ``` python
> print("test images of 5 to 9:", len(x_high_test))
> ```
>
>     test images of 5 to 9: 294
>
> Train `make_cnn(n_classes=5)` from its random starting weights on each draw, for 30 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch). How accurate is it on the test images of the digits 5 to 9, averaged over 10 draws of the 20 images?

> **NOTE:**
>
> *Solution 21*.
>
> Show code
>
> ``` python
> scratch_accs = []
> for draw in range(n_draws):
>     x_few, y_few = draw_few(draw)
>     net = train(make_cnn(n_classes=5, seed=2), x_few, y_few, n_epochs=30)
>     scratch_accs.append(accuracy(net, x_high_test, y_high_test))
> scratch_acc = np.mean(scratch_accs)
> print("accuracy per draw:", np.round(scratch_accs, 2))
> ```
>
>     accuracy per draw: [0.91 0.82 0.86 0.83 0.73 0.82 0.81 0.84 0.61 0.87]
>
> Averaged over the 10 draws, the network classifies 80.9% of the 294 test images correctly. Its [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) ranges from 60.5% to 90.8%, depending on which 20 images it was given.

## 6.2 Reusing layers

> **NOTE:**
>
> **Exercise 22 (Reusing the convolutional layers)**
>
> Show code
>
> ``` python
> is_low = y_train < 5
> n_low = int(is_low.sum())
> low_net = train(make_cnn(n_classes=5), x_train[is_low], y_train[is_low])
> low_test = y_test < 5
> low_acc = accuracy(low_net, x_test[low_test], y_test[low_test])
>
>
> def new_head(train_all, seed=3):
>     # Copy low_net with a new last layer; return it and the parameters to train.
>     net = copy.deepcopy(low_net)
>     torch.manual_seed(seed)
>     net[-1] = nn.Linear(16 * 4 * 4, 5)
>     if train_all:
>         return net, net.parameters()
>     return net, net[-1].parameters()
>
>
> print("training images of 0 to 4:", n_low)
> ```
>
>     training images of 0 to 4: 598
>
> Show code
>
> ``` python
> print("test accuracy on 0 to 4:", round(low_acc, 3))
> ```
>
>     test accuracy on 0 to 4: 0.993
>
> The [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) has 598 labelled images of the digits 0 to 4. `low_net` is `make_cnn(n_classes=5)` trained on them. `new_head()` copies `low_net`, replaces its last linear layer with a new one for the digits 5 to 9, and returns the copy with the [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) to train. With `train_all=False`, those are only the new layer’s. The [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) keep the weights they learned on the digits 0 to 4. Trained this way on the 20 images of each draw, is the network more accurate than the networks of [Solution 21](#sol-few-labels)?

> **NOTE:**
>
> *Solution 22*.
>
> Show code
>
> ``` python
> frozen_accs = []
> for draw in range(n_draws):
>     x_few, y_few = draw_few(draw)
>     net, params = new_head(train_all=False)
>     _ = train(net, x_few, y_few, n_epochs=30, params=params)
>     frozen_accs.append(accuracy(net, x_high_test, y_high_test))
> frozen_acc = np.mean(frozen_accs)
> n_wins = sum(f > s for f, s in zip(frozen_accs, scratch_accs))
> n_head = n_params(net[-1])
> print("accuracy per draw:", np.round(frozen_accs, 2))
> ```
>
>     accuracy per draw: [0.87 0.84 0.86 0.88 0.78 0.86 0.87 0.89 0.75 0.86]
>
> `low_net` classifies 99.3% of the test images of the digits 0 to 4 correctly. With its [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) kept fixed and a new last layer, the network classifies 84.6% of the digits 5 to 9 correctly, averaged over the 10 draws, against 80.9% for the networks trained from random weights. So it is more accurate on average, by 3.7 percentage points, and on 7 of the 10 draws. The new layer has only 1,285 [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) to fit to the 20 images.

> **NOTE:**
>
> **Definition 9 (Transfer learning)** **Transfer learning** uses what a network learned on one task to start learning another task, usually one with far fewer labelled examples [\[4, Sec. 15.2\]](#ref-goodfellow2016deep). One common form keeps the early layers of a network trained on the first task, and trains a new last layer for the second. Networks trained on ImageNet are often reused this way: their first layers find edge-like patterns that are useful for many kinds of images [\[16\]](#ref-yosinski2014transferable).

> **NOTE:**
>
> **Example 13 (Fixing layers with `requires_grad`)**
>
> Show code
>
> ``` python
> reused, _ = new_head(train_all=False)
> for param in reused[:-1].parameters():
>     _ = param.requires_grad_(False)
> n_trainable = sum(p.numel() for p in reused.parameters() if p.requires_grad)
> print("trainable:", n_trainable)
> ```
>
>     trainable: 1285
>
> Show code
>
> ``` python
> print("all:", n_params(reused))
> ```
>
>     all: 2533
>
> [Solution 22](#sol-reuse-features) is [transfer learning](#def-transfer-learning) from the digits 0 to 4 to the digits 5 to 9. It kept the [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) fixed by handing the optimizer only the new layer’s [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter). Another common way marks the reused parameters with `requires_grad_(False)`. Then [backpropagation](../chapters/backpropagation.llms.md#def-backpropagation) computes no [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) for them. Of the 2,533 parameters of the copy, 1,285 still require gradients.

## 6.3 Training every layer

> **NOTE:**
>
> **Exercise 23 (Training every layer from the reused weights)** `new_head(train_all=True)` returns all the [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) of the copy, so training changes the [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) too, starting from the weights they learned on the digits 0 to 4. Trained this way on the 20 images of each draw, is the network more accurate than with the convolutional layers kept fixed?

> **NOTE:**
>
> *Solution 23*.
>
> Show code
>
> ``` python
> tuned_accs = []
> for draw in range(n_draws):
>     x_few, y_few = draw_few(draw)
>     net, params = new_head(train_all=True)
>     _ = train(net, x_few, y_few, n_epochs=30, params=params)
>     tuned_accs.append(accuracy(net, x_high_test, y_high_test))
> tuned_acc = np.mean(tuned_accs)
> print("accuracy per draw:", np.round(tuned_accs, 2))
> ```
>
>     accuracy per draw: [0.89 0.87 0.82 0.87 0.78 0.88 0.84 0.86 0.82 0.83]
>
> | Starting weights of the [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) | Layers trained | Mean test [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) |
> |:---|:---|---:|
> | Random | All | 80.9% |
> | Learned on the digits 0 to 4 | Last only | 84.6% |
> | Learned on the digits 0 to 4 | All | 84.7% |
>
> Training every layer gives a mean accuracy of 84.7%, 0.1 percentage points above the network with fixed [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer). So training every layer is about as accurate, not more. Both start from the weights learned on the digits 0 to 4, and both beat the networks that start from random weights.

[Figure 10](#fig-fine-tune-draws) shows the [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) on every draw in [Solution 23](#sol-fine-tune).

> **NOTE:**
>
> Show code
>
> ``` python
> strategy_names = ["random,\ntrain all layers", "reused,\ntrain last layer", "reused,\ntrain all layers"]
> draw_accs = np.array([scratch_accs, frozen_accs, tuned_accs])
> mean_accs = draw_accs.mean(axis=1)
> fig, ax = plt.subplots(figsize=(6.5, 3.4), layout="constrained")
> for accs in draw_accs.T:
>     ax.plot(strategy_names, accs, color="gray", marker="o", markersize=3, linewidth=0.8);
> ax.plot(strategy_names, mean_accs, color="#0072B2", marker="o", linewidth=3, label="mean of the draws");
> ax.set_xlabel("starting weights of the convolutional layers, and layers trained");
> ax.set_ylabel("test accuracy");
> _ = ax.legend(loc="lower right")
> plt.show()
> ```
>
> [![Test accuracy for three ways of training a network, with one gray line for each of 10 draws of 20 images and a thick blue line for their mean. The mean is lowest with random starting weights, and higher when the reused layers are fixed or are trained too. The gray lines are spread farthest apart with random starting weights.](cnns_files/figure-html/unnamed-chunk-62-19.png)](cnns_files/figure-html/unnamed-chunk-62-19.png "Figure 10: Test accuracy on the digits 5 to 9 for the three choices of starting weights and trained layers. Each gray line is one draw of 20 images.  The accuracy depends less on the draw when the network starts from reused weights.")
>
> Figure 10: [Test](https://morrison-lab.github.io/lds/chapters/generalization.html#def-test-set) [accuracy](https://morrison-lab.github.io/lds/chapters/first-model.html#def-accuracy) on the digits 5 to 9 for the three choices of starting [weights](https://morrison-lab.github.io/lds/chapters/first-model.html#def-parameter) and trained [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer). Each gray line is one draw of 20 images. The accuracy depends less on the draw when the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) starts from reused weights.

> **NOTE:**
>
> **Definition 10 (Fine-tuning)** **Fine-tuning** is [transfer learning](#def-transfer-learning) that trains every layer on the second task, starting from the weights learned on the first, rather than keeping the early layers fixed [\[16\]](#ref-yosinski2014transferable).

> **NOTE:**
>
> **Example 14 (A smaller learning rate for the reused layers)**
>
> Show code
>
> ``` python
> tuned, _ = new_head(train_all=True)
> optimizer = torch.optim.SGD(
>     [
>         {"params": tuned[:-1].parameters(), "lr": 0.005},
>         {"params": tuned[-1].parameters()},
>     ],
>     lr=0.05,
>     momentum=0.9,
> )
> group_lrs = [group["lr"] for group in optimizer.param_groups]
> print("learning rates:", group_lrs)
> ```
>
>     learning rates: [0.005, 0.05]
>
> [Solution 23](#sol-fine-tune) ran [fine-tuning](#def-fine-tuning) with one [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) for every layer. A PyTorch optimizer also takes a list of groups of [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), each with its own options [\[17\]](#ref-pytorch_optim). `optimizer` here would move the reused [convolutional layers](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-convolutional-layer) with learning rate 0.005 and the new last layer with learning rate 0.05.

## 6.4 Further reading

> **NOTE:**
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) builds from one-dimensional to two-dimensional convolutions in chapter 10 [\[14, Ch. 10\]](#ref-prince2023understanding).
> - Zhang et al. [\[9\]](#ref-zhang2023dive) cover [convolutional networks](https://d2l.ai/chapter_convolutional-neural-networks/index.html) in chapter 7, [later architectures](https://d2l.ai/chapter_convolutional-modern/index.html) in chapter 8, and [fine-tuning](https://d2l.ai/chapter_computer-vision/fine-tuning.html) in chapter 14.
> - [CS231n](https://cs231n.stanford.edu/schedule.html) covers convolutional networks and their architectures in lectures 5 and 6, and learning image features without labels in lecture 12 [\[15\]](#ref-adeli2026cs231n).
> - *Deep Learning*’s [chapter 9](https://www.deeplearningbook.org/contents/convnets.html) covers convolutional networks [\[4, Ch. 9\]](#ref-goodfellow2016deep).
> - Dumoulin and Visin [\[11\]](#ref-dumoulin2016guide) work through convolution arithmetic with diagrams.
> - Yosinski et al. [\[16\]](#ref-yosinski2014transferable) measure how well each layer of an ImageNet network transfers to a new task.

# 7 References

\[1\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[2\]

PyTorch Contributors, “Torch.nn.Conv2d.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html>

\[3\]

K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proceedings of the IEEE conference on computer vision and pattern recognition*, 2016, pp. 770–778. doi: [10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).

\[4\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

\[5\]

K. Simonyan and A. Zisserman, “Very deep convolutional networks for large-scale image recognition,” in *International conference on learning representations*, 2015. Available: <https://arxiv.org/abs/1409.1556>

\[6\]

Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, “Gradient-based learning applied to document recognition,” *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998, doi: [10.1109/5.726791](https://doi.org/10.1109/5.726791).

\[7\]

A. Krizhevsky, I. Sutskever, and G. E. Hinton, “ImageNet classification with deep convolutional neural networks,” in *Advances in neural information processing systems*, 2012. Available: <https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks>

\[8\]

M. Lin, Q. Chen, and S. Yan, “Network in network,” in *International conference on learning representations*, 2014. Available: <https://arxiv.org/abs/1312.4400>

\[9\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

\[10\]

Wikipedia contributors, “Image segmentation — Wikipedia, the free encyclopedia.” 2027. Available: <https://en.wikipedia.org/wiki/Image_segmentation>

\[11\]

V. Dumoulin and F. Visin, “A guide to convolution arithmetic for deep learning.” 2016. Available: <https://arxiv.org/abs/1603.07285>

\[12\]

O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in *Medical image computing and computer-assisted intervention – MICCAI 2015*, Springer, 2015, pp. 234–241. doi: [10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28).

\[13\]

Wikipedia contributors, “U-Net — Wikipedia, the free encyclopedia.” 2027. Available: <https://en.wikipedia.org/wiki/U-Net>

\[14\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[15\]

F.-F. Li and E. Adeli, “CS231n: Deep learning for computer vision, spring 2026.” Stanford University, course website, 2026. Available: <https://cs231n.stanford.edu/>

\[16\]

J. Yosinski, J. Clune, Y. Bengio, and H. Lipson, “How transferable are features in deep neural networks?” in *Advances in neural information processing systems*, 2014. Available: <https://arxiv.org/abs/1411.1792>

\[17\]

PyTorch Contributors, “Torch.optim.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/optim.html>

Back to top
