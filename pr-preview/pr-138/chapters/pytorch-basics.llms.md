# Tensors, Automatic Differentiation and Training

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-22

Show code

``` downlit
# The Python chunks on this page import these; reticulate provisions them.
# Attaching reticulate gives the inline R its `py` object.
library(reticulate)
source("../tools/use-torch.R")
use_torch(c("numpy", "pandas", "matplotlib"))
# The first import of matplotlib's fonts on a computer can print a message
# that it is building its font cache. Importing them here sends that message
# to the render's log instead of the output of a chunk below (dds#73).
py_run_string("import matplotlib.font_manager")
```

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; his module on the course’s tools is the starting point for this page. The exercises are new, except that the three exercises of the section on training a model adapt questions L.4 to L.8 of his Lab 2 (Winter 2025).

# 1 Welcome

## 1.1 Plan for this lecture

All code in these notes, and in the homework, uses PyTorch [\[1\]](#ref-paszke2019pytorch). This lecture covers the three parts of PyTorch that everything else is built on, on the handwritten digits from the [course overview](../chapters/course-overview.llms.md):

1.  how PyTorch stores the arrays that hold a network’s inputs, [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) and outputs;
2.  how PyTorch computes the derivative of a loss from the code that computes the loss;
3.  how PyTorch packages a model and the loop that fits it.

# 2 Tensors

## 2.1 The digits in PyTorch

> **NOTE:**
>
> **Exercise 1 (The digits in PyTorch)** Load the digits from [`data/optdigits-test.csv`](data/optdigits-test.csv), the local copy of the [UCI data](https://archive.ics.uci.edu/dataset/80) [\[2\]](#ref-alpaydin1998optdigits) that the course overview uses. Put their pixels into one PyTorch array that holds each image as an 8 by 8 grid, and their labels into another.

> **NOTE:**
>
> *Solution 1*.
>
> Show code
>
> ``` python
> import numpy as np
> import pandas as pd
> import torch
> import matplotlib.pyplot as plt
>
> digits = pd.read_csv("data/optdigits-test.csv", header=None)
> pixels = digits.iloc[:, :64].to_numpy()
> images = torch.tensor(pixels.reshape(-1, 8, 8))
> labels = torch.tensor(digits[64].to_numpy())
> n_images = len(images)
> print(images[0])
> ```
>
>     tensor([[ 0,  0,  5, 13,  9,  1,  0,  0],
>             [ 0,  0, 13, 15, 10, 15,  5,  0],
>             [ 0,  3, 15,  2,  0, 11,  8,  0],
>             [ 0,  4, 12,  0,  0,  8,  8,  0],
>             [ 0,  5,  8,  0,  0,  9,  8,  0],
>             [ 0,  4, 11,  0,  1, 12,  7,  0],
>             [ 0,  2, 14,  5, 10, 12,  0,  0],
>             [ 0,  0,  6, 13, 10,  0,  0,  0]])
>
> Show code
>
> ``` python
> print(labels[:10])
> ```
>
>     tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
>
> `torch.tensor` copies a NumPy array into a PyTorch array. `images` stacks 1797 grids, each with 8 rows and 8 columns, and `labels` holds one number per image.

> **NOTE:**
>
> **Definition 1 (Tensor)** A **[tensor](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-tensor)** is an array of numbers arranged on a regular grid with any number of dimensions [\[3, Sec. 2.1\]](#ref-goodfellow2016deep). Every entry is picked out by one index per dimension.
>
> A tensor with no dimensions is a scalar, one with one dimension is a vector, and one with two is a matrix. PyTorch says “dimensions” (`ndim`, and `dim=` in its functions), where NumPy, which also says `ndim`, calls them “axes” (`axis=`); other sources say “modes”, or call the number of dimensions the tensor’s “order” or “rank”. That “rank” is not the rank of a matrix. Physics and mathematics use “tensor” for a multilinear map, which an array of numbers represents once a basis is chosen; [deep learning](../chapters/course-overview.llms.md#def-deep-learning) means only the array.

> **NOTE:**
>
> **Example 1 (The digits at three sizes)**  
>
> Show code
>
> ``` python
> print(images.ndim, images[0].ndim, images[0, 3].ndim, images[0, 3, 2].ndim)
> ```
>
>     3 2 1 0
>
> Show code
>
> ``` python
> print(images[0, 3])
> ```
>
>     tensor([ 0,  4, 12,  0,  0,  8,  8,  0])
>
> Show code
>
> ``` python
> print(images[0, 3, 2])
> ```
>
>     tensor(12)
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > from matplotlib.patches import Rectangle
> >
> > fig, ax = plt.subplots(figsize=(3.6, 3.6), layout="constrained")
> > ax.imshow(images[0], cmap="gray_r", vmin=0, vmax=16);
> > for row in range(8):
> >     for column in range(8):
> >         value = images[0, row, column].item()
> >         shade = "white" if value > 8 else "black"
> >         ax.text(column, row, value, ha="center", va="center", color=shade);
> > for left, width, color in [(-0.5, 8, "tab:blue"), (1.5, 1, "tab:orange")]:
> >     box = Rectangle((left, 2.5), width, 1, fill=False, edgecolor=color, linewidth=3)
> >     ax.add_patch(box);
> > ax.set_xlabel("column");
> > ax.set_ylabel("row");
> > plt.show()
> > ```
> >
> > [![The first image, a handwritten 0, as an 8 by 8 grid of gray squares with each pixel's number written on it. A blue box surrounds row 3, which reads 0, 4, 12, 0, 0, 8, 8, 0, and an orange box surrounds the 12 in its column 2.](pytorch-basics_files/figure-html/unnamed-chunk-5-1.png)](pytorch-basics_files/figure-html/unnamed-chunk-5-1.png "Figure 1: The matrix images[0], with the vector images[0, 3] in the blue box and the scalar images[0, 3, 2] in the orange one.")
> >
> > Figure 1: The [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) `images[0]`, with the [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) `images[0, 3]` in the blue box and the [scalar](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-scalar) `images[0, 3, 2]` in the orange one.
>
> `images` from [Solution 1](#sol-load-tensor) has three dimensions: image, row and column, each counted from 0.
>
> - Indexing it once, as `images[0]`, gives the first image, a matrix.
> - Indexing it twice, as `images[0, 3]`, gives that image’s row 3, a vector of 8 pixels.
> - Indexing it three times, as `images[0, 3, 2]`, gives one pixel, a [scalar](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-scalar).

> **NOTE:**
>
> **Definition 2 (Shape)** A [tensor](#def-tensor)’s **shape** lists the size of each of its dimensions, in order. PyTorch reports it as `.shape`, or `.size()`; NumPy also calls it `.shape`.

> **NOTE:**
>
> **Example 2 (The shapes of the digits)**  
>
> Show code
>
> ``` python
> print(images.shape, images[0].shape, images[0, 3].shape, images[0, 3, 2].shape)
> ```
>
>     torch.Size([1797, 8, 8]) torch.Size([8, 8]) torch.Size([8]) torch.Size([])
>
> `images` has [shape](#def-shape) (1797, 8, 8): 1797 images, each with 8 rows and 8 columns. Indexing it drops the dimensions that the index fixes: one image has shape (8, 8), one of its rows has shape (8,), and one pixel has the empty shape ().

## 2.2 The average pixel

> **NOTE:**
>
> **Exercise 2 (The average pixel)** Find the average of the 64 pixels of the first image with the [tensor](#def-tensor) method `.mean()`.

> **NOTE:**
>
> *Solution 2*.
>
> Show code
>
> ``` python
> import textwrap
>
> print(images.dtype)
> ```
>
>     torch.int64
>
> Show code
>
> ``` python
> try:
>     images[0].mean()
> except RuntimeError as err:
>     print(textwrap.fill(str(err), 60))
> ```
>
>     mean(): could not infer output dtype. Input dtype must be
>     either a floating point or complex dtype. Got: Long
>
> Show code
>
> ``` python
> first_mean = images[0].float().mean().item()
> print(images[0].float().dtype, first_mean)
> ```
>
>     torch.float32 4.59375
>
> The pixels were read as whole numbers, so the [tensor](#def-tensor) stores 64-bit integers, `torch.int64`, which PyTorch also calls `Long`. `.mean()` refuses them, since an average of integers is not in general an integer. Converting the tensor with `.float()` to 32-bit floating-point numbers fixes it: the first image’s average pixel is 4.59, on the file’s scale of 0 to 16.

> **NOTE:**
>
> **Definition 3 (Data type)** A [tensor](#def-tensor)’s **data type** (in PyTorch, its `dtype`) is the kind of number that every one of its entries stores, such as 64-bit integers (`torch.int64`) or 32-bit floating-point numbers (`torch.float32`, PyTorch’s default for real numbers). All the entries of one tensor share one data type. PyTorch’s [tensor attributes](https://docs.pytorch.org/docs/stable/tensor_attributes.html) page lists them all.

> **NOTE:**
>
> **Example 3 (Two data types for one image)**  
>
> Show code
>
> ``` python
> pixel_int = images[0, 3, 2]
> pixel_float = pixel_int.float()
> print(pixel_int, pixel_int.dtype)
> ```
>
>     tensor(12) torch.int64
>
> Show code
>
> ``` python
> print(pixel_float, pixel_float.dtype)
> ```
>
>     tensor(12.) torch.float32
>
> Show code
>
> ``` python
> print(pixel_int == pixel_float)
> ```
>
>     tensor(True)
>
> In [Solution 2](#sol-mean-pixel), the first image is `torch.int64` as loaded and `torch.float32` after `.float()`. One of its pixels, printed both ways, shows the difference: the float prints with a decimal point, the two compare as equal, and only the [data type](#def-dtype) that stores the value differs.

> **NOTE:**
>
> *Remark 1* (Tensors made without data). A [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model)’s starting numbers do not come from a file. PyTorch has [functions](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) that make a [tensor](#def-tensor) of a given [shape](#def-shape) from nothing:
>
> Show code
>
> ``` python
> generator = torch.Generator().manual_seed(481)
> print(torch.zeros(2, 3))
> ```
>
>     tensor([[0., 0., 0.],
>             [0., 0., 0.]])
>
> Show code
>
> ``` python
> print(torch.arange(4))
> ```
>
>     tensor([0, 1, 2, 3])
>
> Show code
>
> ``` python
> print(torch.rand(3, generator=generator))
> ```
>
>     tensor([0.9338, 0.9069, 0.7529])
>
> - `torch.zeros(2, 3)` is a 2 by 3 [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) of zeros, stored as 32-bit floating-point numbers.
> - `torch.arange(4)` counts from 0 and stops before 4. Its [data type](#def-dtype) is `torch.int64`, because it was given a whole number.
> - `torch.rand(3)` draws 3 [random](https://morrison-lab.github.io/pds/notation.html#def-random) numbers between 0 and 1. Passing a generator with a fixed [seed](https://morrison-lab.github.io/sds/simulation-studies.html#def-seed) makes it draw the same numbers each time the code is run from the start.

## 2.3 Reshaping and averaging

> **NOTE:**
>
> **Exercise 3 (Back to rows of 64)** Turn `images` into a [tensor](#def-tensor) with one row of 64 pixels per image, the arrangement the file stores.

> **NOTE:**
>
> *Solution 3*.
>
> Show code
>
> ``` python
> rows = images.reshape(-1, 64)
> print(rows.shape, torch.equal(rows, torch.tensor(pixels)))
> ```
>
>     torch.Size([1797, 64]) True
>
> `reshape(-1, 64)` asks for rows of 64 and lets PyTorch work out the number of rows, the `-1`. It reads the entries in order, last dimension fastest, so each image’s row 0 comes first, then its row 1, and so on, which undoes the `reshape(-1, 8, 8)` of [Solution 1](#sol-load-tensor). `torch.equal` confirms that the [shapes](#def-shape) and every entry match. The course overview’s [remark on the two arrangements](../chapters/course-overview.llms.md#rem-grid-or-vector) says which models take which.

> **NOTE:**
>
> **Exercise 4 (The average image of each digit)** Compute the average image of each digit, 0 to 9, as one [tensor](#def-tensor) of [shape](#def-shape) (10, 8, 8).

> **NOTE:**
>
> *Solution 4*.
>
> Show code
>
> ``` python
> averages = torch.stack(
>     [images[labels == k].float().mean(dim=0) for k in range(10)]
> )
> print(averages.shape)
> ```
>
>     torch.Size([10, 8, 8])
>
> `labels == k` is a [tensor](#def-tensor) of `True` and `False`, one per image, and indexing `images` with it keeps the images of digit `k`. `.mean(dim=0)` averages over dimension 0, the images, and leaves one average for each row and column. `torch.stack` puts the ten 8 by 8 averages along a new first dimension.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def draw_digits(grids):
> >     """Draw each 8 by 8 grid in `grids` side by side, titled by its index."""
> >     fig, axes = plt.subplots(1, len(grids), figsize=(8, 1.2), layout="constrained")
> >     for k, ax in enumerate(axes):
> >         ax.imshow(grids[k], cmap="gray_r", vmin=0, vmax=16)
> >         ax.set_title(str(k))
> >         ax.set_axis_off()
> >     plt.show()
> >
> > draw_digits(averages)
> > ```
> >
> > [![Ten small grayscale images in a row, the average image of each digit from 0 to 9. The average 0 is a dark ring around a light middle, and the average 1 is a dark vertical bar.](pytorch-basics_files/figure-html/unnamed-chunk-13-3.png)](pytorch-basics_files/figure-html/unnamed-chunk-13-3.png "Figure 2: The average image of each digit among the 1797 images,  from 0 (white) to 16 (black).")
> >
> > Figure 2: The average image of each digit among the 1797 images, from 0 (white) to 16 (black).

## 2.4 Tensors of different shapes

> **NOTE:**
>
> **Exercise 5 (Centering the images)** Subtract the average of all the images from each image, without a loop.

> **NOTE:**
>
> *Solution 5*.
>
> Show code
>
> ``` python
> mean_image = images.float().mean(dim=0)
> centered = images.float() - mean_image
> largest_mean = centered.mean(dim=0).abs().max().item()
> print(images.shape, mean_image.shape, centered.shape)
> ```
>
>     torch.Size([1797, 8, 8]) torch.Size([8, 8]) torch.Size([1797, 8, 8])
>
> Show code
>
> ``` python
> print(largest_mean)
> ```
>
>     5.816511361445009e-07
>
> `mean_image` has [shape](#def-shape) (8, 8), and `images` has shape (1797, 8, 8), yet PyTorch subtracts one from the other. It uses the one average image for every image, as if `mean_image` had been copied 1797 times along a new first dimension, without making the copies. Each pixel of `centered` now averages to 0 over the images, to within 5.8e-07, a floating-point rounding error.

> **NOTE:**
>
> **Definition 4 (Broadcasting)** **Broadcasting** is how an elementwise operation such as `+`, `-`, `*` or `/` combines two [tensors](#def-tensor) of different [shapes](#def-shape) [\[3, Sec. 2.1\]](#ref-goodfellow2016deep). Line the two shapes up from their last dimension backwards, and treat a dimension that one [tensor](#def-tensor) lacks at the front as having size 1. The shapes are compatible when, in every dimension, the two sizes are equal or one of them is 1. In each dimension, the result takes the size that is not 1, or the common size when the two are equal. A tensor with size 1 in a dimension uses its one entry along the whole of it. When the shapes are not compatible, PyTorch raises an error. PyTorch’s [broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html) page states the same rule, which PyTorch takes from NumPy.

> **NOTE:**
>
> **Example 4 (Broadcasting the average image)**  
>
> Show code
>
> ``` python
> print(torch.broadcast_shapes(images.shape, mean_image.shape))
> ```
>
>     torch.Size([1797, 8, 8])
>
> Show code
>
> ``` python
> print(torch.broadcast_shapes(images.shape, mean_image[0].shape))
> ```
>
>     torch.Size([1797, 8, 8])
>
> Show code
>
> ``` python
> print(torch.broadcast_shapes(images.shape, (len(images), 1, 1)))
> ```
>
>     torch.Size([1797, 8, 8])
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > row_names = ["images", "minus\nmean_image", "equals\ncentered"]
> > fig, axes = plt.subplots(3, 5, figsize=(6, 3.8), layout="constrained")
> > for k in range(5):
> >     axes[0, k].imshow(images[k], cmap="gray_r", vmin=0, vmax=16);
> >     axes[1, k].imshow(mean_image, cmap="gray_r", vmin=0, vmax=16);
> >     axes[2, k].imshow(centered[k], cmap="RdBu_r", vmin=-16, vmax=16);
> > for ax in axes.flat:
> >     ax.set_xticks([]);
> >     ax.set_yticks([]);
> > for ax, name in zip(axes[:, 0], row_names):
> >     ax.set_ylabel(name, rotation=0, ha="right", va="center");
> > plt.show()
> > ```
> >
> > [![Three rows of five 8 by 8 grids. The first row holds the first five images, the digits 0 to 4. The second row holds one blurred image, the average, drawn five times. The third row holds their differences, each with red pixels where the image has more ink than the average and blue pixels where it has less.](pytorch-basics_files/figure-html/unnamed-chunk-17-5.png)](pytorch-basics_files/figure-html/unnamed-chunk-17-5.png "Figure 3: The subtraction of Solution 5 for the first five images.  The one average image is used again for each of them.  Red pixels are above the average and blue ones below it.")
> >
> > Figure 3: The subtraction of [Solution 5](#sol-center-images) for the first five images. The one average image is used again for each of them. Red pixels are above the average and blue ones below it.
>
> In [Solution 5](#sol-center-images), the [shapes](#def-shape) (1797, 8, 8) and (8, 8) line up as 8 with 8, 8 with 8, and 1797 with a missing dimension, which counts as 1. So the result has [shape](#def-shape) (1797, 8, 8). A single row of the average image, of shape (8,), is also compatible: it is used for every row of every image. So is a shape of (1797, 1, 1), one number per image, which is used for every pixel of its image. `torch.broadcast_shapes` applies the rule to shapes alone, without any data.

> **NOTE:**
>
> **Exercise 6 (Scaling each image)** Divide each image by its own largest pixel, so that the largest pixel of every image is 1.

> **NOTE:**
>
> *Solution 6*.
>
> Show code
>
> ``` python
> largest = images.float().amax(dim=(1, 2))
> try:
>     images.float() / largest
> except RuntimeError as err:
>     print(textwrap.fill(str(err), 60))
> ```
>
>     The size of tensor a (8) must match the size of tensor b
>     (1797) at non-singleton dimension 2
>
> Show code
>
> ``` python
> largest = images.float().amax(dim=(1, 2), keepdim=True)
> scaled = images.float() / largest
> all_ones = bool((scaled.amax(dim=(1, 2)) == 1).all())
> print(largest.shape, scaled.shape, all_ones)
> ```
>
>     torch.Size([1797, 1, 1]) torch.Size([1797, 8, 8]) True
>
> `.amax(dim=(1, 2))` takes the largest pixel over each image’s rows and columns, giving one number per image, a [tensor](#def-tensor) of [shape](#def-shape) (1797,). Dividing by it fails. By [Definition 4](#def-broadcasting), the last dimensions line up first, and they are 8 and 1797. These sizes differ, and neither is 1. `keepdim=True` makes `.amax` keep the two dimensions it reduced, with size 1. So the largest pixels have shape (1797, 1, 1), and that shape broadcasts against (1797, 8, 8) as in [Example 4](#exm-broadcasting). Every scaled image has 1 as its largest pixel.

## 2.5 Matrix products

> **NOTE:**
>
> **Exercise 7 (The center ink as a matrix product)** An image’s [center ink](../chapters/course-overview.llms.md#sol-zero-or-one) is the average of 8 of its pixels, the ones in rows 2 to 5 and columns 3 and 4, counting from 0. PyTorch computes a [matrix product](https://morrison-lab.github.io/lads/linear-algebra-matrix-multiplication.html#def-matrix-mult) with `@`. Take `rows` from [Exercise 3](#exr-flatten), with one image’s 64 pixels in each row. Which [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) `w` of 64 numbers makes `rows.float() @ w` the center ink of every image?

> **NOTE:**
>
> *Solution 7*. Each entry of `rows.float() @ w` multiplies one image’s 64 pixels by the 64 numbers in `w`, pixel by pixel, and adds up the 64 results. That sum is the average of the 8 center pixels when `w` is 1/8 at those pixels and 0 at the other 56.
>
> Show code
>
> ``` python
> weight_grid = torch.zeros(8, 8)
> weight_grid[2:6, 3:5] = 1 / 8
> w = weight_grid.reshape(64)
> ink = rows.float() @ w
>
> ink_by_slice = images[:, 2:6, 3:5].float().mean(dim=(1, 2))
> ink_gap = (ink - ink_by_slice).abs().max().item()
> print(rows.shape, w.shape, ink.shape)
> ```
>
>     torch.Size([1797, 64]) torch.Size([64]) torch.Size([1797])
>
> Show code
>
> ``` python
> print(ink[:5], ink_gap)
> ```
>
>     tensor([ 0.3750, 15.8750, 11.3750,  8.2500,  9.1250]) 0.0
>
> - Setting the [weights](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight) on an 8 by 8 grid and then reshaping it, as in [Solution 3](#sol-flatten), puts each weight at its own pixel’s place among the 64.
> - The [shapes](#def-shape) (1797, 64) and (64,) give a result of shape (1797,), one number per image.
> - `.float()` is needed because `@` refuses two different [data types](#def-dtype): `rows` holds [integers](https://morrison-lab.github.io/mcs/chapters/divisibility.html#def-integers), and `torch.zeros` makes 32-bit floats.
> - The average of the center pixels taken directly, `ink_by_slice`, holds the same numbers, exactly.
> - `rows * w` is not a [matrix product](https://morrison-lab.github.io/lads/linear-algebra-matrix-multiplication.html#def-matrix-mult). `*` multiplies entry by entry, with [broadcasting](#def-broadcasting), and gives a [tensor](#def-tensor) of shape (1797, 64). Summing each of its rows gives the matrix product.

> **NOTE:**
>
> **Exercise 8 (A difference that should be zero)** Store the [weights](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-weight) of [Solution 7](#sol-weighted-ink) as a column instead, a [tensor](#def-tensor) `w_column` of [shape](#def-shape) (64, 1). Then `ink_column = rows.float() @ w_column` holds the same numbers as `ink`, but its shape is (1797, 1) where that of `ink` is (1797,). What is the average of the squared differences, `((ink_column - ink) ** 2).mean()`?

> **NOTE:**
>
> *Solution 8*.
>
> Show code
>
> ``` python
> w_column = w.reshape(64, 1)
> ink_column = rows.float() @ w_column
> wrong_differences = ink_column - ink
> wrong_average = (wrong_differences**2).mean().item()
> right_average = ((ink_column[:, 0] - ink) ** 2).mean().item()
> print(ink_column.shape, ink.shape, wrong_differences.shape)
> ```
>
>     torch.Size([1797, 1]) torch.Size([1797]) torch.Size([1797, 1797])
>
> Show code
>
> ``` python
> print(wrong_average, right_average)
> ```
>
>     25.488109588623047 0.0
>
> The average of the squared differences is 25.5, not 0. By [Definition 4](#def-broadcasting), the [shapes](#def-shape) line up as 1 with 1797, and 1797 with a missing dimension. Both pairs of sizes are compatible, so the result has shape (1797, 1797). Its entry in row $i$ and column $j$ is image $i$’s ink minus image $j$’s ink.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > corner = wrong_differences[:5, :5]
> > fig, ax = plt.subplots(figsize=(4, 3.6), layout="constrained")
> > ax.imshow(corner, cmap="RdBu_r", vmin=-32, vmax=32);
> > for i in range(5):
> >     for j in range(5):
> >         ax.text(j, i, f"{corner[i, j].item():.1f}", ha="center", va="center");
> >     outline = Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, linewidth=2)
> >     ax.add_patch(outline);
> > ax.set_xlabel("image whose ink is subtracted (ink)");
> > ax.set_ylabel("image it is subtracted from (ink_column)");
> > plt.show()
> > ```
> >
> > [![A 5 by 5 grid of the differences between the center inks of the first five images. The five entries on the diagonal, outlined in black, are 0, and the other 20 are not.](pytorch-basics_files/figure-html/unnamed-chunk-23-7.png)](pytorch-basics_files/figure-html/unnamed-chunk-23-7.png "Figure 4: The first five rows and columns of ink_column - ink.  Only the outlined entries compare an image with itself. ")
> >
> > Figure 4: The first five rows and columns of `ink_column - ink`. Only the outlined entries compare an image with itself.
>
> PyTorch raises no error, and the average is one number, whether the comparison was right or wrong. So a [mean squared error](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-mse) computed from two [tensors](#def-tensor) of such [shapes](#def-shape) shows no sign of the mistake, though it compares each [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) with every image’s label. Taking the one column out, as `ink_column[:, 0]`, gives shape (1797,), and the average is then 0. Printing the shape of each difference catches this mistake.

## 2.6 Tensors and NumPy arrays

> **NOTE:**
>
> **Exercise 9 (Changing a tensor made from an array)** [`torch.from_numpy`](https://docs.pytorch.org/docs/stable/generated/torch.from_numpy.html) also makes a [tensor](#def-tensor) from a NumPy array. Make one tensor with `torch.from_numpy` from a copy of `pixels`, and one with `torch.tensor` from another copy. Set the first entry of each tensor to 99. Which of the two arrays changes?

> **NOTE:**
>
> *Solution 9*.
>
> Show code
>
> ``` python
> shared_array, copied_array = pixels.copy(), pixels.copy()
> shared = torch.from_numpy(shared_array)
> copied = torch.tensor(copied_array)
> shared[0, 0] = 99
> copied[0, 0] = 99
> print(shared_array[0, 0], copied_array[0, 0])
> ```
>
>     99 0
>
> Only the array given to `torch.from_numpy` changes, from 0 to 99. That [tensor](#def-tensor) uses the array’s own memory. `torch.tensor` copies the numbers, so its array keeps 0. The tensor method `.numpy()` shares memory the same way, in the other direction. Sharing saves time and memory on large arrays, but a change to either one changes the other.

## 2.7 Devices

> **NOTE:**
>
> **Definition 5 (Device)** A [tensor](#def-tensor)’s **device** is the processor whose memory holds its entries, and on which operations on the tensor run: the CPU, or a GPU (in PyTorch, `"cuda"` for an NVIDIA GPU). PyTorch makes a tensor on the CPU unless told otherwise, `.to()` copies a tensor to another device, and an operation on two [tensors](#def-tensor) needs both on the same device.

> **NOTE:**
>
> **Example 5 (Where the digits live)**  
>
> Show code
>
> ``` python
> has_gpu = torch.cuda.is_available()
> print(images.device, has_gpu)
> ```
>
>     cpu False
>
> `images` was made without naming a [device](#def-device), so it lives on the CPU. `torch.cuda.is_available()` says whether this computer has an NVIDIA GPU that PyTorch can use; it returned `False` on the computer that built this page. Where it returns `True`, `images.to("cuda")` makes a copy of `images` on the GPU.

> **NOTE:**
>
> PyTorch’s [tensors tutorial](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html) shows more ways to make, index and combine tensors. Its notes on [broadcasting](https://docs.pytorch.org/docs/stable/notes/broadcasting.html) give the rules for an operation on two tensors of different [shapes](#def-shape).

# 3 Automatic differentiation

## 3.1 The soft 0-or-1 rule

The rest of this page differentiates the [soft 0-or-1 rule](../chapters/ml-review.llms.md#exr-log-loss-curve) of the [machine learning review](../chapters/ml-review.llms.md). Among the images of 0s and 1s, it gives each image the probability $\hprob = \sigmoidf{\predvar - \param}$ of being a 1, where $\predvar$ is the image’s [center ink](../chapters/course-overview.llms.md#sol-zero-or-one), its average pixel over rows 2 to 5 and columns 3 and 4, and $\param$ is the rule’s cutoff. Its mean [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss) over those $\nobs$ images, its [empirical risk](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-empirical-risk) under that loss, is

$$\empriskf{\param} = -\avgin \sb{\outvar_i \log \hprob_i + (1 - \outvar_i) \log (1 - \hprob_i)},$$

where $\outvar_i$ is 1 if image $i$ is a 1 and 0 if it is a 0.

> **NOTE:**
>
> **Exercise 10 (The data for the soft rule)** From `images` and `labels`, make a [tensor](#def-tensor) of the center ink $\predvar_i$ of each image of a 0 or a 1, stored as 64-bit floating-point numbers, and a tensor of the matching $\outvar_i$.

> **NOTE:**
>
> *Solution 10*.
>
> Show code
>
> ``` python
> center_ink = images[:, 2:6, 3:5].double().mean(dim=(1, 2))
> is_01 = (labels == 0) | (labels == 1)
> ink_01 = center_ink[is_01]
> is_one = (labels[is_01] == 1).double()
> n_01 = len(ink_01)
> print(n_01)
> ```
>
>     360
>
> Show code
>
> ``` python
> print(ink_01[:5])
> ```
>
>     tensor([ 0.3750, 15.8750,  3.0000, 14.1250,  2.5000], dtype=torch.float64)
>
> Show code
>
> ``` python
> print(is_one[:5])
> ```
>
>     tensor([0., 1., 0., 1., 0.], dtype=torch.float64)
>
> `center_ink` averages the same 8 pixels as `ink_by_slice` in [Solution 7](#sol-weighted-ink): `images[:, 2:6, 3:5]` keeps rows 2 to 5 and columns 3 and 4 of every image, and `.mean(dim=(1, 2))` averages over them, leaving one number per image. `.double()` converts to 64-bit floats, `torch.float64`, so that later comparisons of derivatives are not limited by 32-bit rounding. There are $\nobs$ = 360 images of 0s and 1s.

## 3.2 The slope by hand

> **NOTE:**
>
> **Exercise 11 (The slope of the log loss)** Find the derivative $\dif{\emprisk}{\param}$ of the mean [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss) with respect to the cutoff.
>
> > **TIP:**
> >
> > The [logistic function](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#exm-logistic-function) has derivative $\sigmoid'(z) = \sigmoidf{z}\paren{1 - \sigmoidf{z}}$ ([lds](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#thm-logistic-derivative)).

> **NOTE:**
>
> *Solution 11*. Write $\obsloss{i}$ for image $i$’s [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss), $\obsloss{i} = -\outvar_i \log \hprob_i - (1 - \outvar_i) \log (1 - \hprob_i)$. Its derivative with respect to $\hprob_i$ is
>
> $$\dif{\obsloss{i}}{\hprob_i} = -\frac{\outvar_i}{\hprob_i} + \frac{1 - \outvar_i}{1 - \hprob_i}.$$
>
> Since $\hprob_i = \sigmoidf{\predvar_i - \param}$, the chain rule and the derivative of the logistic function give
>
> $$\begin{aligned}
> \dif{\hprob_i}{\param}
> &= \sigmoid'(\predvar_i - \param) \cdot \dif{}{\param} (\predvar_i - \param) \\
> &= \hprob_i (1 - \hprob_i) \cdot (-1) \\
> &= -\hprob_i (1 - \hprob_i).
> \end{aligned}$$
>
> Multiplying the two,
>
> $$\begin{aligned}
> \dif{\obsloss{i}}{\param}
> &= \dif{\obsloss{i}}{\hprob_i} \cdot \dif{\hprob_i}{\param} \\
> &= \paren{-\frac{\outvar_i}{\hprob_i} + \frac{1 - \outvar_i}{1 - \hprob_i}} \cdot \paren{-\hprob_i (1 - \hprob_i)} \\
> &= \outvar_i (1 - \hprob_i) - (1 - \outvar_i) \hprob_i \\
> &= \outvar_i - \outvar_i \hprob_i - \hprob_i + \outvar_i \hprob_i \\
> &= \outvar_i - \hprob_i.
> \end{aligned}$$
>
> $\emprisk$ is the mean of the $\obsloss{i}$, so its derivative is the mean of theirs:
>
> $$\dif{\emprisk}{\param} = \avgin (\outvar_i - \hprob_i).$$

> **NOTE:**
>
> **Theorem 1 (The slope of the soft rule’s log loss)** The mean [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss) $\emprisk$ of the [soft 0-or-1 rule](../chapters/ml-review.llms.md#exr-log-loss-curve) has derivative
>
> $$\dif{\emprisk}{\param} = \avgin (\outvar_i - \hprob_i)$$
>
> with respect to its cutoff $\param$.

> **NOTE:**
>
> *Proof*. By [Solution 11](#sol-log-loss-slope). The rule is a [logistic regression](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#def-logistic-regression) whose coefficient on $\predvar$ is fixed at 1 and whose intercept is $-\param$, so the formula is also the negative of the intercept component of [lds’s gradient of the log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-cross-entropy-gradient.html#thm-logistic-gradient), divided by $\nobs$ to give the mean.

> **NOTE:**
>
> **Example 6 (The slope at a cutoff of 5)**  
>
> Show code
>
> ``` python
> x_np, y_np = ink_01.numpy(), is_one.numpy()
> p_np = 1 / (1 + np.exp(-(x_np - 5)))
> share_of_ones = np.mean(y_np)
> mean_prob_at_5 = np.mean(p_np)
> slope_by_hand = share_of_ones - mean_prob_at_5
> print(share_of_ones, mean_prob_at_5, slope_by_hand)
> ```
>
>     0.5055555555555555 0.5473628863066621 -0.04180733075110654
>
> By [Theorem 1](#thm-log-loss-slope), the slope is the share of 1s among the images minus the average probability the rule gives them. The 1s make up a share of 0.506 of the 360 images, and at $\param = 5$ the rule’s average probability of a 1 is 0.547. So the slope at $\param = 5$ is -0.0418. It is negative, so raising the cutoff slightly from 5 lowers the [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss). The slope is 0 at the cutoff where the average probability equals the share of 1s.

## 3.3 The slope by autograd

> **NOTE:**
>
> **Exercise 12 (Asking PyTorch for the slope)** Write a function that computes $\empriskf{\param}$ with PyTorch operations. Make $\param = 5$ a [tensor](#def-tensor) created with `requires_grad=True`, compute $\empriskf{5}$, and pass both to [`torch.autograd.grad`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html). How far is the result from the [slope](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) computed by hand in [Example 6](#exm-log-loss-slope)?

> **NOTE:**
>
> *Solution 12*.
>
> Show code
>
> ``` python
> def mean_log_loss(theta):
>     """Mean log loss of the soft 0-or-1 rule with cutoff `theta`."""
>     p = torch.sigmoid(ink_01 - theta)
>     return -torch.mean(is_one * torch.log(p) + (1 - is_one) * torch.log(1 - p))
>
> theta = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
> loss = mean_log_loss(theta)
> (slope_by_autograd,) = torch.autograd.grad(loss, theta)
> slope_gap = abs(slope_by_autograd.item() - slope_by_hand)
> print(loss)
> ```
>
>     tensor(0.0853, dtype=torch.float64, grad_fn=<NegBackward0>)
>
> Show code
>
> ``` python
> print(slope_by_autograd.item(), slope_by_hand, slope_gap)
> ```
>
>     -0.04180733075110652 -0.04180733075110654 2.0816681711721685e-17
>
> `torch.autograd.grad` returns -0.0418. It differs from the [slope](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) by hand by 2.1e-17, a floating-point rounding error.
>
> The code for $\emprisk$ says nothing about its derivative. Because `theta` was made with `requires_grad=True`, PyTorch recorded each operation that turned it into `loss` (the subtraction `ink_01 - theta`, the logistic function, and each operation after them, down to the mean and its change of sign), and `torch.autograd.grad` applied the chain rule to those operations, one at a time. The `grad_fn` that `loss` prints is the record of its last operation.

> **NOTE:**
>
> **Definition 6 (Automatic differentiation (autodiff))** **Automatic differentiation**, also called **autodiff**, computes the derivatives of a function that is given as code, by applying the chain rule to the elementary operations the code performs as it runs [\[1\]](#ref-paszke2019pytorch), [\[3, Sec. 6.5\]](#ref-goodfellow2016deep).
>
> PyTorch implements it in its `torch.autograd` module. The result is the exact derivative of the operations the code performs, up to floating-point rounding. Automatic differentiation is neither symbolic differentiation, which manipulates a formula for the function, nor numerical differentiation, which approximates a derivative from the function’s values at nearby points. lds’s [backpropagation](https://morrison-lab.github.io/lds/chapters/backpropagation.html) chapter derives by hand the derivatives that autodiff computes for a neural network.

> **NOTE:**
>
> **Example 7 (The slope at three cutoffs)** [Solution 12](#sol-autograd-slope) is [automatic differentiation](#def-automatic-differentiation): PyTorch was given only the code for $\emprisk$, and returned its [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) at $\param = 5$. The same code gives the derivative at any other cutoff:
>
> Show code
>
> ``` python
> three_cutoffs = [2.0, 5.0, 12.0]
> three_losses, three_slopes = [], []
> for c in three_cutoffs:
>     theta = torch.tensor(c, dtype=torch.float64, requires_grad=True)
>     loss = mean_log_loss(theta)
>     (slope,) = torch.autograd.grad(loss, theta)
>     three_losses.append(loss.item())
>     three_slopes.append(slope.item())
> print([round(s, 3) for s in three_slopes])
> ```
>
>     [-0.201, -0.042, 0.148]
>
> Show code
>
> ``` python
> # The loss at a grid of cutoffs, to draw its curve.
> cutoffs = np.arange(0, 16.005, 0.01)
> with torch.no_grad():
>     grid_loss = [mean_log_loss(torch.tensor(c)).item() for c in cutoffs]
> print(len(cutoffs))
> ```
>
>     1601
>
> The figure’s curve joins the losses at these 1601 cutoffs, from 0 to 16.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
> > ax.plot(cutoffs, grid_loss, color="gray");
> > for c, height, slope_c in zip(three_cutoffs, three_losses, three_slopes):
> >     ends = np.array([c - 1.5, c + 1.5])
> >     line = height + slope_c * (ends - c)
> >     ax.plot(ends, line, linewidth=2.5, label=f"slope {slope_c:.2f}");
> >     ax.plot(c, height, "o", color="black", markersize=4);
> > ax.set_xlabel(r"cutoff $\theta$");
> > ax.set_ylabel("mean log loss");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![The U-shaped curve of mean log loss against the cutoff, from 0 to 16, with a short straight line touching it at cutoffs 2, 5 and 12. The line at 2 slopes down, the one at 5 slopes down less steeply, and the one at 12 slopes up.](pytorch-basics_files/figure-html/unnamed-chunk-34-9.png)](pytorch-basics_files/figure-html/unnamed-chunk-34-9.png "Figure 5: The mean log loss \emprisk against the cutoff.  Each short line has the slope that PyTorch computed at its black point. ")
> >
> > Figure 5: The mean [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss) $\emprisk$ against the cutoff. Each short line has the [slope](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-slope) that PyTorch computed at its black point.
>
> The [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is negative at 2 and at 5, so a slightly larger cutoff gives a smaller [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) there. It is positive at 12, so a slightly smaller cutoff gives a smaller loss there.

## 3.4 Gradient descent with autograd

> **NOTE:**
>
> **Exercise 13 (Finding the cutoff by gradient descent)** Run 100 steps of [gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#the-algorithm) on $\emprisk$, starting from $\param = 0$ with learning rate $\learnrate = 4$, with each step’s derivative from `torch.autograd.grad`. Where does $\param$ end up?

> **NOTE:**
>
> *Solution 13*.
>
> Show code
>
> ``` python
> learning_rate = 4.0
> theta = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
> descent_path = [theta.item()]
> for step in range(100):
>     (slope,) = torch.autograd.grad(mean_log_loss(theta), theta)
>     with torch.no_grad():
>         theta -= learning_rate * slope
>     descent_path.append(theta.item())
> theta_descent = descent_path[-1]
> (final_slope,) = torch.autograd.grad(mean_log_loss(theta), theta)
> theta_grid = cutoffs[np.argmin(grid_loss)]
> print(theta_descent, final_slope.item(), theta_grid)
> ```
>
>     6.59960743783184 -6.833215346312323e-06 6.6000000000000005
>
> [Gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#the-algorithm) ends at $\param$ = 6.5996, where the slope is -6.8e-06. The lowest [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) on the grid is at 6.60, the cutoff found in [the review’s solution](../chapters/ml-review.llms.md#sol-smooth-loss).
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > first_steps = np.array(descent_path[:11])
> > with torch.no_grad():
> >     first_losses = [mean_log_loss(torch.tensor(c)).item() for c in first_steps]
> >     last_loss = mean_log_loss(torch.tensor(theta_descent)).item()
> > fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
> > ax.plot(cutoffs, grid_loss, color="gray");
> > ax.plot(first_steps, first_losses, "o", label="start and steps 1 to 10");
> > ax.plot(theta_descent, last_loss, "*", markersize=14, label="after 100 steps");
> > ax.set_xlabel(r"cutoff $\theta$");
> > ax.set_ylabel("mean log loss");
> > ax.legend();
> > plt.show()
> > ```
> >
> > [![The U-shaped curve of mean log loss against the cutoff, with a dot at the start and after each of the first 10 steps. The dots start at cutoff 0, high on the left side, and move right and down the curve. Each move is shorter than the one before it. A star marks the cutoff after 100 steps, at the lowest point of the curve.](pytorch-basics_files/figure-html/unnamed-chunk-37-11.png)](pytorch-basics_files/figure-html/unnamed-chunk-37-11.png "Figure 6: The path of gradient descent down the loss curve. The learning rate is the same at every step, so the moves get shorter because the slope gets closer to 0.")
> >
> > Figure 6: The path of [gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#the-algorithm) down the [loss](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function) curve. The [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) is the same at every step, so the moves get shorter because the [slope](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) gets closer to 0.
>
> The update runs inside `torch.no_grad()`, which tells PyTorch not to record it: the step is a change to $\param$, not part of the loss. Without it, the in-place subtraction would raise an error, because PyTorch refuses to record an in-place change to a [tensor](#def-tensor) that was created with `requires_grad=True`.

# 4 Training a model

## 4.1 The soft rule as a PyTorch model

> **NOTE:**
>
> **Exercise 14 (The soft rule as a PyTorch model)** Write the [soft 0-or-1 rule](../chapters/ml-review.llms.md#exr-log-loss-curve) as a subclass of PyTorch’s `nn.Module` whose cutoff is an `nn.Parameter` that starts at 0.

> **NOTE:**
>
> *Solution 14*.
>
> Show code
>
> ``` python
> from torch import nn
>
>
> class SoftRule(nn.Module):
>     """The soft 0-or-1 rule, with its cutoff as a parameter."""
>
>     def __init__(self):
>         super().__init__()
>         self.cutoff = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
>
>     def forward(self, ink):
>         return torch.sigmoid(ink - self.cutoff)
>
>
> rule = SoftRule()
> print(list(rule.parameters()))
> ```
>
>     [Parameter containing:
>     tensor(0., dtype=torch.float64, requires_grad=True)]
>
> - `__init__` runs `nn.Module`’s own setup, then creates the cutoff. Assigning an `nn.Parameter`, a wrapped [tensor](#def-tensor), to an attribute of the rule registers it, so `rule.parameters()` returns it, as the printout shows. An `nn.Parameter` is created with `requires_grad=True`.
> - `forward` computes the probability of a 1 for each image’s center ink. Calling the rule, as `rule(ink_01)`, runs `forward`.

> **NOTE:**
>
> **Definition 7 (PyTorch module)** A **PyTorch module** is an object whose class inherits from `nn.Module` [\[1\]](#ref-paszke2019pytorch). Its `forward` method computes its output from its [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input). It can hold [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), each stored as an `nn.Parameter`, and it can hold other modules. Its `.parameters()` method returns its own parameters and those of every module assigned to one of its attributes, so one call returns all the parameters of a [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) that is built from smaller parts.
>
> Python also uses “module” for a file of code that `import` loads, such as `textwrap`. The two meanings are unrelated.

> **NOTE:**
>
> **Example 8 (Modules with and without parameters)**  
>
> Show code
>
> ``` python
> logistic = nn.Sigmoid()
> rule_names = [name for name, _ in rule.named_parameters()]
> logistic_names = [name for name, _ in logistic.named_parameters()]
> same_output = torch.equal(rule(ink_01), logistic(ink_01 - rule.cutoff))
> print(rule_names, logistic_names, same_output)
> ```
>
>     ['cutoff'] [] True
>
> `rule` from [Solution 14](#sol-soft-rule-module) is a [PyTorch module](#def-module) with one [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter), named `cutoff`. `nn.Sigmoid()` is a PyTorch module too, the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function), and it has no parameters: there is nothing in it to fit. Subtracting the cutoff and calling `nn.Sigmoid()` gives the same [probabilities](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) as calling `rule`.

> **NOTE:**
>
> **Exercise 15 (Training the soft rule with an optimizer)** Train a `SoftRule` from [Solution 14](#sol-soft-rule-module) with `torch.optim.SGD`, using the start, learning rate and number of steps of [Exercise 13](#exr-autograd-descent).

> **NOTE:**
>
> *Solution 15*.
>
> Show code
>
> ``` python
> rule = SoftRule()
> optimizer = torch.optim.SGD(rule.parameters(), lr=learning_rate)
> for step in range(100):
>     optimizer.zero_grad()
>     loss = nn.functional.binary_cross_entropy(rule(ink_01), is_one)
>     loss.backward()
>     optimizer.step()
> theta_module = rule.cutoff.item()
> module_gap = abs(theta_module - theta_descent)
> print(theta_module, module_gap)
> ```
>
>     6.59960743783184 0.0
>
> The trained `SoftRule` has its cutoff at 6.5996, where the loop of [Solution 13](#sol-autograd-descent) ended, exactly. The code splits that loop into the parts that `torch.optim` expects:
>
> - [`nn.functional.binary_cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.binary_cross_entropy.html) computes the mean [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss), $\emprisk$, from the probabilities and the 0-or-1 labels.
> - `optimizer.zero_grad()` clears the gradient stored from the previous step.
> - `loss.backward()` computes the derivative of the loss with respect to the cutoff, as `torch.autograd.grad` did, but stores it in the cutoff’s `.grad` instead of returning it.
> - `optimizer.step()` moves the cutoff by minus the learning rate times its `.grad`, the update that [Solution 13](#sol-autograd-descent) ran inside `torch.no_grad()`.

> **NOTE:**
>
> **Definition 8 (Training step)** A **training step** in PyTorch updates a model’s [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) once, in four stages:
>
> 1.  `optimizer.zero_grad()` clears the gradient stored in each [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter)’s `.grad`;
> 2.  calling the model, and then the [loss function](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-loss-function), computes the loss on a batch of data;
> 3.  `loss.backward()` computes the gradient of the loss with respect to each parameter, by [automatic differentiation](#def-automatic-differentiation), and adds it to that parameter’s `.grad`;
> 4.  `optimizer.step()` updates each parameter using its `.grad`, by the rule of the optimizer, such as [gradient descent](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#the-algorithm) for `torch.optim.SGD`.
>
> Training repeats the step, over the whole [training set](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-training-set) or over one batch of it at a time.

> **NOTE:**
>
> **Example 9 (One step of the soft rule)**  
>
> Show code
>
> ``` python
> one_rule = SoftRule()
> one_optimizer = torch.optim.SGD(one_rule.parameters(), lr=learning_rate)
> grad_at_start = one_rule.cutoff.grad
> one_optimizer.zero_grad()
> one_loss = nn.functional.binary_cross_entropy(one_rule(ink_01), is_one)
> one_loss.backward()
> grad_after_backward = one_rule.cutoff.grad.item()
> one_optimizer.step()
> cutoff_after_step = one_rule.cutoff.item()
> print(grad_at_start, grad_after_backward, cutoff_after_step)
> ```
>
>     None -0.3759104821764343 1.5036419287057372
>
> The code runs the first [training step](#def-training-step) of [Solution 15](#sol-train-soft-rule) one call at a time. A new [parameter](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) has no stored gradient, so its `.grad` is `None`. After `loss.backward()`, the cutoff’s `.grad` holds the slope of $\emprisk$ at $\param = 0$, -0.3759. Then `optimizer.step()` moves the cutoff from 0 to $0 - 4 \times (-0.3759) = 1.5036$.

## 4.2 Leaving out `zero_grad`

> **NOTE:**
>
> **Exercise 16 (Leaving out `zero_grad`)** What happens to the cutoff of a new `SoftRule` trained as in [Solution 15](#sol-train-soft-rule), but without the call to `optimizer.zero_grad()`?

> **NOTE:**
>
> *Solution 16*.
>
> Show code
>
> ``` python
> stale_rule = SoftRule()
> stale_optimizer = torch.optim.SGD(stale_rule.parameters(), lr=learning_rate)
> stale_grads, stale_cutoffs = [], [0.0]
> for step in range(100):
>     loss = nn.functional.binary_cross_entropy(stale_rule(ink_01), is_one)
>     loss.backward()
>     stale_grads.append(stale_rule.cutoff.grad.item())
>     stale_optimizer.step()
>     stale_cutoffs.append(stale_rule.cutoff.item())
> theta_stale = stale_cutoffs[-1]
> sides = np.sign(np.array(stale_cutoffs) - theta_module)
> n_crossings = int(np.sum(sides[1:] != sides[:-1]))
> print(theta_stale, stale_grads[:2], min(stale_cutoffs), max(stale_cutoffs))
> ```
>
>     13.715047620391509 [-0.3759104821764343, -0.619865330559432] -0.20192185662741569 14.864360430182934
>
> Show code
>
> ``` python
> print(n_crossings)
> ```
>
>     13
>
> The cutoff ends at 13.7150, not at 6.5996.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
> > ax.axhline(theta_module, color="gray", linestyle=":");
> > ax.plot(descent_path, label="with zero_grad");
> > ax.plot(stale_cutoffs, label="without zero_grad");
> > ax.set_xlabel("step");
> > ax.set_ylabel(r"cutoff $\theta$");
> > ax.set_ylim(-1, 20);
> > ax.legend(loc="upper center", ncols=2);
> > plt.show()
> > ```
> >
> > [![The cutoff against the step number, for 100 steps. With the stored gradient cleared at each step, the cutoff rises and levels off at a dotted line, the cutoff with the lowest loss. Without clearing it, the cutoff swings from far below the line to far above it and back, and the swings are as large at the end as at the start.](pytorch-basics_files/figure-html/unnamed-chunk-45-13.png)](pytorch-basics_files/figure-html/unnamed-chunk-45-13.png "Figure 7: The cutoff during training with and without optimizer.zero_grad().  The dotted line marks 6.5996,  the final cutoff of the run with the call. ")
> >
> > Figure 7: The cutoff during [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) with and without `optimizer.zero_grad()`. The dotted line marks 6.5996, the final cutoff of the run with the call.
>
> `loss.backward()` adds each new gradient to the one already in `.grad`. So without `optimizer.zero_grad()`, the gradient used at each step is the sum of the gradients of every step so far. The first step is the same as in [Example 9](#exm-training-step), with `.grad` at -0.3759. At the second step, `.grad` is -0.6199, the first step’s gradient plus the second’s. When the cutoff first passes the dotted line, the sum is still negative, so the next step moves the cutoff further past it. Over the 100 steps, the cutoff goes from -0.20 to 14.86 and crosses the line 13 times.
>
> PyTorch adds rather than replaces so that a gradient can be built up over several backward passes, for example over pieces of a batch too large to fit in memory at once.

# References

\[1\]

A. Paszke *et al.*, “PyTorch: An imperative style, high-performance deep learning library,” in *Advances in neural information processing systems*, 2019. Available: <https://arxiv.org/abs/1912.01703>

\[2\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[3\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

Back to top
