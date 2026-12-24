# Loading Data in Minibatches

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2026-12-23

Show code

``` downlit
# The Python chunks on this page import these; reticulate provisions them.
# Attaching reticulate gives the inline R its `py` object.
library(reticulate)
source("../tools/use-torch.R")
use_torch(c("numpy", "pandas"))
```

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers part of his module on the course’s tools. The exercises are new.

# 1 Welcome

## 1.1 Plan for this lecture

The [optimization chapter](../chapters/optimization.llms.md) cut its [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) out of two [tensors](../chapters/pytorch-basics.llms.md#def-tensor) that held the whole [training set](https://morrison-lab.github.io/lds/chapters/first-model.html#def-training-set). This lecture hands that job to PyTorch, so that one [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) function works for more than one [dataset](https://morrison-lab.github.io/sds/model-validation.html#def-data-set) and more than one [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network):

1.  how PyTorch asks for one example at a time;
2.  how to compute examples only when PyTorch asks for them;
3.  how PyTorch gathers examples into [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch);
4.  which parts of a training program change from one problem to the next, and which part a library can supply.

## 1.2 The cars

Show code

``` python
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

auto = pd.read_csv("data/auto.csv")
measured = ["cylinders", "displacement", "horsepower",
            "weight", "acceleration", "year"]
x = torch.tensor(auto[measured].to_numpy(), dtype=torch.float32)
mpg = torch.tensor(auto["mpg"].to_numpy(), dtype=torch.float32)
print(x.shape, mpg.shape)
```

    torch.Size([392, 6]) torch.Size([392])

Show code

``` python
print(auto[["name", "mpg"] + measured].head(3).T)
```

                                          0                  1                   2
    name          chevrolet chevelle malibu  buick skylark 320  plymouth satellite
    mpg                                18.0               15.0                18.0
    cylinders                             8                  8                   8
    displacement                      307.0              350.0               318.0
    horsepower                          130                165                 150
    weight                             3504               3693                3436
    acceleration                       12.0               11.5                11.0
    year                                 70                 70                  70

The [Auto data](https://morrison-lab.github.io/lds/chapters/course-overview.html#dat-auto) hold 392 cars from the UCI Auto MPG [dataset](https://morrison-lab.github.io/sds/model-validation.html#def-data-set) [\[1\]](#ref-quinlan1993auto), from a local copy, [`data/auto.csv`](data/auto.csv). The [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) are 6 measurements of each car, and the [target](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable) is its fuel economy in miles per gallon.

Show code

``` python
_ = torch.manual_seed(481)
n_train = 300
order = torch.randperm(len(x))
x_train, mpg_train = x[order[:n_train]], mpg[order[:n_train]]
x_valid, mpg_valid = x[order[n_train:]], mpg[order[n_train:]]
center, spread = x_train.mean(dim=0), x_train.std(dim=0)
x_train = (x_train - center) / spread
x_valid = (x_valid - center) / spread
print(len(x_train), len(x_valid))
```

    300 92

A [random](https://morrison-lab.github.io/pds/notation.html#def-random) 300 cars form the [training set](https://morrison-lab.github.io/lds/chapters/first-model.html#def-training-set), and the other 92 form the [validation set](https://morrison-lab.github.io/sds/model-validation.html#def-validation-set). Each measurement is rescaled by its mean and [standard deviation](https://morrison-lab.github.io/pds/variance-covariance.html#def-sd) over the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) cars.

# 2 Examples on request

## 2.1 One car at a time

> **NOTE:**
>
> **Exercise 1 (One car at a time)** PyTorch’s `TensorDataset` wraps [tensors](../chapters/pytorch-basics.llms.md#def-tensor) whose first dimension has one position for each example. Suppose `cars = TensorDataset(x_train, mpg_train)` wraps the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) cars. What does `cars[0]` return?

> **NOTE:**
>
> *Solution 1*.
>
> Show code
>
> ``` python
> cars = TensorDataset(x_train, mpg_train)
> print(cars[0])
> ```
>
>     (tensor([-0.8738, -0.3846, -0.3367, -0.4865, -0.3969,  1.7056]), tensor(26.))
>
> Show code
>
> ``` python
> print(len(cars))
> ```
>
>     300
>
> `cars[0]` is the first [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) car: its 6 rescaled measurements, and its miles per gallon. `len(cars)` is the number of training cars, 300.

> **NOTE:**
>
> **Definition 1 (Map-style dataset)** A **map-style dataset** in PyTorch is a Python object `dataset` that answers two requests:
>
> - `len(dataset)` gives the number of examples;
> - `dataset[i]` gives example number `i`, counting from 0.
>
> PyTorch also allows keys that are not numbers. PyTorch’s documentation calls an example a “sample”.

> **NOTE:**
>
> **Example 1 (A list and a set of car names)**  
>
> Show code
>
> ``` python
> names = auto["name"].tolist()
> print(len(names), names[0])
> ```
>
>     392 chevrolet chevelle malibu
>
> The Python list `names` is a [map-style dataset](#def-map-style-dataset), since it has a length and an element for each position. The Python set `set(names)` is not one: it has a length, but `set(names)[0]` is an error, because a set has no order.

## 2.2 Pairs of cars

> **NOTE:**
>
> **Exercise 2 (Every pair of cars)** The 392 cars make 153,664 [ordered pair](https://morrison-lab.github.io/mcs/chapters/cartesian-products.html#def-ordered-pair)s, counting each car paired with itself. Write a class `PairNames`, whose objects are [map-style dataset](#def-map-style-dataset)s of all these [pairs](https://morrison-lab.github.io/mcs/chapters/cartesian-products.html#def-ordered-pair). The class never stores the pairs. Each example is a string such as `"buick skylark 320 or plymouth satellite?"`. Put the pairs that start with car 0 first, then the pairs that start with car 1, and so on.
>
> > **TIP:**
> >
> > Python runs an object’s method `__len__` for `len(pair_names)`, and its method `__getitem__` for `pair_names[i]`. `divmod(i, n)` returns the quotient and the remainder of `i` divided by `n`.

> **NOTE:**
>
> *Solution 2*.
>
> Show code
>
> ``` python
> class PairNames(Dataset):
>     def __len__(self):
>         return len(names) ** 2
>
>     def __getitem__(self, i):
>         first, second = divmod(i, len(names))
>         return f"{names[first]} or {names[second]}?"
>
>
> pair_names = PairNames()
> print(len(pair_names), pair_names[394], sep="\n")
> ```
>
>     153664
>     buick skylark 320 or plymouth satellite?
>
> Example 394 is car 1 with car 2, because 394 is 1 times 392 plus 2. Python makes the string when the code asks for example 394, and makes no other pair. PyTorch’s `Dataset` is the base class of PyTorch’s map-style datasets.

# 3 Minibatches of examples

## 3.1 Gathering examples

> **NOTE:**
>
> **Exercise 3 (Three pairs at a time)** `DataLoader(pair_names, batch_size=3)` gathers the examples of `pair_names`, three at a time and in order, into [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch). What does a `for` loop over it give first?

> **NOTE:**
>
> *Solution 3*.
>
> Show code
>
> ``` python
> for batch in DataLoader(pair_names, batch_size=3):
>     print(type(batch))
>     print(*batch, sep="\n")
>     break
> ```
>
>     <class 'list'>
>     chevrolet chevelle malibu or chevrolet chevelle malibu?
>     chevrolet chevelle malibu or buick skylark 320?
>     chevrolet chevelle malibu or plymouth satellite?
>
> The first [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) is a list of the first three examples. The code leaves the loop there, so it never makes the examples of the later minibatches.

> **NOTE:**
>
> **Definition 2 (Data loader)** A **data loader** in PyTorch is an object of the class `DataLoader`. A `for` loop over it requests the examples of a [dataset](#def-map-style-dataset) and gives them back in [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch).

> **NOTE:**
>
> **Example 2 (Two objects to loop over)** `DataLoader(pair_names, batch_size=3)` in [Exercise 3](#exr-first-names) is a [data loader](#def-data-loader). The list `names` is not one, since a `for` loop over it gives single names, not [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch).

> **NOTE:**
>
> PyTorch’s tutorial [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) loads images from files. Raschka, Liu, and Mirjalili build [data loader](#def-data-loader)s from [tensors](../chapters/pytorch-basics.llms.md#def-tensor) and from local files [\[2, Ch. 12\]](#ref-raschka2022mlpytorch).

# 4 One training function

## 4.1 The function

> **NOTE:**
>
> **Exercise 4 (One training function)** Write a function `fit(net, loader, loss_fn, optimizer, n_epochs)` that goes through the [data loader](#def-data-loader) `loader` `n_epochs` times and takes one [training step](../chapters/pytorch-basics.llms.md#def-training-step) on each [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch). Each minibatch unpacks into `inputs` and `targets`. Assume that `net` returns one column with one number for each example, so that `net(inputs).squeeze(1)` has the same [shape](../chapters/pytorch-basics.llms.md#def-shape) as the [targets](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable).

> **NOTE:**
>
> *Solution 4*.
>
> Show code
>
> ``` python
> def fit(net, loader, loss_fn, optimizer, n_epochs):
>     for epoch in range(n_epochs):
>         for inputs, targets in loader:
>             optimizer.zero_grad()
>             loss = loss_fn(net(inputs).squeeze(1), targets)
>             loss.backward()
>             optimizer.step()
> ```
>
> The inner loop makes one pass over the examples, which is one [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch). Its body is the [training step](../chapters/pytorch-basics.llms.md#def-training-step) of the PyTorch chapter. The function never mentions cars or the number of examples.

## 4.2 Two problems

> **NOTE:**
>
> **Exercise 5 (Miles per gallon of new cars)** Use `fit` to [train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) that [predicts](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) a car’s miles per gallon from its measurements. Give it one [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer) of 32 [ReLU unit](../chapters/feedforward-networks.llms.md#def-relu)s. Train it with `nn.MSELoss()` and [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam) at [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) 0.01, for 50 [epochs](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch) of `DataLoader(cars, batch_size=16, shuffle=True)`.
>
> How does its [root mean squared error](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-rmse) on the [validation set](https://morrison-lab.github.io/sds/model-validation.html#def-validation-set) compare with that of [predicting](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) cars’ mean miles per gallon for every car?

> **NOTE:**
>
> *Solution 5*.
>
> Show code
>
> ``` python
> def make_net(n_inputs, seed=1):
>     torch.manual_seed(seed)
>     return nn.Sequential(nn.Linear(n_inputs, 32), nn.ReLU(), nn.Linear(32, 1))
>
>
> mse = nn.MSELoss()
> mpg_net = make_net(n_measured)
> mpg_adam = torch.optim.Adam(mpg_net.parameters(), lr=0.01)
> car_loader = DataLoader(cars, batch_size=16, shuffle=True)
> fit(mpg_net, car_loader, mse, mpg_adam, n_epochs=50)
> with torch.no_grad():
>     net_rmse = mse(mpg_net(x_valid).squeeze(1), mpg_valid).sqrt().item()
>     mean_rmse = mse(mpg_train.mean().expand(n_valid), mpg_valid).sqrt().item()
> print(f"network {net_rmse:.2f}, mean {mean_rmse:.2f}")
> ```
>
>     network 2.60, mean 7.89
>
> The [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)‘s [root mean squared error](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-rmse) is 2.6 miles per gallon, less than half of the 7.9 miles per gallon from [predicting](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) cars’ mean for every car.

> **NOTE:**
>
> **Exercise 6 (Which car goes further?)** Suppose that a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) has to say which of two cars goes further on a gallon. Each of its examples is made from one [ordered pair](https://morrison-lab.github.io/mcs/chapters/cartesian-products.html#def-ordered-pair) of [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) cars. The example’s [inputs](https://morrison-lab.github.io/pds/loss-risk.html#def-input) are the 6 measurements of the first car, then the 6 measurements of the second. Its [target](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable) is 1 if the first car goes further on a gallon, and 0 otherwise.
>
> Write a function `make_pairs(x, mpg)` that returns a `TensorDataset` of the examples from all the [pairs](https://morrison-lab.github.io/mcs/chapters/cartesian-products.html#def-ordered-pair) of cars in `x`.
>
> > **TIP:**
> >
> > For `i = torch.arange(3)`, `i.repeat_interleave(3)` holds 0, 0, 0, 1, 1, 1, 2, 2, 2, and `i.repeat(3)` holds 0, 1, 2, 0, 1, 2, 0, 1, 2.

> **NOTE:**
>
> *Solution 6*.
>
> Show code
>
> ``` python
> def make_pairs(x, mpg):
>     first = torch.arange(len(x)).repeat_interleave(len(x))
>     second = torch.arange(len(x)).repeat(len(x))
>     inputs = torch.cat([x[first], x[second]], dim=1)
>     return TensorDataset(inputs, (mpg[first] > mpg[second]).float())
>
>
> pairs = make_pairs(x_train, mpg_train)
> print(len(pairs))
> ```
>
>     90000
>
> `first` and `second` hold the numbers of the two cars of each pair. Indexing `x` with them picks out the measurements of all the first cars and all the second cars, and `torch.cat` puts the two side by side. The 90,000 examples come from the 300 [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) cars.

> **NOTE:**
>
> **Exercise 7 (From cars to pairs)** Now [train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) to say which car of a pair goes further on a gallon, from the examples of `pairs`. Its output is the [logit](../chapters/feedforward-networks.llms.md#def-logits) of the [target](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable) being 1, and the [loss function](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) is `nn.BCEWithLogitsLoss()`, the mean [log loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-log-loss) computed from logits.
>
> Keep the [hidden layer](../chapters/feedforward-networks.llms.md#def-hidden-layer), the optimizer, and the [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) of [Exercise 5](#exr-fit-cars), and make one pass over `pairs` in [minibatches](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch) of 256.
>
> Which lines of `fit` have to change?

> **NOTE:**
>
> *Solution 7*. No line has to change. Only what the call passes to `fit` is new:
>
> Show code
>
> ``` python
> pair_net = make_net(2 * n_measured)
> pair_adam = torch.optim.Adam(pair_net.parameters(), lr=0.01)
> pair_loader = DataLoader(pairs, batch_size=256, shuffle=True)
> fit(pair_net, pair_loader, nn.BCEWithLogitsLoss(), pair_adam, n_epochs=1)
> inputs, targets = make_pairs(x_valid, mpg_valid).tensors
> with torch.no_grad():
>     says_first = pair_net(inputs).squeeze(1) > 0
> share_right = (says_first == targets.bool()).float().mean().item()
> share_zero = (targets == 0).float().mean().item()
> print(f"right {share_right:.3f}, target 0 {share_zero:.3f}")
> ```
>
>     right 0.900, target 0 0.513
>
> After one pass over the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [pairs](https://morrison-lab.github.io/mcs/chapters/cartesian-products.html#def-ordered-pair), the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) is right for 90% of the pairs of validation cars. Always answering 0 would be right for 51%. A [logit](../chapters/feedforward-networks.llms.md#def-logits) above 0 is a [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) above one half, so `says_first` is true for the pairs in which the network picks the first car.

## 4.3 Handing over the loop

> **NOTE:**
>
> *Remark 1* (A library that supplies the training loop). The calls to `fit` in [Solution 5](#sol-fit-cars) and [Solution 7](#sol-fit-pairs) differ in every argument: the [data loader](#def-data-loader), the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network), the [loss function](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function), the optimizer, and the number of [epoch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-epoch)s. The loop is the same, so a library such as PyTorch Lightning [\[3\]](#ref-lightning_docs) can supply it. In a Lightning program, the parts of this code go as follows:
>
> - `car_loader` or `pair_loader` goes to the `Trainer`, directly or in a `LightningDataModule`;
> - `net`, `loss_fn`, and `optimizer` go in a `LightningModule`;
> - the job of `fit`, and the choice of `n_epochs`, go to the `Trainer`.
>
> You write a `LightningModule` for each new problem, and Lightning provides the `Trainer`, which also does work that `fit` leaves out, such as saving the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network).

> **NOTE:**
>
> [Lightning in 15 minutes](https://lightning.ai/docs/pytorch/stable/starter/introduction.html) walks through a first PyTorch Lightning program, and shows the methods that its classes need. Raschka, Liu, and Mirjalili end their chapter on the mechanics of PyTorch with a short introduction to Lightning [\[2, Ch. 13\]](#ref-raschka2022mlpytorch).

# 5 References

\[1\]

R. Quinlan, “Auto MPG.” UCI Machine Learning Repository, 1993. doi: [10.24432/C5859H](https://doi.org/10.24432/C5859H).

\[2\]

S. Raschka, Y. (Hayden). Liu, and V. Mirjalili, *Machine learning with PyTorch and Scikit-Learn: Develop machine learning and deep learning models with Python*. Birmingham–Mumbai: Packt Publishing, 2022.

\[3\]

Lightning AI, “PyTorch Lightning documentation.” 2026. Available: <https://lightning.ai/docs/pytorch/stable/>

Back to top
