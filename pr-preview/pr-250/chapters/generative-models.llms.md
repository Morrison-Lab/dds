# Generative Models

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Published

Last modified: 2027-01-01

Brian Hutchinson’s CSCI 481/581 sets the order of topics in these notes, which follow it with his permission; this page covers his module on [generative models](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-generative-model). The exercises are new.

# 1 Welcome

## 1.1 Plan for this lecture

The [language models chapter](../chapters/language-models.llms.md) drew new text one character at a time from a model of the next character. This lecture draws new images and new data points, with [generative models](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-generative-model) made of neural networks:

1.  an [autoencoder](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-autoencoder), and why it does not say how to make a new image;
2.  a variant whose codes follow a known distribution, so that a new image is a decoded draw from it;
3.  two networks trained against each other, one making data and one spotting the fakes;
4.  a network that learns to remove noise, and makes data by removing it a step at a time.

## 1.2 The digits

Show code

``` python
import math

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

digits = pd.read_csv("data/optdigits-test.csv", header=None)
x = torch.tensor(digits.iloc[:, :64].to_numpy(), dtype=torch.float32) / 16
y = torch.tensor(digits[64].to_numpy())
_ = torch.manual_seed(481)
order = torch.randperm(len(x))
n_train = 1200
x_train, y_train = x[order[:n_train]], y[order[:n_train]]
x_test = x[order[n_train:]]
n_test = len(x_test)


def mlp(*sizes):
    # Linear layers of the given sizes, with a ReLU between each pair.
    layers = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(n_in, n_out), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


def train_model(model, loss_fn, n_epochs=100, lr=0.003, seed=0):
    # Adam on minibatches of 64 training images; loss_fn(model, batch) is the loss.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(n_epochs):
        shuffled = torch.randperm(n_train, generator=generator)
        for start in range(0, n_train, 64):
            loss = loss_fn(model, x_train[shuffled[start:start + 64]])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def show_digits(images, n_cols=8):
    # Draws each row of `images` as an 8 by 8 grayscale picture.
    n_rows = math.ceil(len(images) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols, n_rows))
    for ax, image in zip(axes.flat, images):
        ax.imshow(image.reshape(8, 8), cmap="gray_r", vmin=0, vmax=1);
    for ax in axes.flat:
        ax.axis("off");
    plt.show()


print(x_train.shape, x_test.shape)
```

    torch.Size([1200, 64]) torch.Size([597, 64])

The digits are the handwritten digits of the [feedforward networks chapter](../chapters/feedforward-networks.llms.md) [\[1\]](#ref-alpaydin1998optdigits), in [`data/optdigits-test.csv`](data/optdigits-test.csv). They are 8 by 8 images with pixel values scaled to lie between 0 and 1. 1,200 images are for training and the other 597 for testing. `mlp()` builds an [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) from a list of layer sizes, and `train_model()` runs [Adam](https://morrison-lab.github.io/vcods/optimization-step-length.html#def-adam) on minibatches of 64 training images.

# 2 Autoencoders

## 2.1 A two-number code

Show code

``` python
class Autoencoder(nn.Module):
    # Encodes 64 pixels as `code_size` numbers,
    # and decodes those numbers back to 64 pixels between 0 and 1.

    def __init__(self, code_size=2):
        super().__init__()
        self.encoder = mlp(64, 128, code_size)
        self.decoder = nn.Sequential(mlp(code_size, 128, 64), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


def ae_loss(model, batch):
    # Binary cross-entropy of each pixel against its reconstruction,
    # summed over the pixels and averaged over the images.
    return F.binary_cross_entropy(model(batch), batch, reduction="sum") / len(batch)


_ = torch.manual_seed(1)
autoencoder = Autoencoder()
print(autoencoder)
```

    Autoencoder(
      (encoder): Sequential(
        (0): Linear(in_features=64, out_features=128, bias=True)
        (1): ReLU()
        (2): Linear(in_features=128, out_features=2, bias=True)
      )
      (decoder): Sequential(
        (0): Sequential(
          (0): Linear(in_features=2, out_features=128, bias=True)
          (1): ReLU()
          (2): Linear(in_features=128, out_features=64, bias=True)
        )
        (1): Sigmoid()
      )
    )

`Autoencoder` is an [autoencoder](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-autoencoder) whose bottleneck has 2 [units](../chapters/feedforward-networks.llms.md#def-unit), so its encoder turns each image into a code of 2 numbers. Other sources call the code a latent representation or latent variable. `ae_loss()` treats each pixel value as the probability that the pixel is dark.

## 2.2 Reconstruction

> **NOTE:**
>
> **Exercise 1 (Two numbers per image)** Train `autoencoder` with `train_model()` and `ae_loss()`. Is its mean squared error on the test images lower than that of the mean training image, used as the reconstruction of every test image?

> **NOTE:**
>
> *Solution 1*.
>
> Show code
>
> ``` python
> train_model(autoencoder, ae_loss)
> with torch.no_grad():
>     ae_mse = F.mse_loss(autoencoder(x_test), x_test).item()
>     ae_codes = autoencoder.encoder(x_train)
> mean_mse = F.mse_loss(x_train.mean(dim=0).expand_as(x_test), x_test).item()
> error_removed = 1 - ae_mse / mean_mse
> print(ae_mse, mean_mse, error_removed)
> ```
>
>     0.03565862774848938 0.07374946773052216 0.5164896934743354
>
> Yes. Its mean squared error per pixel is 0.036, against 0.074 for the mean image. Two numbers per image remove 52% of the mean image’s squared error.

## 2.3 The codes

> **NOTE:**
>
> **Exercise 2 (Where the codes lie)** Does the [autoencoder](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-autoencoder)’s [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function), `ae_loss()`, make its codes of the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) images follow a distribution we know, so that we could draw new codes from it?

> **NOTE:**
>
> *Solution 2*. No.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def plot_digits(ax, codes):
> >     # Draw each image's code as its digit, so that color is not the only cue.
> >     for digit in range(10):
> >         rows = y_train == digit
> >         ax.scatter(codes[rows, 0], codes[rows, 1], marker=f"${digit}$",
> >                    color=f"C{digit}", s=22, linewidth=0.2);
> >
> >
> > fig, ax = plt.subplots(figsize=(5.5, 4.4))
> > plot_digits(ax, ae_codes);
> > ax.set_xlabel("code 1");
> > ax.set_ylabel("code 2");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![A scatter plot of 1,200 points in the plane, each drawn as the digit of its image, from 0 to 9. Points of the same digit cluster together. Some clusters stand apart and others overlap.](generative-models_files/figure-html/unnamed-chunk-6-1.png)](generative-models_files/figure-html/unnamed-chunk-6-1.png "Figure 1: The autoencoder’s 2-number codes of the training images,  each drawn as the digit it shows.")
> >
> > Figure 1: The [autoencoder](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-autoencoder)’s 2-number codes of the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) images, each drawn as the digit it shows.
>
> Show code
>
> ``` python
> ae_code_mean = ae_codes.mean(dim=0).tolist()
> ae_code_sd = ae_codes.std(dim=0).tolist()
> print(ae_code_mean, ae_code_sd)
> ```
>
>     [0.03216341510415077, 2.2617857456207275] [2.426807403564453, 2.1601953506469727]
>
> Show code
>
> ``` python
> gaps = torch.cdist(ae_codes, ae_codes).fill_diagonal_(math.inf)
> same_digit = (y_train[gaps.argmin(dim=1)] == y_train).float()
> same_share = [same_digit[y_train == digit].mean().item() for digit in range(10)]
> print([round(share, 2) for share in same_share])
> ```
>
>     [0.98, 0.73, 0.79, 0.8, 0.88, 0.65, 0.96, 0.79, 0.56, 0.67]
>
> The codes have means 0.03 and 2.26, and standard deviations 2.43 and 2.16. Images of the same digit get nearby codes, but the codes of some digits overlap. The nearest other code belongs to the same digit for 98% of the images of the digit 0, and for only 56% of the images of the digit 8. Nothing in `ae_loss()` says where the codes should lie, so these numbers come out of training, and a different seed would move them. To make a new image we would have to pick a code to decode, and the [autoencoder](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-autoencoder) gives no distribution to draw that code from.

# 3 Drawing new codes

## 3.1 A distribution for the codes

> **NOTE:**
>
> **Exercise 3 (Codes we can draw)** The codes of [Solution 2](#sol-ae-codes) need not follow any distribution we know. What could the encoder output, and the loss add, so that the codes of the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) images lie roughly where draws from $\dNf{\vzero, \idmat}$ do?

> **NOTE:**
>
> *Solution 3*. Let the encoder output a normal distribution for each image, with a mean and a standard deviation for each coordinate of the code, and train the decoder on draws from it. Then add to the loss the [KL divergence](https://morrison-lab.github.io/pds/cross-entropy.html#def-kl-divergence) of each of those distributions from $\dNf{0, 1}$. The penalty pulls every image’s distribution toward the standard normal, so a draw from $\dNf{\vzero, \idmat}$ is more likely to land where the decoder has seen codes. The reconstruction loss pulls the other way, so the match is only approximate. This needs two results: the KL divergence between two normal distributions, and a way to differentiate through a random draw.

## 3.2 Distance from a standard normal

> **NOTE:**
>
> **Exercise 4 (How far is a normal distribution from the standard normal?)** Let $q = \dNf{\mu, \sigma^2}$ and $p = \dNf{0, 1}$. Find the [KL divergence](https://morrison-lab.github.io/pds/cross-entropy.html#def-kl-divergence) $\kldivf{q}{p}$ as a formula in $\mu$ and $\sigma$.

> **NOTE:**
>
> *Solution 4*. Let $Z \sim q$, so $\E{Z} = \mu$, $\Var{Z} = \E{(Z - \mu)^2} = \sigma^2$, and $\E{Z^2} = \Var{Z} + \E{Z}^2 = \sigma^2 + \mu^2$. The log densities are $\logf{q(z)} = -\frac{1}{2} \logf{2 \pi} - \frac{1}{2} \logf{\sigma^2} - \frac{(z - \mu)^2}{2 \sigma^2}$ and $\logf{p(z)} = -\frac{1}{2} \logf{2 \pi} - \frac{z^2}{2}$. Then
>
> $$\begin{aligned}
> \kldivf{q}{p}
> &= \E{\logf{q(Z)} - \logf{p(Z)}} && \text{(definition)} \\
> &= \E{-\frac{1}{2} \logf{\sigma^2} - \frac{(Z - \mu)^2}{2 \sigma^2} + \frac{Z^2}{2}} && \text{(} \logf{2 \pi} \text{ cancels)} \\
> &= -\frac{1}{2} \logf{\sigma^2} - \frac{\E{(Z - \mu)^2}}{2 \sigma^2} + \frac{\E{Z^2}}{2} && \text{(linearity)} \\
> &= -\frac{1}{2} \logf{\sigma^2} - \frac{\sigma^2}{2 \sigma^2} + \frac{\E{Z^2}}{2} && \text{(variance of } Z \text{)} \\
> &= -\frac{1}{2} \logf{\sigma^2} - \frac{\sigma^2}{2 \sigma^2} + \frac{\sigma^2 + \mu^2}{2} && \text{(second moment)} \\
> &= -\frac{1}{2} \logf{\sigma^2} - \frac{1}{2} + \frac{\sigma^2 + \mu^2}{2} && \text{(cancel } \sigma^2 \text{)} \\
> &= \frac{1}{2} \paren{\mu^2 + \sigma^2 - 1 - \logf{\sigma^2}}. && \text{(collect terms)}
> \end{aligned}$$

> **NOTE:**
>
> **Theorem 1 (KL divergence from the standard normal)** For $\mu \in \reals$ and $\sigma > 0$,
>
> $$\kldivf{\dNf{\mu, \sigma^2}}{\dNf{0, 1}} = \frac{1}{2} \paren{\mu^2 + \sigma^2 - 1 - \logf{\sigma^2}}$$
>
> Kingma and Welling [\[2\]](#ref-kingma2014auto) derive it in their appendix B.

> **NOTE:**
>
> *Proof*. By [Solution 4](#sol-kl-normal).

> **NOTE:**
>
> **Example 1 (Checking the formula)**
>
> Show code
>
> ``` python
> from torch.distributions import Normal, kl_divergence
>
> kl_torch = kl_divergence(Normal(1.0, 0.5), Normal(0.0, 1.0)).item()
> kl_formula = 0.5 * (1.0**2 + 0.5**2 - 1 - math.log(0.5**2))
> print(kl_torch, kl_formula)
> ```
>
>     0.8181471824645996 0.8181471805599453
>
> For $\mu = 1$ and $\sigma = 0.5$, [Theorem 1](#thm-kl-normal) gives $\frac{1}{2} \paren{1 + 0.25 - 1 - \logf{0.25}} = 0.8181$, and `torch.distributions.kl_divergence` [\[3\]](#ref-pytorch_distributions) gives the same value. The divergence is 0 only at $\mu = 0$ and $\sigma = 1$.

## 3.3 Differentiating through a draw

> **NOTE:**
>
> **Exercise 5 (A gradient through a random draw)** An encoder outputs $\mu$ and $\sigma$, and the next layer gets a draw $z$ from $\dNf{\mu, \sigma^2}$. How can we write $z$ so that the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of the loss reaches $\mu$ and $\sigma$?

> **NOTE:**
>
> *Solution 5*. Draw $\noise \sim \dNf{0, 1}$ first, with no [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) involved, and set $z = \mu + \sigma \noise$. Then $z \sim \dNf{\mu, \sigma^2}$, and $z$ is a differentiable function of $\mu$ and $\sigma$, with $\derivf{z}{\mu} = 1$ and $\derivf{z}{\sigma} = \noise$.

> **NOTE:**
>
> **Definition 1 (Reparameterization trick)** The **reparameterization trick** writes a draw $\vz$ from a distribution with [parameters](https://morrison-lab.github.io/lds/chapters/big-ideas.html#def-parameter) $\vth$ as $\vz = g_{\vth}(\vnoise)$, where $\vnoise$ is drawn from a fixed distribution and $g_{\vth}$ is differentiable in $\vth$ [\[2, Sec. 2.4\]](#ref-kingma2014auto). For a normal distribution with mean $\vecf{\mu}$ and standard deviations $\vecf{\sigma}$, $\vz = \vecf{\mu} + \vecf{\sigma} \odot \vnoise$ with $\vnoise \sim \dNf{\vzero, \idmat}$, where $\odot$ multiplies entry by entry.

> **NOTE:**
>
> **Example 2 (Autograd through the draw)**
>
> Show code
>
> ``` python
> mu = torch.tensor(1.0, requires_grad=True)
> sigma = torch.tensor(0.5, requires_grad=True)
> eps = torch.randn((), generator=torch.Generator().manual_seed(0))
> z = mu + sigma * eps
> z.backward()
> print(eps.item(), mu.grad.item(), sigma.grad.item())
> ```
>
>     1.5409960746765137 1.0 1.5409960746765137
>
> With the [reparameterization trick](#def-reparameterization), autograd finds $\derivf{z}{\mu} = 1$ and $\derivf{z}{\sigma} = 1.541$, the value of $\noise$ drawn.

## 3.4 The model

> **NOTE:**
>
> **Definition 2 (Variational autoencoder)** A **variational autoencoder** is a [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) made of two [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)s: an encoder that maps an [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) $\vx$ to a [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) $\vecf{\mu}(\vx) \in \reals^k$ and a vector $\vecf{\sigma}(\vx) \in \reals^k$ with positive entries, and a decoder that maps a code $\vz \in \reals^k$ back to the space of inputs. In training, the code is a draw $\vz = \vecf{\mu}(\vx) + \vecf{\sigma}(\vx) \odot \vnoise$ by the [reparameterization trick](#def-reparameterization). The loss for $\vx$ is the reconstruction loss of the decoded $\vz$ plus $\sumto{j}{k} \kldivf{\dNf{\mu_j(\vx), \sigma_j(\vx)^2}}{\dNf{0, 1}}$ [\[2, Secs. 2.3, 3\]](#ref-kingma2014auto). To make a new input, decode a draw from $\dNf{\vzero, \idmat}$.

> **NOTE:**
>
> **Example 3 (A variational autoencoder for the digits)**
>
> Show code
>
> ``` python
> class VAE(nn.Module):
>     # The encoder's 2 * code_size outputs are the means and the log variances.
>
>     def __init__(self, code_size=2):
>         super().__init__()
>         self.encoder = mlp(64, 128, 2 * code_size)
>         self.decoder = nn.Sequential(mlp(code_size, 128, 64), nn.Sigmoid())
>
>     def forward(self, x):
>         mu, log_var = self.encoder(x).chunk(2, dim=1)
>         z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
>         return self.decoder(z), mu, log_var
>
>
> def vae_terms(model, batch):
>     # The reconstruction loss and the KL term, each averaged over the images.
>     reconstruction, mu, log_var = model(batch)
>     fit = F.binary_cross_entropy(reconstruction, batch, reduction="sum")
>     kl = 0.5 * (mu**2 + log_var.exp() - 1 - log_var).sum()
>     return fit / len(batch), kl / len(batch)
>
>
> def vae_loss(model, batch):
>     return sum(vae_terms(model, batch))
>
>
> _ = torch.manual_seed(1)
> vae = VAE()
> train_model(vae, vae_loss)
> with torch.no_grad():
>     train_mu, train_log_var = vae.encoder(x_train).chunk(2, dim=1)
>     noise = torch.randn(train_mu.shape, generator=torch.Generator().manual_seed(2))
>     vae_codes = train_mu + torch.exp(0.5 * train_log_var) * noise
>     test_mu = vae.encoder(x_test).chunk(2, dim=1)[0]
>     vae_mse = F.mse_loss(vae.decoder(test_mu), x_test).item()
> vae_code_mean = vae_codes.mean(dim=0).tolist()
> vae_code_sd = vae_codes.std(dim=0).tolist()
> print(vae_code_mean, vae_code_sd, vae_mse, sep="\n")
> ```
>
>     [0.02429949678480625, 0.03933579474687576]
>     [1.0026830434799194, 1.0165472030639648]
>     0.03734955936670303
>
> `VAE` is a [variational autoencoder](#def-vae) with codes of 2 numbers, the same [layers](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) as `Autoencoder` except that its encoder has twice as many outputs, and the KL term of [Theorem 1](#thm-kl-normal) added to `ae_loss()`. Its encoder outputs $\logf{\sigma^2}$ rather than $\sigma$, so that any real output gives a valid $\sigma$. After the same training, one draw of the code for each training image gives codes with means 0.02 and 0.04 and standard deviations 1.00 and 1.02, close to the means of 0 and standard deviations of 1 of the standard normal that new codes are drawn from. Decoding $\vecf{\mu}(\vx)$ gives a test mean squared error of 0.037, against 0.036 for the [autoencoder](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-autoencoder) of [Solution 1](#sol-reconstruct).

> **NOTE:**
>
> **Exercise 6 (Without the penalty)** [Train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) the [variational autoencoder](#def-vae) of [Example 3](#exm-vae) again, on the reconstruction [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) alone. What happens to the [standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd)s that its encoder outputs?

> **NOTE:**
>
> *Solution 6*. Typical [standard deviations](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) shrink toward 0.
>
> The random draw of the code makes the decoder’s task harder, because one image reaches the decoder as many different codes. The reconstruction [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) therefore rewards a smaller $\vecf{\sigma}(\vx)$, and nothing opposes it. The KL term does: by [Theorem 1](#thm-kl-normal), it contains the term $-\logf{\sigma^2}$, which grows without bound as $\sigma$ goes to 0.
>
> Show code
>
> ``` python
> def fit_only_loss(model, batch):
>     return vae_terms(model, batch)[0]
>
>
> def code_spread(model):
>     # The typical standard deviation of one image's code,
>     # and the spread of the images' means.
>     with torch.no_grad():
>         mu, log_var = model.encoder(x_train).chunk(2, dim=1)
>     return torch.exp(0.5 * log_var).median().item(), mu.std(dim=0).mean().item()
>
>
> _ = torch.manual_seed(1)
> no_penalty = VAE()
> train_model(no_penalty, fit_only_loss)
> spreads = [code_spread(vae), code_spread(no_penalty)]
> print(pd.DataFrame(
>     spreads,
>     index=["with the KL term", "without it"],
>     columns=["one image", "between images"],
> ).round(3))
> ```
>
>                       one image  between images
>     with the KL term      0.287           0.971
>     without it            0.004           3.269
>
> Without the KL term, the [median](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-median) [standard deviation](https://morrison-lab.github.io/sds/exploratory-descriptive.html#def-sample-sd) of an image’s code falls from 0.29 to 0.004, and the [means](https://morrison-lab.github.io/pds/expectation.html#def-expectation) of different images spread 3.4 times as far apart. A typical image’s code is then almost a fixed point, so the [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) is almost the plain [autoencoder](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-autoencoder) again, with codes that follow no distribution we know.

> **NOTE:**
>
> > **NOTE:**
> >
> > **Exercise 7 (A bound on the log probability)** A [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) draws a code from the [density](https://morrison-lab.github.io/pds/random-variables.html#def-pdf) $\pf{\vz}$, and then an [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) $\vx$ with [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $\pf{\vx \given \vz}$. Both are positive for every $\vz$. Let $q$ be any density for the code that is positive everywhere, and let $\vZ \sim q$, such that the [expectation](https://morrison-lab.github.io/pds/expectation.html#def-expectation) and the [KL divergence](https://morrison-lab.github.io/pds/cross-entropy.html#def-kl-divergence) below are finite. Show that
> >
> > $$\logf{\pf{\vx}} \ge \E{\logf{\pf{\vx \given \vZ}}} - \kldivf{q(\vz)}{\pf{\vz}}.$$
> >
> > > **TIP:**
> > >
> > > For every $\vz$, $\pf{\vx} = \pf{\vx \given \vz} \pf{\vz} / \pf{\vz \given \vx}$.

> **NOTE:**
>
> > **NOTE:**
> >
> > *Solution 7*. Since $\logf{\pf{\vx}}$ does not depend on $\vZ$, it equals its own [expectation](https://morrison-lab.github.io/pds/expectation.html#def-expectation):
> >
> > $$\begin{aligned}
> > \logf{\pf{\vx}}
> > &= \E{\logf{\pf{\vx}}} && \text{(a constant)} \\
> > &= \E{\logf{\frac{\pf{\vx \given \vZ} \pf{\vZ}}{\pf{\vZ \given \vx}}}} && \text{(by the hint)} \\
> > &= \E{\logf{\pf{\vx \given \vZ} \cdot \frac{\pf{\vZ}}{q(\vZ)} \cdot \frac{q(\vZ)}{\pf{\vZ \given \vx}}}} && \text{(multiply by } q / q \text{)} \\
> > &= \E{\logf{\pf{\vx \given \vZ}}} + \E{\logf{\frac{\pf{\vZ}}{q(\vZ)}}} \\
> > &\quad + \E{\logf{\frac{q(\vZ)}{\pf{\vZ \given \vx}}}} && \text{(log of a product)} \\
> > &= \E{\logf{\pf{\vx \given \vZ}}} - \kldivf{q(\vz)}{\pf{\vz}} \\
> > &\quad + \kldivf{q(\vz)}{\pf{\vz \given \vx}}. && \text{(definition of KL)}
> > \end{aligned}$$
> >
> > A [KL divergence](https://morrison-lab.github.io/pds/cross-entropy.html#def-kl-divergence) is never negative. For any [density](https://morrison-lab.github.io/pds/random-variables.html#def-pdf) $r$, $-\logf{t} \ge 1 - t$ with $t = r(\vZ) / q(\vZ)$ gives
> >
> > $$\begin{aligned}
> > \kldivf{q}{r}
> > &= \E{-\logf{\frac{r(\vZ)}{q(\vZ)}}} && \text{(definition of KL)} \\
> > &\ge \E{1 - \frac{r(\vZ)}{q(\vZ)}} && \text{(} -\logf{t} \ge 1 - t \text{)} \\
> > &= 1 - \int q(\vz) \frac{r(\vz)}{q(\vz)} \, d\vz && \text{(write as an integral)} \\
> > &= 1 - \int r(\vz) \, d\vz && \text{(cancel } q(\vz) \text{)} \\
> > &= 0. && \text{(} r \text{ integrates to 1)}
> > \end{aligned}$$
> >
> > So dropping $\kldivf{q(\vz)}{\pf{\vz \given \vx}}$ leaves a [lower bound](https://morrison-lab.github.io/mds/algebra-convexity.html#def-lower-bound).

> **NOTE:**
>
> > **NOTE:**
> >
> > **Theorem 2 (The variational lower bound)** For a code with [density](https://morrison-lab.github.io/pds/random-variables.html#def-pdf) $\pf{\vz}$, an [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) with [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $\pf{\vx \given \vz}$ given the code (or a density, if the input is [continuous](https://morrison-lab.github.io/pds/random-variables.html#def-continuous-rv)), both positive for every $\vz$, and $\vZ \sim q$ for any density $q$ that is positive everywhere,
> >
> > $$\logf{\pf{\vx}} = \E{\logf{\pf{\vx \given \vZ}}} - \kldivf{q(\vz)}{\pf{\vz}} + \kldivf{q(\vz)}{\pf{\vz \given \vx}},$$
> >
> > whenever the terms on the right are finite, and the last term is at least 0.
> >
> > Kingma and Welling [\[2, Sec. 2.2\]](#ref-kingma2014auto) state it for a $q$ that depends on $\vx$.
>
> > **NOTE:**
> >
> > *Proof*. By the definition of [conditional density](https://morrison-lab.github.io/pds/joint-conditional.html#def-cond-density), $\pf{\vx} = \pf{\vx \given \vZ} \pf{\vZ} / \pf{\vZ \given \vx}$. Multiply and divide by $q(\vZ)$, take [logs](https://morrison-lab.github.io/mds/algebra-exponentials.html#def-logarithm), and take the [expectation](https://morrison-lab.github.io/pds/expectation.html#def-expectation):
> >
> > $$\begin{aligned}
> > \logf{\pf{\vx}}
> > &= \E{\logf{\pf{\vx \given \vZ}}} + \E{\logf{\frac{\pf{\vZ}}{q(\vZ)}}} \\
> > &\quad + \E{\logf{\frac{q(\vZ)}{\pf{\vZ \given \vx}}}} && \text{(log of a product)} \\
> > &= \E{\logf{\pf{\vx \given \vZ}}} - \kldivf{q(\vz)}{\pf{\vz}} \\
> > &\quad + \kldivf{q(\vz)}{\pf{\vz \given \vx}}. && \text{(definition of KL)}
> > \end{aligned}$$
> >
> > The last term is a [KL divergence](https://morrison-lab.github.io/pds/cross-entropy.html#def-kl-divergence), and $-\logf{t} \ge 1 - t$ makes every KL divergence at least $1 - \int \pf{\vz \given \vx} \, d\vz = 0$.

> **NOTE:**
>
> > **NOTE:**
> >
> > **Exercise 8 (A bound we can check)** Let the code be one number with [density](https://morrison-lab.github.io/pds/random-variables.html#def-pdf) $\dNf{0, 1}$, and the [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) one number with density $\dNf{z, 1}$ given the code $z$. This [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) is simple enough to know the other two densities exactly: the input has density $\dNf{0, 2}$, and the code has density $\dNf{x / 2, 1 / 2}$ given $x$. At $x = 1$, how much smaller than $\logf{\pf{x}}$ is the bound of [Theorem 2](#thm-elbo) for $q = \dNf{0, 1 / 2}$ and for $q = \dNf{1 / 2, 1 / 2}$?

> **NOTE:**
>
> > **NOTE:**
> >
> > *Solution 8*. By [Theorem 2](#thm-elbo), the bound is too low by the [KL divergence](https://morrison-lab.github.io/pds/cross-entropy.html#def-kl-divergence) of $q$ from the [density](https://morrison-lab.github.io/pds/random-variables.html#def-pdf) of the code given $x$, which is $\dNf{1 / 2, 1 / 2}$ at $x = 1$. So the second gap is 0. We compute both gaps to check [Theorem 2](#thm-elbo).
> >
> > Show code
> >
> > ``` python
> > def lower_bound(x_value, q):
> >     # E[log p(x | Z)] - KL(q || p(z)), with p(x | z) = N(z, 1).
> >     expected_square = (x_value - q.mean) ** 2 + q.variance
> >     fit = -0.5 * math.log(2 * math.pi) - 0.5 * expected_square
> >     return (fit - kl_divergence(q, Normal(0.0, 1.0))).item()
> >
> >
> > x_value = 1.0
> > log_p = Normal(0.0, math.sqrt(2)).log_prob(torch.tensor(x_value)).item()
> > code_given_x = Normal(x_value / 2, math.sqrt(0.5))
> > bounds = {}
> > choices = {"N(0, 1/2)": Normal(0.0, math.sqrt(0.5)), "N(1/2, 1/2)": code_given_x}
> > for name, q in choices.items():
> >     bounds[name] = {
> >         "bound": lower_bound(x_value, q),
> >         "KL from p(z | x)": kl_divergence(q, code_given_x).item(),
> >     }
> > table = pd.DataFrame(bounds).T
> > table["total"] = table.sum(axis=1)
> > print(table.round(4).to_string())
> > ```
> >
> >                   bound  KL from p(z | x)   total
> >     N(0, 1/2)   -1.7655              0.25 -1.5155
> >     N(1/2, 1/2) -1.5155              0.00 -1.5155
> >
> > At $x = 1$, $\logf{\pf{x}} = -1.5155$. Each bound plus its [KL divergence](https://morrison-lab.github.io/pds/cross-entropy.html#def-kl-divergence) gives that value, as [Theorem 2](#thm-elbo) says. The bound with $q = \dNf{0, 1 / 2}$ is too low by 0.25, and the bound with $q = \dNf{1 / 2, 1 / 2}$, the density of the code given $x$, is exact.

> **NOTE:**
>
> *Remark 1* (The loss as a bound). When the reconstruction loss is the negative log probability that the decoder gives $\vx$, as the binary [cross-entropy](https://morrison-lab.github.io/pds/cross-entropy.html#def-cross-entropy) of `vae_loss()` would be for pixels that are each 0 or 1, the negative of the [variational autoencoder](#def-vae)’s loss is a one-draw estimate [\[2, Sec. 2.3\]](#ref-kingma2014auto) of what Kingma and Welling [\[2, Sec. 2.2\]](#ref-kingma2014auto) call the variational lower bound, a lower bound on the log probability of $\vx$. [Theorem 2](#thm-elbo) derives the bound, with the encoder’s [normal distribution](https://morrison-lab.github.io/pds/random-variables.html#def-normal) for $\vx$ as $q$ and $\dNf{\vzero, \idmat}$ as $\pf{\vz}$. Many sources call it the evidence lower bound (ELBO).

## 3.5 Sampling

> **NOTE:**
>
> **Exercise 9 (New digits)** Decode 32 draws from $\dNf{\vzero, \idmat}$ with the trained `vae`.

> **NOTE:**
>
> *Solution 9*.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > with torch.no_grad():
> >     draws = torch.randn(32, 2, generator=torch.Generator().manual_seed(4))
> >     new_digits = vae.decoder(draws)
> > show_digits(new_digits)
> > ```
> >
> > [![Four rows of eight small grayscale images with soft edges, made by the variational autoencoder from random codes. Many look like handwritten digits, and others like a mix of two digits.](generative-models_files/figure-html/unnamed-chunk-17-3.png)](generative-models_files/figure-html/unnamed-chunk-17-3.png "Figure 2: Images decoded from 32 codes drawn from the standard normal distribution.")
> >
> > Figure 2: Images decoded from 32 codes drawn from the standard normal distribution.
>
> The [variational autoencoder](#def-vae) never saw these images. Each is the decoder’s output for a code drawn from the distribution that the KL term pulled the training codes toward.

> **NOTE:**
>
> **Exercise 10 (The same draws, the other decoder)** Decode 1,000 draws from $\dNf{\vzero, \idmat}$ with the trained `vae`, and the same 1,000 draws with the trained `autoencoder`. Which decoder leaves out more of the ten digits?

> **NOTE:**
>
> *Solution 10*. We count a decoded image as the digit of the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) image nearest to it.
>
> Show code
>
> ``` python
> def digit_shares(decoder, draws):
>     # Share of the decoded draws whose nearest training image is each digit.
>     with torch.no_grad():
>         nearest = torch.cdist(decoder(draws), x_train).argmin(dim=1)
>     return (torch.bincount(y_train[nearest], minlength=10) / len(draws)).tolist()
>
>
> code_draws = torch.randn(1000, 2, generator=torch.Generator().manual_seed(4))
> ae_shares = digit_shares(autoencoder.decoder, code_draws)
> vae_shares = digit_shares(vae.decoder, code_draws)
> shares = pd.DataFrame({"autoencoder": ae_shares, "vae": vae_shares})
> print(shares.T.round(2).to_string())
> ```
>
>                    0     1     2     3     4     5     6     7     8     9
>     autoencoder  0.4  0.00  0.00  0.01  0.03  0.08  0.00  0.08  0.08  0.33
>     vae          0.1  0.08  0.08  0.11  0.12  0.03  0.12  0.10  0.17  0.09
>
> Show code
>
> ``` python
> ae_rare = sum(share < 0.01 for share in ae_shares)
> vae_rare = sum(share < 0.01 for share in vae_shares)
> ```
>
> Show code
>
> ``` python
> # A circle of this radius holds 95% of draws from a 2-number standard normal.
> radius = math.sqrt(-2 * math.log(0.05))
> ae_inside = (ae_codes.norm(dim=1) < radius).float().mean().item()
> vae_inside = (vae_codes.norm(dim=1) < radius).float().mean().item()
> print(ae_inside, vae_inside)
> ```
>
>     0.3633333444595337 0.9758333563804626
>
> The plain [autoencoder](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-autoencoder)’s. Of the ten digits, 4 come out of it less than 1% of the time, against 0 for the [variational autoencoder](#def-vae)’s.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), sharex=True, sharey=True)
> > titles = ["autoencoder", "variational autoencoder"]
> > for ax, codes, title in zip(axes, [ae_codes, vae_codes], titles):
> >     plot_digits(ax, codes);
> >     ax.add_patch(plt.Circle((0, 0), radius, fill=False, linewidth=1.5));
> >     ax.set_aspect("equal");
> >     ax.set_xlabel("code 1");
> >     ax.set_title(title);
> > axes[0].set_ylabel("code 2");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Two scatter plots side by side on the same axes, each of 1,200 codes drawn as the digits of their images, with a black circle centered at 0. On the left, the autoencoder's codes spread far beyond the circle, and most lie outside it. On the right, almost all of the variational autoencoder's codes lie inside the circle and fill it.](generative-models_files/figure-html/unnamed-chunk-21-5.png)](generative-models_files/figure-html/unnamed-chunk-21-5.png "Figure 3: Codes of the training images, each drawn as its digit.  The circle holds 95% of the draws from \dNf{\vzero, \idmat}.")
> >
> > Figure 3: Codes of the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) images, each drawn as its digit. The [circle](https://morrison-lab.github.io/lads/linear-algebra-orthogonality.html#def-circle) holds 95% of the draws from $\dNf{\vzero, \idmat}$.
>
> The [circle](https://morrison-lab.github.io/lads/linear-algebra-orthogonality.html#def-circle) in [Figure 3](#fig-code-spread) holds 95% of new draws, and 98% of the [variational autoencoder](#def-vae)’s codes, but only 36% of the [autoencoder](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-autoencoder)’s, so new draws rarely reach its outer clusters.

## 3.6 Why the new digits are blurry

> **NOTE:**
>
> **Exercise 11 (Images that share a code)** Suppose that $m$ [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) images get the same code, so the decoder must make one image for all of them. In those images, one pixel has the values $x_1, \dots, x_m$, each between 0 and 1, and they are not all 0 or all 1. Which value $u$ of that pixel makes the average binary [cross-entropy](https://morrison-lab.github.io/pds/cross-entropy.html#def-cross-entropy) $f(u)$ smallest?
>
> $$f(u) = -\frac{1}{m} \sumto{i}{m} \paren{x_i \logf{u} + (1 - x_i) \logf{1 - u}}.$$

> **NOTE:**
>
> *Solution 11*. $u$ should be the [average](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) of the values $x_1, \dots, x_m$. Let $\smean{x} = \frac{1}{m} \sumto{i}{m} x_i$, with $0 < \smean{x} < 1$.
>
> $$\begin{aligned}
> f(u) &= -\smean{x} \logf{u} - (1 - \smean{x}) \logf{1 - u} && \text{(average each term)} \\
> f'(u) &= -\frac{\smean{x}}{u} + \frac{1 - \smean{x}}{1 - u} && \text{(differentiate)} \\
> 0 &= -\frac{\smean{x}}{u} + \frac{1 - \smean{x}}{1 - u} && \text{(set } f'(u) = 0 \text{)} \\
> 0 &= -\smean{x} (1 - u) + (1 - \smean{x}) u && \text{(multiply by } u (1 - u) \text{)} \\
> 0 &= u - \smean{x} && \text{(expand and cancel)} \\
> u &= \smean{x}. && \text{(solve for } u \text{)}
> \end{aligned}$$
>
> $f''(u) = \smean{x} / u^2 + (1 - \smean{x}) / (1 - u)^2 > 0$, so $u = \smean{x}$ is the [minimum](https://morrison-lab.github.io/mds/algebra-basics.html#def-minimum).
>
> So the best image for a shared code is the average of the images that share it. Strokes that do not line up average to grey, which makes the edges soft.

> **NOTE:**
>
> **Exercise 12 (What blurs the new digits?)** The new digits in [Figure 2](#fig-vae-samples) have softer edges than real ones. Would a code longer than 2 numbers sharpen them?

> **NOTE:**
>
> *Solution 12*. Only a little. We measure sharpness by the average difference between neighbouring pixels, as a share of its value for the real [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) images.
>
> Show code
>
> ``` python
> def edge_strength(images):
>     # Average absolute difference between neighbouring pixels.
>     grid = images.reshape(-1, 8, 8)
>     down = grid.diff(dim=1).abs().mean()
>     across = grid.diff(dim=2).abs().mean()
>     return ((down + across) / 2).item()
>
>
> def sharpness(images):
>     return edge_strength(images) / edge_strength(x_train)
>
>
> def fit_autoencoder(code_size):
>     # Returns reconstructions of the test images.
>     torch.manual_seed(1)
>     model = Autoencoder(code_size)
>     train_model(model, ae_loss)
>     with torch.no_grad():
>         return model(x_test)
>
>
> def fit_vae(code_size, kl_weight=1.0):
>     # Returns 1,000 new digits.
>     def loss_fn(model, batch):
>         fit, kl = vae_terms(model, batch)
>         return fit + kl_weight * kl
>
>     torch.manual_seed(1)
>     model = VAE(code_size)
>     train_model(model, loss_fn)
>     generator = torch.Generator().manual_seed(4)
>     draws = torch.randn(1000, code_size, generator=generator)
>     with torch.no_grad():
>         return model.decoder(draws)
>
>
> code_sizes = [2, 8, 32]
> copies = [fit_autoencoder(size) for size in code_sizes]
> made = [fit_vae(size) for size in code_sizes]
> copy_sharpness = [sharpness(images) for images in copies]
> made_sharpness = [sharpness(images) for images in made]
> print(pd.DataFrame({
>     "code size": code_sizes,
>     "autoencoder's copies": copy_sharpness,
>     "VAE's new digits": made_sharpness,
> }).round(2).to_string(index=False))
> ```
>
>      code size  autoencoder's copies  VAE's new digits
>              2                  0.81              0.75
>              8                  0.93              0.78
>             32                  0.98              0.78
>
> Show code
>
> ``` python
> def distance_to_real(images):
>     # Average distance from each image to the nearest training image.
>     return torch.cdist(images, x_train).min(dim=1).values.mean().item()
>
>
> weak_made = fit_vae(8, kl_weight=0.3)
> weak_sharpness = sharpness(weak_made)
> full_distance = distance_to_real(made[1])
> weak_distance = distance_to_real(weak_made)
> print(weak_sharpness, full_distance, weak_distance)
> ```
>
>     0.8473855435836658 1.1664294004440308 1.2433710098266602
>
> A longer code sharpens the plain [autoencoder](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-autoencoder)’s copies of test images, from 81% of the real sharpness with 2 numbers to 98% with 32, which fits the explanation that images blur when they have to share a code. The [variational autoencoder](#def-vae)’s new digits stay between 75% and 78%.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > show_digits(torch.cat([x_test[:8], copies[0][:8], copies[2][:8], made[2][:8]]))
> > ```
> >
> > [![Four rows of eight small grayscale digits. The first row holds real test images. The second row, copies made from 2-number codes, has softer edges, and some copies look like a different digit. The third row, copies made from 32-number codes, looks almost the same as the first. The fourth row, new digits from a variational autoencoder with 32-number codes, has soft edges.](generative-models_files/figure-html/unnamed-chunk-25-7.png)](generative-models_files/figure-html/unnamed-chunk-25-7.png "Figure 4: From top to bottom: real test images,  the autoencoder’s copies of them from 2 numbers and from 32, and new digits from a variational autoencoder with codes of 32 numbers.")
> >
> > Figure 4: From top to bottom: real test images, the [autoencoder](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-autoencoder)’s copies of them from 2 numbers and from 32, and new digits from a [variational autoencoder](#def-vae) with codes of 32 numbers.
>
> Each code of a [variational autoencoder](#def-vae) is a random draw, and the KL term keeps the draws of different images overlapping. So one code can still come from several images, and the decoder does best with a weighted version of the answer in [Solution 11](#sol-shared-code): it [averages](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-mean) those images, with more weight on the ones more likely to give that code. A weaker KL term tests this explanation. With 8 numbers and the KL term multiplied by 0.3, the sharpness rises from 78% to 85%. But the new digits lie farther from real ones: the average distance to the nearest [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) image rises from 1.17 to 1.24.

# 4 Two networks against each other

## 4.1 Old Faithful

Show code

``` python
faithful = pd.read_csv("data/faithful.csv")
eruptions = torch.tensor(faithful.to_numpy(), dtype=torch.float32)
center, scale = eruptions.mean(dim=0), eruptions.std(dim=0)
standardized = (eruptions - center) / scale
long_share = (eruptions[:, 0] > 3).float().mean().item()


def long_wait_sd(points):
    # Standard deviation of the wait, over the eruptions longer than 3 minutes.
    return points[points[:, 0] > 3, 1].std().item()


real_long_sd = long_wait_sd(eruptions)
print(faithful.head())
```

       eruptions  waiting
    0      3.600       79
    1      1.800       54
    2      3.333       74
    3      2.283       62
    4      4.533       85

Show code

``` python
print(len(faithful), long_share, real_long_sd)
```

    272 0.6433823704719543 5.994239330291748

> **NOTE:**
>
> Show code
>
> ``` python
> def plot_eruptions(ax, points, title):
>     ax.scatter(points[:, 0], points[:, 1], s=6);
>     ax.set_xlabel("eruption (minutes)");
>     ax.set_ylabel("wait (minutes)");
>     ax.set_title(title);
>
>
> fig, ax = plt.subplots(figsize=(4, 3.5))
> plot_eruptions(ax, eruptions, "Old Faithful");
> fig.tight_layout();
> plt.show()
> ```
>
> [![A scatter plot of 272 eruptions of Old Faithful, eruption length in minutes across and waiting time in minutes up. The points form two clusters: short eruptions near 2 minutes with waits near 55 minutes, and long eruptions near 4.5 minutes with waits near 80 minutes.](generative-models_files/figure-html/unnamed-chunk-27-9.png)](generative-models_files/figure-html/unnamed-chunk-27-9.png "Figure 5: The length of each of the 272 eruptions and the wait until the next one.")
>
> Figure 5: The length of each of the 272 eruptions and the wait until the next one.

The rest of the lecture uses smaller data: a local copy, [`data/faithful.csv`](data/faithful.csv), of the 272 eruptions of the Old Faithful geyser in R’s `faithful` data set [\[4\]](#ref-r_faithful). R’s documentation gives its source as Härdle [\[5\]](#ref-hardle1991smoothing); Azzalini and Bowman [\[6\]](#ref-azzalini1990look) analyse a more complete version. `tools/get-faithful.R` writes the copy from R, unchanged. Each row gives an eruption’s length and the wait until the next one, in minutes. The eruptions fall in two clusters, and 64% of them last longer than 3 minutes. `standardized` rescales each column to mean 0 and standard deviation 1.

## 4.2 A forger and a detective

> **NOTE:**
>
> **Exercise 13 (Real or made up?)** A network turns random noise into made-up eruptions. We have the 272 real eruptions but no formula for their density. How could a second network tell the first one how to make its eruptions look more real?

> **NOTE:**
>
> *Solution 13*. Train the second network as a classifier that tells real eruptions from made-up ones. The first network then changes its weights to make the classifier call its eruptions real. As each network improves, the other has a harder task.

> **NOTE:**
>
> **Exercise 14 (The detective’s loss)** The discriminator $\disc$ is a binary [classifier](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-classification): $\discf{\vx}$ is the probability it gives that a point $\vx$ is real. Label a real point 1 and a made-up point 0. What is the sum of its cross-entropy losses on a real point $\vx$ and a made-up point $\genf{\vz}$?

> **NOTE:**
>
> *Solution 14*. For a label $y$ and a predicted probability $u$ of label 1, the [cross-entropy loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-cross-entropy-loss) is $-y \logf{u} - (1 - y) \logf{1 - u}$. The real point has $y = 1$ and $u = \discf{\vx}$, so its [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) is $-\logf{\discf{\vx}}$. The made-up point has $y = 0$ and $u = \discf{\genf{\vz}}$, so its loss is $-\logf{1 - \discf{\genf{\vz}}}$. The sum is
>
> $$-\logf{\discf{\vx}} - \logf{1 - \discf{\genf{\vz}}}.
> \tag{1}$$

> **NOTE:**
>
> **Definition 3 (Generative adversarial network (GAN))** A **generative adversarial network**, or **GAN**, is a pair of [neural networks](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network): a generator $\gen$, which maps a draw $\vz$ of noise to a data point $\genf{\vz}$, and a discriminator $\disc$, which gives the probability $\discf{\vx}$ that a data point $\vx$ is real. They are trained in turn, $\disc$ to maximize and $\gen$ to minimize
>
> $$\ganvalf{\disc}{\gen} = \E{\logf{\discf{\vX}}} + \E{\logf{1 - \discf{\genf{\vZ}}}},
> \tag{2}$$
>
> where $\vX$ is a real data point and $\vZ$ is the noise [\[7, Sec. 3\]](#ref-goodfellow2014generative).

> **NOTE:**
>
> **Example 4 (A GAN for Old Faithful)**
>
> Show code
>
> ``` python
> n_gan_steps = 2000
>
>
> def train_gan(seed, n_steps=n_gan_steps, g_steps=1, save_at=()):
>     # One discriminator step, then `g_steps` generator steps, `n_steps` times.
>     # Returns both networks, and the points made from `show_noise` at the steps
>     # in `save_at`.
>     _ = torch.manual_seed(seed)
>     generator_net, discriminator = mlp(2, 64, 64, 2), mlp(2, 64, 64, 1)
>     adam = dict(lr=1e-3, betas=(0.5, 0.999))
>     g_optimizer = torch.optim.Adam(generator_net.parameters(), **adam)
>     d_optimizer = torch.optim.Adam(discriminator.parameters(), **adam)
>     draws = torch.Generator().manual_seed(seed)
>     real_label, fake_label = torch.ones(64, 1), torch.zeros(64, 1)
>     saved = []
>     for step in range(1, n_steps + 1):
>         rows = torch.randint(0, len(standardized), (64,), generator=draws)
>         fake = generator_net(torch.randn(64, 2, generator=draws)).detach()
>         d_loss = (
>             F.binary_cross_entropy_with_logits(
>                 discriminator(standardized[rows]), real_label)
>             + F.binary_cross_entropy_with_logits(discriminator(fake), fake_label)
>         )
>         d_optimizer.zero_grad()
>         d_loss.backward()
>         d_optimizer.step()
>         for _ in range(g_steps):
>             # Make the discriminator call the made-up points real.
>             fake = generator_net(torch.randn(64, 2, generator=draws))
>             g_loss = F.binary_cross_entropy_with_logits(
>                 discriminator(fake), real_label)
>             g_optimizer.zero_grad()
>             g_loss.backward()
>             g_optimizer.step()
>         if step in save_at:
>             saved.append(make_points(generator_net))
>     return generator_net, discriminator, saved
>
>
> def make_points(generator_net):
>     with torch.no_grad():
>         return generator_net(show_noise)
>
>
> show_noise = torch.randn(1000, 2, generator=torch.Generator().manual_seed(1))
> generator_net, discriminator, _ = train_gan(seed=0)
> gan_points = make_points(generator_net)
> gan_minutes = gan_points * scale + center
> gan_long_share = (gan_minutes[:, 0] > 3).float().mean().item()
> print(gan_long_share, long_share)
> ```
>
>     0.6489999890327454 0.6433823704719543
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharex=True, sharey=True)
> > plot_eruptions(axes[0], eruptions, "real");
> > plot_eruptions(axes[1], gan_minutes, "GAN");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Two scatter plots side by side, the 272 real eruptions on the left and 1,000 made-up ones on the right, eruption length across and wait up. Both show one cluster of short eruptions with short waits and one of long eruptions with long waits. The made-up clusters have different shapes from the real ones, with sharper edges and dense streaks.](generative-models_files/figure-html/unnamed-chunk-29-11.png)](generative-models_files/figure-html/unnamed-chunk-29-11.png "Figure 6: The real eruptions and 1,000 made by the GAN’s generator.")
> >
> > Figure 6: The real eruptions and 1,000 made by the [GAN](#def-gan)’s generator.
>
> Both networks are [MLPs](../chapters/feedforward-networks.llms.md#def-feedforward-network) with two [hidden layers](../chapters/feedforward-networks.llms.md#def-hidden-layer) of 64 [units](../chapters/feedforward-networks.llms.md#def-unit), trained for 2,000 steps on the `standardized` eruptions. The discriminator returns a [logit](../chapters/feedforward-networks.llms.md#def-logits), so `binary_cross_entropy_with_logits`, with label 1 for the real points and 0 for the made-up ones, is the [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) of [Equation 1](#eq-detective-loss), averaged over a [minibatch](https://morrison-lab.github.io/lds/chapters/gradient-descent-practice.html#def-minibatch). Minimizing that loss maximizes $\ganvalf{\disc}{\gen}$. The generator’s loss is $-\logf{\discf{\genf{\vz}}}$, rather than $\ganvalf{\disc}{\gen}$. Of the made-up eruptions, 65% last longer than 3 minutes, against 64% of the real ones.

> **NOTE:**
>
> *Remark 2* (The generator’s loss in practice). [Example 4](#exm-gan) follows Goodfellow et al. [\[7, Sec. 3\]](#ref-goodfellow2014generative), who [train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) $\gen$ to maximize $\logf{\discf{\genf{\vZ}}}$ instead of minimizing $\ganvalf{\disc}{\gen}$. This gives larger [gradients](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) early in training, when $\disc$ rejects the made-up points easily.

## 4.3 What the forger misses

> **NOTE:**
>
> **Exercise 15 (Scoring a generator)** One way to score a model of data is to ask how much probability density it gives to real points it has not seen. Can we score the generator of [Example 4](#exm-gan) this way?

> **NOTE:**
>
> *Solution 15*. Not directly. The generator turns noise into points, but it never gives the density of those points at a given $\vx$. To find that [density](https://morrison-lab.github.io/pds/random-variables.html#def-pdf), we would have to find every $\vz$ with $\genf{\vz} = \vx$, and the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) has no formula for them. Goodfellow et al. [\[7, Sec. 6\]](#ref-goodfellow2014generative) list the missing density as a main disadvantage of the [GAN](#def-gan). So we have to judge a GAN from the points it makes.

> **NOTE:**
>
> **Exercise 16 (Close to real is not enough)** Suppose that every point a generator makes lies close to a real eruption. What else should we measure before calling the generator good?

> **NOTE:**
>
> *Solution 16*. We should also measure the share of real eruptions that have no made-up point near them. A generator that copies one real eruption 1,000 times makes only realistic points, and misses almost every other eruption.
>
> Show code
>
> ``` python
> def far_share(points, others):
>     # Share of `points` at a distance above 0.3 from every one of `others`.
>     nearest = torch.cdist(points, others).min(dim=1).values
>     return (nearest > 0.3).float().mean().item()
>
>
> gan_runs = [(generator_net, discriminator)]  # seed 0, from the example above
> gan_runs += [train_gan(seed)[:2] for seed in range(1, 4)]
> run_points = [make_points(g_net) for g_net, _ in gan_runs]
> stray = [far_share(made, standardized) for made in run_points]
> missed = [far_share(standardized, made) for made in run_points]
> print(pd.DataFrame({"stray": stray, "missed": missed}).round(3))
> ```
>
>        stray  missed
>     0  0.024   0.184
>     1  0.006   0.040
>     2  0.003   0.066
>     3  0.013   0.537
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def plot_missed(axes, runs, titles):
> >     for ax, made, title in zip(axes, runs, titles):
> >         gap = torch.cdist(standardized, made).min(dim=1).values
> >         ax.scatter(*standardized[gap <= 0.3].T, s=14, color="lightgrey");
> >         ax.scatter(*standardized[gap > 0.3].T, s=20, marker="x", color="tab:orange");
> >         ax.scatter(made[:, 0], made[:, 1], s=2, color="tab:blue");
> >         ax.set_xlabel("eruption");
> >         ax.set_title(title);
> >     axes[0].set_ylabel("wait");
> >
> >
> > fig, axes = plt.subplots(1, 4, figsize=(9, 2.9), sharex=True, sharey=True)
> > titles = [f"seed {seed}, missed {m:.0%}" for seed, m in enumerate(missed)]
> > plot_missed(axes, run_points, titles);
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Four scatter plots, one per training run, of 1,000 made-up eruptions in blue on top of the real ones, which are grey. Real eruptions with no made-up point near them are orange crosses. The made-up points lie in the two real clusters in every run, and the number of crosses differs from run to run.](generative-models_files/figure-html/unnamed-chunk-32-13.png)](generative-models_files/figure-html/unnamed-chunk-32-13.png "Figure 7: Four training runs of the GAN of Example 4 that differ only in the random seed. The made-up eruptions are blue, and the real ones are grey,  or orange crosses if no made-up point lies within a distance of 0.3.  Both axes are standardized. ")
> >
> > Figure 7: Four [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) runs of the [GAN](#def-gan) of [Example 4](#exm-gan) that differ only in the [random seed](https://morrison-lab.github.io/sds/model-validation.html#def-random-seed). The made-up eruptions are blue, and the real ones are grey, or orange crosses if no made-up point lies within a distance of 0.3. Both axes are standardized.
>
> `stray` is the share of made-up points far from every real eruption, and `missed` is the share of real eruptions far from every made-up point. Both use the `standardized` eruptions. At most 2.4% of the points are stray in any run, but the missed share runs from 4% to 54%. So one run of a [GAN](#def-gan) says little about the next. Kynkäänniemi et al. [\[8, Sec. 1\]](#ref-kynkaanniemi2019improved) separate the same two questions for made-up images, as the precision and the recall of a generator.

## 4.4 When the forger gets ahead

> **NOTE:**
>
> **Exercise 17 (A detective that stops learning)** Hold the discriminator $\disc$ fixed, and suppose that $\discf{\vx}$ is largest at exactly one point $\vx^*$. Of all possible generators, take the one with the smallest average of $-\logf{\discf{\genf{\vz}}}$ over the noise $\vz$. Which points does that generator make?

> **NOTE:**
>
> *Solution 17*. Only copies of $\vx^*$.
>
> The [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) is an average over $\vz$, and the term for each $\vz$ depends only on its own point $\genf{\vz}$. Each term is smallest when $\genf{\vz} = \vx^*$, so the generator with the smallest average sends every $\vz$ to $\vx^*$.
>
> No term of the loss compares one made-up point with another, so the loss never asks for variety. Only the discriminator can punish repetition. Once it learns to reject the repeated point, making that point no longer gives a small loss.

> **NOTE:**
>
> **Definition 4 (Mode collapse)** **Mode collapse** is a failure of a generator in which it sends many different draws of noise to nearly the same point, so that its points miss much of the variety in the real data.
>
> Goodfellow et al. [\[7, Sec. 6\]](#ref-goodfellow2014generative) call this “the Helvetica scenario”, and warn that it happens when the generator is trained too much between the discriminator’s steps.

> **NOTE:**
>
> **Example 5 (A generator that gets ahead)** To look for [mode collapse](#def-mode-collapse), we let the generator of [Example 4](#exm-gan) take several steps for each step of the discriminator.
>
> Show code
>
> ``` python
> fast_g_steps = 10
> save_at = (300, 400, 500)
> _, _, collapsed = train_gan(
>     seed=0, n_steps=500, g_steps=fast_g_steps, save_at=save_at
> )
> collapsed_missed = [far_share(standardized, made) for made in collapsed]
> print(collapsed_missed)
> ```
>
>     [0.7389705777168274, 0.7977941036224365, 0.9485294222831726]
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, axes = plt.subplots(1, 3, figsize=(8, 3), sharex=True, sharey=True)
> > titles = [
> >     f"step {step}, missed {m:.0%}" for step, m in zip(save_at, collapsed_missed)
> > ]
> > plot_missed(axes, collapsed, titles);
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Three scatter plots of the same generator after 300, 400 and 500 discriminator steps, drawn in blue on top of the real eruptions. In each, the 1,000 made-up points are bunched in a small part of the plot, in a different place each time, and most real eruptions are orange crosses because no made-up point is near them.](generative-models_files/figure-html/unnamed-chunk-35-15.png)](generative-models_files/figure-html/unnamed-chunk-35-15.png "Figure 8: A generator that takes 10 steps for each step of the discriminator, at three times in one training run. The colors and markers are those of Figure 7.")
> >
> > Figure 8: A generator that takes 10 steps for each step of the discriminator, at three times in one [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) run. The colors and markers are those of [Figure 7](#fig-missed-points).
>
> The 1,000 made-up points bunch together at each time, and miss at least 74% of the real eruptions. The bunch also moves during [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training). As in [Solution 17](#sol-fixed-detective), the generator gathers its points where the discriminator accepts them, and the discriminator then learns to reject that place.

## 4.5 The best detective

> **NOTE:**
>
> **Exercise 18 (The best discriminator)** Fix the generator, and let $\gendens$ be the density of its made-up points and $\p$ that of the real ones. Which $\discf{\vx}$ maximizes $\ganvalf{\disc}{\gen}$ of [Definition 3](#def-gan)?

> **NOTE:**
>
> *Solution 18*. A point $\genf{\vZ}$ made up by the generator has density $\gendens$, so $\E{\logf{1 - \discf{\genf{\vZ}}}} = \int \gendensf{\vx} \logf{1 - \discf{\vx}} \, d\vx$. Writing the first [expectation](https://morrison-lab.github.io/pds/expectation.html#def-expectation) the same way puts $\ganval$ in one [integral](https://morrison-lab.github.io/mds/calculus-integration.html#def-riemann-integral) over $\vx$:
>
> $$\ganvalf{\disc}{\gen} = \int \paren{\pf{\vx} \logf{\discf{\vx}} + \gendensf{\vx} \logf{1 - \discf{\vx}}} \, d\vx.$$
>
> The integral is largest when $\discf{\vx}$ maximizes the [integrand](https://morrison-lab.github.io/mds/calculus-integration.html#def-integrand) at each $\vx$ separately. With $a = \pf{\vx}$, $b = \gendensf{\vx}$ and $u = \discf{\vx}$, the integrand is $f(u) = a \logf{u} + b \logf{1 - u}$ on $0 < u < 1$. For $a, b > 0$,
>
> $$\begin{aligned}
> f'(u) &= \frac{a}{u} - \frac{b}{1 - u} && \text{(differentiate)} \\
> 0 &= \frac{a}{u} - \frac{b}{1 - u} && \text{(set } f'(u) = 0 \text{)} \\
> 0 &= a (1 - u) - b u && \text{(multiply by } u (1 - u) \text{)} \\
> 0 &= a - (a + b) u && \text{(collect the terms in } u \text{)} \\
> u &= \frac{a}{a + b}. && \text{(solve for } u \text{)}
> \end{aligned}$$
>
> $f''(u) = -a / u^2 - b / (1 - u)^2 < 0$, so that $u$ is the maximum. Where only $b$ is 0, the integrand increases toward $u = 1$, and where only $a$ is 0, it increases toward $u = 0$; $a / (a + b)$ gives those values too. Where $a = b = 0$, the integrand is 0 for every $u$, so any $u$ is as good as any other. The best discriminator is $\discf{\vx} = \pf{\vx} / \paren{\pf{\vx} + \gendensf{\vx}}$. Where the generator’s density equals the data’s, the best discriminator is $\frac{1}{2}$.

> **NOTE:**
>
> **Theorem 3 (The optimal discriminator)** For a fixed generator whose points have density $\gendens$, and data with density $\p$, the discriminator that maximizes $\ganvalf{\disc}{\gen}$, among all [functions](https://morrison-lab.github.io/mcs/chapters/functions.html#def-function) with values from 0 to 1, is
>
> $$\optdiscf{\vx} = \frac{\pf{\vx}}{\pf{\vx} + \gendensf{\vx}}$$
>
> wherever at least one of the two [densities](https://morrison-lab.github.io/pds/random-variables.html#def-pdf) is not 0.
>
> Goodfellow et al. [\[7, Sec. 4.1\]](#ref-goodfellow2014generative) prove it as their proposition 1.

> **NOTE:**
>
> *Proof*. By [Solution 18](#sol-best-discriminator).

> **NOTE:**
>
> **Exercise 19 (The best discriminator between two normals)** Suppose that the data have one coordinate, with distribution $\dNf{0, 1}$, and that the generator’s points have distribution $\dNf{3, 1}$. Where does the best discriminator call a point more likely real than made up?

> **NOTE:**
>
> *Solution 19*. To the left of $x = 1.5$, halfway between the two [means](https://morrison-lab.github.io/pds/expectation.html#def-expectation).
>
> Divide the top and bottom of [Theorem 3](#thm-best-discriminator) by $\pf{x}$, so that only the ratio of the [densities](https://morrison-lab.github.io/pds/random-variables.html#def-pdf) matters:
>
> $$\begin{aligned}
> \frac{\gendensf{x}}{\pf{x}}
> &= \frac{\expf{-\sqf{x - 3} / 2}}{\expf{-x^2 / 2}} && \text{(two normals)} \\
> &= \expf{\frac{x^2 - \sqf{x - 3}}{2}} && \text{(subtract exponents)} \\
> &= \expf{3 x - 4.5} && \text{(expand the square)} \\
> \optdiscf{x}
> &= \frac{1}{1 + \gendensf{x} / \pf{x}} && \text{(divide by } \pf{x} \text{)} \\
> &= \frac{1}{1 + \expf{3 x - 4.5}} && \text{(substitute)} \\
> &= \sigmoidf{4.5 - 3 x}. && \text{(sigmoid)}
> \end{aligned}
> \tag{3}$$
>
> The best discriminator is more than $\frac{1}{2}$ where $4.5 - 3 x > 0$, which is $x < 1.5$.
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > def plot_best_discriminator(real_mean, made_mean):
> >     x = torch.linspace(-4, 7, 400)
> >     p = torch.exp(-(x - real_mean) ** 2 / 2) / math.sqrt(2 * math.pi)
> >     p_g = torch.exp(-(x - made_mean) ** 2 / 2) / math.sqrt(2 * math.pi)
> >     fig, axes = plt.subplots(2, 1, figsize=(6, 3.6), sharex=True)
> >     axes[0].plot(x, p, label="real");
> >     axes[0].plot(x, p_g, "--", label="generator");
> >     axes[0].set_ylabel("density");
> >     axes[0].legend();
> >     axes[1].plot(x, p / (p + p_g), color="black");
> >     axes[1].set_ylabel("best D(x)");
> >     axes[1].set_xlabel("x");
> >     for ax in axes:
> >         ax.axvline((real_mean + made_mean) / 2, color="grey", linewidth=0.8);
> >     fig.tight_layout();
> >
> >
> > plot_best_discriminator(0, 3)
> > plt.show()
> > ```
> >
> > [![Two plots, one above the other, with the same horizontal axis from -4 to 7. The upper one has two bell curves of equal height, the real density centered at 0 and the generator's centered at 3, which cross at 1.5. The lower one is the best discriminator, which falls from 1 on the left to 0 on the right in an S shape and passes one half at 1.5.](generative-models_files/figure-html/unnamed-chunk-36-17.png)](generative-models_files/figure-html/unnamed-chunk-36-17.png "Figure 9: The densities of the real and made-up points,  and the best discriminator between them. The vertical line is at x = 1.5. ")
> >
> > Figure 9: The densities of the real and made-up points, and the best discriminator between them. The vertical line is at $x = 1.5$.
>
> The best discriminator is a [logistic regression](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#def-logistic-regression) here. At the generator’s points it slopes up toward the real ones, and that [slope](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) tells the generator which way to move them.

> **NOTE:**
>
> **Example 6 (Where the GAN’s discriminator ended up)**
>
> Show code
>
> ``` python
> def mean_real_probability(d_net, points):
>     with torch.no_grad():
>         return torch.sigmoid(d_net(points)).mean().item()
>
>
> d_real = [mean_real_probability(d_net, standardized) for _, d_net in gan_runs]
> d_fake = [
>     mean_real_probability(d_net, made)
>     for (_, d_net), made in zip(gan_runs, run_points)
> ]
> averages = pd.DataFrame({"missed": missed, "D real": d_real, "D made up": d_fake})
> print(averages.round(2))
> ```
>
>        missed  D real  D made up
>     0    0.18    0.51       0.51
>     1    0.04    0.48       0.48
>     2    0.07    0.50       0.50
>     3    0.54    0.51       0.52
>
> If a generator matched the data exactly, [Theorem 3](#thm-best-discriminator) says the best discriminator would give $\frac{1}{2}$ to every point. In the four runs of [Solution 16](#sol-missed-points), the trained discriminators give the real eruptions an average probability of being real between 0.48 and 0.51, and the made-up ones between 0.48 and 0.52. Yet the generators miss up to 54% of the real eruptions. So averages near $\frac{1}{2}$ do not show that a generator matches the data: a small network, trained a step at a time against a moving generator, is not the best discriminator.

> **NOTE:**
>
> **Exercise 20 (A perfect detective)** Suppose that the real points are uniform on $[2, 3]$, that the made-up points are uniform on $[0, 1]$, and that the discriminator is the best one, $\optdisc$. The generator moves one made-up point $x$, with $0 < x < 1$, slightly to the right. How does $\logf{1 - \optdiscf{x}}$, its term of [Equation 2](#eq-gan-value), change?

> **NOTE:**
>
> *Solution 20*.
>
> Moving the point changes nothing. On $[0, 1]$ the real density is $\pf{x} = 0$ and the generator’s is $\gendensf{x} = 1$, so by [Theorem 3](#thm-best-discriminator)
>
> $$\optdiscf{x} = \frac{0}{0 + 1} = 0.
> \tag{4}$$
>
> The same value holds at every point of $[0, 1]$, so the term is $\logf{1} = 0$ before and after the move, and its [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is 0. The made-up points should move right, but a discriminator that rejects all of them equally does not say so. Arjovsky and Bottou [\[9, Sec. 2\]](#ref-arjovsky2017towards) prove a more general version, under conditions on the smoothness of the two [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)s: when the real and made-up points lie in separate regions, the generator’s [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) of $\ganvalf{\disc}{\gen}$ goes to 0 as $\disc$ and its derivatives approach those of the best discriminator.
>
> So either [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) can get too far ahead. A generator that is ahead collapses, as in [Example 5](#exm-mode-collapse), and a discriminator that is ahead can leave the generator with nothing to learn from.

# 5 Adding and removing noise

## 5.1 Adding noise

> **NOTE:**
>
> **Exercise 21 (Adding noise without spreading the data)** Let $x_0$ be one coordinate of a data point, [standardized](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-standardization) to have mean 0 and [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) 1. One step of noising multiplies it by a constant $c > 0$ and adds noise of variance $\gb_1$,
>
> $$x_1 = c \, x_0 + \sqrt{\gb_1} \, \noise_1,$$
>
> where $\noise_1 \sim \dNf{0, 1}$ is [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) of $x_0$ and $0 < \gb_1 < 1$. Which $c$ gives $x_1$ a [variance of](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) 1?

> **NOTE:**
>
> *Solution 21*. $$\begin{aligned}
> \Var{x_1}
> &= \Var{c \, x_0 + \sqrt{\gb_1} \, \noise_1} && \text{(definition of } x_1 \text{)} \\
> &= \Var{c \, x_0} + \Var{\sqrt{\gb_1} \, \noise_1} && \text{(} x_0 \text{ and } \noise_1 \text{ are independent)} \\
> &= c^2 \, \Var{x_0} + \gb_1 \, \Var{\noise_1} && \text{(constants come out squared)} \\
> &= c^2 + \gb_1. && \text{(both variances are 1)}
> \end{aligned}$$
>
> Setting $c^2 + \gb_1 = 1$ gives $c = \sqrt{1 - \gb_1}$. With $c = 1$, each step would add its noise [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) to the total, and the points would spread further at every step. With $c = \sqrt{1 - \gb_1}$, the noise replaces part of the data, and the variance stays 1 after any number of steps.

> **NOTE:**
>
> **Exercise 22 (Adding noise twice)** Start from a data point $\vx_0$, and take two steps with the factor of [Solution 21](#sol-keep-spread):
>
> $$\vx_1 = \sqrt{1 - \gb_1} \, \vx_0 + \sqrt{\gb_1} \, \vnoise_1,
> \qquad
> \vx_2 = \sqrt{1 - \gb_2} \, \vx_1 + \sqrt{\gb_2} \, \vnoise_2,$$
>
> with $\vnoise_1$ and $\vnoise_2$ independent draws from $\dNf{\vzero, \idmat}$. What is the distribution of $\vx_2$ given $\vx_0$?

> **NOTE:**
>
> *Solution 22*. Substitute $\vx_1$ into $\vx_2$:
>
> $$\begin{aligned}
> \vx_2
> &= \sqrt{1 - \gb_2} \paren{\sqrt{1 - \gb_1} \, \vx_0 + \sqrt{\gb_1} \, \vnoise_1} + \sqrt{\gb_2} \, \vnoise_2 && \text{(substitute } \vx_1 \text{)} \\
> &= \sqrt{1 - \gb_2} \sqrt{1 - \gb_1} \, \vx_0 + \sqrt{1 - \gb_2} \sqrt{\gb_1} \, \vnoise_1 + \sqrt{\gb_2} \, \vnoise_2 && \text{(distribute)} \\
> &= \sqrt{(1 - \gb_1)(1 - \gb_2)} \, \vx_0 + \sqrt{(1 - \gb_2) \gb_1} \, \vnoise_1 + \sqrt{\gb_2} \, \vnoise_2. && \text{(} \sqrt{a} \sqrt{b} = \sqrt{a b} \text{)}
> \end{aligned}$$
>
> The last two terms are independent normal vectors with mean $\vzero$, so their sum is normal with mean $\vzero$ and covariance
>
> $$\begin{aligned}
> \paren{(1 - \gb_2) \gb_1 + \gb_2} \idmat
> &= \paren{\gb_1 - \gb_1 \gb_2 + \gb_2} \idmat && \text{(expand)} \\
> &= \paren{1 - (1 - \gb_1)(1 - \gb_2)} \idmat. && \text{(factor)}
> \end{aligned}$$
>
> So $\vx_2$ given $\vx_0$ is $\dNf{\sqrt{\cumkeep_2} \, \vx_0, (1 - \cumkeep_2) \idmat}$, where $\cumkeep_2 = (1 - \gb_1)(1 - \gb_2)$.

> **NOTE:**
>
> **Definition 5 (Forward diffusion process)** A **forward diffusion process** with noise levels $\gb_1, \dots, \gb_T$ between 0 and 1 turns a data point $\vx_0$ into $\vx_1, \dots, \vx_T$ by
>
> $$\vx_t = \sqrt{1 - \gb_t} \, \vx_{t - 1} + \sqrt{\gb_t} \, \vnoise_t,
> \qquad t = 1, \dots, T,$$
>
> with independent $\vnoise_t \sim \dNf{\vzero, \idmat}$ [\[10, Sec. 2\]](#ref-ho2020denoising). We write $\cumkeep_t \eqdef \prodto{s}{t} (1 - \gb_s)$; Ho et al. [\[10, Sec. 2\]](#ref-ho2020denoising) also write $\alpha_t$ for $1 - \gb_t$, which these notes do not use.

> **NOTE:**
>
> **Example 7 (A noise schedule)**
>
> Show code
>
> ``` python
> n_steps = 100
> betas = torch.linspace(1e-4, 0.1, n_steps)
> alpha_bars = torch.cumprod(1 - betas, dim=0)
> print(alpha_bars[[9, 49, 99]])
> ```
>
>     tensor([0.9545, 0.2830, 0.0056])
>
> With $T = 100$ steps and $\gb_t$ rising evenly from 0.0001 to 0.1, $\cumkeep_t$ is 0.95 after 10 steps, 0.283 after 50 and 0.0056 after 100. Ho et al. [\[10, Sec. 4\]](#ref-ho2020denoising) use $T = 1000$ steps, with $\gb_t$ from 0.0001 to 0.02.

> **NOTE:**
>
> **Theorem 4 (Noise added in one step)** In a [forward diffusion process](#def-forward-process), $\vx_t$ given $\vx_0$ is $\dNf{\sqrt{\cumkeep_t} \, \vx_0, (1 - \cumkeep_t) \idmat}$, so $\vx_t = \sqrt{\cumkeep_t} \, \vx_0 + \sqrt{1 - \cumkeep_t} \, \vnoise$ with $\vnoise \sim \dNf{\vzero, \idmat}$ [\[10, Sec. 2\]](#ref-ho2020denoising).

> **NOTE:**
>
> *Proof*. By induction on $t$. For $t = 1$, $\cumkeep_1 = 1 - \gb_1$ and the statement is the definition. If it holds for $t - 1$, then $\vx_t = \sqrt{1 - \gb_t} \paren{\sqrt{\cumkeep_{t - 1}} \, \vx_0 + \sqrt{1 - \cumkeep_{t - 1}} \, \vnoise'} + \sqrt{\gb_t} \, \vnoise_t$, where $\vnoise' \sim \dNf{\vzero, \idmat}$ depends only on $\vnoise_1, \dots, \vnoise_{t - 1}$ and so is independent of $\vnoise_t$. The steps of [Solution 22](#sol-noise-twice), with $\cumkeep_{t - 1}$ in place of $1 - \gb_1$ and $\gb_t$ in place of $\gb_2$, give mean $\sqrt{\cumkeep_t} \, \vx_0$ and [covariance](https://morrison-lab.github.io/pds/variance-covariance.html#def-cov-vec-x) $(1 - \cumkeep_t) \idmat$.

> **NOTE:**
>
> **Example 8 (Noising the eruptions)**
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharex=True, sharey=True)
> > noise = torch.randn(standardized.shape, generator=torch.Generator().manual_seed(5))
> > for ax, t in zip(axes, [0, 10, 50, 100]):
> >     alpha_bar = 1.0 if t == 0 else alpha_bars[t - 1].item()
> >     noised = math.sqrt(alpha_bar) * standardized + math.sqrt(1 - alpha_bar) * noise
> >     ax.scatter(noised[:, 0], noised[:, 1], s=4);
> >     ax.set_title(f"step {t}");
> >     ax.set_xlabel("eruption (standardized)");
> > axes[0].set_ylabel("wait (standardized)");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Four scatter plots of the standardized eruptions after 0, 10, 50 and 100 steps of added noise. The two clusters are clear at step 0, slightly spread at step 10, and mostly merged at step 50; at step 100 the points form one round cloud centred at 0.](generative-models_files/figure-html/unnamed-chunk-40-19.png)](generative-models_files/figure-html/unnamed-chunk-40-19.png "Figure 10: The standardized eruptions after t steps of a forward diffusion process, with the noise schedule of Example 7.")
> >
> > Figure 10: The standardized eruptions after $t$ steps of a [forward diffusion process](#def-forward-process), with the noise schedule of [Example 7](#exm-forward-process).
>
> [Figure 10](#fig-forward-process) draws each step at once from [Theorem 4](#thm-forward-marginal), without computing the steps before it. By step 100, $\vx_T$ is close to a draw from $\dNf{\vzero, \idmat}$.

## 5.2 Removing noise in one jump

> **NOTE:**
>
> **Exercise 23 (Undoing the noise)** A network looks at $\vx_t$ and guesses the noise $\est{\vnoise}$ that [Theorem 4](#thm-forward-marginal) added to $\vx_0$. What estimate of $\vx_0$ follows from its guess?

> **NOTE:**
>
> *Solution 23*. Solve $\vx_t = \sqrt{\cumkeep_t} \, \vx_0 + \sqrt{1 - \cumkeep_t} \, \est{\vnoise}$ for $\vx_0$:
>
> $$\est{\vx}_0 = \frac{\vx_t - \sqrt{1 - \cumkeep_t} \, \est{\vnoise}}{\sqrt{\cumkeep_t}}.$$
>
> A network that predicts the noise well can remove it, so predicting the noise is a way to predict the data.

> **NOTE:**
>
> **Exercise 24 (When the guess is slightly wrong)** Suppose the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)’s guess of the noise is off by a [vector](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-column-vector) $\vecf{d}$, so that $\est{\vnoise} = \vnoise + \vecf{d}$. How far is the estimate $\est{\vx}_0$ of [Solution 23](#sol-undo-noise) from $\vx_0$?

> **NOTE:**
>
> *Solution 24*. $$\begin{aligned}
> \est{\vx}_0
> &= \frac{\vx_t - \sqrt{1 - \cumkeep_t} \, \paren{\vnoise + \vecf{d}}}{\sqrt{\cumkeep_t}} && \text{(substitute } \est{\vnoise} = \vnoise + \vecf{d} \text{)} \\
> &= \frac{\vx_t - \sqrt{1 - \cumkeep_t} \, \vnoise}{\sqrt{\cumkeep_t}} - \frac{\sqrt{1 - \cumkeep_t}}{\sqrt{\cumkeep_t}} \, \vecf{d} && \text{(split the fraction)} \\
> &= \vx_0 - \frac{\sqrt{1 - \cumkeep_t}}{\sqrt{\cumkeep_t}} \, \vecf{d}. && \text{(the first term is } \vx_0 \text{)}
> \end{aligned}$$
>
> The error of the guess is multiplied by $\sqrt{1 - \cumkeep_t} / \sqrt{\cumkeep_t}$.
>
> Show code
>
> ``` python
> error_factors = ((1 - alpha_bars) / alpha_bars).sqrt()
> factor_10, factor_50, factor_100 = error_factors[[9, 49, 99]].tolist()
> print(factor_10, factor_50, factor_100)
> ```
>
>     0.21831265091896057 1.5917941331863403 13.303202629089355
>
> On the noise schedule of [Example 7](#exm-forward-process), the factor is 0.22 at step 10, 1.6 at step 50, and 13 at step 100. Going from pure noise to data in one jump therefore needs a nearly perfect guess.

## 5.3 Removing noise a step at a time

> **NOTE:**
>
> **Exercise 25 (The last step’s share of the noise)** Take one coordinate of a [forward diffusion process](#def-forward-process) and a step $t > 1$. A [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) can estimate $\noise$, all the noise in $x_t$, but a step back has to remove $\noise_t$, the noise from step $t$. What is the [mean of](https://morrison-lab.github.io/pds/conditional-expectation.html#def-cond-expectation) $\noise_t$ given $\noise$?
>
> By the proof of [Theorem 4](#thm-forward-marginal),
>
> $$\sqrt{1 - \cumkeep_t} \, \noise = \sqrt{(1 - \gb_t)(1 - \cumkeep_{t - 1})} \, \noise' + \sqrt{\gb_t} \, \noise_t,$$
>
> where $\noise'$, the noise from the first $t - 1$ steps, is [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) of $\noise_t$, and $\noise$, $\noise'$, and $\noise_t$ are each $\dNf{0, 1}$.
>
> > **TIP:**
> >
> > Two $\dNf{0, 1}$ variables $\noise$ and $\noise_t$ with a [joint](https://morrison-lab.github.io/pds/joint-conditional.html#def-joint-distribution) [normal distribution](https://morrison-lab.github.io/pds/random-variables.html#def-normal) and [covariance](https://morrison-lab.github.io/pds/covariance.html#def-cov) $\rho$ have $\condE{\noise_t}{\noise} = \rho \, \noise$.

> **NOTE:**
>
> *Solution 25*. $\noise$ and $\noise_t$ are both sums of multiples of the [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) [normal](https://morrison-lab.github.io/pds/random-variables.html#def-normal) variables $\noise'$ and $\noise_t$, so their [joint distribution](https://morrison-lab.github.io/pds/joint-conditional.html#def-joint-distribution) is normal. Let $a = \sqrt{(1 - \gb_t)(1 - \cumkeep_{t - 1})}$, and find their [covariance](https://morrison-lab.github.io/pds/variance-covariance.html#def-cov):
>
> $$\begin{aligned}
> \Covs{\noise_t}{\noise}
> &= \Covs{\noise_t}{\frac{a \, \noise' + \sqrt{\gb_t} \, \noise_t}{\sqrt{1 - \cumkeep_t}}} && \text{(substitute } \noise \text{)} \\
> &= \frac{a \, \Covs{\noise_t}{\noise'} + \sqrt{\gb_t} \, \Covs{\noise_t}{\noise_t}}{\sqrt{1 - \cumkeep_t}} && \text{(covariance is linear)} \\
> &= \frac{\sqrt{\gb_t} \, \Covs{\noise_t}{\noise_t}}{\sqrt{1 - \cumkeep_t}} && \text{(by independence)} \\
> &= \frac{\sqrt{\gb_t}}{\sqrt{1 - \cumkeep_t}}. && \text{(} \noise_t \text{ has variance 1)}
> \end{aligned}$$
>
> By the hint,
>
> $$\condE{\noise_t}{\noise} = \frac{\sqrt{\gb_t}}{\sqrt{1 - \cumkeep_t}} \, \noise.$$

> **NOTE:**
>
> **Exercise 26 (One step back)** A [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) guesses that the noise in $\vx_t$ is $\est{\vnoise}$. Use the definition of a [forward diffusion process](#def-forward-process) and [Solution 25](#sol-last-noise) to estimate $\vx_{t - 1}$ from $\vx_t$ and $\est{\vnoise}$.

> **NOTE:**
>
> *Solution 26*. Solve $\vx_t = \sqrt{1 - \gb_t} \, \vx_{t - 1} + \sqrt{\gb_t} \, \vnoise_t$ for $\vx_{t - 1}$, then put the mean of [Solution 25](#sol-last-noise), with the guess $\est{\vnoise}$ for all the noise, in place of the unknown $\vnoise_t$:
>
> $$\begin{aligned}
> \vx_{t - 1}
> &= \frac{1}{\sqrt{1 - \gb_t}} \paren{\vx_t - \sqrt{\gb_t} \, \vnoise_t} && \text{(solve for } \vx_{t - 1} \text{)} \\
> \est{\vx}_{t - 1}
> &= \frac{1}{\sqrt{1 - \gb_t}} \paren{\vx_t - \sqrt{\gb_t} \, \frac{\sqrt{\gb_t}}{\sqrt{1 - \cumkeep_t}} \, \est{\vnoise}} && \text{(put in the mean of } \vnoise_t \text{)} \\
> &= \frac{1}{\sqrt{1 - \gb_t}} \paren{\vx_t - \frac{\gb_t}{\sqrt{1 - \cumkeep_t}} \, \est{\vnoise}}. && \text{(} \sqrt{\gb_t} \sqrt{\gb_t} = \gb_t \text{)}
> \end{aligned}$$
>
> Show code
>
> ``` python
> step_factors = betas / ((1 - betas).sqrt() * (1 - alpha_bars).sqrt())
> largest_step_factor = step_factors.max().item()
> print(largest_step_factor)
> ```
>
>     0.10570664703845978
>
> An error $\vecf{d}$ in the guess is multiplied by $\gb_t / \paren{\sqrt{1 - \gb_t} \sqrt{1 - \cumkeep_t}}$ here, which is at most 0.11 on the noise schedule of [Example 7](#exm-forward-process). One step back is far less sensitive to the guess than the jump of [Solution 24](#sol-guess-error).
>
> The real $\vx_{t - 1}$ varies around the estimate $\est{\vx}_{t - 1}$, because $\vnoise_t$ varies around its mean.

> **NOTE:**
>
> > **NOTE:**
> >
> > **Exercise 27 (How far the real step varies)** Take one coordinate and a step $t > 1$. What is the [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-cond-variance) of $x_{t - 1}$ given $x_t$ and all the noise $\noise$ in it?
> >
> > > **TIP:**
> > >
> > > In the hint of [Exercise 25](#exr-last-noise), the [variance of](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $\noise_t$ given $\noise$ is $1 - \rho^2$.

> **NOTE:**
>
> > **NOTE:**
> >
> > *Solution 27*. The first line of [Solution 26](#sol-step-back) gives $x_{t - 1} = \paren{x_t - \sqrt{\gb_t} \, \noise_t} / \sqrt{1 - \gb_t}$, where only $\noise_t$ is unknown. Its distribution given $\noise$ does not change when $x_t$ is known too, because the data point $x_0$ is [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) of all the noise. By [Solution 25](#sol-last-noise), $\rho^2 = \gb_t / (1 - \cumkeep_t)$.
> >
> > $$\begin{aligned}
> > \Var{x_{t - 1} \given x_t, \noise}
> > &= \frac{\gb_t}{1 - \gb_t} \Var{\noise_t \given \noise} && \text{(constants come out squared)} \\
> > &= \frac{\gb_t}{1 - \gb_t} \paren{1 - \frac{\gb_t}{1 - \cumkeep_t}} && \text{(by the hint)} \\
> > &= \frac{\gb_t}{1 - \gb_t} \cdot \frac{1 - \cumkeep_t - \gb_t}{1 - \cumkeep_t} && \text{(common denominator)} \\
> > &= \frac{\gb_t}{1 - \gb_t} \cdot \frac{1 - (1 - \gb_t) \cumkeep_{t - 1} - \gb_t}{1 - \cumkeep_t} && \text{(} \cumkeep_t = (1 - \gb_t) \cumkeep_{t - 1} \text{)} \\
> > &= \frac{\gb_t}{1 - \gb_t} \cdot \frac{(1 - \gb_t)(1 - \cumkeep_{t - 1})}{1 - \cumkeep_t} && \text{(factor out } 1 - \gb_t \text{)} \\
> > &= \frac{1 - \cumkeep_{t - 1}}{1 - \cumkeep_t} \, \gb_t. && \text{(cancel } 1 - \gb_t \text{)}
> > \end{aligned}$$
> >
> > This [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) is smaller than $\gb_t$. Ho et al. [\[10, Sec. 3.2\]](#ref-ho2020denoising) compare sampling with this variance to sampling with a larger one, and report similar results.

> **NOTE:**
>
> **Definition 6 (Denoising diffusion model (denoising diffusion probabilistic model, DDPM))** A **denoising diffusion model**, which Ho et al. [\[10\]](#ref-ho2020denoising) call a **denoising diffusion probabilistic model** (**DDPM**), is defined for a [forward diffusion process](#def-forward-process). It [trains](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network), denoted by $\noisepredf{\vx_t}{t}$, to predict the noise in $\vx_t$, by minimizing $\normsq{\vnoise - \noisepredf{\sqrt{\cumkeep_t} \, \vx_0 + \sqrt{1 - \cumkeep_t} \, \vnoise}{t}}$ over data points $\vx_0$, steps $t$ drawn uniformly from $1, \dots, T$, and $\vnoise \sim \dNf{\vzero, \idmat}$. To make a new point, it draws $\vx_T \sim \dNf{\vzero, \idmat}$ and steps back, for $t = T, \dots, 1$:
>
> $$\vx_{t - 1} = \frac{1}{\sqrt{1 - \gb_t}} \paren{\vx_t - \frac{\gb_t}{\sqrt{1 - \cumkeep_t}} \, \noisepredf{\vx_t}{t}} + \sqrt{\gb_t} \, \vz_t,$$
>
> with $\vz_t \sim \dNf{\vzero, \idmat}$ for $t > 1$ and $\vz_1 = \vzero$ [\[10, Secs. 3.2, 3.4\]](#ref-ho2020denoising). Each step back uses the estimate of [Solution 26](#sol-step-back).

> **NOTE:**
>
> **Example 9 (A noise predictor for Old Faithful)**
>
> Show code
>
> ``` python
> class NoisePredictor(nn.Module):
>     # Predicts the noise in a 2-number point x_t, given t / T as a third input.
>
>     def __init__(self):
>         super().__init__()
>         self.net = mlp(3, 128, 128, 2)
>
>     def forward(self, x, t):
>         return self.net(torch.cat([x, (t / n_steps).unsqueeze(1)], dim=1))
>
>
> def train_noise_predictor(model, n_updates=4000, seed=0):
>     # Returns the mean loss over the last 500 updates.
>     generator = torch.Generator().manual_seed(seed)
>     optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
>     losses = []
>     for update in range(n_updates):
>         chosen = torch.randint(0, len(standardized), (128,), generator=generator)
>         x0 = standardized[chosen]
>         t = torch.randint(1, n_steps + 1, (128,), generator=generator)
>         noise = torch.randn(128, 2, generator=generator)
>         alpha_bar = alpha_bars[t - 1].unsqueeze(1)
>         noised = alpha_bar.sqrt() * x0 + (1 - alpha_bar).sqrt() * noise
>         loss = F.mse_loss(model(noised, t.float()), noise)
>         optimizer.zero_grad()
>         loss.backward()
>         optimizer.step()
>         losses.append(loss.item())
>     return sum(losses[-500:]) / 500
>
>
> _ = torch.manual_seed(0)
> predictor = NoisePredictor()
> predictor_loss = train_noise_predictor(predictor)
> print(predictor_loss)
> ```
>
>     0.27842648106813433
>
> `NoisePredictor` is an [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) that takes the noised point and $t / T$, trained for 4,000 updates on the [denoising diffusion model](#def-diffusion-model)’s loss, with the noise schedule of [Example 7](#exm-forward-process). Each update draws its data points, its values of $t$, and its noise at random, and makes $\vx_t$ at once by [Theorem 4](#thm-forward-marginal).

> **NOTE:**
>
> *Remark 3* (A network for images).
>
> An eruption is only 2 numbers, so an [MLP](../chapters/feedforward-networks.llms.md#def-feedforward-network) is enough for `NoisePredictor`. Ho et al. [\[10, Sec. 4\]](#ref-ho2020denoising) make images, and their [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) is a [U-Net](../chapters/cnns.llms.md#def-unet), a [convolutional network](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-cnn) that shrinks its [feature maps](https://morrison-lab.github.io/lds/chapters/cnn-rnn.html#def-feature-map) and then grows them back. It is told $t$ too, as `NoisePredictor` is.

## 5.4 Sampling from the model

> **NOTE:**
>
> **Exercise 28 (New eruptions from noise)** Write a function that starts from draws of $\dNf{\vzero, \idmat}$ and takes the $T$ steps back of [Definition 6](#def-diffusion-model) with `predictor`. Use it to make 1,000 eruptions.

> **NOTE:**
>
> *Solution 28*.
>
> Show code
>
> ``` python
> def step_back_from_noise(model, n_points=1000, seed=1):
>     # Returns [x_0, x_1, ..., x_T], so path[t] holds the points at step t.
>     generator = torch.Generator().manual_seed(seed)
>     points = torch.randn(n_points, 2, generator=generator)
>     path = [points]
>     with torch.no_grad():
>         for t in range(n_steps, 0, -1):
>             beta, alpha_bar = betas[t - 1], alpha_bars[t - 1]
>             guess = model(points, torch.full((n_points,), float(t)))
>             points = points - beta / (1 - alpha_bar).sqrt() * guess
>             points = points / (1 - beta).sqrt()
>             if t > 1:
>                 fresh_noise = torch.randn(n_points, 2, generator=generator)
>                 points = points + beta.sqrt() * fresh_noise
>             path.append(points)
>     return path[::-1]
>
>
> path = step_back_from_noise(predictor)
> diffusion_points = path[0] * scale + center
> diffusion_long_share = (diffusion_points[:, 0] > 3).float().mean().item()
> diffusion_long_sd = long_wait_sd(diffusion_points)
> print(diffusion_long_share, diffusion_long_sd)
> ```
>
>     0.5849999785423279 6.451003551483154
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharex=True, sharey=True)
> > plot_eruptions(axes[0], eruptions, "real");
> > plot_eruptions(axes[1], diffusion_points, "diffusion");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Two scatter plots side by side, the 272 real eruptions on the left and 1,000 made by the diffusion model on the right. Both show a cluster of short eruptions and a cluster of long ones.](generative-models_files/figure-html/unnamed-chunk-45-21.png)](generative-models_files/figure-html/unnamed-chunk-45-21.png "Figure 11: The real eruptions and 1,000 made by the denoising diffusion model.")
> >
> > Figure 11: The real eruptions and 1,000 made by the [denoising diffusion model](#def-diffusion-model).
>
> Of the points it makes, 58% last longer than 3 minutes, against 64% of the real eruptions. They spread around each cluster: among the eruptions longer than 3 minutes, the waits have standard deviation 6.5 minutes, against 6.0 for the real ones.

> **NOTE:**
>
> **Example 10 (The way back from noise)**
>
> Show code
>
> ``` python
> def gap_share(points):
>     # Share of standardized points between the clusters, at 2.6 to 3.4 minutes.
>     minutes = points[:, 0] * scale[0] + center[0]
>     return ((minutes > 2.6) & (minutes < 3.4)).float().mean().item()
>
>
> gap_100, gap_50, gap_10, gap_0 = [gap_share(path[t]) for t in [100, 50, 10, 0]]
> gap_real = gap_share(standardized)
> for share in [gap_100, gap_50, gap_10, gap_0, gap_real]:
>     print(round(share, 3))
> ```
>
>     0.223
>     0.239
>     0.091
>     0.062
>     0.037
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharex=True, sharey=True)
> > for ax, t in zip(axes, [100, 50, 10, 0]):
> >     ax.scatter(path[t][:, 0], path[t][:, 1], s=4);
> >     ax.set_title(f"step {t}");
> >     ax.set_xlabel("eruption (standardized)");
> > axes[0].set_ylabel("wait (standardized)");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Four scatter plots of the same 1,000 points on the way back from noise, at steps 100, 50, 10 and 0. At steps 100 and 50 the points form one cloud. At step 10 they are pulling apart into two groups, with fewer points between them. At step 0 they form two separate clusters.](generative-models_files/figure-html/unnamed-chunk-48-23.png)](generative-models_files/figure-html/unnamed-chunk-48-23.png "Figure 12: The 1,000 points of Figure 11 at four of the steps back. ")
> >
> > Figure 12: The 1,000 points of [Figure 11](#fig-diffusion-model) at four of the steps back.
>
> [Figure 12](#fig-sampling-path) runs [Figure 10](#fig-forward-process) in reverse. The share of the points that lie between the two clusters, at 2.6 to 3.4 minutes, is 22% at step 100, 24% at step 50, 9% at step 10, and 6% at the end, against 4% of the real eruptions. The clusters form in the second half of the steps.

> **NOTE:**
>
> **Example 11 (One jump from noise)**
>
> Show code
>
> ``` python
> with torch.no_grad():
>     guess = predictor(path[n_steps], torch.full((1000,), float(n_steps)))
> last_bar = alpha_bars[-1]
> jumped = (path[n_steps] - (1 - last_bar).sqrt() * guess) / last_bar.sqrt()
> far_jump, far_steps = far_share(jumped, standardized), far_share(path[0], standardized)
> print(far_jump, far_steps)
> ```
>
>     0.5400000214576721 0.004000000189989805
>
> > **NOTE:**
> >
> > Show code
> >
> > ``` python
> > fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharex=True, sharey=True)
> > for ax, made, title in zip(axes, [jumped, path[0]], ["one jump", "100 steps"]):
> >     ax.scatter(standardized[:, 0], standardized[:, 1], s=30, color="lightgrey");
> >     ax.scatter(made[:, 0], made[:, 1], s=4);
> >     ax.set_xlabel("eruption (standardized)");
> >     ax.set_title(title);
> > axes[0].set_ylabel("wait (standardized)");
> > fig.tight_layout();
> > plt.show()
> > ```
> >
> > [![Two scatter plots side by side, each of 1,000 points made from the same noise, with the real eruptions in grey behind them. On the left, many of the points made in one jump lie where there are no real eruptions. On the right, the points made in 100 steps cover the two real clusters.](generative-models_files/figure-html/unnamed-chunk-51-25.png)](generative-models_files/figure-html/unnamed-chunk-51-25.png "Figure 13: Eruptions made from the same 1,000 draws of noise by the same network,  in one jump and in 100 steps. The real eruptions are in grey. ")
> >
> > Figure 13: Eruptions made from the same 1,000 draws of noise by the same [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network), in one jump and in 100 steps. The real eruptions are in grey.
>
> The left panel of [Figure 13](#fig-one-jump) applies the formula of [Solution 23](#sol-undo-noise) once, at step 100. By [Solution 24](#sol-guess-error), that jump multiplies the [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network)’s error by 13. Of the points it makes, 54% lie at a distance of more than 0.3, in standardized units, from every real eruption, against 0.4% of the points made in 100 steps.

## 5.5 Telling the network the step

> **NOTE:**
>
> **Exercise 29 (A network that is not told the step)** `NoisePredictor` takes $t$ as well as $\vx_t$. [Train](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) of the same hidden sizes that sees only $\vx_t$. Does it make eruptions as good as those of `predictor`?

> **NOTE:**
>
> *Solution 29*. No.
>
> Show code
>
> ``` python
> class StepBlindPredictor(nn.Module):
>     # Predicts the noise in x_t from x_t alone; it ignores t.
>
>     def __init__(self):
>         super().__init__()
>         self.net = mlp(2, 128, 128, 2)
>
>     def forward(self, x, t):
>         return self.net(x)
>
>
> _ = torch.manual_seed(0)
> blind = StepBlindPredictor()
> blind_loss = train_noise_predictor(blind)
> gap_blind = gap_share(step_back_from_noise(blind)[0])
> print(blind_loss, predictor_loss, gap_blind, gap_0)
> ```
>
>     0.36284047350287435 0.27842648106813433 0.1889999955892563 0.06199999898672104
>
> Without $t$, the [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) [loss](https://morrison-lab.github.io/lds/chapters/first-model.html#def-loss-function) ends at 0.36 instead of 0.28, and 19% of the eruptions it makes fall between the two clusters, against 6% for `predictor`. The same point can be a real eruption with a trace of noise at step 1 or almost all noise at step 100, and the noise to remove differs. A [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) that sees only the point has to give one answer for both.

## 5.6 Further reading

> **NOTE:**
>
> - [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) gives [GAN](#def-gan)s, [variational autoencoder](#def-vae)s, and diffusion models a chapter each, and covers how to measure a generative model in chapter 14 [\[11, Ch. 14, 15, 17, 18\]](#ref-prince2023understanding).
> - [Chapter 20](https://d2l.ai/chapter_generative-adversarial-networks/index.html) of Zhang et al. [\[12\]](#ref-zhang2023dive) trains a GAN on points, then on images.
> - [CS231n](https://cs231n.stanford.edu/schedule.html) covers generative models in lectures 13 and 14 [\[13\]](#ref-adeli2026cs231n).
> - *Deep Learning*’s [chapter 20](https://www.deeplearningbook.org/contents/generative_models.html) covers variational autoencoders and GANs, and why generative models are hard to compare [\[14, Secs. 20.10.3, 20.10.4, 20.14\]](#ref-goodfellow2016deep).
> - Kingma and Welling [\[2\]](#ref-kingma2014auto) introduced the variational autoencoder.
> - Goodfellow et al. [\[7\]](#ref-goodfellow2014generative) introduced the GAN.
> - Ho et al. [\[10\]](#ref-ho2020denoising) introduced the [denoising diffusion model](#def-diffusion-model).

# 6 References

\[1\]

E. Alpaydin and C. Kaynak, “Optical recognition of handwritten digits.” UCI Machine Learning Repository, 1998. doi: [10.24432/C50P49](https://doi.org/10.24432/C50P49).

\[2\]

D. P. Kingma and M. Welling, “Auto-encoding variational Bayes,” in *2nd international conference on learning representations*, 2014. doi: [10.48550/arXiv.1312.6114](https://doi.org/10.48550/arXiv.1312.6114).

\[3\]

PyTorch Contributors, “Probability distributions: torch.distributions.” PyTorch documentation, 2026. Available: <https://docs.pytorch.org/docs/stable/distributions.html>

\[4\]

R Core Team, “Faithful: Old Faithful geyser data.” R package datasets documentation, 2026. Available: <https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/faithful.html>

\[5\]

W. Härdle, *Smoothing techniques: With implementation in S*. in Springer series in statistics. New York: Springer, 1991. doi: [10.1007/978-1-4612-4432-5](https://doi.org/10.1007/978-1-4612-4432-5).

\[6\]

A. Azzalini and A. W. Bowman, “A look at some data on the Old Faithful geyser,” *Applied Statistics*, vol. 39, no. 3, pp. 357–365, 1990, doi: [10.2307/2347385](https://doi.org/10.2307/2347385).

\[7\]

I. Goodfellow *et al.*, “Generative adversarial nets,” in *Advances in neural information processing systems*, 2014. Available: <https://papers.nips.cc/paper/5423-generative-adversarial-nets>

\[8\]

T. Kynkäänniemi, T. Karras, S. Laine, J. Lehtinen, and T. Aila, “Improved precision and recall metric for assessing generative models,” in *Advances in neural information processing systems*, 2019. doi: [10.48550/arXiv.1904.06991](https://doi.org/10.48550/arXiv.1904.06991).

\[9\]

M. Arjovsky and L. Bottou, “Towards principled methods for training generative adversarial networks,” in *5th international conference on learning representations*, 2017. doi: [10.48550/arXiv.1701.04862](https://doi.org/10.48550/arXiv.1701.04862).

\[10\]

J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” in *Advances in neural information processing systems*, 2020, pp. 6840–6851. Available: <https://arxiv.org/abs/2006.11239>

\[11\]

S. J. D. Prince, *Understanding deep learning*. MIT Press, 2023. Available: <https://udlbook.github.io/udlbook/>

\[12\]

A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into deep learning*. Cambridge University Press, 2023. Available: <https://d2l.ai/>

\[13\]

F.-F. Li and E. Adeli, “CS231n: Deep learning for computer vision, spring 2026.” Stanford University, course website, 2026. Available: <https://cs231n.stanford.edu/>

\[14\]

I. Goodfellow, Y. Bengio, and A. Courville, *Deep learning*. MIT Press, 2016. Available: <https://www.deeplearningbook.org/>

Back to top
