# Prerequisite Self-Test

Code

- [Show All Code](javascript:void(0))
- [Hide All Code](javascript:void(0))

Check the background that CSCI 481 and CSCI 581 assume

Published

Last modified: 2026-12-19

This self-test checks the background that the course assumes from its first week: the [machine learning](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-machine-learning), and the math and programming behind it, from DATA 371 or DATA 471 for CSCI 481, and from DATA 571 for CSCI 581. The WWU catalog lists these courses as the prerequisites for [CSCI 481](https://web4u.banner.wwu.edu/pls/wwis/bwckctlg.p_disp_course_detail?cat_term_in=202720&subj_code_in=CSCI&crse_numb_in=481) and [CSCI 581](https://web4u.banner.wwu.edu/pls/wwis/bwckctlg.p_disp_course_detail?cat_term_in=202720&subj_code_in=CSCI&crse_numb_in=581). It is not graded, and nobody sees your answers.

Work each exercise on paper, without notes or a calculator, before you open its solution. To work on paper, download the [exercises as a PDF](prerequisite-self-test-exercises.pdf), which has no solutions.

The exercises in the first six parts take about 40 minutes, and the graduate part about 15 more. Only your final answers need checking, but work that you can follow helps you find a mistake. Each solution explains the answer and names a section of the machine learning notes, [*Machine Learning for Data Science* (lds)](https://morrison-lab.github.io/lds/), to review if you missed the exercise. The code is in Python with NumPy, as in the course.

Everyone should work the 14 exercises of the first six parts. The 3 exercises of the graduate part are expected of CSCI 581 students, and CSCI 481 students may try them. Score yourself by giving one point for each exercise you got right, with no partial credit. Each solution says what a correct answer includes. Your score on the first six parts tells you what to do next:

- If you scored 13 or 14, you are ready.
- If you scored 10 to 12, and missed at most one exercise in each part, read the review sections that the solutions of the exercises you missed name, before the first week.
- If you scored 9 or less, or you missed two or more exercises in one part, send the instructor, Ezra Morrison, a message through the Canvas inbox in the first week, and the two of you will plan how you can catch up.

If you are in CSCI 581 and missed more than one exercise of the graduate part, read the review sections that their solutions name, too.

The [scoring guide](#sec-prereq-scoring) at the end of this page maps each part to the material to review.

# Linear algebra

> **NOTE:**
>
> **Exercise 1 (A matrix times a vector)** Let
>
> $$\matr{A} = \sbmat{1 & 2 \\ 0 & -1 \\ 3 & 1}
> \quad \text{and} \quad
> \vx = \sbmat{2 \\ 1}.
> \tag{1}$$
>
> Find $\matr{A} \vx$.

> **NOTE:**
>
> *Solution 1*. $\matr{A} \vx = \sbmat{4 \\ -1 \\ 7}$. Entry $i$ of $\matr{A} \vx$ is the [dot product](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-dot-product) of [row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) $i$ of $\matr{A}$ with $\vx$: $1 \cdot 2 + 2 \cdot 1 = 4$, $0 \cdot 2 + (-1) \cdot 1 = -1$, and $3 \cdot 2 + 1 \cdot 1 = 7$. A $3 \times 2$ [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) times a vector of length 2 gives a vector of length 3.
>
> To review, read [matrices and the matrix product](https://morrison-lab.github.io/lds/chapters/math-prereqs.html#matrices-and-the-matrix-product) in lds.

> **NOTE:**
>
> **Exercise 2 (A dot product)** Let $\vecf{u} = (3, 4)$ and $\vecf{v} = (1, -2)$. Find the [dot product](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-dot-product) $\tp{\vecf{u}} \vecf{v}$.

> **NOTE:**
>
> *Solution 2*. $\tp{\vecf{u}} \vecf{v} = 3 \cdot 1 + 4 \cdot (-2) = -5$. The dot product multiplies matching entries and adds the products. Its negative sign says that the two vectors point more away from each other than toward each other.
>
> To review, read [vectors and inner products](https://morrison-lab.github.io/lds/chapters/math-prereqs.html#vectors-and-inner-products) in lds.

> **NOTE:**
>
> **Exercise 3 (The length of a vector)** Find the [Euclidean norm](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-euclidean-norm) $\norm{\vecf{u}}$ of the vector $\vecf{u} = (3, 4)$ of [Exercise 2](#exr-prereq-dot-product).

> **NOTE:**
>
> *Solution 3*. $\norm{\vecf{u}} = \sqrt{3^2 + 4^2} = \sqrt{25} = 5$. The [Euclidean norm](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-euclidean-norm) is the [square root](https://morrison-lab.github.io/mds/algebra-basics.html#def-square-root) of the [dot product](https://morrison-lab.github.io/lads/linear-algebra-vectors.html#def-dot-product) of a vector with itself.
>
> To review, read [vectors and inner products](https://morrison-lab.github.io/lds/chapters/math-prereqs.html#vectors-and-inner-products) in lds.

# Calculus

> **NOTE:**
>
> **Exercise 4 (The slope of the logistic function)** Let $\sigmoidf{z} = 1 / (1 + \e{-z})$ be the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function). Find its [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) at $z = 0$.
>
> > **TIP:**
> >
> > First find the [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) for any $z$, and check that it equals $\sigmoidf{z} \paren{1 - \sigmoidf{z}}$.

> **NOTE:**
>
> *Solution 4*. At $z = 0$, the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) has [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) $1/4$. By the chain rule,
>
> $$\begin{aligned}
> \dif{}{z} \frac{1}{1 + \e{-z}}
> &= \frac{\e{-z}}{\paren{1 + \e{-z}}^2} \\
> &= \frac{1}{1 + \e{-z}} \cdot \frac{\e{-z}}{1 + \e{-z}} \\
> &= \sigmoidf{z} \paren{1 - \sigmoidf{z}}.
> \end{aligned}
> \tag{2}$$
>
> Since $\sigmoidf{0} = 1/2$, the derivative is $(1/2)(1/2) = 1/4$. Count the exercise as correct for $1/4$ by either route.
>
> To review, read [derivatives and gradients](https://morrison-lab.github.io/lds/chapters/math-prereqs.html#sec-gradients) in lds.

> **NOTE:**
>
> **Exercise 5 (A gradient in two variables)** Let $f(x, y) = x^2 y + 3 y$. Find the [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) $\gradf{f}$ at the point $(x, y) = (1, 2)$.

> **NOTE:**
>
> *Solution 5*. $\gradf{f}(1, 2) = (4, 4)$. The [partial derivatives](https://morrison-lab.github.io/vcods/vector-calculus-gradients.html#def-partial-derivative) are
>
> $$\derivf{f}{x} = 2 x y
> \quad \text{and} \quad
> \derivf{f}{y} = x^2 + 3,
> \tag{3}$$
>
> which at $(1, 2)$ are $2 \cdot 1 \cdot 2 = 4$ and $1 + 3 = 4$. The [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) stacks the partial derivatives into a vector.
>
> To review, read [derivatives and gradients](https://morrison-lab.github.io/lds/chapters/math-prereqs.html#sec-gradients) in lds.

> **NOTE:**
>
> **Exercise 6 (The chain rule)** Let $h(x) = \lnf{1 + \e{2 x}}$. Find $h'(0)$.

> **NOTE:**
>
> *Solution 6*. $h'(0) = 1$. By the chain rule, with [inner function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-inner-function) $u(x) = 1 + \e{2 x}$ and [outer function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-outer-function) $\ln u$,
>
> $$h'(x) = \frac{1}{1 + \e{2 x}} \cdot 2 \e{2 x}.
> \tag{4}$$
>
> At $x = 0$ the [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is $\frac{1}{2} \cdot 2 = 1$.
>
> To review, read [derivatives and gradients](https://morrison-lab.github.io/lds/chapters/math-prereqs.html#sec-gradients) in lds.

# Gradient descent

> **NOTE:**
>
> **Exercise 7 (One step of gradient descent in two dimensions)** Run one step of [gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) on $f(\vw) = w_1^2 + 3 w_2^2$, starting from $\vw_0 = (1, 1)$ with [learning rate](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#def-learning-rate) $\learnrate = 0.1$. Find $\vw_1$.

> **NOTE:**
>
> *Solution 7*. $\vw_1 = (0.8, 0.4)$. The [gradient](https://morrison-lab.github.io/lds/chapters/linear-regression-derivation.html#def-gradient) is $\gradf{f}(\vw) = (2 w_1, 6 w_2)$, which is $(2, 6)$ at $\vw_0$. The update is
>
> $$\vw_1 = \vw_0 - \learnrate \gradf{f}(\vw_0) = (1, 1) - 0.1 \cdot (2, 6) = (0.8, 0.4).
> \tag{5}$$
>
> The coordinate with the steeper [slope](https://morrison-lab.github.io/mds/algebra-polynomials.html#def-slope) moves further.
>
> To review, read [the gradient descent algorithm](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#the-algorithm) in lds.

# Probability

> **NOTE:**
>
> **Exercise 8 (Bayes’ rule)** In a collection of email, 20% of the messages are spam. The word “prize” appears in 50% of the spam messages and in 10% of the other messages. A message contains “prize”. What is the [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) that it is spam?

> **NOTE:**
>
> *Solution 8*. A message that contains “prize” is spam with [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $5/9$, about $0.56$. By the law of total probability, the share of messages that contain “prize” is
>
> $$0.2 \cdot 0.5 + 0.8 \cdot 0.1 = 0.1 + 0.08 = 0.18,
> \tag{6}$$
>
> and by Bayes’ rule the probability of spam given “prize” is
>
> $$\frac{0.2 \cdot 0.5}{0.18} = \frac{0.1}{0.18} = \frac{5}{9}.
> \tag{7}$$
>
> To review, read [probability foundations and distributions](https://morrison-lab.github.io/lds/chapters/probability.html#sec-probability-foundations) in lds.

> **NOTE:**
>
> **Exercise 9 (Mean and variance of a coin flip)** A [random variable](https://morrison-lab.github.io/pds/random-variables.html#def-random-variable) $X$ is 1 with [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $0.2$ and 0 otherwise. Find $\E{X}$ and $\var{X}$.

> **NOTE:**
>
> *Solution 9*. $\E{X} = 0.2$ and $\var{X} = 0.16$. The mean is $1 \cdot 0.2 + 0 \cdot 0.8 = 0.2$. Since $X^2 = X$, $\E{X^2} = 0.2$, so
>
> $$\var{X} = \E{X^2} - \E{X}^2 = 0.2 - 0.04 = 0.16.
> \tag{8}$$
>
> In general a [Bernoulli](https://morrison-lab.github.io/pds/random-variables.html#def-bernoulli) variable with success [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $p$ has mean $p$ and [variance](https://morrison-lab.github.io/pds/variance-covariance.html#def-variance) $p (1 - p)$. Count the exercise as correct only if both values are right.
>
> To review, read [expectation, variance, and covariance](https://morrison-lab.github.io/lds/chapters/probability.html#sec-expectation-variance) in lds.

> **NOTE:**
>
> **Exercise 10 (A likelihood)** A coin lands heads with an unknown [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) $p$. Three [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt) flips give heads, heads, tails. Write the [likelihood](https://morrison-lab.github.io/sds/intro-MLEs.html#def-lik) of $p$, the probability of these three [outcomes](https://morrison-lab.github.io/mds/measures-measure-spaces.html#def-outcome) as a function of $p$.

> **NOTE:**
>
> *Solution 10*. Heads, heads, tails has [likelihood](https://morrison-lab.github.io/sds/intro-MLEs.html#def-lik) $\Likf{p} = p^2 (1 - p)$. The flips are [independent](https://morrison-lab.github.io/pds/independence.html#def-indpt), so the [probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) of the three [outcomes](https://morrison-lab.github.io/mds/measures-measure-spaces.html#def-outcome) is the product of their probabilities: $p \cdot p \cdot (1 - p)$. Its [logarithm](https://morrison-lab.github.io/mds/algebra-exponentials.html#def-logarithm), the [log-likelihood](https://morrison-lab.github.io/sds/intro-MLEs.html#def-loglik), is $\llikf{p} = 2 \lnf{p} + \lnf{1 - p}$.
>
> To review, read [fitting the model by maximum likelihood](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#fitting-the-model-by-maximum-likelihood) in lds.

# Supervised learning

> **NOTE:**
>
> **Exercise 11 (Mean squared error)** A [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model) [predicts](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-predicted-value) $\eoutvar = 2 x + 1$. Find its [mean squared error](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-mse) on the three examples $(x, \outvar) = (0, 1)$, $(1, 2)$ and $(2, 6)$.

> **NOTE:**
>
> *Solution 11*. On these three examples, the [model](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-model)’s [mean squared error](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-mse) is $2/3$. The [predictions](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) are 1, 3 and 5, so the errors $\outvar - \eoutvar$ are 0, $-1$ and 1, and the mean of their [squares](https://morrison-lab.github.io/mds/algebra-basics.html#def-square) is $(0 + 1 + 1) / 3 = 2/3$.
>
> To review, read the definition of [mean squared error](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-mse) in lds.

> **NOTE:**
>
> **Exercise 12 (One-hot encoding)** A [classifier](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-classification) sorts images into [three classes](https://morrison-lab.github.io/sds/classification.html#def-class), in the order cat, dog, bird. Write the [one-hot encoding](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-one-hot-encoding) of the [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable) “bird”.

> **NOTE:**
>
> *Solution 12*. $(0, 0, 1)$. A [one-hot encoding](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-one-hot-encoding) is a vector with one entry per [class](https://morrison-lab.github.io/sds/classification.html#def-class), which is 1 at the [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable)’s class and 0 everywhere else.
>
> To review, read the definition of [one-hot encoding](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-one-hot-encoding) in lds.

# Python and NumPy

> **NOTE:**
>
> **Exercise 13 (Broadcasting in NumPy)** Consider this Python code.
>
> ``` python
> import numpy as np
> a = np.array([[1], [2]])
> b = np.array([10, 20, 30])
> c = a + b
> ```
>
> What is the shape of `c`, and what are its entries?

> **NOTE:**
>
> *Solution 13*. `c` has shape `(2, 3)`. NumPy broadcasts the column `a`, of shape `(2, 1)`, across the three [columns](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-column), and the row `b`, of shape `(3,)`, down the two [rows](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row), so entry `[i, j]` of `c` is `a[i, 0] + b[j]`:
>
> Show code
>
> ``` python
> import numpy as np
> a = np.array([[1], [2]])
> b = np.array([10, 20, 30])
> c = a + b
> print(c.shape)
> ```
>
>     (2, 3)
>
> Show code
>
> ``` python
> print(c)
> ```
>
>     [[11 21 31]
>      [12 22 32]]
>
> Count the exercise as correct only if both the shape and the entries are right.
>
> To review, read [matrices, broadcasting, and summaries](https://morrison-lab.github.io/lds/chapters/programming-primer.html#matrices-broadcasting-and-summaries) in lds.

> **NOTE:**
>
> **Exercise 14 (A Boolean mask in NumPy)** Consider this Python code.
>
> ``` python
> import numpy as np
> x = np.array([3, -1, 4, -1, 5])
> ```
>
> What is `x[x > 0]`?

> **NOTE:**
>
> *Solution 14*. `x[x > 0]` holds the positive entries of `x`. `x > 0` is a Boolean array that is `True` where an entry is positive, and indexing with it keeps those entries, in order:
>
> Show code
>
> ``` python
> import numpy as np
> x = np.array([3, -1, 4, -1, 5])
> print(x[x > 0])
> ```
>
>     [3 4 5]
>
> To review, read [indexing, slicing, and masks](https://morrison-lab.github.io/lds/chapters/programming-primer.html#indexing-slicing-and-masks) in lds.

# Graduate part

These exercises are expected of CSCI 581 students. CSCI 481 students may try them; the course teaches what it needs of them when it first uses them.

> **NOTE:**
>
> **Exercise 15 (A Jacobian)** Let $\vecf{f} : \reals^2 \to \reals^2$ be
>
> $$\vecf{f}(x_1, x_2) = \paren{x_1 x_2, \; x_1 + x_2^2}.
> \tag{9}$$
>
> Find the [Jacobian matrix](https://morrison-lab.github.io/vcods/vector-calculus-derivative-rules.html#def-jacobian-matrix) of $\vecf{f}$ at $(x_1, x_2) = (1, 2)$.

> **NOTE:**
>
> *Solution 15*. At $(1, 2)$, the [Jacobian matrix](https://morrison-lab.github.io/vcods/vector-calculus-derivative-rules.html#def-jacobian-matrix) of $\vecf{f}$ is
>
> $$\sbmat{2 & 1 \\ 1 & 4}.
> \tag{10}$$
>
> [Row](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-row) $i$ of the Jacobian holds the [partial derivatives](https://morrison-lab.github.io/vcods/vector-calculus-gradients.html#def-partial-derivative) of output $i$, and [column](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-column) $j$ the [derivatives](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) with respect to [input](https://morrison-lab.github.io/pds/loss-risk.html#def-input) $j$:
>
> $$\sbmat{
> \derivf{f_1}{x_1} & \derivf{f_1}{x_2} \\
> \derivf{f_2}{x_1} & \derivf{f_2}{x_2}
> }
> = \sbmat{x_2 & x_1 \\ 1 & 2 x_2}.
> \tag{11}$$
>
> [Backpropagation](https://morrison-lab.github.io/lds/chapters/backpropagation.html#def-backpropagation) multiplies Jacobians like this one, [layer](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-layer) by layer. Some sources write the [transpose](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix-transpose) of this [matrix](https://morrison-lab.github.io/lads/linear-algebra-matrices.html#def-matrix) and call it the Jacobian; these notes use the layout above, with one row per output.
>
> To review, read [deriving the gradient](https://morrison-lab.github.io/lds/chapters/backpropagation.html#deriving-the-gradient) in lds.

> **NOTE:**
>
> **Exercise 16 (A maximum likelihood estimate)** Find the value of $p$ that maximizes the [likelihood](https://morrison-lab.github.io/sds/intro-MLEs.html#def-lik) $\Likf{p} = p^2 (1 - p)$ of [Exercise 10](#exr-prereq-likelihood), for $0 < p < 1$.

> **NOTE:**
>
> *Solution 16*. $\est{p} = 2/3$, the share of flips that were heads. Maximize the [log-likelihood](https://morrison-lab.github.io/sds/intro-MLEs.html#def-loglik) $\llikf{p} = 2 \lnf{p} + \lnf{1 - p}$, which has the same [maximizer](https://morrison-lab.github.io/mds/algebra-basics.html#def-argmax). Its [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is
>
> $$\dif{\llikf{p}}{p} = \frac{2}{p} - \frac{1}{1 - p},
> \tag{12}$$
>
> which is zero when $2 (1 - p) = p$, that is, at $p = 2/3$. The derivative is positive below $2/3$ and negative above it, so $2/3$ is the [maximum](https://morrison-lab.github.io/mds/algebra-basics.html#def-maximum).
>
> To review, read [fitting the model by maximum likelihood](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#fitting-the-model-by-maximum-likelihood) in lds.

> **NOTE:**
>
> **Exercise 17 (The gradient of the logistic loss)** For one example with [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable) $\outvar \in \{0, 1\}$, [logistic regression](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#def-logistic-regression)’s [cross-entropy loss](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#def-cross-entropy-loss), as a function of the score $z$, is
>
> $$\lossf{z} = -\outvar \lnf{\sigmoidf{z}} - (1 - \outvar) \lnf{1 - \sigmoidf{z}}.
> \tag{13}$$
>
> Show that $\dif{\lossf{z}}{z} = \sigmoidf{z} - \outvar$. You may use the [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) of the [logistic function](https://morrison-lab.github.io/mcs/chapters/functions.html#def-logistic-function) from [Exercise 4](#exr-prereq-sigmoid-slope).

> **NOTE:**
>
> *Solution 17*. [Denote](https://morrison-lab.github.io/mcs/chapters/expressions-algorithms.html#def-denotes) $\sigmoidf{z}$ by $s$. By [Exercise 4](#exr-prereq-sigmoid-slope), its [derivative](https://morrison-lab.github.io/mds/calculus-derivatives.html#def-derivative) is $s (1 - s)$, so by the chain rule,
>
> $$\begin{aligned}
> \dif{\lossf{z}}{z}
> &= -\outvar \frac{s (1 - s)}{s} + (1 - \outvar) \frac{s (1 - s)}{1 - s} \\
> &= -\outvar (1 - s) + (1 - \outvar) s \\
> &= s - \outvar.
> \end{aligned}
> \tag{14}$$
>
> The derivative is the [predicted probability](https://morrison-lab.github.io/sds/classification.html#def-predicted-probability) minus the [label](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-output-variable), so it is small when the [prediction](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-prediction) is close to the label. Count the exercise as correct if each step follows from the one before.
>
> To review, read [the gradient](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#the-gradient) of the [logistic regression](https://morrison-lab.github.io/lds/chapters/logistic-regression.html#def-logistic-regression) [loss](https://morrison-lab.github.io/sds/model-validation.html#def-observation-loss) in lds.

# Scoring guide

Each part of the self-test has a row here, with its exercises and where to review them. If you missed most of a part, start with the sections of the [machine learning](https://morrison-lab.github.io/lds/chapters/course-overview.html#def-machine-learning) notes listed for it. The cutoffs on this page are rules of thumb for planning your review, not a grade.

| Part | Exercises | Where to review in lds |
|:---|:---|:---|
| Linear algebra | 1 to 3 | [Vectors and inner products](https://morrison-lab.github.io/lds/chapters/math-prereqs.html#vectors-and-inner-products), [matrices and the matrix product](https://morrison-lab.github.io/lds/chapters/math-prereqs.html#matrices-and-the-matrix-product) |
| Calculus | 4 to 6 | [Derivatives and gradients](https://morrison-lab.github.io/lds/chapters/math-prereqs.html#sec-gradients) |
| [Gradient descent](https://morrison-lab.github.io/vcods/optimization-gradient-descent.html#def-gradient-descent) | 7 | [The gradient descent algorithm](https://morrison-lab.github.io/lds/chapters/gradient-descent.html#the-algorithm) |
| [Probability](https://morrison-lab.github.io/pds/probability-basics.html#def-probability) | 8 to 10 | [Probability foundations](https://morrison-lab.github.io/lds/chapters/probability.html#sec-probability-foundations), [expectation and variance](https://morrison-lab.github.io/lds/chapters/probability.html#sec-expectation-variance), [maximum likelihood](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#fitting-the-model-by-maximum-likelihood) |
| [Supervised learning](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-supervised) | 11 and 12 | [Mean squared error](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-mse), [one-hot encoding](https://morrison-lab.github.io/lds/chapters/learning-problems.html#def-one-hot-encoding) |
| Python and NumPy | 13 and 14 | [Indexing, slicing, and masks](https://morrison-lab.github.io/lds/chapters/programming-primer.html#indexing-slicing-and-masks), [broadcasting](https://morrison-lab.github.io/lds/chapters/programming-primer.html#matrices-broadcasting-and-summaries) |
| Graduate part | 15 to 17 | [Deriving the gradient](https://morrison-lab.github.io/lds/chapters/backpropagation.html#deriving-the-gradient), [maximum likelihood](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#fitting-the-model-by-maximum-likelihood), [the logistic regression gradient](https://morrison-lab.github.io/lds/chapters/logistic-regression-fitting.html#the-gradient) |

If you are unsure whether you are ready for the course, the exercises you missed matter more than the total: a miss in calculus (exercises 4 to 6) or in gradient descent (exercise 7) is the one to fix first, because [training](https://morrison-lab.github.io/lds/chapters/anatomy.html#def-training) a [network](https://morrison-lab.github.io/lds/chapters/neural-nets.html#def-neural-network) is gradient descent on a [loss](https://morrison-lab.github.io/sds/model-validation.html#def-observation-loss) whose gradient the chain rule computes.

Back to top
