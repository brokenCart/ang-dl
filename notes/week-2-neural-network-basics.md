# Week 2: Neural Network Basics

Course: *Neural Networks and Deep Learning* (Andrew Ng, DeepLearning.AI).
Previous: [Week 1: Introduction to Deep Learning](week-1-introduction-to-deep-learning.md)

**In one paragraph.** Logistic regression is treated as a tiny neural network. We define the model, a convex cost, and gradient descent. We get the gradients from a computation graph (forward pass for the cost, backward pass for derivatives), then remove the `for` loops with NumPy so a full training step takes a few lines.

**Contents**

- Part A: [Setup](#1-binary-classification-and-notation) · [Model](#2-logistic-regression) · [Loss and cost](#3-loss-and-cost) · [Gradient descent](#4-gradient-descent) · [Derivatives](#5-derivatives) · [Computation graph](#6-computation-graph) · [LR gradients](#7-gradients-for-logistic-regression) · [m examples](#8-gradient-descent-on-m-examples)
- Part B: [Vectorization](#9-vectorization) · [Vectorized LR](#10-vectorized-logistic-regression) · [Broadcasting](#11-broadcasting) · [NumPy vectors](#12-numpy-vector-pitfalls)
- Optional: [Where the cost comes from](#13-where-the-cost-function-comes-from-optional)
- Reference: [Notation for deeper networks](#14-notation-for-deeper-networks-reference)
- [Cheat sheet](#cheat-sheet) · [Slips in the source material](#slips-in-the-source-material)

---

# Part A: Logistic regression as a neural network

## 1. Binary classification and notation

Goal: from input $x$, predict a label $y \in \{0, 1\}$. Running example: cat (1) vs not cat (0). Others: account hacked or not, tumour malignant or benign.

**Image → feature vector.** A 64×64 colour image is three 64×64 matrices (red, green, blue). Each cell holds a pixel intensity. Unroll them all into one column vector, first the red values, then green, then blue:

$$n_x = 64 \times 64 \times 3 = 12288$$

| Symbol | Meaning | Shape |
|---|---|---|
| $n_x$ (or $n$) | number of input features | scalar |
| $m$ | number of training examples ($m_{train}$, $m_{test}$) | scalar |
| $(x^{(i)}, y^{(i)})$ | the $i$-th training example | $x^{(i)}$: $(n_x, 1)$ |
| $X$ | all inputs, one example per **column** | $(n_x, m)$ |
| $Y$ | all labels, one per column | $(1, m)$ |

$$X = \begin{bmatrix} | & | & & | \\ x^{(1)} & x^{(2)} & \cdots & x^{(m)} \\ | & | & & | \end{bmatrix}, \qquad Y = \begin{bmatrix} y^{(1)} & y^{(2)} & \cdots & y^{(m)} \end{bmatrix}$$

- Superscript $(i)$ always means "belongs to example $i$".
- Some courses stack examples in rows. Columns make neural network code simpler, so this course uses columns throughout.

## 2. Logistic regression

We want a probability: $\hat{y} = P(y = 1 \mid x)$, so $0 \le \hat{y} \le 1$.

Parameters: weights $w \in \mathbb{R}^{n_x}$ and bias $b \in \mathbb{R}$ (one handout calls $b$ the "threshold").

$\hat{y} = w^T x + b$ does not work, because it can be negative or greater than 1. Pass it through the sigmoid instead:

$$z = w^T x + b, \qquad \hat{y} = a = \sigma(z) = \frac{1}{1 + e^{-z}}$$

| $z$ | $\sigma(z)$ |
|---|---|
| large positive | ≈ 1 (since $e^{-z} \approx 0$) |
| 0 | 0.5 |
| large negative | ≈ 0 (since $e^{-z}$ is huge) |

**Alternative notation (not used here).** Some courses add $x_0 = 1$ and write $\hat{y} = \sigma(\theta^T x)$, where $\theta_0$ is $b$ and $\theta_1 \dots \theta_{n_x}$ are $w$. Keeping $w$ and $b$ separate is easier in neural network code.

## 3. Loss and cost

**Loss**: error on *one* example. **Cost**: average loss over the *whole* training set.

**Why not squared error?** $\tfrac{1}{2}(\hat{y} - y)^2$ makes the optimisation non-convex for logistic regression. With several local optima, gradient descent may miss the global one.

**Loss used instead (cross-entropy):**

$$\mathcal{L}(\hat{y}, y) = -\big( y \log \hat{y} + (1 - y)\log(1 - \hat{y}) \big)$$

- If $y = 1$: $\mathcal{L} = -\log \hat{y}$. Small loss needs $\hat{y}$ large, so it is pushed towards 1.
- If $y = 0$: $\mathcal{L} = -\log(1 - \hat{y})$. Small loss needs $\hat{y}$ small, so it is pushed towards 0.

**Cost:**

$$J(w, b) = \frac{1}{m}\sum_{i=1}^{m} \mathcal{L}(\hat{y}^{(i)}, y^{(i)}) = -\frac{1}{m}\sum_{i=1}^{m}\Big[ y^{(i)}\log\hat{y}^{(i)} + (1 - y^{(i)})\log(1 - \hat{y}^{(i)}) \Big]$$

Training means finding $w, b$ that minimise $J$. Here $\log$ is always the natural log. Section 13 derives this cost.

## 4. Gradient descent

$J(w, b)$ is **convex**: one bowl, one global minimum. So initialisation barely matters for logistic regression, and zeros are the usual choice.

Repeat until convergence:

$$w := w - \alpha \frac{\partial J(w,b)}{\partial w}, \qquad b := b - \alpha \frac{\partial J(w,b)}{\partial b}$$

- $\alpha$ is the **learning rate**: how big each step is.
- The derivative is the slope at the current point, so each step goes in the steepest downhill direction.

**Why the sign works (1-D picture):**

| Position | Slope | Update | Moves |
|---|---|---|---|
| Right of the minimum | positive | subtract a positive | left, towards the minimum |
| Left of the minimum | negative | subtract a negative | right, towards the minimum |

**Notation**

- $d$ for a function of one variable, $\partial$ (partial derivative) for two or more. Both mean "slope in that direction".
- In code, `dw` means $\partial J / \partial w$ and `db` means $\partial J / \partial b$.

## 5. Derivatives

**Derivative = slope = height / width** of a tiny triangle on the curve. Nudge $a$ slightly and see how many times more $f(a)$ moves.

| $f(a)$ | $f'(a)$ | At $a = 2$ | Check with a 0.001 nudge |
|---|---|---|---|
| $3a$ | $3$ | 3 | 6 → 6.003 |
| $a^2$ | $2a$ | 4 | 4 → ≈ 4.004 |
| $a^3$ | $3a^2$ | 12 | 8 → ≈ 8.012 |
| $\ln a$ | $1/a$ | 0.5 | 0.69315 → ≈ 0.69365 |

- A straight line has the same slope everywhere. For a curve the slope depends on where you are: for $a^2$ it is 4 at $a = 2$ and 10 at $a = 5$.
- The checks are approximate because 0.001 is not infinitesimal. For example, $2.001^2 = 4.004001$. The formal definition uses an infinitely small nudge.

## 6. Computation graph

A computation graph breaks a calculation into steps:

- **Forward pass** (left → right): compute the output.
- **Backward pass** (right → left): compute the derivatives.

Example: $J(a, b, c) = 3(a + bc)$ with $a = 5, b = 3, c = 2$.

```
a = 5 ─────────────────┐
                       ├──► v = a + u = 11 ──► J = 3v = 33
b = 3 ─┐               │
       ├─► u = bc = 6 ─┘
c = 2 ─┘
```

### Backward pass and the chain rule

If $a$ affects $v$ and $v$ affects $J$, multiply the effects along the path:

$$\frac{dJ}{da} = \frac{dJ}{dv}\cdot\frac{dv}{da}$$

| Step | Calculation | Result | In code |
|---|---|---|---|
| 1 | $dJ/dv$ | 3 | `dv` |
| 2 | $dJ/da = dJ/dv \cdot dv/da = 3 \cdot 1$ | 3 | `da` |
| 3 | $dJ/du = dJ/dv \cdot dv/du = 3 \cdot 1$ | 3 | `du` |
| 4 | $dJ/db = dJ/du \cdot du/db = 3 \cdot c = 3 \cdot 2$ | 6 | `db` |
| 5 | $dJ/dc = dJ/du \cdot du/dc = 3 \cdot b = 3 \cdot 3$ | 9 | `dc` |

Check step 4: $b: 3 \to 3.001$ gives $u = 6.002$, $v = 11.002$, $J = 33.006$. $J$ rose 6 times as much as $b$.

**Why right to left?** Each result is reused by the next: $dJ/dv$ gives $dJ/da$ and $dJ/du$, and $dJ/du$ gives $dJ/db$ and $dJ/dc$.

**Naming convention.** In code, `dvar` means $\dfrac{d(\text{final output})}{d(\text{var})}$. The final output (here $J$) is left implicit.

## 7. Gradients for logistic regression

One example, two features:

```
x1, w1 ─┐
x2, w2 ─┼──► z = w1·x1 + w2·x2 + b ──► a = σ(z) ──► L(a, y)
b      ─┘
```

Working backwards:

$$da = \frac{d\mathcal{L}}{da} = -\frac{y}{a} + \frac{1 - y}{1 - a}$$

$$dz = \frac{d\mathcal{L}}{dz} = a - y$$

$$dw_1 = x_1\,dz, \qquad dw_2 = x_2\,dz, \qquad db = dz$$

Update: $w_1 := w_1 - \alpha\,dw_1$, $\; w_2 := w_2 - \alpha\,dw_2$, $\; b := b - \alpha\,db$.

### Why $dz = a - y$ (optional)

**Step 1.** Put $d\mathcal{L}/da$ over a common denominator:

$$\frac{d\mathcal{L}}{da} = \frac{-y(1-a) + a(1-y)}{a(1-a)} = \frac{a - y}{a(1-a)}$$

**Step 2.** Differentiate the sigmoid:

$$\frac{da}{dz} = \frac{e^{-z}}{(1 + e^{-z})^2} = \sigma(z)\big(1 - \sigma(z)\big) = a(1-a)$$

**Step 3.** Chain rule; the awkward factor cancels:

$$\frac{d\mathcal{L}}{dz} = \frac{a - y}{a(1-a)} \cdot a(1-a) = a - y$$

So the gradient is simply **prediction minus label**.

## 8. Gradient descent on m examples

$J$ is an average of losses, so its gradient is the average of the per-example gradients:

$$\frac{\partial J}{\partial w_1} = \frac{1}{m}\sum_{i=1}^{m} dw_1^{(i)}$$

One step, written with loops (pseudocode):

```text
J = 0; dw1 = 0; dw2 = 0; db = 0

for i = 1 to m:
    z(i)  = w^T x(i) + b
    a(i)  = sigmoid(z(i))
    J    += -[ y(i) log a(i) + (1 - y(i)) log(1 - a(i)) ]
    dz(i) = a(i) - y(i)
    dw1  += x1(i) * dz(i)
    dw2  += x2(i) * dz(i)
    db   += dz(i)

J /= m; dw1 /= m; dw2 /= m; db /= m

w1 := w1 - alpha * dw1
w2 := w2 - alpha * dw2
b  := b  - alpha * db
```

- `dw1`, `dw2`, `db` are **accumulators** over the training set, so they have no $(i)$. `dz(i)` belongs to one example, so it does.
- All of this is a **single** step of gradient descent.
- **Weakness:** two explicit loops, one over the $m$ examples and one over the $n_x$ features. That is too slow on large datasets, which leads to Part B.

---

# Part B: Python and vectorization

## 9. Vectorization

**Rule of thumb: whenever possible, avoid explicit `for` loops.**

```python
import time
import numpy as np

n = 1_000_000
a = np.random.rand(n)
b = np.random.rand(n)

tic = time.time()
c_vec = np.dot(a, b)                 # vectorized
t_vec = 1000 * (time.time() - tic)

tic = time.time()
c_loop = 0.0
for i in range(n):                   # explicit loop
    c_loop += a[i] * b[i]
t_loop = 1000 * (time.time() - tic)

print(f"vectorized: {t_vec:.2f} ms, loop: {t_loop:.2f} ms")
assert np.isclose(c_vec, c_loop)     # same answer
```

In the lecture demo this took about 1.5 ms vectorized and 480 ms with the loop, roughly **300 times** faster. Your numbers will differ.

**Why it is faster.** CPUs and GPUs both have SIMD instructions (*single instruction, multiple data*). NumPy's built-in functions can use that parallelism; a Python loop cannot. GPUs are especially good at it, but CPUs benefit too.

### Common replacements

| Task | Loop version | Vectorized |
|---|---|---|
| $z = w^T x + b$ | sum of `w[i] * x[i]` | `np.dot(w.T, x) + b` |
| $u = Av$, i.e. $u_i = \sum_j A_{ij} v_j$ | two nested loops | `np.dot(A, v)` |
| $u_i = e^{v_i}$ | `math.exp` per element | `np.exp(v)` |
| Element-wise log, absolute value | loop | `np.log(v)`, `np.abs(v)` |
| $\max(v_i, 0)$ | loop | `np.maximum(v, 0)` |
| Square, reciprocal | loop | `v**2`, `1/v` |

**First improvement to section 8.** Replace `dw1, dw2, …` with one vector, which removes the loop over features:

- `dw = np.zeros((n_x, 1))`
- `dw += x_i * dz_i`
- `dw /= m`

## 10. Vectorized logistic regression

Now remove the loop over examples.

**Forward pass**

$$Z = \begin{bmatrix} z^{(1)} & \cdots & z^{(m)} \end{bmatrix} = w^T X + \begin{bmatrix} b & \cdots & b \end{bmatrix}, \qquad A = \sigma(Z)$$

**Backward pass**

$$dZ = A - Y, \qquad dw = \frac{1}{m} X\, dZ^T, \qquad db = \frac{1}{m}\sum_{i=1}^{m} dz^{(i)}$$

$X\,dZ^T$ works because it expands to $x^{(1)}dz^{(1)} + \dots + x^{(m)}dz^{(m)}$, exactly the sum the loop accumulated.

| Quantity | Shape |
|---|---|
| $X$ | $(n_x, m)$ |
| $w$, $dw$ | $(n_x, 1)$ |
| $Y, Z, A, dZ$ | $(1, m)$ |
| $b$, $db$ | scalar |

**Complete example**

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Toy data: 2 features, 200 examples, label is 1 when x1 + x2 > 0
rng = np.random.default_rng(0)
n_x, m = 2, 200
X = rng.normal(size=(n_x, m))
Y = (X[0:1, :] + X[1:2, :] > 0).astype(float)

w = np.zeros((n_x, 1))
b = 0.0
alpha = 0.5
costs = []

for step in range(1000):
    # forward
    Z = np.dot(w.T, X) + b
    A = sigmoid(Z)
    costs.append(-np.mean(Y * np.log(A) + (1 - Y) * np.log(1 - A)))

    # backward
    dZ = A - Y
    dw = np.dot(X, dZ.T) / m
    db = np.sum(dZ) / m

    # update
    w -= alpha * dw
    b -= alpha * db

assert X.shape == (n_x, m) and Y.shape == (1, m)
assert dw.shape == w.shape == (n_x, 1)
accuracy = np.mean((A > 0.5) == (Y == 1))
print(f"cost {costs[0]:.3f} -> {costs[-1]:.3f}, accuracy {accuracy:.1%}")
```

The loop over **iterations** stays; there is no way to vectorize that one. The loops over examples and features are gone.

The first cost is $\ln 2 \approx 0.693$, because $w = 0, b = 0$ predicts 0.5 for everything. That is a handy sanity check.

## 11. Broadcasting

NumPy stretches the smaller array to match the larger, then works element by element.

| Operation (`+ - * /`) | What NumPy does |
|---|---|
| $(m, n)$ with $(1, n)$ | copies the row $m$ times |
| $(m, n)$ with $(m, 1)$ | copies the column $n$ times |
| $(m, 1)$ or $(1, n)$ with a number | copies the number to every element |

```python
import numpy as np

M = np.array([[1, 2, 3],
              [4, 5, 6]])

print(M + np.array([[100, 200, 300]]))    # (2,3) + (1,3)
# [[101 202 303]
#  [104 205 306]]

print(M + np.array([[100], [200]]))       # (2,3) + (2,1)
# [[101 102 103]
#  [204 205 206]]
```

This is what happens to `b` in `np.dot(w.T, X) + b`.

**Worked example.** Calories from each source in 100 g of food. What percentage comes from carbs, protein and fat?

```python
import numpy as np

#              apples  beef   eggs  potatoes
A = np.array([[56.0,   0.0,   4.4,  68.0],    # carbs
              [ 1.2, 104.0,  52.0,   8.0],    # protein
              [ 1.8, 135.0,  99.0,   0.9]])   # fat

cal = A.sum(axis=0)                           # column totals: 59, 239, 155.4, 76.9
percentage = 100 * A / cal.reshape(1, 4)      # (3,4) / (1,4)
print(percentage.round(1))                    # apples: 94.9% of calories from carbs
```

- `axis=0` sums **down** the columns; `axis=1` sums **across** the rows.
- `reshape` is $O(1)$, so use it freely to guarantee a shape.
- MATLAB/Octave's `bsxfun` is similar but not identical.

## 12. NumPy vector pitfalls

Broadcasting's flexibility can hide bugs. Adding a row vector to a column vector raises no error; it silently returns a matrix.

**Avoid rank-1 arrays**, whose shape is `(n,)`. They are neither row nor column vectors:

```python
import numpy as np

a = np.random.randn(5)          # shape (5,): rank-1, avoid
print(a.shape, a.T.shape)       # (5,) (5,)   transpose does nothing
print(np.dot(a, a.T))           # a single number, not a matrix

a = np.random.randn(5, 1)       # shape (5, 1): a real column vector
print(a.T.shape)                # (1, 5)
print(np.dot(a, a.T).shape)     # (5, 5)      outer product, as expected

assert a.shape == (5, 1)        # cheap check, doubles as documentation
```

Habits that prevent these bugs:

1. Create vectors as `(n, 1)` or `(1, n)`, never `(n,)`.
2. Add `assert x.shape == (...)` generously.
3. If you end up with a rank-1 array, fix it with `a = a.reshape(n, 1)`.

---

# 13. Where the cost function comes from (optional)

The cost is **maximum likelihood estimation**.

**One example.** With $\hat{y} = P(y=1 \mid x)$:

- $y = 1$: $\; p(y \mid x) = \hat{y}$
- $y = 0$: $\; p(y \mid x) = 1 - \hat{y}$

Both cases fit in one formula, because anything to the power 0 is 1:

$$p(y \mid x) = \hat{y}^{\,y}\,(1 - \hat{y})^{(1-y)}$$

Log is strictly increasing, so maximising $p$ is the same as maximising $\log p$:

$$\log p(y \mid x) = y\log\hat{y} + (1-y)\log(1-\hat{y}) = -\mathcal{L}(\hat{y}, y)$$

Maximising the probability is therefore **minimising the loss**. That is where the minus sign comes from.

**All $m$ examples.** Assuming they are IID (independent and identically distributed), probabilities multiply and logs add:

$$\log \prod_{i=1}^{m} p(y^{(i)} \mid x^{(i)}) = \sum_{i=1}^{m} \log p(y^{(i)} \mid x^{(i)}) = -\sum_{i=1}^{m}\mathcal{L}(\hat{y}^{(i)}, y^{(i)})$$

Flip the sign to minimise, and scale by $1/m$ for convenience:

$$J(w,b) = \frac{1}{m}\sum_{i=1}^{m}\mathcal{L}(\hat{y}^{(i)}, y^{(i)})$$

---

# 14. Notation for deeper networks (reference)

Logistic regression has one layer. From Week 3 on, networks have several, so the course adds a second kind of superscript:

- Round brackets $(i)$: the $i$-th training **example**.
- Square brackets $[l]$: the $l$-th **layer**.
- Subscript $j$: the $j$-th **unit** in a layer.

So $a_j^{[l](i)}$ is the activation of unit $j$ in layer $l$ for example $i$.

**Sizes**

| Symbol | Meaning |
|---|---|
| $L$ | number of layers (the input is layer 0 and is not counted) |
| $n_x = n^{[0]}$ | input size |
| $n^{[l]}$ (also $n_h^{[l]}$) | number of units in layer $l$ |
| $n_y = n^{[L]}$ | output size, or number of classes |

**Objects**

| Symbol | Meaning | Shape |
|---|---|---|
| $X$ | inputs, one example per column | $(n_x, m)$ |
| $Y$ | labels, one example per column | $(n_y, m)$; $(1, m)$ in this week's case |
| $W^{[l]}$ | weights into layer $l$ | $(n^{[l]}, n^{[l-1]})$ |
| $b^{[l]}$ | biases of layer $l$ | $(n^{[l]}, 1)$ |
| $g^{[l]}$ | activation function of layer $l$ | |
| $\hat{y} = a^{[L]}$ | prediction: the last layer's activation | $(n_y, 1)$ |

**General activation formula**, for one unit and then for a whole layer:

$$a_j^{[l]} = g^{[l]}\big(z_j^{[l]}\big), \qquad z_j^{[l]} = \sum_k w_{jk}^{[l]}\, a_k^{[l-1]} + b_j^{[l]}$$

$$z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}, \qquad a^{[l]} = g^{[l]}\big(z^{[l]}\big), \qquad a^{[0]} = x$$

Logistic regression is the case $L = 1$, $n^{[1]} = 1$, $g^{[1]} = \sigma$, with $W^{[1]} = w^T$.

**Other costs you may see**

- Cross-entropy with several classes, for one-hot labels: $\; -\sum_i \sum_k y_k^{(i)} \log \hat{y}_k^{(i)}$. It is usually paired with a **softmax** output layer.
- Absolute error (L1): $\; \sum_i \lvert y^{(i)} - \hat{y}^{(i)} \rvert$.

**Reading network diagrams.** Nodes are inputs, activations or outputs. Edges are weights and biases, and their labels are usually left off to keep the picture clean.

---

## Cheat sheet

| | One example | All $m$ examples | NumPy |
|---|---|---|---|
| Linear step | $z = w^T x + b$ | $Z = w^T X + b$ | `Z = np.dot(w.T, X) + b` |
| Activation | $a = \sigma(z)$ | $A = \sigma(Z)$ | `A = 1 / (1 + np.exp(-Z))` |
| Loss / cost | $\mathcal{L}(a, y)$ | $J = \frac{1}{m}\sum \mathcal{L}$ | `J = -np.mean(Y*np.log(A) + (1-Y)*np.log(1-A))` |
| Output gradient | $dz = a - y$ | $dZ = A - Y$ | `dZ = A - Y` |
| Weight gradient | $dw = x\,dz$ | $dw = \frac{1}{m}X\,dZ^T$ | `dw = np.dot(X, dZ.T) / m` |
| Bias gradient | $db = dz$ | $db = \frac{1}{m}\sum dz^{(i)}$ | `db = np.sum(dZ) / m` |
| Update | | $w := w - \alpha\,dw$, $\; b := b - \alpha\,db$ | `w -= alpha*dw; b -= alpha*db` |

### Check yourself

1. Why does squared error cause trouble for logistic regression?
2. What are the shapes of $X$, $Y$, $w$, $Z$ and $dZ$?
3. Derive $dz = a - y$ without looking.
4. Why does the backward pass go right to left?
5. Which loop can you not vectorize away?
6. What is the shape of `(3, 4) + (3, 1)`? Of `(3, 1) + (1, 4)`?

## Slips in the source material

Worth knowing if you compare these notes with the originals:

- **C1_W2 slide 32** prints $dz^{(i)} = a^{(i)}(1 - a^{(i)})$. The correct value is $a^{(i)} - y^{(i)}$, as on slides 23, 26 and 37. The same slide loops to $n$; it should be $m$.
- **C1_W2 slide 30** writes $u_i$ with a double sum. For a single $u_i$ the sum is over $j$ only.
- **"Broadcasting in Python" video** says `cal` is already a 1×4 matrix. In fact `A.sum(axis=0)` has shape `(4,)`, a rank-1 array. The division still works, but the `reshape` is not redundant if you want a true `(1, 4)`; `A.sum(axis=0, keepdims=True)` also gives that.
- **The same video** says a $(1, n)$ row is copied $n$ times in the general rule. It is copied $m$ times.
- **"Logistic Regression Cost Function" handout** says that for $y = 1$, $\log \hat{y}$ should be close to 1. $\hat{y}$ should be close to 1, but $\log \hat{y}$ should be close to **0**, its maximum.
- **"Logistic Regression" handout** lists $x$ and $y$ among the parameters. Only $w$ and $b$ are learned; $x$ and $y$ are data. It also writes $\sigma(z) = 1$ and $\sigma(z) = 0$ at the extremes, where $\approx$ is correct.
- **"Standard notations" handout**:
  - It gives $n_y = n_h^{[L+1]}$, which conflicts with its own $\hat{y} = a^{[L]}$. With the input as layer 0, $n_y = n^{[L]}$.
  - Its cost sums start at $i = 0$; with examples numbered 1 to $m$ they should start at $i = 1$.
  - Its Figure 1 labels the first column of nodes $a^{[1]}$, although each is fed by a single input. Figure 2 follows the usual convention, with the inputs as their own column and $a^{[1]}$ as the first hidden layer.

---

*Sources: Week 2 lecture videos, the C1_W2 slides, the four Week 2 handouts (Standard notations for Deep Learning, Binary Classification, Logistic Regression, Logistic Regression Cost Function), and the DeepLearning.AI community post "Derivation of DL/dz". The runnable examples are written for these notes; the sigmoid derivative in section 7 is worked out here because the post only states it. In section 14, the layer-wide formulas and the link back to logistic regression are added to the handout's per-unit version.*
