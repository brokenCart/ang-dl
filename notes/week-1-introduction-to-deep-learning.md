# Week 1: Introduction to Deep Learning

Course: *Neural Networks and Deep Learning* (Andrew Ng, DeepLearning.AI).
Next: [Week 2: Neural Network Basics](week-2-neural-network-basics.md)

**In one paragraph.** A neural network is many simple units stacked together to learn a function $x \to y$. Almost all of its economic value so far comes from supervised learning. The core ideas are decades old. They work now because we have far more labelled data, far more compute, and algorithms that use that compute better.

---

## 1. What is a neural network?

### A single neuron

Task: predict house price from size.

- Plain linear regression fits a straight line, which eventually predicts negative prices.
- Fix: clip the line at zero. The result is flat at 0, then rises linearly.
- That clipped line is already a neural network with one neuron.

```
size (x) ──► ( neuron ) ──► price (y)
```

The neuron computes a linear function of its input, then takes the max with 0. This shape is the **ReLU** (rectified linear unit); "rectify" means "take the max with 0":

$$\text{ReLU}(z) = \max(0, z)$$

### Stacking neurons

With more features, intermediate concepts can sit between input and output:

| Inputs | Intermediate concept | Output |
|---|---|---|
| size, number of bedrooms | family size it can fit | |
| zip / postal code | walkability | price |
| zip / postal code, wealth | school quality | |

This table is only for intuition. In a real network you do **not** choose what each middle unit means:

```
x1 size      ─┐
x2 bedrooms  ─┤   every input goes     ┌─ (h1) ─┐
x3 zip code  ─┼──► to every       ───► ├─ (h2) ─┼──► (out) ──► y
x4 wealth    ─┘   hidden unit          └─ (h3) ─┘
```

- **Input layer**: the features $x$.
- **Hidden units**: the middle circles. Each one receives *all* the input features.
- **Densely connected**: every input connects to every unit in the next layer.
- You supply only $(x, y)$ pairs. The network works out what the hidden units should represent.

With enough $(x, y)$ examples, networks are very good at finding functions that map $x$ to $y$ accurately.

---

## 2. Supervised learning with neural networks

**Supervised learning**: learn a function from input $x$ to output $y$, given examples of both.

| Input $x$ | Output $y$ | Application | Typical architecture |
|---|---|---|---|
| Home features | Price | Real estate | Standard NN |
| Ad + user info | Click? (0/1) | Online advertising | Standard NN |
| Image | Object class (1…1000) | Photo tagging | CNN |
| Audio | Text transcript | Speech recognition | RNN |
| English text | Chinese text | Machine translation | RNN |
| Image + radar | Positions of other cars | Autonomous driving | Custom / hybrid |

Much of the practical skill is choosing the right $x$ and $y$ for the problem, then fitting that component into a larger system.

### Matching architecture to data

- **Standard NN**: general feature vectors.
- **CNN (convolutional)**: images.
- **RNN (recurrent)**: one-dimensional sequences. Audio unfolds over time; language arrives one word or character at a time.
- **Hybrid**: mixed inputs, such as camera plus radar.

> **Beyond the lecture:** the course material predates the shift to transformers, which now dominate translation and much of speech and language work. RNNs remain a good way to learn sequence modelling.

### Structured vs unstructured data

| | Structured | Unstructured |
|---|---|---|
| Form | Database tables | Audio, images, free text |
| Features | Each has a defined meaning (size, age, ad ID) | Raw pixels, samples, words |
| Historically | Easier for computers | Much harder for computers, natural for people |

- Deep learning's big change was making computers much better at **unstructured** data.
- Those successes get the press because people relate to them. A lot of the short-term economic value is still in **structured** data: ad targeting, recommendations, predictions over large databases.

---

## 3. Why is deep learning taking off?

### Scale drives progress

```
performance
   ▲
   │                                      ______ large NN
   │                          ______------
   │                  ___-----  ________________ medium NN
   │             __---____------
   │          _--__----_________________________ small NN
   │        _-_--_______________________________ traditional (SVM,
   │      _--                                    logistic regression)
   │    _-
   └──────────────────────────────────────────►
     small m                       large m    amount of labelled data
```

- **Traditional algorithms** improve at first, then plateau; they cannot exploit very large datasets.
- **Neural networks** keep improving with more data, and larger ones improve for longer.
- Top performance needs **both** a big enough network **and** a lot of data.
- "Scale" means both network size (units, parameters, connections) and data size.
- The x-axis is **labelled** data, i.e. $(x, y)$ pairs. Notation: $m$ = number of training examples.

**Small-data regime.** On the left of the plot the ordering is not well defined. Results depend more on hand-engineered features and algorithm details, so a well-tuned SVM can beat a neural network there. Large networks dominate consistently only when $m$ is large.

**Limits.** "Bigger network" or "more data" is one of the most reliable ways to improve, until you run out of data or training takes too long.

### The three drivers

1. **Data**: digitised activity, phones, cameras and sensors produce far more of it.
2. **Computation**: GPUs, specialised hardware, faster networking.
3. **Algorithms**: many of the key innovations matter *because* they make training faster.

### Example: sigmoid → ReLU

| | Sigmoid | ReLU |
|---|---|---|
| Gradient | Close to 0 at both ends | 1 for all positive inputs, 0 for negative |
| Effect on gradient descent | Tiny gradients → tiny updates → slow learning | Gradient much less likely to shrink → faster learning |

A simple algorithmic change whose main payoff was computational.

### Why speed matters: the iteration loop

```
   Idea ──► Code ──► Experiment
    ▲                    │
    └────────────────────┘
```

Building networks is highly iterative. A result in 10 minutes or a day lets you try many ideas; a result in a month does not. Faster computation therefore speeds up both applied work and research.

All three drivers are still improving, which is the argument for expecting continued progress.

---

## Recap

- Neuron = linear function + non-linearity (e.g. ReLU). Network = many neurons stacked.
- You provide $x$ and $y$; the hidden units are learned.
- Most value so far comes from supervised learning.
- Standard NN → tabular, CNN → images, RNN → sequences.
- Scale of data **and** scale of network, plus faster algorithms, explain the recent rise.
- With little data, feature engineering can matter more than the choice of algorithm.

### Check yourself

1. Why is ReLU a sensible output shape for house prices?
2. Why shouldn't you label a hidden unit "family size" in advance?
3. In which regime can an SVM beat a large neural network, and why?
4. Why does switching from sigmoid to ReLU speed up gradient descent?

---

*Sources: Week 1 lecture videos ("What is a Neural Network?", "Supervised Learning with Neural Networks", "Why is Deep Learning taking off?") and the C1_W1 slides.*
