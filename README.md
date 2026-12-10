# 🚀 When AI Disagrees: Detecting Noisy Labels in Image Classification

### A 4-week journey from neural networks to a mini research project

Welcome!

Over the next four weeks, we're going to learn how neural networks work, build them, experiment with them, and eventually use them to investigate a real problem in computer vision.

The objective is NOT to become someone who can memorise 20 neural network architectures and throw around technical jargon.

The objective is to become someone who can **understand an idea, implement it, experiment with it, and explain what happened.**

There will be coding. There will be debugging. There will be errors that make absolutely no sense.

Congratulations, you're officially learning machine learning.

---

# 🎯 1. What are we trying to build?

Imagine a dataset containing thousands of images, each with a label.

For example, an image contains a cat, but the dataset labels it as a dog.

This is called **label noise** — when the labels provided in a dataset are incorrect or inconsistent.

Our central research question is:

> Can disagreements between multiple machine learning models help us identify potentially incorrectly labelled images?

We'll use the **CIFAR-10N dataset**, which contains human-annotated image labels, including noisy annotations.

By the end, we'll aim to build a pipeline that:

1. Trains image classification models.
2. Collects predictions from multiple models.
3. Compares predictions with the dataset-provided labels.
4. Calculates disagreement scores.
5. Ranks potentially suspicious samples.
6. Evaluates how effectively we can identify noisy labels.

One important distinction: model disagreement does not automatically prove that a label is incorrect. Models can make mistakes too. Understanding this is part of the research.

---

# 📅 2. The Four-Week Roadmap

# WEEK 1 — Neural Network Foundations 🧠

**Theme: Understand what's happening inside the black box.**

### CampusX — 100 Days of Deep Learning

Watch these selected videos:

| Video | Topic | Link |
|---|---|---|
| 2 | What is Deep Learning? | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=2) |
| 3 | Types of Neural Networks | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=3) |
| 4 | Perceptron and Neuron | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=4) |
| 5 | Perceptron Trick and Training | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=5) |
| 6–14 | Loss functions, MLPs and neural network fundamentals | [Watch playlist](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn) |
| 15 | Backpropagation — The What | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=15) |
| 16 | Backpropagation — The How | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=16) |
| 17 | Backpropagation — The Why | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=17) |
| 18 | MLP Memoization | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=18) |

### Additional resource — MUST WATCH

**Samson Zhang: Neural Network from Scratch**

[Building a Neural Network FROM SCRATCH — NumPy and Math](https://www.youtube.com/watch?v=w8yWXqWQYmU&t=1333s)

This is an important resource because it helps you understand the mathematics and implementation behind a neural network without relying on TensorFlow or PyTorch to do everything.

### 🛠️ Mini-project: Build a Neural Network from Scratch

Using NumPy:

- Implement a basic neural network.
- Write the forward propagation function.
- Implement a loss function.
- Implement backpropagation and weight updates.
- Train it on a classification problem.

Then build an ANN for handwritten digit classification using MNIST.

You can refer to the CampusX projects, but try to understand and implement the important components yourself.

### Deliverables

- A working NumPy neural network implementation.
- A notebook demonstrating training on a classification dataset.
- An MNIST classification experiment.
- Notes explaining forward propagation, loss, backpropagation and gradient descent.

**By the end of Week 1:** You should understand how a neural network makes predictions and how its weights get updated when its predictions are wrong.

---

# WEEK 2 — Optimisation and Improving Neural Networks ⚙️

**Theme: Making neural networks learn better.**

A neural network that runs is not necessarily a good neural network. Now we learn how to train one properly.

### CampusX — 100 Days of Deep Learning

| Video | Topic | Link |
|---|---|---|
| 20 | Vanishing and Exploding Gradients | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=20) |
| 21 | Improving Neural Network Performance | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=21) |
| 22 | Early Stopping | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=22) |
| 23 | Data Scaling | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=23) |
| 24–25 | Dropout and implementation | [Watch playlist](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn) |
| 27–28 | Activation functions and ReLU variants | [Watch playlist](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn) |
| 31 | Batch Normalisation | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=31) |
| 32–33 | Optimisers and moving averages | [Watch playlist](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn) |
| 34 | SGD with Momentum | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=34) |
| 35 | Nesterov Accelerated Gradient | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=35) |
| 36 | AdaGrad | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=36) |
| 37 | RMSProp | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=37) |
| 38 | Adam | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=38) |

### 🛠️ Mini-project: The Optimiser Showdown

Take a neural network and train it using different optimisation algorithms.

Compare:

- SGD
- SGD with Momentum
- AdaGrad
- RMSProp
- Adam

Investigate:

- How quickly does each optimiser converge?
- How does the loss change during training?
- What happens when you change the learning rate?
- Does one optimiser perform better on your chosen dataset?

Also experiment with dropout and batch normalisation.

Plot training
