# When AI Disagrees: Detecting Noisy Labels in Image Classification

### A 4-week journey from neural networks to a mini research project

Welcome!

Over the next four weeks, we're going to learn how neural networks work, build them, experiment with them, and eventually use them to investigate a real problem in computer vision.

The objective is NOT to become someone who can memorise 20 neural network architectures and throw around technical jargon.

The objective is to become someone who can **understand an idea, implement it, experiment with it, and explain what happened.**

There will be coding. There will be debugging. There will be errors that make absolutely no sense.

Congratulations, you're officially learning machine learning.

Python Video Playlist: 
https://www.youtube.com/watch?v=t2_Q2BRzeEE&list=PL0--sAWljl5LEzNyN5Z4zlorThiIUYEV_ 
(watch till lecture 5)

NumPy foundations:
https://madewithml.com/courses/foundations/numpy/
https://www.youtube.com/watch?v=Utgwk0r9Zq4&t=1038s

---

#  1. What are we trying to build?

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

One important distinction: model disagreement does not automatically prove that a label is incorrect. Models can make mistakes too. Understanding this is part of the research. We are not going to be following random videos. This is a STRUCTURED guide, and I believe one of the best you'll come across your journey in Deep Learning.

---

#  2. The Four-Week Roadmap

# WEEK 1 — Neural Network Foundations 



**Theme: Understand what's happening inside the black box.**

### CampusX — 100 Days of Deep Learning

Watch these selected videos: (many videos have an interactive website where you can play with neural networks, please play with it, and spend time there. They are there to help you visualize. My favourite one is this:
https://playground.tensorflow.org/#activation=tanh&batchSize=10&dataset=circle&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&networkShape=4,2&seed=0.75407&showTestData=false&discretize=false&percTrainData=50&x=true&y=true&xTimesY=false&xSquared=false&ySquared=false&cosX=false&sinX=false&cosY=false&sinY=false&collectStats=false&problem=classification&initZero=false&hideText=false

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

Using NumPy:

- Implement a basic neural network.
- Write the forward propagation function.
- Implement a loss function.
- Implement backpropagation and weight updates.
- Train it on a classification problem.

Then build an ANN for handwritten digit classification using MNIST.

You can refer to the CampusX projects, but try to understand and implement the important components yourself.

### Deliverables

- An MNIST classification experiment.


**By the end of Week 1:** You should understand how a neural network makes predictions and how its weights get updated when its predictions are wrong.

---

# WEEK 2 — Optimisation and Improving Neural Networks 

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

PLOT training and validation loss so you can actually SEE what's happening.

**By the end of Week 2:** You should understand what optimisers do and why different training techniques exist.

---

# WEEK 3 — Computer Vision, CNNs and ResNet 

**Theme: Teaching neural networks to understand images.**

Now we move from ordinary numerical data to images.

### CampusX — 100 Days of Deep Learning

| Video | Topic | Link |
|---|---|---|
| 40 | Introduction to CNNs | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=40) |
| 41 | CNNs and the Visual Cortex | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=41) |
| 42 | Convolution Operation | [Watch](https://www.youtube.com/watch?v=cgJx3GvQ5y8) |
| 43 | Padding and Strides | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=43) |
| 44 | Pooling Layers | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=44) |
| 45 | LeNet-5 Architecture | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=45) |
| 46 | CNN vs ANN | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=46) |
| 47–48 | Backpropagation in CNNs | [Watch playlist](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn) |
| 49 | Cat vs Dog Image Classification Project | [Watch](https://www.youtube.com/playlist?list=PLKnIA16_RmvYuZauWaPlRTC54KxSNLtNn&index=49) |

### Additional resources — ResNet

These are separate from the CampusX playlist.

1. [Residual Networks (ResNet) — Explainer](https://www.youtube.com/watch?v=w1UsKanMatM&t=6s)
2. [ResNet from Scratch](https://www.youtube.com/watch?v=DkNIBBBvcPs&t=1705s)

Pay particular attention to skip connections and why they help train deeper networks.

### Additional learning resource — PyTorch

[Official PyTorch Tutorials](https://pytorch.org/tutorials/)

Get comfortable with tensors, datasets, data loaders, model definitions, loss functions and training loops.

### 🛠️ Mini-project: Build an Image Classifier 

Your task is to build and train a CNN.

1. Understand image representation: pixels, RGB channels and tensors.
2. Load and preprocess an image dataset.
3. Build a CNN using PyTorch.
4. Train it on CIFAR-10 or the Cat vs Dog dataset.
5. Evaluate its performance.
6. Explore ResNet and residual connections.

Try implementing a simple CNN yourself before relying on pretrained architectures.

### Deliverables

-Any classification project except Cat VS Dog

**By the end of Week 3:** You should be able to take an image dataset, build a CNN and train an image classifier.

---

# WEEK 4 — CIFAR-10N and Noisy Label Detection 

**Theme: Bringing everything together.**

Now we finally get to the actual research problem.

### Additional resource — CIFAR-10N

[CIFAR-10N Dataset Video](https://www.youtube.com/watch?v=OgriaU-OXdI&t=545s)

### Important references

- [CIFAR-N official project resources](https://noisylabels.com/)
- [CIFAR-N GitHub repository](https://github.com/UCSC-REAL/cifar-10-100n)

Understand how CIFAR-10N is structured, what the annotations represent and how noisy labels can be evaluated.

### 🛠️ Final project: Detecting Noisy Labels using Model Disagreement

Our workflow:

**Step 1 — Understand the dataset**

- Load CIFAR-10N.
- Inspect images and labels.
- Understand the different annotations.
- Identify which labels can be used to evaluate noisy-label detection.

**Step 2 — Train classification models**

- Train multiple image classification models.
- Save their predictions.
- Compare predictions with the provided labels.

**Step 3 — Calculate disagreement**

- Identify samples where models disagree with the provided label.
- Calculate disagreement scores.
- Rank samples based on how suspicious their labels appear.

**Step 4 — Evaluate**

Use suitable metrics where reliable ground-truth noise information is available:

- Precision
- Recall
- F1-score
- AUROC

**Step 5 — Analyse results**

- Inspect samples flagged by the models.
- Investigate cases where disagreement does not indicate an incorrect label.
- Discuss limitations.
- Compare model performance before and after an appropriate noisy-label filtering experiment.

### Deliverables

- CIFAR-10N loading and inspection notebook.
- Model training code.
- Prediction and disagreement calculation code.
- Ranked list of potentially suspicious samples.
- Evaluation metrics and plots.
- Final notebook explaining methodology, results and limitations.

**By the end of Week 4:** You should have a working end-to-end pipeline and be able to explain what it does, why it works and where it might fail.

---

#  3. Workload — Don't Panic

Here's the good news: **the workload is intentionally chill.**

We're targeting approximately 7–9 hours per week, depending on how much you experiment.

I'm deliberately giving you time to explore things beyond the lectures.

Why?

Because theoretical knowledge alone just doesn't make it.

Watching someone implement a neural network and implementing one yourself are two VERY different experiences.

I'd much rather you spend two hours understanding backpropagation and implementing it than watch another five videos without knowing what happened.

A large portion of your time should go into:

| Activity | What I expect |
|---|---|
| Learning | Watch lectures and understand concepts. |
| Coding | Get comfortable with Python, NumPy and PyTorch. |
| From-scratch implementation | Implement important concepts and networks yourself. |
| Experimentation | Change parameters, test ideas and compare results. |
| Notes | Explain concepts in your own words. |
| Questions | Ask whenever something doesn't make sense. |

**Please don't treat the video playlist as a Netflix watchlist.**

The number of videos completed is not your progress metric.

Your ability to implement, understand and experiment is.

---

#  4. Tools and Technologies

We'll primarily work with:

- Python
- NumPy
- Matplotlib
- PyTorch
- Jupyter Notebook / Google Colab
- Git and GitHub

You don't need to know all of these before starting. We'll learn what we need as we go.

---

#  5. Ground Rules

1. Don't blindly copy code. Understand what the important lines are doing.
2. Implement things yourself, especially when the goal is to understand how something works.
3. Experiment beyond the lectures.
4. Maintain notes.
5. Ask questions. No question is too basic.
6. Don't hide your mistakes. Bugs and failed experiments are part of learning.
7. Be consistent. A little progress every week beats a 12-hour coding marathon the night before submission.

You are not expected to understand everything immediately. You are expected to make an honest attempt.

---

#  6. What You'll Have at the End

By the end of four weeks, you should have:

- Implemented a neural network from scratch using NumPy.
- Understood forward propagation and backpropagation.
- Experimented with optimisation algorithms.
- Built and trained CNNs using PyTorch.
- Explored ResNet and residual connections.
- Worked with image classification datasets.
- Understood label noise and CIFAR-10N.
- Built a basic noisy-label detection pipeline.
- Learned to analyse and communicate experimental results.

---

#  One Last Thing

Don't worry if some concepts feel difficult at first. That's normal. I'm always available for help.

You don't need to be an expert in deep learning before starting. The entire point is to learn it by doing it.

Be curious. Experiment. Break things. Fix them. Ask questions.

And please, for the love of gradient descent, don't just copy-paste code from ChatGPT and call it a day.

**Let's build something cool. 🚀**
