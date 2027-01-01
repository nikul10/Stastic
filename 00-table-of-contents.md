# Probability and Statistics for AI: From Zero to Generative Models

## Table of contents

### Stage 1 · Basics

| Chapter | Topic | Learning goal |
|---:|---|---|
| 1 | Data types, mean, median, variance and standard deviation | Choose a summary for each data type and show how one extreme value changes it. |
| 2 | Counting, permutations and combinations | Count the ways to select or rank three search results and explain when order matters. |
| 3 | Sample spaces, events and probability rules | List possible outcomes and calculate the chance that at least one of two detectors fires. |
| 4 | Conditional probability and independence | Test whether knowing one detector fired changes the chance that the other fires. |
| 5 | Bayes’ theorem | Use a defect rate and a detector’s error rates to find the chance a flagged item is defective. |
| 6 | Random variables and their probability functions (PMF, PDF and CDF) | Use probability masses, densities and cumulative probabilities to find the chance of a range. |
| 7 | Expectation and variance | Calculate the average cost per prediction and how widely individual costs vary. |

### Stage 2 · Distributions

| Chapter | Topic | Learning goal |
|---:|---|---|
| 8 | Bernoulli, binomial, categorical and multinomial distributions | Model a single label or a batch of label counts for two or more classes. |
| 9 | Uniform, Gaussian, exponential and Poisson distributions | Match a model to random positions, measurement errors, waiting times or arrival counts. |
| 10 | Joint, marginal and conditional distributions | Build a table for two variables, total its rows and calculate probabilities within one row. |
| 11 | Covariance and correlation | Measure how two features vary together and show how changing units affects each measure. |
| 12 | The multivariate Gaussian | Generate pairs of related measurements and explain the tilt and width of their point cloud. |
| 13 | The law of large numbers and the central limit theorem | Simulate how an average settles down and how averages vary across repeated samples. |

### Stage 3 · Inference

| Chapter | Topic | Learning goal |
|---:|---|---|
| 14 | Sampling, estimators, bias and variance | Compare two ways to estimate a population value by measuring systematic error and spread. |
| 15 | Maximum likelihood estimation (MLE) | Derive the click rate that makes an observed sequence of clicks and misses most likely. |
| 16 | Prior distributions and maximum a posteriori estimation (MAP) | Combine prior beliefs with observed clicks and see how the most likely rate shifts. |
| 17 | Confidence intervals and bootstrapping | Resample data to build an interval and check how often it covers the true value in simulations. |
| 18 | Hypothesis testing and A/B tests | Run a randomized comparison and measure how surprising the result is under no effect. |

### Stage 4 · Machine learning

| Chapter | Topic | Learning goal |
|---:|---|---|
| 19 | Linear and logistic regression | Fit one model to predict a delivery time and another to predict the chance of a late delivery. |
| 20 | Entropy, cross-entropy, Kullback–Leibler divergence and mutual information | Measure uncertainty, the cost of wrong probabilities and how much a feature reveals about a label. |
| 21 | The bias–variance tradeoff and regularization | Vary a penalty on model weights and track how bias, variance and test error change. |
| 22 | Naive Bayes and Gaussian mixtures | Predict a class from labeled training data and discover groups in unlabeled data. |
| 23 | Expectation–maximization (EM) | Fit a Gaussian mixture by alternating between group probabilities and updated group parameters. |
| 24 | Evaluation metrics and calibration | Compare false alarms with misses and check how often events given an 80% chance occur. |

### Stage 5 · Language models

| Chapter | Topic | Learning goal |
|---:|---|---|
| 25 | Markov chains and hidden Markov models (HMMs) | Simulate changes between states and infer hidden states from noisy observations. |
| 26 | N-grams and autoregressive models | Build a text generator that counts short sequences and predicts one word at a time. |
| 27 | Softmax, temperature, top-k and top-p sampling | Turn scores into probabilities and compare three ways to control the variety of generated text. |
| 28 | Perplexity | Calculate perplexity from next-token probabilities and explain when two scores are comparable. |

### Stage 6 · Advanced topics

| Chapter | Topic | Learning goal |
|---:|---|---|
| 29 | Monte Carlo and Markov chain Monte Carlo (MCMC) | Estimate an average from random draws and measure how dependence affects accuracy. |
| 30 | Variational inference and the evidence lower bound (ELBO) | Derive a lower bound on log evidence and use it to approximate a difficult posterior distribution. |
| 31 | Variational autoencoders (VAEs) | Encode images as distributions over hidden features and generate new images from random draws. |
| 32 | Diffusion and score matching | Connect noise prediction to the slope of log density and generate a sample by denoising in steps. |
| 33 | Markov decision processes (MDPs) and policy gradients | Model a sequence of decisions and adjust action probabilities to increase expected total reward. |
| 34 | Reinforcement learning from human feedback (RLHF) and preference models | Learn a reward model from human comparisons and use it to guide a language model’s replies. |
| 35 | Uncertainty estimation and conformal prediction | Build intervals from held-out errors and explain when their coverage guarantee holds. |
