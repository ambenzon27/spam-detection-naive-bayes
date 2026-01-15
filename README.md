# Spam Email Detection using Naive Bayes Classifier

A spam email classifier implementation using the Naive Bayes algorithm with Laplace (Lambda) smoothing, trained and evaluated on the TREC06p email dataset.

## Overview

This project implements a probabilistic spam filter that classifies emails as either "spam" or "ham" (not spam) using the Naive Bayes algorithm. The classifier uses word frequencies and Bayesian probability to make predictions.

## Features

- **Naive Bayes Classification**: Probabilistic classifier based on Bayes' theorem with independence assumptions
- **Laplace Smoothing**: Handles unseen words using Lambda smoothing parameter
- **Lambda Optimization**: Compares classifier performance across different smoothing values
- **Feature Analysis**: Identifies top 200 most informative words for classification
- **Performance Visualization**: Plots for data distribution and precision/recall curves

## Algorithm

### Naive Bayes Formula

For classification, the algorithm computes:

```
P(class|document) ∝ P(class) × ∏ P(word|class)
```

Using log probabilities to avoid underflow:
```
score(class) = log(P(class)) + Σ log(P(word|class))
```

### Laplace Smoothing

To handle words not seen during training:
```
P(word|class) = (count(word, class) + λ) / (total_words_in_class + λ × vocabulary_size)
```

## Results

### Lambda Value Comparison

| Lambda | Train Precision | Train Recall | Test Precision | Test Recall |
|--------|-----------------|--------------|----------------|-------------|
| 2.0    | ~0.95          | ~0.95        | ~0.95          | ~0.95       |
| 1.0    | ~0.96          | ~0.96        | ~0.95          | ~0.95       |
| 0.5    | ~0.97          | ~0.96        | ~0.95          | ~0.95       |
| 0.1    | ~0.98          | ~0.97        | ~0.95          | ~0.95       |
| 0.005  | ~0.99          | ~0.98        | ~0.94          | ~0.94       |

Lower lambda values improve training performance but may lead to overfitting.

## Dataset

- **Source**: TREC 2006 Public Spam Corpus (trec06p)
- **Split**: 70% training / 30% testing
- **Preprocessing**: Extracts alphabetic words using regex

## Usage

### Requirements

```python
import os
import re
import math
import matplotlib.pyplot as plt
```

### Running the Classifier

1. Update the `directory` variable to point to your TREC06p dataset location
2. Run the Jupyter notebook:
```bash
jupyter notebook "Spam_Naive Bayes_Lambda.ipynb"
```

### Input Data Format

The dataset expects:
- A `labels` file with format: `spam/ham filename`
- A `data` directory containing email files

## Project Structure

```
SPAM detection/
├── Spam_Naive Bayes_Lambda.ipynb    # Main implementation notebook
├── Report_Spam_Naive Bayes_Lambda.pdf   # Detailed project report
└── README.md                         # This file
```

## Key Functions

| Function | Description |
|----------|-------------|
| `load_labels()` | Loads spam/ham labels from file |
| `parse_emails()` | Recursively reads and tokenizes emails |
| `train_naive_bayes()` | Trains classifier with specified lambda |
| `classify_email()` | Predicts spam/ham for a single email |
| `evaluate_classifier()` | Calculates precision and recall |
| `get_top_informative_words()` | Identifies most discriminative words |

## Visualizations

The notebook generates:
1. **Distribution plots**: Spam vs Ham counts in training/test sets
2. **Precision-Recall curves**: Performance across different lambda values (log scale)

## Course

AI 201 - Artificial Intelligence

## License

This project is for educational purposes.
