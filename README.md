[naive_bayes_readme.md](https://github.com/user-attachments/files/36751191/naive_bayes_readme.md)
# Naive_Bayes
Naive Bayes is a family of simple, fast, and surprisingly powerful probabilistic supervised classification algorithms based on Bayes' Theorem. It is called "naive" because it makes a strong assumption that all input features are conditionally independent of one another given the class label.

<img width="783" height="391" alt="images (4)" src="https://github.com/user-attachments/assets/ccc311d1-d974-46b2-9350-481d9f438b53" />


# Naive Bayes

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## 📌 Overview

**Naive Bayes** is a family of simple, fast, and surprisingly powerful probabilistic **supervised classification algorithms** based on **Bayes' Theorem**. It is called *"naive"* because it makes a strong assumption that all input features are **conditionally independent** of one another given the class label.

Despite this simplifying assumption rarely holding true in real-world data, Naive Bayes performs exceptionally well in high-dimensional settings such as **spam filtering, sentiment analysis, document classification, and medical diagnosis**.

This repository covers the core intuition, mathematical formulation, popular Naive Bayes variants, Laplace smoothing, evaluation metrics, and a practical Python implementation using Scikit-Learn.

---

## 🧮 Mathematical Formulation

### Bayes' Theorem

Given a feature vector $\mathbf{x} = (x_1, x_2, \dots, x_n)$ and a class label $y$, Bayes' Theorem computes the **posterior probability** of class $y$ given the observed features:

$$P(y \mid \mathbf{x}) = \frac{P(\mathbf{x} \mid y) \, P(y)}{P(\mathbf{x})}$$

Where:
* $P(y \mid \mathbf{x})$ is the **Posterior Probability**: probability of class $y$ given features $\mathbf{x}$.
* $P(\mathbf{x} \mid y)$ is the **Likelihood**: probability of observing features $\mathbf{x}$ given class $y$.
* $P(y)$ is the **Prior Probability**: overall probability of class $y$ in the dataset.
* $P(\mathbf{x})$ is the **Evidence (Marginal Likelihood)**: probability of observing features $\mathbf{x}$ (constant across all classes).

### The "Naive" Independence Assumption

Assuming features $x_1, x_2, \dots, x_n$ are conditionally independent given $y$:

$$P(\mathbf{x} \mid y) = \prod_{i=1}^{n} P(x_i \mid y)$$

Since the denominator $P(\mathbf{x})$ is constant for all classes, the **Maximum A Posteriori (MAP)** decision rule predicts the class $\hat{y}$ that maximizes the numerator:

$$\hat{y} = \arg\max_{y} \; P(y) \prod_{i=1}^{n} P(x_i \mid y)$$

### Log-Probability Trick

Multiplying many small probabilities can cause numerical underflow in floating-point arithmetic. In practice, models maximize the sum of **log-probabilities**:

$$\hat{y} = \arg\max_{y} \left( \log P(y) + \sum_{i=1}^{n} \log P(x_i \mid y) \right)$$

---

## 🔀 Common Variants of Naive Bayes

| Variant | Data Type / Distribution | Typical Use Cases |
| :--- | :--- | :--- |
| **Gaussian Naive Bayes (`GaussianNB`)** | Continuous features assumed to follow a normal (Gaussian) distribution. | Tabular datasets, sensor data, Iris / medical measurements. |
| **Multinomial Naive Bayes (`MultinomialNB`)** | Discrete count data (e.g., word counts or TF-IDF frequencies). | Text classification, spam detection, topic modeling. |
| **Bernoulli Naive Bayes (`BernoulliNB`)** | Binary/Boolean features ($0$ or $1$, present or absent). | Document classification where word *presence* matters more than count. |
| **Complement Naive Bayes (`ComplementNB`)** | Adapted Multinomial NB using the complement of each class. | Imbalanced text classification datasets. |

### Gaussian Likelihood Formula

For continuous features in **GaussianNB**:

$$P(x_i \mid y) = \frac{1}{\sqrt{2\pi\sigma_y^2}} \exp\left( -\frac{(x_i - \mu_y)^2}{2\sigma_y^2} \right)$$

where $\mu_y$ and $\sigma_y^2$ are the mean and variance of feature $x_i$ for class $y$.

---

## 🩹 Zero-Frequency Problem & Laplace Smoothing

If a feature value never appears with a particular class in the training set, $P(x_i \mid y) = 0$, which wipes out the entire product of probabilities.

To prevent this, **Laplace (Additive) Smoothing** adds a small constant $\alpha$ (typically $\alpha = 1$) to every count:

$$P(x_i \mid y) = \frac{\text{count}(x_i, y) + \alpha}{\text{count}(y) + \alpha \cdot |V|}$$

where $|V|$ is the total number of unique feature values (e.g., vocabulary size).

---

## 📊 Evaluation Metrics

Evaluate Naive Bayes classifiers using standard classification metrics:

* **Accuracy:** Proportion of correctly classified instances.
* **Precision:** $\frac{TP}{TP + FP}$ — Reliability of positive predictions (crucial for spam filters to avoid flagging legitimate emails).
* **Recall (Sensitivity):** $\frac{TP}{TP + FN}$ — Ability to capture all actual positive instances.
* **F1-Score:** Harmonic mean of Precision and Recall.
* **ROC-AUC:** Measures the model's ability to rank positive instances higher than negative ones.

---

## 🚀 Quick Start & Implementation

### Prerequisites

Install the required Python libraries:

```bash
pip install numpy pandas scikit-learn
```

### Example Python Code (Text Classification with MultinomialNB)

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# 1. Sample dataset (Spam vs Ham)
texts = [
    "Win a free iPhone now! Click here",
    "Meeting scheduled for 10 AM tomorrow",
    "Claim your cash prize today",
    "Please review the attached project report",
    "Congratulations! You won a lottery ticket",
    "Let's grab lunch at noon",
    "Urgent: verify your bank account immediately",
    "Happy birthday! Hope you have a great day"
]
labels = [1, 0, 1, 0, 1, 0, 1, 0]  # 1 = Spam, 0 = Ham

# 2. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=42, stratify=labels
)

# 3. Build a Pipeline (TF-IDF + Multinomial Naive Bayes)
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("nb", MultinomialNB(alpha=1.0))  # alpha=1.0 applies Laplace smoothing
])

# 4. Train and predict
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 5. Evaluate the model
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))
```

---

## 📂 Repository Structure

```text
├── data/                   # Dataset files (CSV, text corpora, etc.)
├── notebooks/              # Jupyter Notebooks with EDA & experiments
├── src/                    # Preprocessing, training, and evaluation scripts
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## 🛠️ Pros and Cons

### ✅ Advantages
* **Extremely Fast:** Training and inference take linear time $O(n \cdot d)$, making it ideal for real-time predictions and huge datasets.
* **Works Well with Small Data:** Requires far less training data than discriminative models like Logistic Regression or Neural Networks.
* **Excels in High Dimensions:** Very effective for text data with tens of thousands of features (bag-of-words / TF-IDF).
* **Handles Multi-Class Naturally:** Scales effortlessly to multiple target classes.

### ❌ Limitations
* **Strong Independence Assumption:** Rarely holds true in reality; correlated features can degrade performance.
* **Poorly Calibrated Probabilities:** While it often picks the right class label, its raw probability outputs (`predict_proba`) can be overly confident (close to $0$ or $1$).
* **Zero-Frequency Issue:** Requires smoothing to handle unseen feature-class combinations.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](../../issues) or submit a pull request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
