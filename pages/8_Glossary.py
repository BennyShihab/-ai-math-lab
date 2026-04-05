"""
Glossary — AI Math Lab
=======================
Plain-English definitions for every term used in the lab.
"""

import streamlit as st
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from theme import apply_theme

st.set_page_config(page_title="Glossary · AI Math Lab", page_icon="📖", layout="wide")

apply_theme()



st.markdown('''
<div class="htb-title-green">&gt;_ Glossary — Every Term Explained Simply<span class="cursor">█</span></div>
<div style="color:#6e7c96;font-family:'JetBrains Mono',monospace;font-size:0.82rem;margin-top:0.3rem;">
// Can't remember what a gradient is? Search below. No jargon, no assumptions.
</div>
''', unsafe_allow_html=True)
st.caption("Can't remember what a gradient is? Look it up here. No jargon, no assumptions.")

search = st.text_input("🔍 Search terms...", placeholder="e.g. gradient, vector, softmax")
st.markdown("---")

# ── All terms ────────────────────────────────────────────────────────────────
TERMS = {
    "Fundamentals": [
        ("Variable", "A letter that stands for a number that can change.",
         "x = 5, then x can later be 10. In AI, x is usually your input data."),
        ("Function f(x)", "A rule that takes an input and produces an output. Like a machine: put x in, get f(x) out.",
         "f(x) = x² means: square whatever you put in. f(3) = 9."),
        ("Input / Output", "The value you feed into a function (input) and what it produces (output).",
         "Neural network input = image pixels. Output = probabilities like [0.87, 0.10, 0.03]."),
        ("Formula", "A mathematical rule written using symbols.",
         "Area of circle = π × r². Plug in r=5, get area = 78.5."),
        ("Equation", "A statement that two things are equal. Solving it means finding the unknown.",
         "2x + 3 = 11 → solving gives x = 4."),
        ("Constant", "A number that never changes (unlike a variable).",
         "π ≈ 3.14159 is always the same. In AI, learning rate is often a constant like 0.01."),
    ],
    "Calculus": [
        ("Derivative", "Measures how fast a function changes at a specific point. It is the slope of the curve at that point.",
         "f(x) = x² → f'(x) = 2x. At x=3, the slope is 6 (steep). At x=0, slope is 0 (flat bottom)."),
        ("Slope", "How steep a line or curve is. Positive = going up. Negative = going down. Zero = flat.",
         "A hill's slope tells you which way is uphill. AI uses slope to decide how to update weights."),
        ("Gradient", "Like a derivative, but for functions with multiple inputs. It is a list of derivatives — one for each input.",
         "Loss depends on weights w1, w2, w3. The gradient is [∂L/∂w1, ∂L/∂w2, ∂L/∂w3]."),
        ("Gradient Descent", "The main algorithm AI uses to learn. Follow the gradient (slope) downhill to reduce error.",
         "Each training step: weight = weight − learning_rate × gradient. Repeat until error is small."),
        ("Loss / Cost", "A number measuring how wrong the model's predictions are. Lower loss = better model.",
         "Predicted price = £300k, actual = £250k. Loss = (300-250)² = 2500. Goal: minimize loss."),
        ("Learning Rate", "Controls how big each step is in gradient descent. Too big = overshoot. Too small = very slow.",
         "learning_rate = 0.01 means move 1% of the gradient distance each step."),
        ("Chain Rule", "How to compute the derivative through a chain of operations (used in backpropagation).",
         "If z = f(g(x)), then dz/dx = f'(g(x)) × g'(x). Neural nets chain dozens of functions."),
        ("Backpropagation", "The algorithm that computes gradients for every weight in a neural network using the chain rule.",
         "Forward pass: compute predictions. Backward pass: compute gradients layer by layer, back to front."),
        ("Partial Derivative", "The derivative of a function with multiple variables, treating all but one as constant.",
         "L(w, b) → ∂L/∂w means: how does L change if we only vary w? Used for each weight separately."),
        ("Local Minimum", "A point where the function is lower than nearby points, but not necessarily the lowest overall.",
         "Like a valley — the ball settles here even if there is a deeper valley elsewhere."),
        ("Saddle Point", "A point where slope = 0 in some directions but not others. Neither a peak nor a valley.",
         "Common in deep learning loss landscapes — gradient descent can slow down near saddle points."),
    ],
    "Linear Algebra": [
        ("Scalar", "Just a plain single number.",
         "5, -3.2, 0.001 are all scalars. Temperature = 22°C is a scalar."),
        ("Vector", "A list of numbers with a direction and magnitude. Represents a point in space.",
         "[3, 4] is a 2D vector. In AI, a word embedding might be a vector of 768 numbers."),
        ("Matrix", "A 2D grid of numbers arranged in rows and columns.",
         "A 3×2 matrix has 3 rows and 2 columns. Neural network weight layers are matrices."),
        ("Tensor", "A generalization: scalar = 0D tensor, vector = 1D tensor, matrix = 2D tensor, higher = 3D+.",
         "A batch of 32 images, each 28×28 pixels with 3 color channels = shape [32, 28, 28, 3] tensor."),
        ("Dot Product", "Multiply matching elements of two vectors and add them all up. Measures similarity.",
         "[1,2,3] · [4,5,6] = 1×4 + 2×5 + 3×6 = 4+10+18 = 32."),
        ("Matrix Multiplication", "Combines two matrices by computing dot products of rows and columns.",
         "Shape (2×3) @ (3×4) → (2×4). This is what a neural network layer does: output = W @ input."),
        ("Transpose", "Flip a matrix — rows become columns.",
         "[[1,2],[3,4]] transposed = [[1,3],[2,4]]. Written as Aᵀ."),
        ("Magnitude / Norm", "The 'length' of a vector. Computed as the square root of the sum of squared components.",
         "||[3,4]|| = √(9+16) = √25 = 5."),
        ("Unit Vector", "A vector with magnitude exactly 1. Used to represent direction without length.",
         "Normalize [3,4] → [0.6, 0.8]. Length = 1."),
        ("Cosine Similarity", "Measures the angle between two vectors. 1 = same direction, 0 = perpendicular, -1 = opposite.",
         "Used in recommendation systems and NLP — similar items have high cosine similarity."),
        ("Embedding", "A dense vector representation of something (word, user, image) learned by a model.",
         "'cat' → [0.2, -0.8, 0.4, ...]. Similar words are geometrically close in embedding space."),
        ("Eigenvalue / Eigenvector", "Special vector/number pair: when a matrix acts on the eigenvector, it only scales it (no rotation).",
         "Used in PCA for dimensionality reduction — principal components are eigenvectors."),
        ("Basis Vector", "Vectors that define the coordinate system. Any vector = weighted sum of basis vectors.",
         "In 2D: basis = [1,0] and [0,1]. Neural networks learn new basis vectors for their data."),
        ("Linear Transformation", "A matrix operation that stretches, rotates, or flips a vector.",
         "Rotation matrices rotate points. Scaling matrices stretch them. Neural layers transform features."),
    ],
    "Probability": [
        ("Probability", "A number between 0 and 1 measuring how likely an event is. 0 = impossible, 1 = certain.",
         "P(heads) = 0.5. P(spam) = 0.3. P(cat in photo) = 0.87."),
        ("Random Variable", "A variable whose value is determined by a random process.",
         "X = result of a die roll. X can be 1, 2, 3, 4, 5, or 6."),
        ("Distribution", "Describes all possible values a random variable can take and their probabilities.",
         "Normal distribution: bell curve. Uniform distribution: all values equally likely."),
        ("Normal Distribution", "Bell-shaped curve. Most values cluster around the mean. Described by mean (μ) and standard deviation (σ).",
         "Heights, measurement errors, and many natural phenomena follow a normal distribution."),
        ("Expected Value", "The average outcome if you repeated the experiment infinitely many times.",
         "Die roll: E[X] = (1+2+3+4+5+6)/6 = 3.5. You'll never roll 3.5, but that's the long-run average."),
        ("Conditional Probability", "The probability of A given that B has already happened. Written P(A given B).",
         "P(spam given email contains 'buy') = 0.77. The condition 'contains buy' updates the probability."),
        ("Bayes' Theorem", "How to update a probability when you get new evidence.",
         "P(disease given positive test) = P(positive test given disease) × P(disease) / P(positive test)."),
        ("Prior", "Your probability estimate before seeing any evidence.",
         "P(spam) = 0.3 means 30% of emails are spam, before reading the email."),
        ("Posterior", "Your updated probability after seeing evidence.",
         "After reading 'buy now click here', P(spam given email) = 0.95."),
        ("Likelihood", "How probable the observed evidence is, given a specific hypothesis.",
         "P(these words given spam) = how often spam emails contain these words."),
        ("Independence", "Two events are independent if knowing one tells you nothing about the other.",
         "Two fair coin flips are independent. In AI, the Naive Bayes model assumes feature independence."),
        ("Sampling", "Drawing random values from a distribution.",
         "Sampling from a Normal(0,1) gives values like -0.3, 1.2, 0.07. Used in Monte Carlo methods."),
        ("Softmax", "A function that converts any list of numbers into a valid probability distribution (sums to 1).",
         "Logits [2.1, 0.8, -0.5] → softmax → [0.72, 0.21, 0.07]. Now they're probabilities."),
        ("Entropy", "Measures uncertainty or randomness. High entropy = very uncertain. Low entropy = confident.",
         "Uniform distribution [0.25, 0.25, 0.25, 0.25] → high entropy. [0.97, 0.01, 0.01, 0.01] → low."),
    ],
    "Statistics": [
        ("Mean (Average)", "Sum all values and divide by how many there are.",
         "[2, 4, 6, 8] → mean = (2+4+6+8)/4 = 5."),
        ("Median", "The middle value when sorted. Not affected by extreme outliers.",
         "[1, 2, 3, 100] → median = 2.5. Mean would be 26.5 — misleading!"),
        ("Mode", "The most frequently occurring value.",
         "[1, 2, 2, 3, 4] → mode = 2."),
        ("Variance", "Average of squared differences from the mean. Measures how spread out data is.",
         "σ² = Σ(x - mean)² / n. High variance = data is scattered."),
        ("Standard Deviation (σ)", "Square root of variance. In the same units as the original data.",
         "Salary mean = £50k, σ = £10k → most people earn between £40k and £60k."),
        ("Correlation", "Measures the strength and direction of the relationship between two variables. Range: -1 to +1.",
         "Correlation(height, weight) ≈ 0.7 → taller people tend to weigh more."),
        ("Regression", "Finding the best line (or curve) through data to predict one variable from another.",
         "Linear regression: price = a × size + b. Gradient descent finds the best a and b."),
        ("Overfitting", "When a model learns the training data too well — including noise — and fails on new data.",
         "A model that memorizes 1000 training examples but can't generalize to example 1001."),
        ("Underfitting", "When a model is too simple to capture the patterns in the data.",
         "Fitting a straight line to data that has a curve. Training and test errors both high."),
        ("Bias-Variance Tradeoff", "Simple models have high bias (wrong assumptions). Complex models have high variance (unstable).",
         "Goal: find the sweet spot where both bias and variance are acceptably low."),
        ("Training Set", "Data the model learns from.",
         "80% of dataset used to train. Model adjusts weights to fit this data."),
        ("Test Set", "Data the model never sees during training. Used to evaluate real performance.",
         "20% of dataset held out. If test error >> train error, the model is overfitting."),
        ("Confusion Matrix", "A table showing correct and incorrect predictions for a classifier.",
         "Rows = actual class. Columns = predicted class. Diagonal = correct predictions."),
        ("Precision", "Of all the positive predictions the model made, how many were actually positive?",
         "Precision = TP / (TP + FP). High precision = few false alarms."),
        ("Recall", "Of all the actual positives, how many did the model correctly find?",
         "Recall = TP / (TP + FN). High recall = few missed cases (important in medical AI)."),
        ("F1 Score", "Harmonic mean of precision and recall. Balanced metric when both matter.",
         "F1 = 2 × (precision × recall) / (precision + recall). Perfect = 1.0."),
        ("AUC-ROC", "Area Under the ROC Curve. Measures how well a model separates classes across all thresholds.",
         "AUC = 1.0 → perfect classifier. AUC = 0.5 → no better than random guessing."),
        ("Outlier", "A data point that is very far from the rest of the data.",
         "Income dataset: most values £20k–£80k, but one is £10M. That's an outlier — may skew your model."),
        ("Normalization", "Scaling features so they have similar ranges. Prevents large-valued features from dominating.",
         "Scale all features to [0, 1] or standardize to mean=0, std=1."),
        ("p-value", "Probability of observing your results (or more extreme) if there were no real effect.",
         "p < 0.05 is often used as 'statistically significant'. But use with caution — it's easily misused."),
        ("Sampling Bias", "When the data you collected doesn't represent the population you care about.",
         "Training a face detector only on light-skinned faces → poor performance on darker skin tones."),
    ],
    "Neural Networks / AI": [
        ("Neural Network", "A model made of layers of connected 'neurons' that learns to map inputs to outputs.",
         "Each layer = matrix multiplication + activation function. Stacked layers learn complex patterns."),
        ("Weight", "A number inside a neural network that the model adjusts during training.",
         "output = weight × input + bias. Training finds the weights that minimize loss."),
        ("Bias (in neural networks)", "An extra parameter added to each neuron. Lets the model shift the output.",
         "output = W @ x + b. Bias b is separate from the input — it's a learnable offset."),
        ("Activation Function", "A non-linear function applied after each layer. Without it, the network is just linear.",
         "ReLU: f(x) = max(0, x). Sigmoid: f(x) = 1/(1+e^-x). Non-linearity lets networks learn complex shapes."),
        ("Layer", "A group of neurons in a neural network. Input layer → hidden layers → output layer.",
         "Each hidden layer learns progressively more abstract features."),
        ("Batch", "A subset of training data processed together before updating weights.",
         "Batch size 32 = compute gradients on 32 examples, then update weights once."),
        ("Epoch", "One complete pass through the entire training dataset.",
         "Training for 10 epochs = the model sees every training example 10 times."),
        ("Hyperparameter", "Settings you choose before training that aren't learned from data.",
         "Learning rate, batch size, number of layers, dropout rate are all hyperparameters."),
        ("Inference", "Using a trained model to make predictions on new data (not training).",
         "Deploying ChatGPT to answer questions = inference. Training it on data = training."),
        ("Feature", "A measurable input variable used to make predictions.",
         "House price model features: size, location, number of rooms, age of building."),
        ("Label / Target", "The correct answer you're trying to predict.",
         "In a spam classifier: label = 'spam' or 'not spam'. In regression: label = actual price."),
        ("Logits", "The raw, unnormalized output numbers from a neural network before softmax.",
         "Logits [2.1, 0.8, -0.5] are just scores. Run softmax to get probabilities [0.72, 0.21, 0.07]."),
        ("Regularization", "Techniques to prevent overfitting by penalizing model complexity.",
         "L2 regularization: adds sum of squared weights to loss. Dropout: randomly zeroes out neurons during training."),
    ],
}

# ── Filter by search ──────────────────────────────────────────────────────────
def render_term(name, definition, example):
    st.markdown(f"""
    <div class="htb-card">
        <div style="font-family:'JetBrains Mono',monospace;font-weight:700;color:#9fef00;font-size:1rem;">{name}</div>
        <div style="color:#a4b1cd;margin-top:0.3rem;">{definition}</div>
        <div style="background:#0d1321;border-radius:4px;padding:0.4rem 0.8rem;margin-top:0.6rem;font-size:0.85rem;color:#9fef00;font-family:'JetBrains Mono',monospace;border-left:2px solid #9fef00;">📌 Example: {example}</div>
    </div>
    """, unsafe_allow_html=True)

query = search.strip().lower()

for category, terms in TERMS.items():
    filtered = [(n, d, e) for n, d, e in terms
                if not query or query in n.lower() or query in d.lower() or query in e.lower()]
    if not filtered:
        continue

    color_map = {
        "Fundamentals": "#f0f6fc",
        "Calculus": "#6C63FF",
        "Linear Algebra": "#48CAE4",
        "Probability": "#F72585",
        "Statistics": "#06D6A0",
        "Neural Networks / AI": "#FFB703",
    }
    color = color_map.get(category, "#f0f6fc")
    icons = {"Calculus": "//", "Linear Algebra": "[]", "Probability": "~", "Statistics": "%", "Neural Networks / AI": ">>", "Fundamentals": "#"}
    icon = icons.get(category, ">")
    st.markdown(
        f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:1.15rem;font-weight:800;'
        f'margin-top:2rem;margin-bottom:0.8rem;color:{color};">'
        f'<span style="color:#2b3a55;">{icon}&nbsp;</span>{category}'
        f'</div>',
        unsafe_allow_html=True
    )

    cols = st.columns(2)
    for i, (name, definition, example) in enumerate(filtered):
        with cols[i % 2]:
            render_term(name, definition, example)

if query and not any(
    any(query in n.lower() or query in d.lower() or query in e.lower() for n, d, e in terms)
    for terms in TERMS.values()
):
    st.warning(f'No terms found for "{search}". Try a shorter keyword.')

st.markdown("---")

# ── Nav ───────────────────────────────────────────────────────────────────────
st.markdown("### Navigate")
col1, col2, col3 = st.columns([1, 4, 1])
with col1:
    st.page_link("pages/7_Practice_Mode.py", label="← Practice Mode")
with col3:
    st.page_link("app.py", label="Home 🏠")
