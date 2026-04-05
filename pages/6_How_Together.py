"""
How All 4 Math Areas Work Together in Real AI
===============================================
The complete pipeline: from data to trained model, with all 4 pillars highlighted.
"""

import streamlit as st
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from theme import apply_theme
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="How Together · AI Math Lab", page_icon="🔗", layout="wide")

apply_theme()



st.markdown('''
<div class="htb-title-cyan">&gt;_ How All 4 Work Together in Real AI<span class="cursor" style="color:#00b4d8;">█</span></div>
<div style="color:#6e7c96;font-family:'JetBrains Mono',monospace;font-size:0.82rem;margin-top:0.3rem;">
// The complete pipeline: from raw data to trained model
</div>
''', unsafe_allow_html=True)
st.caption("This is the big picture. Every AI training loop uses all four math pillars simultaneously.")
st.markdown("---")


# ── Overview statement ───────────────────────────────────────────────────────
st.markdown("""
## The Core Insight

When an AI model trains, it's not using just one branch of math.
**All four pillars work together in every single training step.**

Here's how they connect in the most common AI scenario: training a neural network.
""")

# ── Visual pipeline ───────────────────────────────────────────────────────────
st.markdown("## The Complete AI Training Pipeline")

pipeline_fig = go.Figure()
steps = [
    ("1. Raw Data\n(images, text, numbers, prices)", 0.08, "#06D6A0"),
    ("2. Vectors &\nMatrices", 0.26, "#48CAE4"),
    ("3. Prediction\n(logits)", 0.44, "#6C63FF"),
    ("4. Probability\n(softmax)", 0.62, "#F72585"),
    ("5. Loss\n(MSE / cross-entropy)", 0.79, "#FFB703"),
    ("6. Gradient\n& Weight Update", 0.95, "#FF6B6B"),
]

for label, x, color in steps:
    # Convert hex to rgba for fillcolor
    h = color.lstrip("#")
    r_c, g_c, b_c = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    pipeline_fig.add_shape(
        type="rect", x0=x-0.085, x1=x+0.085, y0=0.25, y1=0.75,
        fillcolor=f"rgba({r_c},{g_c},{b_c},0.13)", line=dict(color=color, width=2),
    )
    pipeline_fig.add_annotation(
        x=x, y=0.5, text=label, showarrow=False,
        font=dict(color="#f0f6fc", size=11), align="center",
    )

# Arrows (line + arrowhead marker — axref/ayref="paper" removed in Plotly 6)
arrow_x2, arrow_y2, ahead_x, ahead_y = [], [], [], []
for i in range(len(steps) - 1):
    x_s = steps[i][1] + 0.085
    x_e = steps[i+1][1] - 0.085
    arrow_x2 += [x_s, x_e, None]
    arrow_y2 += [0.5, 0.5, None]
    ahead_x.append(x_e)
    ahead_y.append(0.5)

pipeline_fig.add_trace(go.Scatter(
    x=arrow_x2, y=arrow_y2, mode="lines",
    line=dict(color="rgba(255,255,255,0.53)", width=2),
    showlegend=False, hoverinfo="skip",
))
pipeline_fig.add_trace(go.Scatter(
    x=ahead_x, y=ahead_y, mode="markers",
    marker=dict(symbol="arrow-right", size=12, color="rgba(255,255,255,0.53)"),
    showlegend=False, hoverinfo="skip",
))

# Math labels below
math_labels = [
    ("📊 Statistics\nunderstands data", 0.08, "#06D6A0"),
    ("📐 Linear Algebra\nvectors & matrices", 0.26, "#48CAE4"),
    ("📐 Linear Algebra\nW @ x + b", 0.44, "#48CAE4"),
    ("🎲 Probability\nsoftmax", 0.62, "#F72585"),
    ("📊 Statistics\nMSE or CE loss", 0.79, "#FFB703"),
    ("🔢 Calculus\ngradient descent", 0.95, "#6C63FF"),
]
for label, x, color in math_labels:
    pipeline_fig.add_annotation(
        x=x, y=0.12, text=label, showarrow=False,
        font=dict(color=color, size=9), align="center",
    )

# Loop-back label (arrow replaced with text since paper-coord arrows removed in Plotly 6)
pipeline_fig.add_annotation(
    x=0.5, y=0.02, text="← repeat until converged →", showarrow=False,
    font=dict(color="rgba(255,255,255,0.4)", size=9), align="center",
)

pipeline_fig.update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(visible=False, range=[0, 1]),
    yaxis=dict(visible=False, range=[0, 1]),
    height=270, margin=dict(l=0, r=0, t=10, b=10),
)
st.plotly_chart(pipeline_fig, use_container_width=True)

st.markdown("---")


# ── Step by step breakdown ────────────────────────────────────────────────────
st.markdown("## Step-by-Step Walkthrough")

with st.expander("📊 Step 1 — Statistics: Understanding the Data", expanded=True):
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        Before ANY model training, you must understand your data:

        - **Distribution:** Is it roughly normal? Skewed? Bimodal?
        - **Scale:** Are features on wildly different scales? (house area vs. price)
        - **Outliers:** Are there corrupted or extreme values?
        - **Correlations:** Do some features predict others?
        - **Balance:** For classification — do we have 50% cat / 50% dog, or 99% / 1%?

        **Actions:**
        ```python
        import pandas as pd
        df = pd.read_csv("data.csv")
        df.describe()              # All stats at once
        df.hist()                  # See distributions
        df.corr()                  # Feature correlations
        ```

        **Then:**
        - Normalize features: `(x - mean) / std` → mean=0, std=1
        - Handle outliers: clip, remove, or use robust loss functions
        - Split: train (80%) / validation (10%) / test (10%)
        """)
    with col2:
        st.markdown("""
        <div class="card stats">
        <b>📊 Statistics Role:</b><br/><br/>
        • Understand data quality<br/>
        • Choose right preprocessing<br/>
        • Detect biases and imbalances<br/>
        • Set evaluation baselines<br/>
        • Design train/test splits<br/><br/>
        <b>If you skip this:</b><br/>
        Garbage in → garbage out.<br/>
        No amount of model sophistication
        fixes bad input data.
        </div>
        """, unsafe_allow_html=True)

with st.expander("📐 Step 2 — Linear Algebra: Representing Data as Vectors"):
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        Every data point is converted to a **vector** (list of numbers):

        - Image (28×28 pixels) → vector of 784 numbers
        - Sentence → embedding vector (768 or 1536 dimensions)
        - User profile → vector of features (age, location, purchase history)
        - Product → feature vector

        **Then organized into matrices:**
        - 100 training examples × 784 features → matrix shape (100, 784)
        - This matrix is passed through the network in one batch operation

        **The forward pass is matrix multiplication:**
        ```python
        # Layer computation
        z = W @ x + b    # W is (output_dim × input_dim) matrix

        # All 100 examples at once (vectorized!)
        Z = X @ W.T + b  # X is (100, 784), W is (256, 784), result: (100, 256)
        ```

        This is why GPUs are so important — they are built for matrix multiplication at scale.
        """)
    with col2:
        st.markdown("""
        <div class="card linalg">
        <b>📐 Linear Algebra Role:</b><br/><br/>
        • Represent data as vectors<br/>
        • Organize batches as matrices<br/>
        • Forward pass = matmul<br/>
        • Attention = similarity matrices<br/>
        • Embeddings = vector spaces<br/><br/>
        <b>Key operation:</b><br/>
        <code>output = W @ input + b</code><br/>
        This runs billions of times per second
        in a modern AI system.
        </div>
        """, unsafe_allow_html=True)

with st.expander("🎲 Step 3 — Probability: Model Output as Uncertainty"):
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        The raw model output (logits) is converted to **probabilities** via softmax.

        Why probabilities, not just a class label?

        1. **Uncertainty quantification:** "82% cat" tells us much more than "cat"
        2. **Training signal:** cross-entropy loss uses probabilities
        3. **Multi-label:** some images have multiple valid answers
        4. **Decision making:** you can set thresholds based on confidence

        **Softmax:**
        ```python
        def softmax(logits):
            e = np.exp(logits - logits.max())
            return e / e.sum()

        logits = model.forward(x)  # e.g., [3.1, 0.8, -0.5]
        probs = softmax(logits)    # [0.81, 0.14, 0.05]
        # Now: valid probability distribution!
        ```

        **Cross-entropy loss (for classification):**
        ```python
        loss = -np.log(probs[true_class])
        # If model said 0.81 for correct class: loss = -log(0.81) = 0.21 (small, good!)
        # If model said 0.05 for correct class: loss = -log(0.05) = 3.0 (large, bad!)
        ```
        """)
    with col2:
        st.markdown("""
        <div class="card prob">
        <b>🎲 Probability Role:</b><br/><br/>
        • Model outputs → valid probabilities<br/>
        • Measure uncertainty per prediction<br/>
        • Cross-entropy loss for training<br/>
        • Bayesian uncertainty estimation<br/>
        • Sampling for generation (LLMs)<br/><br/>
        <b>Key insight:</b><br/>
        The cross-entropy loss is derived
        directly from maximum likelihood
        estimation — a probabilistic framework
        for fitting a distribution to data.
        </div>
        """, unsafe_allow_html=True)

with st.expander("🔢 Step 4 — Calculus: Computing Gradients and Updating Weights"):
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        Now we have a loss value. We need to update the weights to reduce it.

        **Backpropagation (chain rule):**
        ```python
        # The loss is a function of all weights
        # L = f(W₁, W₂, ..., Wₙ)

        # We need: how much does L change for each weight?
        # ∂L/∂W₁, ∂L/∂W₂, ..., ∂L/∂Wₙ

        # PyTorch does this automatically:
        loss.backward()   # Computes ALL gradients via chain rule

        # Then gradient descent:
        for param in model.parameters():
            param.data -= learning_rate * param.grad
        ```

        **The chain rule in backprop:**
        ```
        ∂L/∂W₁ = (∂L/∂output) × (∂output/∂hidden) × (∂hidden/∂W₁)
        ```

        Each × multiplies the "error signal" propagated backwards through each layer.

        **This repeats for every training step:**
        1. Forward pass: compute prediction
        2. Compute loss
        3. Backward pass: compute gradients (chain rule)
        4. Update weights (gradient descent)
        5. Go to step 1
        """)
    with col2:
        st.markdown("""
        <div class="card calc">
        <b>🔢 Calculus Role:</b><br/><br/>
        • Compute gradient of loss w.r.t. all weights<br/>
        • Chain rule: backpropagation algorithm<br/>
        • Gradient descent: update rule<br/>
        • Learning rate: step size<br/>
        • Partial derivatives: which weight to change by how much<br/><br/>
        <b>Key equation:</b><br/>
        <code>w ← w - α · ∂L/∂w</code><br/>
        This runs for every weight,
        billions of times, over millions of batches.
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")


# ── Interactive pipeline demo ─────────────────────────────────────────────────
st.markdown("## Interactive: One Training Step, Fully Traced")
st.markdown("Watch all 4 math areas activate in sequence for a single training step.")

col_ctrl, col_trace = st.columns([1, 2])
with col_ctrl:
    # Simple 1D regression to make math explicit
    x_val  = st.slider("Input x:", -3.0, 3.0, 1.5, 0.1, key="pip_x")
    y_true = st.slider("True y (target):", -5.0, 5.0, 3.0, 0.1, key="pip_y")
    w_val  = st.slider("Current weight w:", -5.0, 5.0, -1.0, 0.1, key="pip_w")
    b_val  = st.slider("Current bias b:", -5.0, 5.0, 0.0, 0.1, key="pip_b")
    lr_val = st.select_slider("Learning rate:", [0.01, 0.05, 0.1, 0.3, 0.5], value=0.1, key="pip_lr")

# Forward pass
y_pred  = w_val * x_val + b_val
loss    = (y_pred - y_true)**2
grad_w  = 2 * (y_pred - y_true) * x_val
grad_b  = 2 * (y_pred - y_true)
w_new   = w_val - lr_val * grad_w
b_new   = b_val - lr_val * grad_b
loss_new = ((w_new * x_val + b_new) - y_true)**2

with col_trace:
    st.markdown("### Trace of One Training Step")

    st.markdown(f"""
    <div class="card stats">
    <b>📊 Step 1 — Statistics: Data</b><br/>
    Input: <code>x = {x_val:.2f}</code> &nbsp;|&nbsp; Target: <code>y_true = {y_true:.2f}</code><br/>
    (In real training, this would be one batch from thousands of samples)
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="card linalg">
    <b>📐 Step 2 — Linear Algebra: Forward Pass</b><br/>
    <code>y_pred = w × x + b = {w_val:.2f} × {x_val:.2f} + {b_val:.2f} = <b>{y_pred:.3f}</b></code><br/>
    (In real networks: y_pred = W @ x + b — matrix multiply across many neurons)
    </div>
    """, unsafe_allow_html=True)

    err_bar = "🟥" * min(int(abs(y_pred - y_true) * 3), 15)
    st.markdown(f"""
    <div class="card prob">
    <b>🎲 Step 3 — Probability: (Loss Computation)</b><br/>
    Error: <code>residual = {y_pred:.3f} - {y_true:.2f} = {y_pred - y_true:.3f}</code><br/>
    MSE Loss: <code>(y_pred - y_true)² = {loss:.4f}</code> &nbsp; {err_bar}<br/>
    (For classifiers: softmax → cross-entropy loss — a probabilistic measure)
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="card calc">
    <b>🔢 Step 4 — Calculus: Gradients + Update</b><br/>
    <code>∂L/∂w = 2(y_pred - y_true) × x = 2 × {y_pred-y_true:.3f} × {x_val:.2f} = {grad_w:.4f}</code><br/>
    <code>∂L/∂b = 2(y_pred - y_true) = {grad_b:.4f}</code><br/>
    <code>w_new = {w_val:.2f} - {lr_val} × {grad_w:.4f} = <b>{w_new:.4f}</b></code><br/>
    <code>b_new = {b_val:.2f} - {lr_val} × {grad_b:.4f} = <b>{b_new:.4f}</b></code>
    </div>
    """, unsafe_allow_html=True)

    delta = loss_new - loss
    arrow = "⬇️" if delta < 0 else "⬆️"
    st.success(f"**After this step:** Loss changed from {loss:.4f} → {loss_new:.4f} {arrow} ({delta:+.4f})")

st.markdown("---")


# ── Why All Four Are Necessary ────────────────────────────────────────────────
st.markdown("## Why You Can't Remove Any Pillar")

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown("""
    <div class="card calc">
    <b>🔢 Without Calculus:</b><br/><br/>
    No gradients → no learning.<br/>
    The model can't know which direction to improve.<br/><br/>
    You'd have to randomly guess weights
    — which works in 2D but fails
    in billions-parameter space.
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="card linalg">
    <b>📐 Without Linear Algebra:</b><br/><br/>
    No vectors → can't represent data.<br/>
    No matrices → can't do forward pass efficiently.<br/><br/>
    You'd have to process one feature at a time —
    modern AI would be 1000x slower
    and couldn't scale.
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="card prob">
    <b>🎲 Without Probability:</b><br/><br/>
    No uncertainty estimates.<br/>
    Can't express model confidence.<br/>
    No principled loss function (cross-entropy).<br/><br/>
    Model outputs would be arbitrary numbers
    with no interpretation.
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown("""
    <div class="card stats">
    <b>📊 Without Statistics:</b><br/><br/>
    Can't understand your data.<br/>
    Can't detect overfitting.<br/>
    Can't evaluate model performance.<br/><br/>
    You'd train blindly and have no way
    to know if the model actually works
    on new data.
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Real world connection ─────────────────────────────────────────────────────
st.markdown("## In a Real Large Language Model (Like GPT)")

st.markdown("""
When you send a message to ChatGPT and it responds, here's what happens mathematically:
""")

tab1, tab2, tab3 = st.tabs(["📥 Input Processing", "⚙️ Forward Pass", "📤 Generation"])

with tab1:
    st.markdown("""
    **Your message: "What is the capital of France?"**

    **📊 Statistics:**
    - Your input is tokenized (split into word-pieces)
    - Each token has been assigned an ID from training statistics

    **📐 Linear Algebra:**
    - Each token ID → 1536-dimensional embedding vector
    - Positional encoding vector is added
    - Result: sequence of vectors, stacked into a matrix (num_tokens × 1536)

    ```python
    # Token: "What" → ID 2264 → lookup embedding vector
    token_embedding = embedding_matrix[2264]   # shape: (1536,)
    # Stack all tokens:
    input_matrix = np.vstack([token_embedding, ...])  # (8 tokens × 1536)
    ```
    """)

with tab2:
    st.markdown("""
    **Processing through 96 transformer layers (GPT-4 scale):**

    For EACH layer:

    **📐 Linear Algebra:**
    ```
    Q = input @ W_q    # Query vectors
    K = input @ W_k    # Key vectors
    V = input @ W_v    # Value vectors

    attention_scores = Q @ K.T / sqrt(1536)  # How much each token attends to each other
    ```

    **🎲 Probability:**
    ```
    attention_weights = softmax(attention_scores)  # Valid probability distribution
    context = attention_weights @ V                # Weighted combination
    ```

    **📐 Linear Algebra again:**
    ```
    output = context @ W_out + b   # Project back
    ```

    **🔢 Calculus (during training):**
    ```
    loss.backward()       # Chain rule through all 96 layers!
    optimizer.step()      # Gradient descent on 175 billion parameters
    ```
    """)

with tab3:
    st.markdown("""
    **Generating "Paris":**

    **🎲 Probability:**
    ```python
    logits = model.forward(input_matrix)    # shape: (vocab_size,) = 50,000 numbers
    probs = softmax(logits)                 # Convert to probability distribution

    # probs["Paris"] = 0.832  (highest!)
    # probs["France"] = 0.043
    # probs["London"] = 0.021
    # probs["Berlin"] = 0.018
    # ... (50,000 total probabilities summing to 1.0)
    ```

    **Sample from distribution:**
    ```python
    next_token = np.random.choice(vocab, p=probs)  # → "Paris"
    ```

    **📊 Statistics (evaluation):**
    ```python
    # After generating: measure perplexity, BLEU, human preference scores
    # These tell us if the model is actually generating good text
    ```

    This entire process runs in ~100ms on modern hardware — powered by matrix operations
    on specialized GPUs that can do trillions of multiply-adds per second.
    """)

st.markdown("---")
st.markdown("### ✅ The Big Picture")
c1, c2 = st.columns(2)
with c1:
    st.success("""
    **Linear Algebra** represents and transforms data.
    **Calculus** teaches the model by computing error gradients.
    **Probability** interprets outputs as confidence levels.
    **Statistics** ensures the model generalizes to real-world data.
    """)
with c2:
    st.info("""
    None of these is more important than the others.
    They are four lenses for the same underlying system.
    Understanding all four means you can:
    - Debug training failures
    - Understand why models behave as they do
    - Design better architectures
    - Evaluate models honestly
    """)

# ── Navigation ────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### What's next?")
st.caption("Time to test yourself! Practice Mode has 32 questions across all 4 topics.")
nav1, nav2, nav3 = st.columns([1, 4, 1])
with nav1:
    st.page_link("pages/5_Mini_AI_Lab.py", label="← Mini AI Lab")
with nav3:
    st.page_link("pages/7_Practice_Mode.py", label="Practice Mode →")
