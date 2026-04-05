"""
Practice / Quiz / Challenge Mode
===================================
Interactive concept checks, prediction questions, and mini coding challenges.
"""

import streamlit as st
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from theme import apply_theme
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="Practice Mode · AI Math Lab", page_icon="🎯", layout="wide")

apply_theme()



st.markdown('''
<div class="htb-title-yellow">&gt;_ Practice Mode<span class="cursor" style="color:#ffcc02;">█</span></div>
<div style="color:#6e7c96;font-family:'JetBrains Mono',monospace;font-size:0.82rem;margin-top:0.3rem;">
// Test your understanding — 32 challenges across all 4 modules
</div>
''', unsafe_allow_html=True)
st.caption("Test your understanding. Predict first, then check.")
st.markdown("---")

# ── Session state for score tracking ─────────────────────────────────────────
if "score" not in st.session_state:
    st.session_state.score = 0
if "answered" not in st.session_state:
    st.session_state.answered = {}

# ── Sidebar score tracker ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Your Score")
    total_answered = len(st.session_state.answered)
    total_correct  = sum(1 for v in st.session_state.answered.values() if v)
    st.metric("Correct", f"{total_correct} / {total_answered}")
    if total_answered > 0:
        pct = int(total_correct / total_answered * 100)
        color = "#06D6A0" if pct >= 70 else "#FFB703" if pct >= 50 else "#F72585"
        st.markdown(f"<div style='font-size:2rem; color:{color}; font-weight:900;'>{pct}%</div>", unsafe_allow_html=True)
    if st.button("🔄 Reset Score"):
        st.session_state.answered = {}
        st.session_state.score = 0
        st.rerun()

# ── Helper function ───────────────────────────────────────────────────────────
def quiz_question(qid: str, topic_badge: str, question: str, options: list,
                  correct_idx: int, explanation: str):
    """Render a multiple choice question with feedback."""
    already_answered = qid in st.session_state.answered

    st.markdown(f"""
    <div class="q-card {'correct' if st.session_state.answered.get(qid) else 'neutral'}">
    <span class="badge {topic_badge}">{topic_badge.upper()}</span>
    <b>{question}</b>
    </div>
    """, unsafe_allow_html=True)

    choice = st.radio("Choose:", options, key=f"q_{qid}", index=None,
                       disabled=already_answered)

    col_btn, col_status = st.columns([1, 3])
    with col_btn:
        if not already_answered:
            if st.button("Check Answer", key=f"btn_{qid}"):
                if choice is not None:
                    is_correct = options.index(choice) == correct_idx
                    st.session_state.answered[qid] = is_correct
                    st.rerun()
                else:
                    st.warning("Please select an answer first.")

    if already_answered:
        was_correct = st.session_state.answered[qid]
        if was_correct:
            st.success(f"✅ Correct! {explanation}")
        else:
            correct_ans = options[correct_idx]
            st.error(f"❌ Not quite. Correct: **{correct_ans}**\n\n{explanation}")
    st.markdown("")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION TABS
# ═════════════════════════════════════════════════════════════════════════════
section = st.radio(
    "Choose practice area:",
    ["🔢 Calculus", "📐 Linear Algebra", "🎲 Probability", "📊 Statistics",
     "🤖 AI Integration", "🎮 Visual Challenges", "💻 Code Challenges"],
    horizontal=True,
)
st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# CALCULUS QUESTIONS
# ══════════════════════════════════════════════════════════════════════
if section.startswith("🔢"):
    st.markdown("## 🔢 Calculus Questions")

    quiz_question(
        "c1", "calc",
        "Q1. If f(x) = x², what is the derivative f'(x)?",
        ["x", "2x", "x²/2", "2"],
        1,
        "The derivative of x² is 2x. At any point x, the slope of the parabola equals 2 times x. "
        "This is the power rule: d/dx(xⁿ) = n·xⁿ⁻¹."
    )

    quiz_question(
        "c2", "calc",
        "Q2. In gradient descent, what does a very HIGH learning rate (e.g., 10.0) typically cause?",
        ["Slow convergence", "Overfitting", "Overshooting the minimum / divergence", "Better generalization"],
        2,
        "A high learning rate takes huge steps, often jumping past the minimum and bouncing around or diverging. "
        "The training loss explodes instead of decreasing. This is why learning rate is a critical hyperparameter."
    )

    quiz_question(
        "c3", "calc",
        "Q3. The derivative of the loss at a point is -3. The learning rate is 0.1. What is the weight update (w_new - w_old)?",
        ["-0.3", "+0.3", "-3", "+3"],
        1,
        "w_new = w_old - lr × gradient = w_old - 0.1 × (-3) = w_old + 0.3. "
        "The negative gradient means we're going uphill, so GD moves in the positive direction (subtract a negative = add)."
    )

    quiz_question(
        "c4", "calc",
        "Q4. At a local minimum of a loss function, what is the gradient value?",
        ["Maximum positive value", "Zero", "Maximum negative value", "Undefined"],
        1,
        "At a minimum (or maximum, or saddle point), the slope is flat — gradient = 0. "
        "This is exactly how gradient descent finds minima: it converges when the gradient → 0."
    )

    quiz_question(
        "c5", "calc",
        "Q5. Backpropagation in neural networks is an application of which mathematical rule?",
        ["Product rule", "L'Hôpital's rule", "Chain rule", "Integration by parts"],
        2,
        "Backpropagation uses the chain rule to compute how the loss changes with respect to each weight, "
        "propagating gradients backwards layer by layer. ∂L/∂W₁ = (∂L/∂output)(∂output/∂hidden)(∂hidden/∂W₁)"
    )


# ══════════════════════════════════════════════════════════════════════
# LINEAR ALGEBRA QUESTIONS
# ══════════════════════════════════════════════════════════════════════
elif section.startswith("📐"):
    st.markdown("## 📐 Linear Algebra Questions")

    quiz_question(
        "l1", "linalg",
        "Q1. What is the dot product of vectors [1, 2, 3] and [4, 5, 6]?",
        ["15", "32", "12", "21"],
        1,
        "Dot product = 1×4 + 2×5 + 3×6 = 4 + 10 + 18 = 32. "
        "The dot product measures how much two vectors 'align' with each other."
    )

    quiz_question(
        "l2", "linalg",
        "Q2. Two vectors have cosine similarity = 0.98. What does this mean?",
        ["They are nearly perpendicular", "They point in nearly the same direction",
         "One is much longer than the other", "They are nearly opposite"],
        1,
        "Cosine similarity ranges from -1 to 1. Close to 1 means nearly parallel (same direction = very similar). "
        "This is how AI finds similar words, sentences, products, or users."
    )

    quiz_question(
        "l3", "linalg",
        "Q3. You multiply a (100 × 784) matrix by a (784 × 256) matrix. What is the output shape?",
        ["(100 × 256)", "(784 × 784)", "(100 × 784)", "(256 × 100)"],
        0,
        "Matrix multiplication: (m × n) × (n × p) → (m × p). "
        "So (100 × 784) × (784 × 256) = (100 × 256). "
        "This is a neural network layer: 100 input samples, mapped from 784 to 256 features."
    )

    quiz_question(
        "l4", "linalg",
        "Q4. In AI embeddings, 'king - man + woman ≈ queen' works because...",
        ["The model memorized this specific equation",
         "Relationships between concepts are encoded as directions in vector space",
         "Word lengths are similar",
         "The model uses integer arithmetic"],
        1,
        "Word embeddings encode semantic relationships as geometric directions. "
        "The vector from 'man' to 'king' (royalty + male) is approximately the same as from 'woman' to 'queen'. "
        "Subtraction/addition of vectors = composition of semantic relationships."
    )

    quiz_question(
        "l5", "linalg",
        "Q5. What does it mean to 'normalize' a vector?",
        ["Remove outlier values", "Set its length to 1 while keeping direction",
         "Sort its components", "Subtract the mean"],
        1,
        "Normalizing (creating a unit vector): v̂ = v / ||v||. "
        "This preserves direction but makes magnitude = 1. "
        "It's used before computing cosine similarity so magnitude doesn't affect the comparison."
    )


# ══════════════════════════════════════════════════════════════════════
# PROBABILITY QUESTIONS
# ══════════════════════════════════════════════════════════════════════
elif section.startswith("🎲"):
    st.markdown("## 🎲 Probability Questions")

    quiz_question(
        "p1", "prob",
        "Q1. A model outputs logits [3.0, 1.0, -0.5] for classes [cat, dog, fox]. After softmax, which is highest?",
        ["dog", "fox", "cat", "They're all equal"],
        2,
        "Softmax amplifies the largest logit. cat has logit 3.0 (highest), so after softmax, "
        "P(cat) will be highest — roughly 0.84 in this case. "
        "Softmax: e^x_i / sum(e^x) for each class."
    )

    quiz_question(
        "p2", "prob",
        "Q2. In an LLM, what does LOWER temperature (e.g., 0.1) produce?",
        ["More creative, random outputs",
         "More focused, deterministic outputs — always picks the highest probability token",
         "Longer responses",
         "Higher accuracy on math"],
        1,
        "Low temperature sharpens the probability distribution — the highest-probability token becomes overwhelmingly likely. "
        "High temperature flattens it, making lower-probability tokens more likely (more 'creative'/random)."
    )

    quiz_question(
        "p3", "prob",
        "Q3. What does P(spam | 'buy now') mean?",
        ["Probability that the email contains 'buy now'",
         "Probability the email is spam given it contains 'buy now'",
         "Probability that spam emails exist",
         "The prior probability of any email being spam"],
        1,
        "P(A | B) = conditional probability of A given B. "
        "P(spam | 'buy now') = given this email contains 'buy now', how likely is it spam? "
        "This is the core of Bayes' theorem, used in Naive Bayes email classifiers."
    )

    quiz_question(
        "p4", "prob",
        "Q4. The Normal distribution has mean=50 and std=10. What range contains ~95% of values?",
        ["40-60", "30-70", "20-80", "45-55"],
        1,
        "The 68-95-99.7 rule: ±2 standard deviations from the mean contains ~95% of values. "
        "50 ± 2×10 = 30 to 70. This is used to detect anomalies: values outside ±3σ are rare (~0.3%)."
    )

    quiz_question(
        "p5", "prob",
        "Q5. A model predicts [0.6, 0.3, 0.1] for [cat, dog, bird]. Is this a valid probability distribution?",
        ["Yes — sums to 1, all non-negative",
         "No — values should be integers",
         "No — must include more classes",
         "Yes, but only if model accuracy is >90%"],
        0,
        "A valid probability distribution requires: (1) all values ≥ 0, (2) values sum to 1. "
        "Here: 0.6+0.3+0.1 = 1.0 ✓ and all ≥ 0 ✓. This is a valid distribution. "
        "Softmax always produces valid distributions."
    )


# ══════════════════════════════════════════════════════════════════════
# STATISTICS QUESTIONS
# ══════════════════════════════════════════════════════════════════════
elif section.startswith("📊"):
    st.markdown("## 📊 Statistics Questions")

    quiz_question(
        "s1", "stats",
        "Q1. Your model has Train R² = 0.98 but Test R² = 0.51. What is happening?",
        ["Underfitting", "Overfitting", "Good generalization", "Data leakage"],
        1,
        "Overfitting: the model memorized the training data (near-perfect train score) but "
        "fails to generalize to new data (poor test score). "
        "Fix: regularization, more data, simpler model, dropout."
    )

    quiz_question(
        "s2", "stats",
        "Q2. A dataset has mean=50 and median=30. This suggests the data is...",
        ["Normally distributed", "Right-skewed with high outliers pulling the mean up",
         "Left-skewed", "Perfectly balanced"],
        1,
        "When mean > median, the distribution is right-skewed — large outliers on the right pull the mean up. "
        "For example, wealth distribution: most people have modest income (median), but billionaires "
        "pull the average (mean) much higher."
    )

    quiz_question(
        "s3", "stats",
        "Q3. Before training a neural network, you should normalize features because...",
        ["It makes the data more beautiful",
         "Features on very different scales cause gradient descent to be slow and unbalanced",
         "Neural networks can't handle large numbers",
         "It prevents overfitting"],
        1,
        "If one feature is [0-1] and another is [0-1,000,000], gradients for the large feature "
        "will dominate, making learning unstable. Normalization ensures all features have equal influence "
        "on gradient updates (mean=0, std=1 per feature)."
    )

    quiz_question(
        "s4", "stats",
        "Q4. Two variables have correlation r = -0.92. This means...",
        ["They are unrelated",
         "When one goes up, the other tends to strongly go down",
         "One causes the other",
         "Both decrease together"],
        1,
        "r = -0.92 is a strong negative correlation: when one variable increases, the other tends "
        "to decrease (and vice versa). Strength: |r| close to 1 means strong. Sign: - means opposite direction. "
        "Important: correlation ≠ causation!"
    )

    quiz_question(
        "s5", "stats",
        "Q5. In a train/test split, why should you NEVER evaluate your model on training data?",
        ["It would be too slow",
         "Training data evaluation shows if the model memorized — not if it generalizes",
         "Training data is too small",
         "The model wasn't trained on it"],
        1,
        "A model that memorizes training data would score perfectly on it but fail on new data. "
        "The test set simulates real-world deployment where the model sees data it never trained on. "
        "The test score is the honest measure of real performance."
    )


# ══════════════════════════════════════════════════════════════════════
# AI INTEGRATION QUESTIONS
# ══════════════════════════════════════════════════════════════════════
elif section.startswith("🤖"):
    st.markdown("## 🤖 AI Integration Questions")
    st.markdown("*These test how the 4 math areas connect in real AI systems.*")

    quiz_question(
        "ai1", "calc",
        "Q1. What does PyTorch's `loss.backward()` compute?",
        ["The forward pass",
         "The gradients of the loss with respect to all model parameters",
         "The test set accuracy",
         "A new random initialization of weights"],
        1,
        "`loss.backward()` runs backpropagation: it applies the chain rule repeatedly to compute "
        "∂L/∂w for every weight w in the network. These gradients are then used by the optimizer "
        "(e.g., Adam) to update the weights."
    )

    quiz_question(
        "ai2", "linalg",
        "Q2. In a Transformer, what is the 'attention matrix'?",
        ["A matrix of model weights",
         "A probability matrix showing how much each token attends to every other token",
         "The embedding lookup table",
         "The final output layer weights"],
        1,
        "Attention matrix = softmax(Q·Kᵀ / √d_k). Shape: (seq_len × seq_len). "
        "Entry [i,j] = how much token i should attend to token j. "
        "It's a probability matrix (rows sum to 1 via softmax) computed using vector dot products."
    )

    quiz_question(
        "ai3", "prob",
        "Q3. An LLM generates text by...",
        ["Copying the most common sentences from training data",
         "Sampling from a probability distribution over the vocabulary at each step",
         "Picking the longest valid sentence",
         "Using integer rankings of words"],
        1,
        "At each step, the LLM: (1) computes logits for all ~50,000 vocabulary tokens, "
        "(2) applies softmax to get probabilities, (3) samples from this distribution. "
        "This is why LLMs are non-deterministic — the same prompt can produce different answers."
    )

    quiz_question(
        "ai4", "stats",
        "Q4. What is 'data drift' in AI production systems?",
        ["A bug in data loading",
         "The input data distribution changing over time from what the model was trained on",
         "Overfitting on test data",
         "Random errors in labels"],
        1,
        "Data drift: the real-world data distribution shifts after deployment. "
        "A fraud detection model trained on 2020 data may fail in 2024 because fraud patterns changed. "
        "Statistics (comparing distributions) is used to detect drift and trigger retraining."
    )

    quiz_question(
        "ai5", "linalg",
        "Q5. Why are GPUs so much better than CPUs for AI?",
        ["GPUs have faster clock speeds",
         "GPUs are designed for massive parallel matrix operations, which are the core of AI",
         "GPUs have more RAM",
         "CPUs can't handle floating point numbers"],
        1,
        "Neural networks are dominated by matrix multiplications. A modern GPU can do trillions "
        "of floating-point matrix operations per second (FLOPS) in parallel. "
        "CPUs are optimized for sequential logic. Linear algebra IS the neural network, "
        "so hardware optimized for matrices = hardware optimized for AI."
    )


# ══════════════════════════════════════════════════════════════════════
# VISUAL CHALLENGES
# ══════════════════════════════════════════════════════════════════════
elif section.startswith("🎮"):
    st.markdown("## 🎮 Visual Interpretation Challenges")
    st.markdown("Look at the visual, then answer the question.")

    # Challenge 1: Gradient descent
    st.markdown("### Challenge 1 — Gradient Descent Analysis")
    np.random.seed(42)
    xs_ch = np.linspace(-4, 4, 300)
    loss_surface = xs_ch**2 - 2*xs_ch + 1  # (x-1)²

    # GD path with bad LR
    path_bad = [3.0]
    x_b = 3.0
    for _ in range(8):
        x_b = x_b - 1.2 * 2 * (x_b - 1)
        x_b = np.clip(x_b, -5, 5)
        path_bad.append(x_b)

    path_good = [3.0]
    x_g = 3.0
    for _ in range(8):
        x_g = x_g - 0.2 * 2 * (x_g - 1)
        path_good.append(x_g)

    fig_ch1 = go.Figure()
    fig_ch1.add_trace(go.Scatter(x=xs_ch, y=loss_surface, mode="lines",
                                  line=dict(color="#6C63FF", width=3), name="Loss surface"))
    fig_ch1.add_trace(go.Scatter(
        x=path_bad, y=[(xi-1)**2 for xi in path_bad],
        mode="lines+markers", name="Path A",
        line=dict(color="#F72585", width=2), marker=dict(size=8),
    ))
    fig_ch1.add_trace(go.Scatter(
        x=path_good, y=[(xi-1)**2 for xi in path_good],
        mode="lines+markers", name="Path B",
        line=dict(color="#06D6A0", width=2), marker=dict(size=8),
    ))
    fig_ch1.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f0f6fc"), height=300, legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig_ch1.update_xaxes(showgrid=True, gridcolor="#1e2d45")
    fig_ch1.update_yaxes(showgrid=True, gridcolor="#1e2d45")
    st.plotly_chart(fig_ch1, use_container_width=True)

    quiz_question(
        "v1", "calc",
        "Looking at the chart: which path (A or B) has the better learning rate?",
        ["Path A (pink) — it's faster",
         "Path B (green) — it converges smoothly to minimum",
         "They perform the same",
         "Neither — both overshoot"],
        1,
        "Path B (green) has a good learning rate — smooth convergence to the minimum at x=1. "
        "Path A (pink) has too LARGE a learning rate — it overshoots the minimum and bounces back and forth, "
        "which can prevent convergence or cause the loss to explode."
    )

    st.markdown("---")

    # Challenge 2: Distribution
    st.markdown("### Challenge 2 — Distribution Comparison")
    np.random.seed(10)
    d1 = np.random.normal(0, 0.5, 500)   # narrow, confident
    d2 = np.random.normal(0, 2.5, 500)   # wide, uncertain

    fig_ch2 = go.Figure()
    fig_ch2.add_trace(go.Histogram(x=d1, nbinsx=40, histnorm="probability density",
                                    name="Model A output", marker_color="#48CAE4", opacity=0.7))
    fig_ch2.add_trace(go.Histogram(x=d2, nbinsx=40, histnorm="probability density",
                                    name="Model B output", marker_color="#F72585", opacity=0.7))
    fig_ch2.update_layout(
        barmode="overlay",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f0f6fc"), height=280, legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig_ch2.update_xaxes(showgrid=True, gridcolor="#1e2d45")
    fig_ch2.update_yaxes(showgrid=True, gridcolor="#1e2d45")
    st.plotly_chart(fig_ch2, use_container_width=True)

    quiz_question(
        "v2", "prob",
        "Both models predict the same class on average. Which model is more CONFIDENT?",
        ["Model A (blue, narrow distribution)",
         "Model B (red, wide distribution)",
         "They are equally confident",
         "Can't tell without accuracy scores"],
        0,
        "A narrow distribution (small σ) means most predictions are tightly clustered — high confidence. "
        "A wide distribution (large σ) means high variance — the model is uncertain. "
        "In Bayesian ML, we model this uncertainty explicitly using the full distribution, not just a point estimate."
    )

    st.markdown("---")

    # Challenge 3: Vectors
    st.markdown("### Challenge 3 — Vector Similarity")

    fig_ch3 = go.Figure()
    vectors = {
        "A": np.array([3, 3]),
        "B": np.array([3, -3]),
        "C": np.array([2.8, 3.2]),
    }
    colors_v = {"A": "#48CAE4", "B": "#F72585", "C": "#06D6A0"}
    for name, v in vectors.items():
        fig_ch3.add_annotation(x=v[0], y=v[1], ax=0, ay=0,
                                xref="x", yref="y", axref="x", ayref="y",
                                arrowhead=3, arrowwidth=3, arrowcolor=colors_v[name],
                                showarrow=True, text=f"  {name}")
    fig_ch3.add_shape(type="line", x0=-4, y0=0, x1=4, y1=0, line=dict(color="#555", width=1))
    fig_ch3.add_shape(type="line", x0=0, y0=-4, x1=0, y1=4, line=dict(color="#555", width=1))
    fig_ch3.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f0f6fc"), height=300,
        xaxis=dict(range=[-4.5, 4.5], showgrid=True, gridcolor="#1e2d45"),
        yaxis=dict(range=[-4.5, 4.5], showgrid=True, gridcolor="#1e2d45", scaleanchor="x"),
    )
    st.plotly_chart(fig_ch3, use_container_width=True)

    quiz_question(
        "v3", "linalg",
        "Which pair of vectors has the HIGHEST cosine similarity?",
        ["A and B", "A and C", "B and C"],
        1,
        "A=[3,3] and C=[2.8,3.2] point in almost identical directions (both northeast). "
        "Their cosine similarity ≈ 0.999. "
        "A and B point at 90° (A northeast, B southeast) — cosine sim ≈ 0. "
        "In AI, high cosine similarity = the items are semantically similar (like similar words or users)."
    )


# ══════════════════════════════════════════════════════════════════════
# CODE CHALLENGES
# ══════════════════════════════════════════════════════════════════════
elif section.startswith("💻"):
    st.markdown("## 💻 Code Challenges")
    st.markdown("Read the code, predict the output, then check your answer.")

    # Challenge 1
    st.markdown("### Code Challenge 1 — Gradient Descent Step")
    st.code("""
w = 4.0
learning_rate = 0.5
gradient = 2 * w   # derivative of w²

w_new = w - learning_rate * gradient
print(w_new)
""", language="python")

    quiz_question(
        "cc1", "calc",
        "What does this code print?",
        ["0.0", "2.0", "8.0", "-4.0"],
        0,
        "gradient = 2 * 4.0 = 8.0. "
        "w_new = 4.0 - 0.5 * 8.0 = 4.0 - 4.0 = 0.0. "
        "This is one step of gradient descent on f(w) = w², which has minimum at w=0!"
    )

    st.markdown("---")

    # Challenge 2
    st.markdown("### Code Challenge 2 — Dot Product")
    st.code("""
import numpy as np
a = np.array([1, 0, -1])
b = np.array([3, 4, 5])
result = np.dot(a, b)
print(result)
""", language="python")

    quiz_question(
        "cc2", "linalg",
        "What does this code print?",
        ["12", "-2", "0", "8"],
        1,
        "Dot product: 1×3 + 0×4 + (-1)×5 = 3 + 0 - 5 = -2. "
        "Negative dot product means the vectors have an obtuse angle between them (>90°) — "
        "in AI, this means they point in opposite-ish directions, i.e., they are dissimilar."
    )

    st.markdown("---")

    # Challenge 3
    st.markdown("### Code Challenge 3 — Softmax")
    st.code("""
import numpy as np

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

logits = np.array([1.0, 1.0, 1.0])
probs = softmax(logits)
print(probs[0].round(3))
""", language="python")

    quiz_question(
        "cc3", "prob",
        "What does this code print?",
        ["1.0", "0.5", "0.333", "0.0"],
        2,
        "All three logits are equal (1.0, 1.0, 1.0). After softmax, each class gets equal probability: 1/3 ≈ 0.333. "
        "This makes intuitive sense: if the model is equally 'excited' about all classes, it should be equally uncertain. "
        "Maximum entropy distribution."
    )

    st.markdown("---")

    # Challenge 4
    st.markdown("### Code Challenge 4 — Correlation")
    st.code("""
import numpy as np
x = np.array([1, 2, 3, 4, 5])
y = -2 * x + 10
r = np.corrcoef(x, y)[0, 1]
print(r)
""", language="python")

    quiz_question(
        "cc4", "stats",
        "What is the value of r?",
        ["1.0", "-1.0", "0.0", "-0.5"],
        1,
        "y = -2x + 10 is a perfect linear NEGATIVE relationship (as x increases, y decreases perfectly). "
        "Pearson correlation r = -1.0 for any perfect negative linear relationship. "
        "r = +1 for perfect positive, 0 for no linear relationship."
    )

    st.markdown("---")

    # Challenge 5
    st.markdown("### Code Challenge 5 — Matrix Shape")
    st.code("""
import numpy as np
X = np.random.randn(64, 784)    # batch of 64 images, 784 pixels each
W = np.random.randn(784, 128)   # weight matrix

output = X @ W
print(output.shape)
""", language="python")

    quiz_question(
        "cc5", "linalg",
        "What shape is `output`?",
        ["(784, 784)", "(64, 128)", "(128, 64)", "(784, 128)"],
        1,
        "(64 × 784) @ (784 × 128) = (64 × 128). "
        "Inner dimensions (784) must match. Output = (outer dim of first) × (outer dim of second). "
        "This represents 64 images each transformed from 784 pixels to 128 learned features — one neural network layer!"
    )


st.markdown("---")

# Final score display
total_answered = len(st.session_state.answered)
total_correct  = sum(1 for v in st.session_state.answered.values() if v)
if total_answered > 0:
    pct = int(total_correct / total_answered * 100)
    if pct >= 80:
        st.balloons()
        st.success(f"🎉 Excellent! {total_correct}/{total_answered} correct ({pct}%). You've got a strong grasp of AI math!")
    elif pct >= 60:
        st.info(f"👍 Good work! {total_correct}/{total_answered} correct ({pct}%). Review the sections where you struggled.")
    else:
        st.warning(f"💪 Keep studying! {total_correct}/{total_answered} correct ({pct}%). Revisit the concept sections and demos.")

st.markdown("""
---
<center><small>
💡 Tip: After getting a question wrong, go back to that section's "👁️ Visual" or "💻 Code" tab
to see the concept in action.
</small></center>
""", unsafe_allow_html=True)

# ── Navigation ────────────────────────────────────────────────────────────────
st.markdown("---")
nav1, nav2, nav3 = st.columns([1, 4, 1])
with nav1:
    st.page_link("pages/6_How_Together.py", label="← How Together")
with nav2:
    st.markdown("<center>Unsure about a term? Check the Glossary.</center>", unsafe_allow_html=True)
with nav3:
    st.page_link("pages/8_Glossary.py", label="Glossary →")
