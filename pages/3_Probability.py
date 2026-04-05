"""
Probability for AI Engineering
================================
Topics: randomness, distributions, Bernoulli, normal dist, sampling, conditional probability,
        expected value, softmax intuition, prediction confidence
"""

import streamlit as st
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from theme import apply_theme
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

st.set_page_config(page_title="Probability · AI Math Lab", page_icon="🎲", layout="wide")

apply_theme()



st.markdown('''
<div class="htb-title-purple">&gt;_ Probability for AI Engineering<span class="cursor" style="color:#bd93f9;">█</span></div>
<div style="color:#6e7c96;font-family:'JetBrains Mono',monospace;font-size:0.82rem;margin-top:0.3rem;">
// AI models do not say yes/no — they say "87% confident". That is probability.
</div>
''', unsafe_allow_html=True)
st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 1: PROBABILITY BASICS & SIMULATION
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 1 — Probability Basics: What Does Random Mean?")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use", "🎮 Try It"]
)

with tab1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What Is Probability?

        Probability is a number between 0 and 1 that measures **how likely something is**.

        - `0.0` = impossible (never happens)
        - `0.5` = equal chance either way (coin flip)
        - `1.0` = certain (always happens)

        ---
        ### The Frequentist View (Most Intuitive)

        > *"If you repeat this experiment many times, probability = fraction of times the event happens."*

        Flip a fair coin 1000 times → about 500 heads → P(heads) ≈ 0.5

        ---
        ### Key Rules

        **Rule 1: Probabilities must sum to 1**
        ```
        P(heads) + P(tails) = 0.5 + 0.5 = 1.0
        P(cat) + P(dog) + P(bird) = 0.7 + 0.2 + 0.1 = 1.0
        ```

        **Rule 2: Complement**
        ```
        P(NOT event) = 1 - P(event)
        ```

        **Rule 3: Independent events multiply**
        ```
        P(heads AND heads) = 0.5 × 0.5 = 0.25
        ```

        **Conditional Probability:**
        ```
        P(A | B) = "probability of A given B happened"
        ```

        This is everywhere in AI — "given this email content, what's P(spam)?"

        ---
        ### Expected Value

        The **average outcome** if you repeated the experiment many times.

        Roll a die: E[X] = (1+2+3+4+5+6)/6 = **3.5**

        This is the long-run average, not any single outcome.
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Probability Vocabulary</b><br/><br/>
        🎯 <b>Event</b><br/>
        Something that might happen<br/><br/>
        📊 <b>P(event)</b><br/>
        Number from 0 to 1<br/><br/>
        🔀 <b>Random variable</b><br/>
        Variable whose value is random<br/><br/>
        📈 <b>Distribution</b><br/>
        All probabilities for all outcomes<br/><br/>
        🔗 <b>Conditional P(A|B)</b><br/>
        Probability of A given B is true<br/><br/>
        📉 <b>Independence</b><br/>
        One event doesn't affect the other
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="htb-insight">
        🎯 <b>AI Connection:</b><br/>
        Softmax output = valid probability distribution<br/>
        [0.82, 0.14, 0.04] → P(cat), P(dog), P(fox)<br/><br/>
        Sums to 1.0 ✓<br/>
        All ≥ 0 ✓<br/>
        This is a probability distribution!
        </div>
        """, unsafe_allow_html=True)

with tab2:
    st.markdown("### Simulation: Law of Large Numbers")
    st.markdown("Watch how observed probability converges to true probability as sample size grows.")

    col_ctrl, col_viz = st.columns([1, 2])
    with col_ctrl:
        true_p = st.slider("True probability of success:", 0.01, 0.99, 0.6, 0.01, key="p_true")
        n_trials = st.select_slider("Number of trials:", [10, 50, 100, 500, 1000, 5000, 10000], value=1000, key="n_trials")
        seed = st.number_input("Random seed (for reproducibility):", 0, 999, 42, key="p_seed")

    np.random.seed(int(seed))
    results = np.random.random(n_trials) < true_p  # True = success
    cumulative_p = np.cumsum(results) / np.arange(1, n_trials + 1)

    with col_viz:
        fig_lln = go.Figure()
        fig_lln.add_trace(go.Scatter(
            x=list(range(1, n_trials + 1)),
            y=cumulative_p,
            mode="lines", name="Observed P",
            line=dict(color="#bd93f9", width=2),
        ))
        fig_lln.add_hline(y=true_p, line_dash="dash", line_color="#FFB703",
                           annotation_text=f"True P = {true_p}", annotation_position="top right")
        fig_lln.update_layout(
            title="Cumulative Observed Probability vs. True Probability",
            xaxis_title="Number of trials", yaxis_title="Observed probability",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=350,
            xaxis=dict(showgrid=True, gridcolor="#1e2d45"),
            yaxis=dict(showgrid=True, gridcolor="#1e2d45", range=[0, 1]),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_lln, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("True P", f"{true_p:.2f}")
    m2.metric("Observed P", f"{cumulative_p[-1]:.4f}")
    m3.metric("Error", f"{abs(cumulative_p[-1] - true_p):.4f}", delta_color="inverse")

    st.success("🔑 **Law of Large Numbers**: With enough data, observed frequency ≈ true probability. AI models need lots of data for the same reason!")

with tab3:
    st.code("""
import numpy as np

# ── Basic probability simulation ──────────────────────────────────────
np.random.seed(42)

# Flip a biased coin: P(heads) = 0.7
def flip_coin(p_heads=0.7):
    return np.random.random() < p_heads   # True = heads

# Simulate many flips
n = 10000
results = [flip_coin(0.7) for _ in range(n)]
observed_p = sum(results) / n
print(f"Observed P(heads) = {observed_p:.4f}")   # ≈ 0.7

# ── Vectorized (much faster) ──────────────────────────────────────────
results = np.random.random(n) < 0.7       # Whole array at once
print(f"Heads: {results.sum()} / {n}")

# ── Conditional probability example ──────────────────────────────────
# P(spam | contains "buy") — Naive Bayes style
P_spam = 0.3               # 30% of emails are spam
P_buy_given_spam = 0.8     # 80% of spam contains "buy"
P_buy_given_ham  = 0.1     # 10% of legit emails contain "buy"
P_buy = P_buy_given_spam * P_spam + P_buy_given_ham * (1 - P_spam)

# Bayes' theorem: P(spam | buy) = P(buy | spam) * P(spam) / P(buy)
P_spam_given_buy = (P_buy_given_spam * P_spam) / P_buy
print(f"P(spam given 'buy') = {P_spam_given_buy:.3f}")   # ≈ 0.774

# ── Expected value ────────────────────────────────────────────────────
# Die roll: E[X] = sum of value × probability
values = np.arange(1, 7)
probs  = np.ones(6) / 6       # Uniform: each face = 1/6
E_X = np.sum(values * probs)
print(f"E[die roll] = {E_X:.2f}")   # 3.5

# Verify by simulation
rolls = np.random.randint(1, 7, size=100_000)
print(f"Simulated average: {rolls.mean():.3f}")   # ≈ 3.5
""", language="python")

with tab4:
    st.markdown("""
    <div class="htb-ai-box">
    🤖 <b>Every AI classification model outputs a probability distribution.</b>
    The model doesn't say "this is a cat" — it says "87% cat, 10% dog, 3% fox".
    Understanding probability means understanding what these numbers mean and how to use them.
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        **Probability in AI Systems:**

        | System | Probability Used |
        |--------|-----------------|
        | **Email classifier** | P(spam given email content) |
        | **Image classifier** | P(cat), P(dog), P(bird) |
        | **LLM (ChatGPT)** | P(next token given previous tokens) |
        | **Medical AI** | P(disease given symptoms) |
        | **Recommendation** | P(user likes item) |
        | **Speech recognition** | P(word sequence given audio) |
        | **Anomaly detection** | P(transaction is fraud) |
        """)
    with c2:
        st.markdown("""
        **Softmax: Turning Numbers into Probabilities**

        Neural networks output raw "logits" — any real numbers.
        **Softmax** converts them to probabilities:

        ```python
        import numpy as np

        logits = np.array([2.1, 0.8, -0.5])   # raw model output
        # "cat", "dog", "fox" — not probabilities yet!

        def softmax(x):
            e_x = np.exp(x - x.max())   # subtract max for stability
            return e_x / e_x.sum()

        probs = softmax(logits)
        print(probs)  # [0.72, 0.22, 0.06]
        # Now: 72% cat, 22% dog, 6% fox ✓
        # Sums to 1.0 ✓
        ```

        **Why exponentiation?** It makes all values positive and
        amplifies differences — the winning class gets a bigger share.
        """)

with tab5:
    st.markdown("### 🎮 Probability Simulator")

    sim_type = st.radio("Choose simulation:", [
        "Coin Flip",
        "Dice Roll",
        "Custom Event"
    ], horizontal=True, key="sim_type")

    col_s1, col_s2 = st.columns([1, 2])
    with col_s1:
        if sim_type == "Coin Flip":
            p_sim = st.slider("P(heads):", 0.01, 0.99, 0.5, 0.01, key="sim_p_coin")
            values_sim = [1, 0]
            probs_sim  = [p_sim, 1 - p_sim]
            labels = ["Heads", "Tails"]
        elif sim_type == "Dice Roll":
            bias = st.slider("Bias towards 6 (0=fair, 1=always 6):", 0.0, 1.0, 0.0, 0.05, key="sim_dice_bias")
            base_p = (1 - bias) / 6
            probs_sim = [base_p] * 5 + [base_p + bias]
            probs_sim = np.array(probs_sim) / sum(probs_sim)
            values_sim = [1, 2, 3, 4, 5, 6]
            labels = [str(v) for v in values_sim]
            p_sim = probs_sim[0]
        else:
            p_sim = st.slider("P(success):", 0.01, 0.99, 0.3, 0.01, key="sim_p_custom")
            values_sim = [1, 0]
            probs_sim  = [p_sim, 1 - p_sim]
            labels = ["Success", "Failure"]

        n_sim = st.select_slider("Trials:", [10, 50, 100, 500, 1000, 5000], value=500, key="sim_n")

    np.random.seed(0)
    if sim_type == "Dice Roll":
        outcomes = np.random.choice(values_sim, size=n_sim, p=probs_sim)
    else:
        outcomes = np.random.choice(values_sim, size=n_sim, p=probs_sim)

    counts = {v: (outcomes == v).sum() for v in values_sim}
    obs_probs = {v: counts[v] / n_sim for v in values_sim}

    with col_s2:
        fig_sim = go.Figure()
        xs = [str(l) for l in labels]
        fig_sim.add_trace(go.Bar(
            x=xs, y=list(probs_sim), name="True probability",
            marker_color="#9fef00", opacity=0.7,
        ))
        fig_sim.add_trace(go.Bar(
            x=xs, y=[obs_probs[v] for v in values_sim], name="Observed frequency",
            marker_color="#bd93f9", opacity=0.9,
        ))
        fig_sim.update_layout(
            barmode="group", title=f"True vs Observed Probabilities ({n_sim} trials)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=320,
            xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#1e2d45"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_sim, use_container_width=True)

    st.info(f"**Expected value**: {np.mean(outcomes):.3f} | **Observed outcomes**: {dict(counts)}")


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 2: DISTRIBUTIONS
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 2 — Probability Distributions")
st.markdown("*How probabilities are spread across all possible outcomes*")

tab_d1, tab_d2, tab_d3, tab_d4, tab_d5 = st.tabs(
    ["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use", "🎮 Try It"]
)

with tab_d1:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### What Is a Distribution?

        A **probability distribution** tells us:
        > *For each possible outcome, what's the probability of that outcome?*

        ---
        ### Three Important Distributions in AI

        **1. Bernoulli Distribution**
        - Two outcomes: success (p) or failure (1-p)
        - Example: spam or not, fraud or not, click or not
        - Used in: binary classification, logistic regression

        **2. Normal (Gaussian) Distribution** 🔔
        - The famous bell curve
        - Defined by mean (μ) and standard deviation (σ)
        - ~68% of data within 1σ, ~95% within 2σ, ~99.7% within 3σ
        - Example: height, weight, sensor noise, model errors
        - Used in: data modeling, weight initialization, noise modeling

        **3. Categorical / Softmax Distribution**
        - Multiple outcomes with different probabilities
        - Must sum to 1.0
        - Example: class probabilities from a classifier
        - Used in: all classification heads of neural networks

        ---
        ### Why Normal Distribution Everywhere?

        **Central Limit Theorem:** Average of many independent random things → Normal distribution.

        This is why noise is Gaussian, errors are Gaussian, weight initialization is Gaussian.
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Normal Distribution Parameters</b><br/><br/>
        📍 <b>Mean (μ)</b><br/>
        Center of the bell<br/>
        Where most values cluster<br/><br/>
        📏 <b>Std Deviation (σ)</b><br/>
        Width of the bell<br/>
        Larger σ = more spread out = more uncertain<br/><br/>
        ⬜ <b>Variance (σ²)</b><br/>
        Spread squared<br/><br/>
        📐 <b>68-95-99.7 Rule:</b><br/>
        Within 1σ: 68% of data<br/>
        Within 2σ: 95% of data<br/>
        Within 3σ: 99.7% of data
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="htb-insight">
        💡 <b>Intuition:</b><br/>
        Small σ = model is confident (narrow bell)<br/>
        Large σ = model is uncertain (wide bell)<br/><br/>
        In Bayesian AI, we model BOTH the prediction
        AND the uncertainty — using distributions, not just point estimates.
        </div>
        """, unsafe_allow_html=True)

with tab_d2:
    st.markdown("### Interactive Distribution Explorer")

    dist_type = st.selectbox("Distribution type:", ["Normal", "Bernoulli", "Binomial", "Uniform"], key="dist_type")

    col_ctrl, col_viz = st.columns([1, 2])
    with col_ctrl:
        if dist_type == "Normal":
            mu    = st.slider("Mean (μ):", -5.0, 5.0, 0.0, 0.1, key="norm_mu")
            sigma = st.slider("Std deviation (σ):", 0.1, 5.0, 1.0, 0.1, key="norm_sigma")
            n_samples = st.slider("Sample size:", 100, 5000, 1000, 100, key="norm_n")
            np.random.seed(42)
            samples = np.random.normal(mu, sigma, n_samples)
        elif dist_type == "Bernoulli":
            p_bern = st.slider("P(success):", 0.01, 0.99, 0.5, 0.01, key="bern_p")
            n_samples = st.slider("Sample size:", 10, 1000, 200, 10, key="bern_n")
            np.random.seed(42)
            samples = np.random.binomial(1, p_bern, n_samples)
        elif dist_type == "Binomial":
            n_binom = st.slider("n (trials):", 1, 50, 10, 1, key="binom_n_trials")
            p_binom = st.slider("P(success):", 0.01, 0.99, 0.5, 0.01, key="binom_p")
            n_samples = st.slider("Sample size:", 100, 5000, 1000, 100, key="binom_samples")
            np.random.seed(42)
            samples = np.random.binomial(n_binom, p_binom, n_samples)
        else:  # Uniform
            low  = st.slider("Low:", -10.0, 0.0, 0.0, 0.5, key="unif_low")
            high = st.slider("High:", 0.0, 10.0, 1.0, 0.5, key="unif_high")
            n_samples = st.slider("Sample size:", 100, 5000, 1000, 100, key="unif_n")
            np.random.seed(42)
            samples = np.random.uniform(low, high, n_samples)

        st.markdown(f"""
        <div class="htb-card">
        <b>Sample Statistics:</b><br/>
        Mean: {samples.mean():.3f}<br/>
        Std Dev: {samples.std():.3f}<br/>
        Min: {samples.min():.3f}<br/>
        Max: {samples.max():.3f}
        </div>
        """, unsafe_allow_html=True)

    with col_viz:
        fig_dist = go.Figure()

        if dist_type == "Normal":
            # Histogram
            fig_dist.add_trace(go.Histogram(
                x=samples, histnorm="probability density", nbinsx=50,
                name="Samples", marker_color="#bd93f9", opacity=0.7,
            ))
            # True PDF overlay
            x_pdf = np.linspace(samples.min() - 0.5, samples.max() + 0.5, 200)
            y_pdf = stats.norm.pdf(x_pdf, mu, sigma)
            fig_dist.add_trace(go.Scatter(
                x=x_pdf, y=y_pdf, mode="lines", name="True PDF",
                line=dict(color="#FFB703", width=3),
            ))
            # Shade ±1σ and ±2σ
            for k, color, label in [(1, "rgba(108,99,255,0.2)", "±1σ (68%)"), (2, "rgba(72,202,228,0.13)", "±2σ (95%)")]:
                fig_dist.add_vrect(x0=mu-k*sigma, x1=mu+k*sigma, fillcolor=color,
                                   line_width=0, annotation_text=label)

        elif dist_type in ["Bernoulli", "Binomial"]:
            vals, cnts = np.unique(samples, return_counts=True)
            fig_dist.add_trace(go.Bar(
                x=vals, y=cnts/len(samples), name="Observed P",
                marker_color="#bd93f9",
            ))
        else:
            fig_dist.add_trace(go.Histogram(
                x=samples, histnorm="probability density", nbinsx=40,
                name="Samples", marker_color="#bd93f9", opacity=0.7,
            ))

        fig_dist.update_layout(
            title=f"{dist_type} Distribution (n={n_samples})",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=370,
            xaxis=dict(showgrid=True, gridcolor="#1e2d45"),
            yaxis=dict(showgrid=True, gridcolor="#1e2d45"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

with tab_d3:
    st.code("""
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# ── Normal distribution ───────────────────────────────────────────────
mu, sigma = 0, 1          # Standard normal
samples = np.random.normal(mu, sigma, 10000)

print(f"Mean: {samples.mean():.3f}")   # ≈ 0
print(f"Std:  {samples.std():.3f}")    # ≈ 1

# What fraction falls within ±2 standard deviations?
within_2sigma = np.mean(np.abs(samples - mu) < 2 * sigma)
print(f"Within 2σ: {within_2sigma:.3f}")   # ≈ 0.954 (95.4%)

# ── Softmax (categorical distribution) ───────────────────────────────
def softmax(logits):
    e = np.exp(logits - logits.max())   # subtract max for numerical stability
    return e / e.sum()

# Raw neural network output (logits)
logits = np.array([3.2, 1.1, -0.5, 0.2])
probs = softmax(logits)
classes = ["cat", "dog", "fox", "rabbit"]

for c, p in zip(classes, probs):
    bar = "█" * int(p * 30)
    print(f"{c:8s}: {p:.3f} {bar}")

# cat    : 0.812 ████████████████████████
# dog    : 0.110 ███
# fox    : 0.022 ▌
# rabbit : 0.057 █

# ── Sampling for LLM text generation ─────────────────────────────────
# LLM outputs probabilities for next token — we sample from this!
next_token_probs = softmax(np.array([2.0, 1.5, 0.8, 0.3]))
tokens = ["the", "a", "my", "their"]

# "Temperature" controls randomness:
def sample_with_temperature(logits, temperature=1.0):
    scaled = logits / temperature          # lower T = more confident
    probs = softmax(scaled)
    return np.random.choice(len(probs), p=probs)

logits = np.array([2.0, 1.5, 0.8, 0.3])
print("T=0.5 (focused):", tokens[sample_with_temperature(logits, 0.5)])
print("T=1.0 (normal):", tokens[sample_with_temperature(logits, 1.0)])
print("T=2.0 (creative):", tokens[sample_with_temperature(logits, 2.0)])
""", language="python")

with tab_d4:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        **Where Distributions Appear in AI:**

        | Distribution | AI Use Case |
        |-------------|-------------|
        | **Normal** | Weight initialization (Kaiming, Xavier) |
        | **Normal** | Modeling noise in data |
        | **Bernoulli** | Binary classification (spam/not spam) |
        | **Categorical** | Multi-class classification (softmax) |
        | **Multinomial** | Language modeling (next token) |
        | **Gaussian** | Variational Autoencoders (VAE) |
        | **Any dist.** | Monte Carlo simulation for uncertainty |
        """)
    with c2:
        st.markdown("""
        **Temperature in LLMs:**

        When GPT generates text, it samples from a probability distribution over the vocabulary.
        The **temperature** parameter controls how "peaked" vs "flat" that distribution is:

        - **T < 1** → sharper distribution → more deterministic, repetitive
        - **T = 1** → normal sampling
        - **T > 1** → flatter distribution → more random, "creative"

        This is pure probability in action. You're not changing what the model knows —
        you're changing how it samples from its probability distribution.

        "ChatGPT temperature" = the σ of the softmax output distribution.
        """)

with tab_d5:
    st.markdown("### 🎮 Softmax Temperature Lab")
    st.markdown("See how temperature changes an AI model's output probabilities — just like in real LLMs!")

    col_l, col_r = st.columns([1, 2])
    with col_l:
        st.markdown("**Model logits (raw scores):**")
        l1 = st.slider("Logit 'the':",   -3.0, 5.0, 3.0, 0.1, key="sm_l1")
        l2 = st.slider("Logit 'a':",     -3.0, 5.0, 2.0, 0.1, key="sm_l2")
        l3 = st.slider("Logit 'my':",    -3.0, 5.0, 0.5, 0.1, key="sm_l3")
        l4 = st.slider("Logit 'their':", -3.0, 5.0, -0.5, 0.1, key="sm_l4")
        temp = st.slider("Temperature:", 0.1, 3.0, 1.0, 0.1, key="sm_temp")

        logits_sm = np.array([l1, l2, l3, l4])
        tokens_sm = ["the", "a", "my", "their"]
        colors_sm = ["#6C63FF", "#48CAE4", "#F72585", "#06D6A0"]

        def softmax_t(logits, T):
            e = np.exp((logits - logits.max()) / T)
            return e / e.sum()

        probs_sm = softmax_t(logits_sm, temp)
        st.markdown(f"**Entropy**: {-np.sum(probs_sm * np.log(probs_sm + 1e-9)):.3f} bits")
        st.caption("Higher entropy = more uniform = more uncertain/creative")

    with col_r:
        fig_sm = go.Figure()
        fig_sm.add_trace(go.Bar(
            x=tokens_sm, y=probs_sm,
            marker_color=colors_sm,
            text=[f"{p:.3f}" for p in probs_sm],
            textposition="outside",
        ))
        fig_sm.update_layout(
            title=f"Token Probabilities at Temperature = {temp}",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=330,
            yaxis=dict(showgrid=True, gridcolor="#1e2d45", range=[0, 1]),
            xaxis=dict(showgrid=False),
        )
        st.plotly_chart(fig_sm, use_container_width=True)

        if temp < 0.5:
            st.info("🔒 Very low temperature: model almost always picks 'the'. Predictable but boring.")
        elif temp > 2.0:
            st.warning("🎲 Very high temperature: almost equal probabilities. Very random, often incoherent.")
        else:
            st.success("⚖️ Balanced temperature: favors high-logit tokens but allows variety.")


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 3: INDEPENDENCE
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 3 — Independence: When Events Don't Affect Each Other")

tab_i1, tab_i2, tab_i3 = st.tabs(["📖 Concept", "👁️ Visual", "🎮 Try It"])

with tab_i1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What Is Independence?

        Two events A and B are **independent** if knowing A happened gives you
        zero information about whether B happened.

        **The test:** P(A and B) = P(A) × P(B)

        If this holds → independent. If not → dependent (related).

        ---
        ### Examples

        **Independent:**
        - Flipping coin 1 and coin 2 (separate coins)
        - Height of a random person and today's stock price
        - Output of two different random number generators

        **NOT Independent (Dependent):**
        - Studying hard → higher exam score (obviously related)
        - Drawing card 1 and card 2 without replacement (deck changes)
        - Weather today and umbrella sales today

        ---
        ### Why Independence Matters in AI

        **Naive Bayes** assumes features are independent given the class label.
        This "naive" assumption makes the math tractable:

        ```
        P(spam | word1, word2, word3)
        = P(word1|spam) × P(word2|spam) × P(word3|spam) × P(spam) / P(words)
        ```

        It ignores correlations between words — naive but surprisingly powerful.
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Independence Rule:</b><br/><br/>
        If A ⊥ B (independent):<br/>
        P(A ∩ B) = P(A) × P(B)<br/><br/>
        P(A | B) = P(A)<br/>
        (knowing B gives no info about A)<br/><br/>
        <b>Conditional Independence:</b><br/>
        A ⊥ B | C<br/>
        "A and B are independent given C"<br/><br/>
        Used in: Naive Bayes, Bayesian networks,<br/>
        graphical models, causal inference
        </div>
        """, unsafe_allow_html=True)

with tab_i2:
    st.markdown("### Visualize: Independent vs Dependent Events")

    col_ctrl, col_viz = st.columns([1, 2])
    with col_ctrl:
        dep_strength = st.slider("Dependence strength:", 0.0, 1.0, 0.0, 0.05,
                                  key="dep_strength",
                                  help="0 = fully independent, 1 = fully dependent")
        n_ind = st.slider("Sample size:", 200, 5000, 1000, 100, key="ind_n")

    np.random.seed(42)
    x_base = np.random.random(n_ind)
    if dep_strength == 0:
        y_base = np.random.random(n_ind)
        title_dep = "Independent (r ≈ 0)"
    else:
        noise_level = 1 - dep_strength
        y_base = dep_strength * x_base + noise_level * np.random.random(n_ind)
        title_dep = f"Dependent (strength={dep_strength:.2f})"

    A_events = x_base > 0.5
    B_events = y_base > 0.5
    pA = A_events.mean()
    pB = B_events.mean()
    pAB = (A_events & B_events).mean()
    expected_if_indep = pA * pB

    with col_viz:
        fig_ind = go.Figure()
        colors_ab = np.where(A_events & B_events, "#06D6A0",
                    np.where(A_events, "#48CAE4",
                    np.where(B_events, "#F72585", "#555555")))
        fig_ind.add_trace(go.Scatter(x=x_base, y=y_base, mode="markers",
                                      marker=dict(color=list(colors_ab), size=4, opacity=0.6),
                                      name="Points"))
        fig_ind.add_vline(x=0.5, line_color="white", line_dash="dash", line_width=1)
        fig_ind.add_hline(y=0.5, line_color="white", line_dash="dash", line_width=1)
        fig_ind.add_annotation(x=0.75, y=0.75, text="A and B", showarrow=False,
                                font=dict(color="#06D6A0", size=12))
        fig_ind.add_annotation(x=0.75, y=0.25, text="A only", showarrow=False,
                                font=dict(color="#00b4d8", size=12))
        fig_ind.add_annotation(x=0.25, y=0.75, text="B only", showarrow=False,
                                font=dict(color="#bd93f9", size=12))
        fig_ind.update_layout(
            title=f"{title_dep}",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=340, showlegend=False,
            xaxis=dict(showgrid=True, gridcolor="#1e2d45", title="Event A value"),
            yaxis=dict(showgrid=True, gridcolor="#1e2d45", title="Event B value"),
        )
        st.plotly_chart(fig_ind, use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("P(A)", f"{pA:.3f}")
    m2.metric("P(B)", f"{pB:.3f}")
    m3.metric("P(A and B) observed", f"{pAB:.3f}")
    m4.metric("P(A)×P(B) if indep", f"{expected_if_indep:.3f}")

    diff = abs(pAB - expected_if_indep)
    if diff < 0.02:
        st.success(f"✅ These events are approximately INDEPENDENT — P(A∩B) ≈ P(A)×P(B) (diff={diff:.4f})")
    else:
        st.warning(f"⚠️ These events are DEPENDENT — P(A∩B) = {pAB:.3f} ≠ P(A)×P(B) = {expected_if_indep:.3f} (diff={diff:.4f})")

with tab_i3:
    st.markdown("### 🎮 Build Intuition: Independence Test")
    st.markdown("**Scenario: Are study hours and exam score independent?**")
    study_dep = st.slider("How much study affects score:", 0.0, 1.0, 0.8, 0.05, key="study_dep")
    np.random.seed(10)
    hours = np.random.uniform(0, 10, 500)
    score = study_dep * hours * 10 + (1-study_dep) * np.random.uniform(0, 100, 500)
    score = np.clip(score, 0, 100)
    r = np.corrcoef(hours, score)[0,1]
    pAB_study = ((hours > 5) & (score > 60)).mean()
    pA_study  = (hours > 5).mean()
    pB_study  = (score > 60).mean()
    st.metric("Correlation r", f"{r:.3f}")
    m1, m2, m3 = st.columns(3)
    m1.metric("P(A∩B) observed", f"{pAB_study:.3f}")
    m2.metric("P(A)×P(B)", f"{pA_study*pB_study:.3f}")
    m3.metric("Difference", f"{abs(pAB_study - pA_study*pB_study):.3f}")
    if study_dep > 0.3:
        st.error("❌ NOT independent — study hours and score are correlated. Naive Bayes would make a wrong assumption here!")
    else:
        st.success("✅ Near independent — the study effect is negligible in this scenario.")


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 4: CONDITIONAL PROBABILITY & BAYES
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 4 — Conditional Probability & Bayes' Theorem")
st.markdown("*The math behind spam filters, medical diagnosis, and LLM next-token prediction*")

tab_c1, tab_c2, tab_c3, tab_c4, tab_c5 = st.tabs(
    ["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use", "🎮 Try It"]
)

with tab_c1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### Conditional Probability

        **P(A | B)** = "probability of A, given that B already happened"

        This is different from P(A)! Knowing B changes everything.

        **Example:**
        - P(rain tomorrow) = 0.3 (just based on season)
        - P(rain tomorrow | clouds today) = 0.7 (knowing clouds, much more likely)

        The extra information (clouds) **updates** our probability.

        ---
        ### Bayes' Theorem

        How do we go from P(evidence | cause) to P(cause | evidence)?

        ```
        P(cause | evidence) = P(evidence | cause) × P(cause)
                               ────────────────────────────────
                                        P(evidence)
        ```

        - **Prior** P(cause): what we believed before
        - **Likelihood** P(evidence | cause): how likely is this evidence given the cause
        - **Posterior** P(cause | evidence): updated belief after seeing evidence

        ---
        ### Spam Filter Example

        ```
        Prior:     P(spam) = 0.3       (30% of emails are spam)
        Likelihood: P("buy" | spam) = 0.8
        Posterior:  P(spam | "buy") = ?

        = 0.8 × 0.3 / P("buy") ≈ 0.77
        ```

        Seeing "buy" updates spam probability from 30% → 77%.
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Bayes' Theorem:</b><br/><br/>
        P(A|B) = P(B|A) × P(A) / P(B)<br/><br/>
        <b>The 3 terms:</b><br/>
        📌 <b>Prior</b> — before seeing evidence<br/>
        🔍 <b>Likelihood</b> — how likely evidence under hypothesis<br/>
        📊 <b>Posterior</b> — after seeing evidence<br/><br/>
        <b>Used in:</b><br/>
        • Spam filters (Naive Bayes)<br/>
        • Medical diagnosis<br/>
        • LLM next-word prediction<br/>
        • Bayesian neural networks<br/>
        • A/B testing analysis
        </div>
        """, unsafe_allow_html=True)

with tab_c2:
    st.markdown("### Interactive Bayes' Theorem Calculator")

    scenario = st.selectbox("Choose scenario:", [
        "Spam filter",
        "Medical test",
        "Fraud detection",
    ], key="bayes_scenario")

    if scenario == "Spam filter":
        prior_label = "P(spam) — base spam rate"
        likel_label = "P(word | spam) — word in spam"
        falsp_label = "P(word | ham) — word in legit mail"
        prior_def, likel_def, falsp_def = 0.30, 0.80, 0.10
    elif scenario == "Medical test":
        prior_label = "P(disease) — disease prevalence"
        likel_label = "P(+ | disease) — test sensitivity"
        falsp_label = "P(+ | healthy) — false positive rate"
        prior_def, likel_def, falsp_def = 0.01, 0.95, 0.10
    else:
        prior_label = "P(fraud) — base fraud rate"
        likel_label = "P(flag | fraud) — detection rate"
        falsp_label = "P(flag | legit) — false alarm rate"
        prior_def, likel_def, falsp_def = 0.002, 0.90, 0.05

    col_sl, col_res = st.columns([1, 1])
    with col_sl:
        prior = st.slider(prior_label, 0.001, 0.99, prior_def, 0.001, format="%.3f", key="bayes_prior")
        likel = st.slider(likel_label, 0.01, 1.0, likel_def, 0.01, key="bayes_likel")
        falsp = st.slider(falsp_label, 0.001, 0.5, falsp_def, 0.001, key="bayes_falsp")

    p_evidence = likel * prior + falsp * (1 - prior)
    posterior  = (likel * prior) / (p_evidence + 1e-12)

    with col_res:
        fig_bayes = go.Figure()
        fig_bayes.add_trace(go.Bar(
            x=["Prior P(cause)", "Posterior P(cause|evidence)"],
            y=[prior, posterior],
            marker_color=["#6C63FF", "#06D6A0"],
            text=[f"{prior:.3f}", f"{posterior:.3f}"],
            textposition="outside",
        ))
        fig_bayes.add_hline(y=0.5, line_color="#FFB703", line_dash="dash",
                             annotation_text="50% threshold")
        fig_bayes.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=280, yaxis=dict(range=[0, 1.1]),
        )
        st.plotly_chart(fig_bayes, use_container_width=True)

    st.markdown(f"""
    **Calculation:**
    - P(evidence) = {likel:.3f} × {prior:.3f} + {falsp:.3f} × {1-prior:.3f} = **{p_evidence:.4f}**
    - P(cause | evidence) = ({likel:.3f} × {prior:.3f}) / {p_evidence:.4f} = **{posterior:.4f}**
    """)

    delta = posterior - prior
    if abs(delta) < 0.05:
        st.info(f"Evidence barely changes the probability ({prior:.3f} → {posterior:.3f}). Weak evidence or base rate dominates.")
    elif delta > 0:
        st.warning(f"Evidence strongly updates probability upward: {prior:.3f} → {posterior:.3f} (+{delta:.3f})")
    else:
        st.success(f"Evidence updates probability downward: {prior:.3f} → {posterior:.3f} ({delta:.3f})")

    if scenario == "Medical test" and prior < 0.02 and likel > 0.9:
        st.error("""
        ⚠️ **Base rate neglect:** Even with 95% sensitivity, a positive test for a rare disease
        (1% prevalence) only gives ~9% true probability of having the disease!
        This is why population screening with imperfect tests is so tricky.
        """)

with tab_c3:
    st.code("""
import numpy as np

# ── Bayes' Theorem from scratch ───────────────────────────────────────
def bayes_update(prior, likelihood, false_positive_rate):
    '''
    prior: P(cause)
    likelihood: P(evidence | cause is TRUE)
    false_positive_rate: P(evidence | cause is FALSE)
    Returns: posterior P(cause | evidence)
    '''
    p_evidence = likelihood * prior + false_positive_rate * (1 - prior)
    posterior  = (likelihood * prior) / p_evidence
    return posterior, p_evidence

# Spam filter example
prior, likelihood, fpr = 0.30, 0.80, 0.10
posterior, p_ev = bayes_update(prior, likelihood, fpr)
print(f"P(spam | 'buy') = {posterior:.3f}")  # 0.774

# Sequential updates: multiple words
prior = 0.30
words = [("buy",   0.80, 0.10),
         ("free",  0.90, 0.05),
         ("click", 0.70, 0.15)]

print("\\nSequential Bayesian updates:")
print(f"Prior: {prior:.3f}")
for word, lik, fpr in words:
    prior, _ = bayes_update(prior, lik, fpr)
    print(f"After '{word}': P(spam) = {prior:.3f}")

# Medical test: why base rate matters
print("\\n--- Medical Test ---")
for prevalence in [0.001, 0.01, 0.10, 0.30]:
    post, _ = bayes_update(prevalence, 0.95, 0.10)
    print(f"  Prevalence={prevalence:.3f}: P(disease | positive) = {post:.3f}")
# Key insight: low prevalence → most positives are false positives!
""", language="python")

with tab_c4:
    st.markdown("""
    **Bayes' Theorem in Real AI:**

    | System | Prior | Likelihood | Posterior |
    |--------|-------|------------|-----------|
    | **Spam filter** | P(spam) = 0.3 | P(words given spam) | P(spam given email) |
    | **Medical AI** | Disease prevalence | P(scan given disease) | P(disease given scan) |
    | **LLM** | Token frequency | P(token given context) | Most likely next word |
    | **Object detection** | P(car in image) | P(bounding box given car) | P(car given box) |
    | **Bayesian optimization** | Prior on f(x) | Observed data | Posterior → next query |

    **Bayesian Neural Networks** take this further:
    instead of learning fixed weights, they learn a **distribution over weights**
    — so the model knows what it doesn't know.
    """)

with tab_c5:
    st.markdown("### 🎮 Build a Sequential Bayesian Updater")
    st.markdown("Add evidence one at a time and watch the probability update:")

    if "bayes_prior_seq" not in st.session_state:
        st.session_state.bayes_prior_seq = 0.30
    if "bayes_history" not in st.session_state:
        st.session_state.bayes_history = [0.30]

    col_upd, col_hist = st.columns([1, 2])
    with col_upd:
        lik_new = st.slider("P(evidence | cause true):", 0.01, 1.0, 0.80, 0.01, key="seq_lik")
        fpr_new = st.slider("P(evidence | cause false):", 0.01, 0.5, 0.10, 0.01, key="seq_fpr")

        if st.button("➕ Add this evidence"):
            p_ev = lik_new * st.session_state.bayes_prior_seq + fpr_new * (1 - st.session_state.bayes_prior_seq)
            new_posterior = (lik_new * st.session_state.bayes_prior_seq) / (p_ev + 1e-12)
            st.session_state.bayes_prior_seq = new_posterior
            st.session_state.bayes_history.append(new_posterior)

        if st.button("🔄 Reset to prior 0.30"):
            st.session_state.bayes_prior_seq = 0.30
            st.session_state.bayes_history = [0.30]
            st.rerun()

        st.metric("Current P(cause)", f"{st.session_state.bayes_prior_seq:.4f}")

    with col_hist:
        fig_seq = go.Figure()
        fig_seq.add_trace(go.Scatter(x=list(range(len(st.session_state.bayes_history))),
                                      y=st.session_state.bayes_history,
                                      mode="lines+markers",
                                      line=dict(color="#06D6A0", width=2),
                                      marker=dict(size=8),
                                      name="P(cause)"))
        fig_seq.add_hline(y=0.5, line_color="#FFB703", line_dash="dash")
        fig_seq.update_layout(
            title="Probability updating as evidence accumulates",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=280,
            yaxis=dict(range=[0, 1], showgrid=True, gridcolor="#1e2d45"),
            xaxis=dict(title="Evidence pieces added", showgrid=True, gridcolor="#1e2d45"),
        )
        st.plotly_chart(fig_seq, use_container_width=True)


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# JUPYTER NOTEBOOK DOWNLOAD
# ══════════════════════════════════════════════════════════════════════
st.markdown("## 📓 Probability Lab Notebook")
nb_cols = st.columns([2, 1])
with nb_cols[0]:
    st.markdown("""
    **The notebook includes:**
    - Basic probability simulation and Law of Large Numbers
    - Independence testing with coin flips and card draws
    - Bayes' theorem — spam filter step by step
    - Distributions: Bernoulli, Normal, Softmax
    - Build a complete Naive Bayes classifier from scratch
    - Coding challenges with TODO cells
    """)
with nb_cols[1]:
    try:
        with open("notebooks/probability_lab.ipynb", "rb") as f:
            nb_bytes = f.read()
        st.download_button(
            label="⬇️ Download probability_lab.ipynb",
            data=nb_bytes,
            file_name="probability_lab.ipynb",
            mime="application/json",
            use_container_width=True,
        )
    except FileNotFoundError:
        st.warning("Run `python notebooks/generate_notebooks.py` to create notebooks.")
    st.info("Open with: `jupyter notebook` or VS Code")

with st.expander("New to Jupyter? Here is how to set it up (click to open)"):
    st.markdown("""
    ### How to Open a Jupyter Notebook

    **Step 1 - Install Jupyter** (if not already installed):
    ```bash
    pip install notebook
    ```

    **Step 2 - Download the .ipynb file** using the button above and save it to your Desktop.

    **Step 3 - Open your terminal / command prompt.**

    **Step 4 - Navigate to the folder:**
    ```bash
    cd Desktop
    ```

    **Step 5 - Start Jupyter:**
    ```bash
    jupyter notebook
    ```
    A browser tab opens automatically. Click the .ipynb file to open it.

    **Step 6 - Run cells** by clicking on them and pressing Shift + Enter.

    ---
    **Easier option: Google Colab (no installation needed)**
    1. Go to colab.research.google.com
    2. Click File then Upload notebook
    3. Upload the .ipynb file and run cells with Shift + Enter

    **Also works in VS Code** with the Jupyter extension installed.
    """)



st.markdown("---")
st.markdown("### ✅ Probability Checkpoint")
c1, c2, c3 = st.columns(3)
c1.success("Probability: a number 0-1 measuring how likely something is. All outcomes sum to 1.")
c2.success("Normal distribution: bell curve defined by mean and std. Describes most natural variation.")
c3.success("Softmax: converts raw model scores to valid probabilities. Powers every AI classifier.")
# ── Navigation ────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### What's next?")
st.caption("You've learned how AI expresses **uncertainty**. Now see how to **evaluate** AI with data.")
nav1, nav2, nav3 = st.columns([1, 4, 1])
with nav1:
    st.page_link("pages/2_Linear_Algebra.py", label="← Linear Algebra")
with nav3:
    st.page_link("pages/4_Statistics.py", label="Statistics →")
