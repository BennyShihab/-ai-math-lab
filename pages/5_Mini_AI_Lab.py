"""
Mini AI Systems Lab
=====================
Four hands-on demos combining all 4 math pillars:
  A. Linear Regression Trainer
  B. Tiny Neural Network Intuition
  C. Similarity Search / Embeddings
  D. Classification Confidence Demo
"""

import streamlit as st
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from theme import apply_theme
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

st.set_page_config(page_title="Mini AI Lab · AI Math Lab", page_icon="🤖", layout="wide")

apply_theme()



st.markdown('''
<div class="htb-title-red">&gt;_ Mini AI Systems Lab<span class="cursor" style="color:#ff6b6b;">█</span></div>
<div style="color:#6e7c96;font-family:'JetBrains Mono',monospace;font-size:0.82rem;margin-top:0.3rem;">
// All four math pillars — working together to build real AI demos
</div>
''', unsafe_allow_html=True)
st.caption("All four math pillars — working together to build real AI systems.")
st.markdown("---")
st.info("Each demo below is a simplified but real AI system. All 4 math areas appear together in each one.", icon="🔬")

demo = st.radio(
    "Choose a demo:",
    ["A — Linear Regression Trainer", "B — Tiny Neural Network", "C — Similarity Search", "D — Classification Confidence"],
    horizontal=True,
)

st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# DEMO A: LINEAR REGRESSION TRAINER
# ══════════════════════════════════════════════════════════════════════
if demo.startswith("A"):
    st.markdown("## Demo A — Linear Regression Trainer")
    st.markdown("""
    <span class="math-badge stats">📊 Statistics: data understanding</span>
    <span class="math-badge calc">🔢 Calculus: gradient descent</span>
    <span class="math-badge linalg">📐 Linear Algebra: weights & inputs</span>
    <span class="math-badge prob">🎲 Probability: noisy data</span>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("*Train a linear regression model from scratch using gradient descent — step by step.*")

    col_ctrl, col_main = st.columns([1, 2])
    with col_ctrl:
        st.markdown("### Data Setup")
        true_w = st.slider("True weight (slope):", -3.0, 3.0, 2.0, 0.1, key="lrt_w")
        true_b = st.slider("True bias (intercept):", -5.0, 5.0, 1.0, 0.5, key="lrt_b")
        noise_lrt = st.slider("Data noise:", 0.1, 4.0, 1.0, 0.1, key="lrt_noise")
        n_lrt = st.slider("Data points:", 20, 150, 60, 10, key="lrt_n")

        st.markdown("### Training Setup")
        lr_lrt = st.select_slider("Learning rate:", [0.001, 0.005, 0.01, 0.05, 0.1, 0.5], value=0.05, key="lrt_lr")
        epochs_lrt = st.slider("Training epochs:", 5, 200, 50, 5, key="lrt_epochs")

    # Generate data
    np.random.seed(42)
    X_lrt = np.random.uniform(-3, 3, n_lrt)
    y_lrt = true_w * X_lrt + true_b + np.random.normal(0, noise_lrt, n_lrt)

    # Train with gradient descent
    w_lrt = 0.0  # start at zero
    b_lrt = 0.0
    loss_history = []
    w_history    = [w_lrt]
    b_history    = [b_lrt]

    for ep in range(epochs_lrt):
        y_pred = w_lrt * X_lrt + b_lrt
        residuals = y_pred - y_lrt
        mse = np.mean(residuals**2)
        loss_history.append(mse)

        # Gradients (calculus!)
        grad_w = (2 / n_lrt) * np.sum(residuals * X_lrt)
        grad_b = (2 / n_lrt) * np.sum(residuals)

        # Update (gradient descent!)
        w_lrt -= lr_lrt * grad_w
        b_lrt -= lr_lrt * grad_b
        w_history.append(w_lrt)
        b_history.append(b_lrt)

    with col_main:
        tab_a1, tab_a2, tab_a3 = st.tabs(["📈 Fit + Loss", "🔄 Weight History", "💡 Explanation"])

        with tab_a1:
            fig_a = make_subplots(rows=1, cols=2, subplot_titles=["Data + Regression Line", "Loss Over Epochs"])

            fig_a.add_trace(go.Scatter(x=X_lrt, y=y_lrt, mode="markers",
                                       marker=dict(color="#00b4d8", size=7, opacity=0.7), name="Data"), row=1, col=1)
            x_line = np.linspace(-3.5, 3.5, 100)
            fig_a.add_trace(go.Scatter(x=x_line, y=true_w * x_line + true_b,
                                       mode="lines", name="True line",
                                       line=dict(color="#06D6A0", width=2, dash="dash")), row=1, col=1)
            fig_a.add_trace(go.Scatter(x=x_line, y=w_lrt * x_line + b_lrt,
                                       mode="lines", name="Learned line",
                                       line=dict(color="#FFB703", width=3)), row=1, col=1)

            fig_a.add_trace(go.Scatter(x=list(range(epochs_lrt)), y=loss_history,
                                       mode="lines", name="MSE Loss",
                                       line=dict(color="#ff6b6b", width=2)), row=1, col=2)

            fig_a.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f0f6fc"), height=380, showlegend=False,
            )
            fig_a.update_xaxes(showgrid=True, gridcolor="#1e2d45")
            fig_a.update_yaxes(showgrid=True, gridcolor="#1e2d45")
            st.plotly_chart(fig_a, use_container_width=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Learned w", f"{w_lrt:.3f}", delta=f"True: {true_w:.1f}")
            m2.metric("Learned b", f"{b_lrt:.3f}", delta=f"True: {true_b:.1f}")
            m3.metric("Final MSE", f"{loss_history[-1]:.3f}")
            m4.metric("Epochs trained", epochs_lrt)

        with tab_a2:
            fig_wh = make_subplots(rows=1, cols=2, subplot_titles=["Weight w over training", "Bias b over training"])
            epochs_axis = list(range(epochs_lrt + 1))
            fig_wh.add_trace(go.Scatter(x=epochs_axis, y=w_history, mode="lines+markers",
                                        line=dict(color="#9fef00", width=2), marker=dict(size=4), name="w"), row=1, col=1)
            fig_wh.add_hline(y=true_w, line_dash="dash", line_color="#FFB703",
                              annotation_text=f"Target w={true_w}", row=1, col=1)

            fig_wh.add_trace(go.Scatter(x=epochs_axis, y=b_history, mode="lines+markers",
                                        line=dict(color="#ff6b6b", width=2), marker=dict(size=4), name="b"), row=1, col=2)
            fig_wh.add_hline(y=true_b, line_dash="dash", line_color="#FFB703",
                              annotation_text=f"Target b={true_b}", row=1, col=2)

            fig_wh.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f0f6fc"), height=320, showlegend=False,
            )
            fig_wh.update_xaxes(showgrid=True, gridcolor="#1e2d45")
            fig_wh.update_yaxes(showgrid=True, gridcolor="#1e2d45")
            st.plotly_chart(fig_wh, use_container_width=True)
            st.info("Watch the weights converge toward the true values as training progresses!")

        with tab_a3:
            st.markdown("""
            ### What Just Happened?

            **Step by step:**

            1. 📊 **Statistics**: We generated data from a true relationship (y = wx + b) with random noise.
               The noise represents real-world uncertainty — measurements aren't perfect.

            2. 📐 **Linear Algebra**: The model is `y = w·x + b`.
               `w` and `b` are the **weights** the model learns. `x` is the input vector.
               `w·x` is a dot product (scalar multiply in 1D).

            3. 🔢 **Calculus**: We computed gradients of the loss:
               - `∂MSE/∂w = (2/n) Σ (y_pred - y_true) × x`
               - `∂MSE/∂b = (2/n) Σ (y_pred - y_true)`
               These tell us which direction to adjust each weight.

            4. 🎲 **Probability**: The noise we added is Gaussian (Normal distribution).
               Assuming Gaussian noise is why MSE is the right loss — it's the maximum likelihood
               estimator under Gaussian noise assumption.

            **This is literally how linear regression, logistic regression, and every neural network trains.**
            The difference is just more layers and more complex functions.
            """)

    st.markdown("""
    <div class="htb-insight">
    💡 <b>Key Insight:</b> The model started at w=0, b=0 (knows nothing) and gradually learned the true
    relationship just by repeatedly computing gradients and taking small steps. This is machine learning in its purest form.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# DEMO B: TINY NEURAL NETWORK
# ══════════════════════════════════════════════════════════════════════
elif demo.startswith("B"):
    st.markdown("## Demo B — Tiny Neural Network Intuition")
    st.markdown("""
    <span class="math-badge linalg">📐 Linear Algebra: matrix multiply</span>
    <span class="math-badge calc">🔢 Calculus: gradient, loss</span>
    <span class="math-badge prob">🎲 Probability: output probabilities</span>
    <span class="math-badge stats">📊 Statistics: bias-variance</span>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("*Trace the path of data through a small neural network — one forward pass at a time.*")

    col_ctrl, col_main = st.columns([1, 2])
    with col_ctrl:
        st.markdown("### Input (2 features)")
        x1 = st.slider("Input x₁:", -3.0, 3.0, 1.0, 0.1, key="nn_x1")
        x2 = st.slider("Input x₂:", -3.0, 3.0, 0.5, 0.1, key="nn_x2")
        st.markdown("### Network")
        hidden_size = st.slider("Hidden neurons:", 2, 8, 4, 1, key="nn_hidden")
        seed_nn = st.slider("Weight seed (try different!):", 0, 20, 7, key="nn_seed")

        np.random.seed(seed_nn)
        W1 = np.random.randn(hidden_size, 2) * 0.5
        b1 = np.zeros(hidden_size)
        W2 = np.random.randn(2, hidden_size) * 0.5   # 2 output classes
        b2 = np.zeros(2)

        def relu(x):
            return np.maximum(0, x)

        def softmax(x):
            e = np.exp(x - x.max())
            return e / e.sum()

        x_in    = np.array([x1, x2])
        z1      = W1 @ x_in + b1      # linear transform (matrix multiply!)
        a1      = relu(z1)            # non-linear activation
        z2      = W2 @ a1 + b2        # second linear transform
        probs   = softmax(z2)         # probabilities (sums to 1)

        prediction = ["Class A", "Class B"][np.argmax(probs)]
        confidence = probs.max()

    with col_main:
        tab_b1, tab_b2, tab_b3 = st.tabs(["🔬 Forward Pass", "⚖️ Weights Heatmap", "📐 Math Breakdown"])

        with tab_b1:
            # Draw network diagram
            fig_nn = go.Figure()

            layer_x = [0.1, 0.4, 0.7, 0.95]
            layer_sizes = [2, hidden_size, hidden_size, 2]
            node_colors = ["#48CAE4", "#6C63FF", "#6C63FF", "#F72585"]
            node_vals = [
                [x1, x2],
                list(z1),
                list(a1),
                list(probs),
            ]
            node_labels = [
                [f"x₁={x1:.1f}", f"x₂={x2:.1f}"],
                [f"z={v:.2f}" for v in z1],
                [f"a={v:.2f}" for v in a1],
                [f"P={v:.2f}" for v in probs],
            ]

            for layer_i, (lx, lsize, lcolor, lvals, llabels) in enumerate(
                zip(layer_x, layer_sizes, node_colors, node_vals, node_labels)
            ):
                ys = np.linspace(0.1, 0.9, lsize)
                for yi, val, lbl in zip(ys, lvals, llabels):
                    # Connection lines to next layer
                    if layer_i < len(layer_x) - 1:
                        next_lx = layer_x[layer_i + 1]
                        next_ys = np.linspace(0.1, 0.9, layer_sizes[layer_i + 1])
                        for ny in next_ys:
                            fig_nn.add_shape(type="line", x0=lx, y0=yi, x1=next_lx, y1=ny,
                                             line=dict(color="rgba(255,255,255,0.08)", width=1))
                    # Node circle
                    intensity = min(abs(val) / 2, 1)
                    fig_nn.add_shape(type="circle", x0=lx-0.04, y0=yi-0.06, x1=lx+0.04, y1=yi+0.06,
                                     fillcolor=lcolor, line=dict(color="white", width=1), opacity=0.3 + 0.7*intensity)
                    fig_nn.add_annotation(x=lx, y=yi, text=lbl, showarrow=False,
                                          font=dict(color="white", size=9), align="center")

            # Layer labels
            for lx, label in zip(layer_x, ["Input\nLayer", "Z¹ (linear)", "A¹ (ReLU)", "Output\n(softmax)"]):
                fig_nn.add_annotation(x=lx, y=0.02, text=label, showarrow=False,
                                      font=dict(color="#AAAAAA", size=10), align="center")

            fig_nn.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f0f6fc"), height=400,
                xaxis=dict(visible=False, range=[-0.05, 1.05]),
                yaxis=dict(visible=False, range=[-0.05, 1.05]),
            )
            st.plotly_chart(fig_nn, use_container_width=True)

            m1, m2, m3 = st.columns(3)
            m1.metric("Prediction", prediction)
            m2.metric("P(Class A)", f"{probs[0]:.3f}")
            m3.metric("P(Class B)", f"{probs[1]:.3f}")

        with tab_b2:
            fig_wt = make_subplots(rows=1, cols=2, subplot_titles=["W1 (input→hidden)", "W2 (hidden→output)"])
            fig_wt.add_trace(go.Heatmap(z=W1, colorscale="RdBu", zmid=0,
                                        showscale=True, name="W1"), row=1, col=1)
            fig_wt.add_trace(go.Heatmap(z=W2, colorscale="RdBu", zmid=0,
                                        showscale=True, name="W2"), row=1, col=2)
            fig_wt.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f0f6fc"), height=300,
            )
            st.plotly_chart(fig_wt, use_container_width=True)
            st.caption("Red = positive weights, Blue = negative. Change the seed to see different random initializations.")

        with tab_b3:
            st.markdown("### Step-by-step Math")
            st.code(f"""
# Input vector
x = [{x1:.2f}, {x2:.2f}]

# Layer 1: Linear transform
# z1 = W1 @ x + b1  (matrix multiplication!)
z1 = {np.round(z1, 3).tolist()}

# Layer 1: ReLU activation (non-linearity)
# relu(x) = max(0, x) — "fires" only if positive
a1 = {np.round(a1, 3).tolist()}

# Layer 2: Linear transform
# z2 = W2 @ a1 + b2
z2 = {np.round(z2, 3).tolist()}

# Output: Softmax → valid probability distribution
# P(class) = exp(zi) / sum(exp(z))
probs = {np.round(probs, 3).tolist()}
# → P(Class A) = {probs[0]:.3f}, P(Class B) = {probs[1]:.3f}

# Prediction: argmax
prediction = "{'Class A' if np.argmax(probs)==0 else 'Class B'}"
            """, language="python")

            st.markdown("""
            **Math used:**
            - 📐 `W1 @ x` = **matrix multiply** (Linear Algebra)
            - 🔢 ReLU activation = non-linearity that allows learning (Calculus: gradient exists for x>0)
            - 🎲 Softmax output = valid **probability distribution** (Probability)
            - 🔢 To train: compute loss → **gradient descent** (Calculus)
            """)


# ══════════════════════════════════════════════════════════════════════
# DEMO C: SIMILARITY SEARCH
# ══════════════════════════════════════════════════════════════════════
elif demo.startswith("C"):
    st.markdown("## Demo C — Similarity Search & Embeddings Toy")
    st.markdown("""
    <span class="math-badge linalg">📐 Linear Algebra: cosine similarity</span>
    <span class="math-badge prob">🎲 Probability: confidence/ranking</span>
    <span class="math-badge stats">📊 Statistics: clustering</span>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("*A toy version of semantic search — find the most similar items to a query using vectors.*")

    # Predefined items with 2D embeddings (like a tiny embedding space)
    items = {
        "🐱 cat":       np.array([2.0,  1.5]),
        "🐶 dog":       np.array([1.8,  1.2]),
        "🐦 bird":      np.array([0.5,  2.5]),
        "🚗 car":       np.array([-2.0, -1.0]),
        "🚌 bus":       np.array([-1.8, -1.5]),
        "✈️ plane":     np.array([-0.5, -2.5]),
        "🍎 apple":     np.array([2.5, -1.5]),
        "🍊 orange":    np.array([2.2, -1.8]),
        "🎵 music":     np.array([-2.5,  1.5]),
        "🎸 guitar":    np.array([-2.2,  1.8]),
        "📚 book":      np.array([-0.5,  0.5]),
        "💻 laptop":    np.array([-1.0, -0.5]),
    }
    item_names = list(items.keys())
    embeddings = np.array(list(items.values()))

    col_ctrl, col_main = st.columns([1, 2])
    with col_ctrl:
        st.markdown("### Your Query Vector")
        q1 = st.slider("Query dimension 1:", -3.5, 3.5, 2.0, 0.1, key="sim_q1")
        q2 = st.slider("Query dimension 2:", -3.5, 3.5, 1.5, 0.1, key="sim_q2")
        top_k = st.slider("Show top K results:", 1, 8, 5, key="sim_k")
        st.markdown("""
        <div class="htb-card">
        In real systems (like semantic search or recommendation), your query
        might be a sentence embedded by a model like <b>sentence-transformers</b>.
        Here we're using 2D embeddings so you can see the geometry.
        </div>
        """, unsafe_allow_html=True)

    query = np.array([q1, q2])

    # Compute cosine similarities
    def cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

    similarities = [cosine_sim(query, emb) for emb in embeddings]
    ranked = np.argsort(similarities)[::-1]

    with col_main:
        tab_c1, tab_c2 = st.tabs(["🗺️ Embedding Space", "🏆 Ranked Results"])

        with tab_c1:
            fig_c = go.Figure()

            # All items
            for name, emb in items.items():
                sim = cosine_sim(query, emb)
                alpha = max(0.2, sim)
                fig_c.add_trace(go.Scatter(
                    x=[emb[0]], y=[emb[1]], mode="markers+text",
                    text=[name], textposition="top center",
                    marker=dict(color="#00b4d8", size=12, opacity=float(max(0.2, sim))),
                    showlegend=False,
                ))

            # Query vector
            fig_c.add_annotation(x=q1, y=q2, ax=0, ay=0,
                                  xref="x", yref="y", axref="x", ayref="y",
                                  arrowhead=3, arrowwidth=3, arrowcolor="#FFB703",
                                  showarrow=True, text="")
            fig_c.add_trace(go.Scatter(x=[q1], y=[q2], mode="markers+text",
                                       text=["🔍 Query"], textposition="top right",
                                       marker=dict(color="#FFB703", size=16, symbol="star"),
                                       name="Query", showlegend=True))

            # Top result highlighted
            top_name = item_names[ranked[0]]
            top_emb  = items[top_name]
            fig_c.add_trace(go.Scatter(x=[top_emb[0]], y=[top_emb[1]], mode="markers",
                                       marker=dict(color="#ff6b6b", size=18, symbol="circle-open", line=dict(width=3)),
                                       name=f"Best match: {top_name}"))

            fig_c.update_layout(
                title="2D Embedding Space — items close to query = similar",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f0f6fc"), height=420,
                xaxis=dict(showgrid=True, gridcolor="#1e2d45", range=[-4, 4]),
                yaxis=dict(showgrid=True, gridcolor="#1e2d45", range=[-3.5, 3.5], scaleanchor="x"),
                legend=dict(bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig_c, use_container_width=True)

        with tab_c2:
            st.markdown("### Similarity Rankings")
            df_results = pd.DataFrame({
                "Item": [item_names[i] for i in ranked[:top_k]],
                "Cosine Similarity": [f"{similarities[i]:.4f}" for i in ranked[:top_k]],
                "Rank": list(range(1, top_k + 1)),
            })

            fig_rank = go.Figure(go.Bar(
                x=[similarities[i] for i in ranked[:top_k]],
                y=[item_names[i] for i in ranked[:top_k]],
                orientation="h",
                marker_color=["#FFB703"] + ["#48CAE4"] * (top_k - 1),
                text=[f"{similarities[i]:.3f}" for i in ranked[:top_k]],
                textposition="inside",
            ))
            fig_rank.update_layout(
                title=f"Top {top_k} most similar items to your query",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f0f6fc"), height=320,
                xaxis=dict(showgrid=True, gridcolor="#1e2d45", range=[-1.1, 1.1]),
                yaxis=dict(showgrid=False, autorange="reversed"),
            )
            st.plotly_chart(fig_rank, use_container_width=True)

    st.markdown("""
    <div class="htb-insight">
    🔑 This is how Google's semantic search, Spotify's song recommendations, and ChatGPT's RAG retrieval work.
    The key insight: if you can map things to vectors where <b>similar = close</b>, then similarity search = vector math!
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# DEMO D: CLASSIFICATION CONFIDENCE
# ══════════════════════════════════════════════════════════════════════
elif demo.startswith("D"):
    st.markdown("## Demo D — Classification Confidence Demo")
    st.markdown("""
    <span class="math-badge prob">🎲 Probability: class distributions</span>
    <span class="math-badge stats">📊 Statistics: data overlap</span>
    <span class="math-badge calc">🔢 Calculus: decision boundary</span>
    <span class="math-badge linalg">📐 Linear Algebra: feature space</span>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("*See how a classifier's confidence changes based on data separation and where in the feature space you are.*")

    col_ctrl, col_main = st.columns([1, 2])
    with col_ctrl:
        st.markdown("### Data Setup")
        class_sep = st.slider("Class separation:", 0.5, 5.0, 2.0, 0.1, key="cls_sep")
        class_noise = st.slider("Class spread:", 0.3, 2.0, 0.7, 0.1, key="cls_noise")
        n_cls = st.slider("Points per class:", 30, 200, 100, 10, key="cls_n")

        st.markdown("### Query Point")
        qx_cls = st.slider("Query x:", -5.0, 5.0, 0.0, 0.1, key="cls_qx")
        qy_cls = st.slider("Query y:", -5.0, 5.0, 0.0, 0.1, key="cls_qy")

    np.random.seed(5)
    # Class A (around -sep/2)
    X_a = np.random.normal([-class_sep/2, 0], class_noise, (n_cls, 2))
    X_b = np.random.normal([ class_sep/2, 0], class_noise, (n_cls, 2))

    # Simple logistic-style classification: distance to each class center
    center_a = np.array([-class_sep/2, 0])
    center_b = np.array([ class_sep/2, 0])

    q = np.array([qx_cls, qy_cls])
    dist_a = np.linalg.norm(q - center_a)
    dist_b = np.linalg.norm(q - center_b)

    # Convert distances to probabilities (inverse distance, softmax-style)
    raw_scores = np.array([-dist_a, -dist_b])
    probs_cls = np.exp(raw_scores) / np.exp(raw_scores).sum()

    with col_main:
        tab_d1, tab_d2 = st.tabs(["🗺️ Feature Space", "📊 Confidence Analysis"])

        with tab_d1:
            # Decision boundary heatmap
            xx, yy = np.meshgrid(np.linspace(-6, 6, 60), np.linspace(-6, 6, 60))
            grid = np.c_[xx.ravel(), yy.ravel()]
            dist_grid_a = np.linalg.norm(grid - center_a, axis=1)
            dist_grid_b = np.linalg.norm(grid - center_b, axis=1)
            raw_grid = np.c_[-dist_grid_a, -dist_grid_b]
            prob_grid = np.exp(raw_grid) / np.exp(raw_grid).sum(axis=1, keepdims=True)
            prob_a_grid = prob_grid[:, 0].reshape(xx.shape)

            fig_d = go.Figure()
            fig_d.add_trace(go.Contour(
                x=np.linspace(-6, 6, 60), y=np.linspace(-6, 6, 60),
                z=prob_a_grid,
                colorscale=[[0, "rgba(247,37,133,0.2)"], [0.5, "rgba(255,255,255,0.07)"], [1, "rgba(72,202,228,0.2)"]],
                showscale=False, contours=dict(start=0, end=1, size=0.1),
                opacity=0.5,
            ))

            # Decision boundary at 0.5
            fig_d.add_trace(go.Contour(
                x=np.linspace(-6, 6, 60), y=np.linspace(-6, 6, 60),
                z=prob_a_grid,
                contours=dict(start=0.5, end=0.5, coloring="lines"),
                line=dict(color="#FFB703", width=2, dash="dash"),
                showscale=False, name="Decision boundary",
            ))

            # Data points
            fig_d.add_trace(go.Scatter(x=X_a[:,0], y=X_a[:,1], mode="markers",
                                       marker=dict(color="#00b4d8", size=6, opacity=0.7), name="Class A"))
            fig_d.add_trace(go.Scatter(x=X_b[:,0], y=X_b[:,1], mode="markers",
                                       marker=dict(color="#ff6b6b", size=6, opacity=0.7), name="Class B"))

            # Query point
            cls_color = "#48CAE4" if probs_cls[0] > 0.5 else "#F72585"
            fig_d.add_trace(go.Scatter(
                x=[qx_cls], y=[qy_cls], mode="markers+text",
                marker=dict(color=cls_color, size=18, symbol="star", line=dict(color="white", width=2)),
                text=[f"Query\nP(A)={probs_cls[0]:.2f}"],
                textposition="top center",
                name="Query",
            ))

            # Class centers
            fig_d.add_trace(go.Scatter(x=[center_a[0]], y=[center_a[1]], mode="markers",
                                       marker=dict(color="#00b4d8", size=20, symbol="diamond",
                                                   line=dict(color="white", width=2)), name="Center A"))
            fig_d.add_trace(go.Scatter(x=[center_b[0]], y=[center_b[1]], mode="markers",
                                       marker=dict(color="#ff6b6b", size=20, symbol="diamond",
                                                   line=dict(color="white", width=2)), name="Center B"))

            fig_d.update_layout(
                title="Feature Space — color shows P(Class A)",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f0f6fc"), height=430,
                xaxis=dict(showgrid=True, gridcolor="#1e2d45", range=[-6, 6]),
                yaxis=dict(showgrid=True, gridcolor="#1e2d45", range=[-6, 6], scaleanchor="x"),
                legend=dict(bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig_d, use_container_width=True)

        with tab_d2:
            st.markdown("### Confidence at Query Point")
            m1, m2, m3 = st.columns(3)
            m1.metric("P(Class A)", f"{probs_cls[0]:.3f}")
            m2.metric("P(Class B)", f"{probs_cls[1]:.3f}")
            m3.metric("Prediction", "Class A" if probs_cls[0] > 0.5 else "Class B")

            # Confidence bar
            fig_conf = go.Figure(go.Bar(
                x=[probs_cls[0], probs_cls[1]],
                y=["Class A", "Class B"],
                orientation="h",
                marker_color=["#48CAE4", "#F72585"],
                text=[f"{p:.3f}" for p in probs_cls],
                textposition="inside",
            ))
            fig_conf.add_vline(x=0.5, line_color="#FFB703", line_dash="dash",
                                annotation_text="50% threshold")
            fig_conf.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f0f6fc"), height=200,
                xaxis=dict(range=[0, 1]),
            )
            st.plotly_chart(fig_conf, use_container_width=True)

            uncertainty = 1 - max(probs_cls)
            if uncertainty < 0.1:
                st.success("🎯 High confidence — query point is deep in one class region")
            elif uncertainty < 0.3:
                st.info("👍 Moderate confidence")
            else:
                st.warning("⚠️ Low confidence — query is near the decision boundary. Small changes in input would flip the prediction!")

            st.markdown("""
            **Why confidence varies:**
            - Near the decision boundary: roughly equal distance to both classes → ~50/50
            - Deep in a class region: far from the other class → high confidence
            - Classes that overlap a lot → lower maximum confidence everywhere

            **This is why AI models often say "I'm not sure" or output low-confidence predictions**
            when the input is ambiguous or unlike the training data!
            """)

st.markdown("---")
st.markdown("""
<div class="htb-insight">
🚀 <b>Next Step:</b> Now that you've seen these demos, head to the "How Together" section to see
the complete picture of how all 4 math pillars connect in one pipeline.
</div>
""", unsafe_allow_html=True)

# ── Navigation ────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### What's next?")
st.caption("You've seen AI in action. Now understand the **full picture** of how math connects.")
nav1, nav2, nav3 = st.columns([1, 4, 1])
with nav1:
    st.page_link("pages/4_Statistics.py", label="← Statistics")
with nav3:
    st.page_link("pages/6_How_Together.py", label="How Together →")
