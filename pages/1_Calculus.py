"""
Calculus for AI Engineering
============================
Topics: functions, derivatives, gradients, gradient descent, chain rule, loss minimization
"""

import streamlit as st
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from theme import apply_theme
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Calculus · AI Math Lab", page_icon="🔢", layout="wide")

apply_theme()

# ── Shared CSS ────────────────────────────────────────────────────────────────


# ── Page header ───────────────────────────────────────────────────────────────
st.markdown('''
<div class="htb-title-green">&gt;_ Calculus for AI Engineering<span class="cursor">█</span></div>
<div style="color:#6e7c96;font-family:'JetBrains Mono',monospace;font-size:0.82rem;margin-top:0.3rem;">
// The math of change and optimisation — how AI models learn to improve themselves
</div>
''', unsafe_allow_html=True)

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════
# BEGINNER PRIMER: What is a function?
# ═══════════════════════════════════════════════════════════════════════
with st.expander("🔰 Complete beginner? Start here — What is a function? (click to open)", expanded=True):
    col_p1, col_p2 = st.columns([3, 2])
    with col_p1:
        st.markdown("""
        ### Before Calculus — You Need to Know: What Is a Function?

        A **function** is just a machine. You put a number in, you get a number out.

        ---
        **Example 1 — Doubling machine:**
        ```
        f(x) = 2 × x

        Put in 3  →  get out 6
        Put in 5  →  get out 10
        Put in -1 →  get out -2
        ```

        **Example 2 — Squaring machine:**
        ```
        f(x) = x²

        Put in 1  →  get out 1
        Put in 3  →  get out 9
        Put in 4  →  get out 16
        ```

        ---
        ### What does `x` mean?

        `x` is just a **placeholder**. It means "whatever number you want to put in."
        When you write `f(3)`, you replace every `x` with `3`.

        ---
        ### What does a function look like on a graph?

        - The **horizontal axis (x-axis)** = your input
        - The **vertical axis (y-axis)** = your output `f(x)`
        - Each point on the curve = one (input, output) pair

        For `f(x) = x²`, at x=2 the output is 4, so the point `(2, 4)` is on the curve.

        ---
        ### Why does this matter for AI?

        An AI model **is** a function:
        - Input = pixels of an image
        - Output = probability it's a cat

        Calculus tells us: **how do we improve this function?** That's exactly what you'll learn next.
        """)
    with col_p2:
        st.markdown("""
        <div class="htb-card">
        <b>Function Quick Reference</b><br/><br/>
        ✏️ <b>f(x) = x²</b><br/>
        "f of x equals x squared"<br/><br/>
        ✏️ <b>f(3) = 9</b><br/>
        "when x is 3, output is 9"<br/><br/>
        ✏️ <b>x = input</b><br/>
        The number you put in<br/><br/>
        ✏️ <b>f(x) = output</b><br/>
        The number you get out<br/><br/>
        ✏️ <b>Graph</b><br/>
        A picture of all inputs and outputs at once<br/><br/>
        ✏️ <b>Curve</b><br/>
        The shape the function makes on a graph
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="htb-insight">
        💡 <b>Key insight:</b><br/>
        You already use functions every day:<br/><br/>
        • Tax = income × 0.2<br/>
        • Distance = speed × time<br/>
        • Area = length × width<br/><br/>
        All of these are functions — they take inputs and produce outputs.
        </div>
        """, unsafe_allow_html=True)
    st.success("✅ Got it? Great. Now you're ready to learn what a **derivative** is — it's just the slope of a function's curve at one specific point.")

st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════
# SECTION 1: DERIVATIVES & SLOPES
# ═══════════════════════════════════════════════════════════════════════
st.markdown("## Part 1 — Derivatives & Slopes")
st.markdown("*What is a derivative? Why does AI need it?*")

tab_concept, tab_visual, tab_code, tab_ai, tab_try = st.tabs(
    ["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use", "🎮 Try It"]
)

# ─── CONCEPT ─────────────────────────────────────────────────────────────────
with tab_concept:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What Is a Derivative? (No Jargon)

        Imagine you're driving a car. Your **position** changes over time.
        The **derivative** of position is your **speed** — how fast your position is changing.

        In math, if we have a function `f(x)`, the derivative tells us:
        > *"If I change x by a tiny bit, how much does f(x) change?"*

        That's it. The derivative = **the slope at a specific point**.

        ---
        ### Why "Slope"?
        Think of a hill. At the bottom, the slope is zero — flat.
        Going up, the slope is positive. Coming down, negative.

        If you're a ball rolling on this hill, the slope tells you **which direction to roll**.

        ---
        ### The Formal Idea (but keep it visual)

        For `f(x) = x²`:
        - At x=0: slope = 0 (flat bottom of a bowl)
        - At x=1: slope = 2 (going up)
        - At x=-1: slope = -2 (going down on other side)

        The derivative of `x²` is `2x`. So slope = 2 × (your x position).
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Key Terms</b><br/><br/>
        🔹 <b>Function f(x)</b><br/>Maps input x to output y<br/><br/>
        🔹 <b>Slope</b><br/>Steepness at a point<br/><br/>
        🔹 <b>Derivative f'(x)</b><br/>Slope formula for all x<br/><br/>
        🔹 <b>Tangent Line</b><br/>Straight line touching curve at one point, same slope<br/><br/>
        🔹 <b>Rate of Change</b><br/>How fast output changes as input changes
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="htb-insight">
        💡 <b>Intuition Check:</b><br/>
        If f(x) = x², then f'(x) = 2x<br/>
        At x=3: slope = 6<br/>
        At x=0: slope = 0 (minimum!)<br/>
        At x=-2: slope = -4
        </div>
        """, unsafe_allow_html=True)

    with st.expander("📚 Deeper: The Formal Definition"):
        st.markdown(r"""
        The derivative is defined as:

        $$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

        This means: take the slope of a line from `f(x)` to `f(x+h)`,
        then shrink `h` to zero. What the slope approaches is the derivative.

        **In Python**, we approximate this numerically:
        ```python
        def derivative(f, x, h=1e-5):
            return (f(x + h) - f(x - h)) / (2 * h)
        ```
        This "central difference" method is used constantly in numerical computing.
        """)

# ─── VISUAL ──────────────────────────────────────────────────────────────────
with tab_visual:
    st.markdown("### See the Tangent Line Move Along the Curve")

    func_choice = st.selectbox(
        "Choose a function to explore:",
        ["x²", "x³ - 3x", "sin(x)", "(x-2)² + 1", "x⁴ - 4x²"],
        key="deriv_func_visual",
    )

    func_map = {
        "x²":          (lambda x: x**2,        lambda x: 2*x),
        "x³ - 3x":     (lambda x: x**3 - 3*x,  lambda x: 3*x**2 - 3),
        "sin(x)":      (lambda x: np.sin(x),    lambda x: np.cos(x)),
        "(x-2)² + 1":  (lambda x: (x-2)**2 + 1, lambda x: 2*(x-2)),
        "x⁴ - 4x²":   (lambda x: x**4 - 4*x**2, lambda x: 4*x**3 - 8*x),
    }

    f, df = func_map[func_choice]
    x_range = (-4.0, 4.0) if func_choice != "sin(x)" else (-6.28, 6.28)

    x_pt = st.slider("Move point x:", x_range[0], x_range[1], 1.0, 0.1, key="deriv_x_pt")

    xs = np.linspace(x_range[0], x_range[1], 400)
    ys = f(xs)

    slope = df(x_pt)
    y_pt  = f(x_pt)

    # Tangent line: y = slope*(x - x_pt) + y_pt
    x_tan = np.array([x_pt - 1.5, x_pt + 1.5])
    y_tan = slope * (x_tan - x_pt) + y_pt

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=func_choice,
                             line=dict(color="#9fef00", width=3)))
    fig.add_trace(go.Scatter(x=x_tan, y=y_tan, mode="lines", name="Tangent line",
                             line=dict(color="#ff6b6b", width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=[x_pt], y=[y_pt], mode="markers", name=f"Point ({x_pt:.1f})",
                             marker=dict(color="#FFB703", size=12, symbol="circle")))

    fig.update_layout(
        title=f"f(x) = {func_choice}  |  Slope at x={x_pt:.2f} is {slope:.3f}",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f0f6fc"), height=400,
        xaxis=dict(showgrid=True, gridcolor="#1e2d45", zeroline=True, zerolinecolor="#555"),
        yaxis=dict(showgrid=True, gridcolor="#1e2d45", zeroline=True, zerolinecolor="#555"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Current x", f"{x_pt:.2f}")
    c2.metric("f(x) value", f"{y_pt:.3f}")
    c3.metric("Slope (derivative)", f"{slope:.3f}",
              delta="rising" if slope > 0 else ("falling" if slope < 0 else "flat"))

    st.markdown("""
    <div class="htb-insight">
    👁️ Watch how the pink tangent line changes slope as you slide x.<br/>
    • Slope = 0 → you're at a local min or max<br/>
    • Positive slope → function going up<br/>
    • Negative slope → function going down<br/>
    <b>AI uses this to find the minimum of the loss function!</b>
    </div>
    """, unsafe_allow_html=True)

# ─── CODE ────────────────────────────────────────────────────────────────────
with tab_code:
    st.markdown("### Python: Computing Derivatives Numerically")
    st.code("""
import numpy as np
import matplotlib.pyplot as plt

# --- Define a function ---
def f(x):
    return x**2          # Our loss surface (simplified)

# --- Numerical derivative (central difference) ---
def derivative(f, x, h=1e-5):
    # Rise over run, as h → 0
    return (f(x + h) - f(x - h)) / (2 * h)

# --- Test it ---
x_point = 3.0
slope = derivative(f, x_point)
print(f"f({x_point}) = {f(x_point)}")      # 9.0
print(f"f'({x_point}) = {slope:.4f}")      # ≈ 6.0  (correct: 2*3 = 6)

# --- Plot function + tangent line ---
x = np.linspace(-5, 5, 200)
y = f(x)

y_pt  = f(x_point)
x_tan = np.array([x_point - 1, x_point + 1])
y_tan = slope * (x_tan - x_point) + y_pt   # y = m(x-x0) + y0

plt.figure(figsize=(8, 5))
plt.plot(x, y, 'b-', linewidth=2, label='f(x) = x²')
plt.plot(x_tan, y_tan, 'r--', linewidth=2, label=f'Tangent (slope={slope:.2f})')
plt.scatter([x_point], [y_pt], color='orange', s=100, zorder=5)
plt.legend(); plt.grid(True, alpha=0.3)
plt.title('Function and its Tangent Line')
plt.show()
""", language="python")

    st.markdown("""
    <div class="htb-insight">
    💡 The formula <code>(f(x+h) - f(x-h)) / (2h)</code> is called the <b>central difference</b>.
    It's what PyTorch uses internally when you call <code>.backward()</code> — but in a smarter,
    analytical form called <b>automatic differentiation</b>.
    </div>
    """, unsafe_allow_html=True)

# ─── AI USE ──────────────────────────────────────────────────────────────────
with tab_ai:
    st.markdown("### Where Derivatives Appear in AI")
    st.markdown("""
    <div class="htb-ai-box">
    🤖 <b>Backpropagation</b> — the algorithm that trains neural networks — is just the
    <b>chain rule of calculus</b> applied repeatedly through each layer. Every weight update
    uses a derivative of the loss with respect to that weight.
    </div>
    """, unsafe_allow_html=True)

    ai_c1, ai_c2 = st.columns(2)
    with ai_c1:
        st.markdown("""
        **Real AI Systems That Use Derivatives Daily:**

        1. **ChatGPT / LLMs** — trained via gradient descent for weeks, computing millions of derivatives per second

        2. **Image Classifiers (ResNet, ViT)** — each pixel's effect on the loss is computed via partial derivatives

        3. **Recommendation Systems (Netflix, Spotify)** — embedding vectors are updated using gradients of the ranking loss

        4. **Fraud Detection** — logistic regression uses the derivative of the cross-entropy loss

        5. **AlphaFold** — protein structure prediction optimized via gradient descent through 3D space
        """)
    with ai_c2:
        st.markdown("""
        **PyTorch Code (Real AI Library):**
        ```python
        import torch

        # A simple "model" (weight)
        w = torch.tensor(3.0, requires_grad=True)

        # Loss function: how wrong are we?
        loss = w ** 2  # want loss = 0

        # Backpropagation: compute derivative
        loss.backward()

        # PyTorch computed: d(loss)/d(w) = 2w = 6
        print(w.grad)  # tensor(6.)

        # Gradient descent step: move w towards minimum
        w = w - 0.1 * w.grad  # w = 3 - 0.6 = 2.4
        ```
        This is literally how neural networks train. `loss.backward()` calls the chain rule automatically.
        """)

# ─── TRY IT ──────────────────────────────────────────────────────────────────
with tab_try:
    st.markdown("### 🎮 Experiment: Explore How Slope Changes")

    col_left, col_right = st.columns([1, 2])
    with col_left:
        exp_func = st.selectbox("Function:", ["x²", "x³ - 3x", "sin(x)", "(x-2)² + 1"], key="try1_func")
        x_min_e, x_max_e = st.slider("x range:", -10.0, 10.0, (-4.0, 4.0), key="try1_range")
        show_deriv = st.checkbox("Also plot the derivative f'(x)", value=True, key="try1_show_d")

    f_exp, df_exp = func_map[exp_func]
    xs_exp  = np.linspace(x_min_e, x_max_e, 300)
    ys_exp  = f_exp(xs_exp)
    dys_exp = df_exp(xs_exp)

    with col_right:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=xs_exp, y=ys_exp, mode="lines", name=f"f(x) = {exp_func}",
                                  line=dict(color="#9fef00", width=3)))
        if show_deriv:
            fig2.add_trace(go.Scatter(x=xs_exp, y=dys_exp, mode="lines", name="f'(x) — derivative",
                                      line=dict(color="#ff6b6b", width=2, dash="dot")))
        # Mark zeros of derivative
        sign_changes = np.where(np.diff(np.sign(dys_exp)))[0]
        for sc in sign_changes:
            xz = xs_exp[sc]
            fig2.add_vline(x=xz, line_dash="dash", line_color="#FFB703", opacity=0.5)
            fig2.add_annotation(x=xz, y=0, text="slope=0", showarrow=True,
                                 font=dict(color="#FFB703", size=10),
                                 arrowcolor="#FFB703", ax=0, ay=-30)

        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=350,
            xaxis=dict(showgrid=True, gridcolor="#1e2d45"),
            yaxis=dict(showgrid=True, gridcolor="#1e2d45"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.success("🌟 Notice: where the pink derivative line crosses 0 (vertical orange dashes) — that's a min or max! AI finds these points to minimize loss.")


st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════
# SECTION 2: GRADIENT DESCENT
# ═══════════════════════════════════════════════════════════════════════
st.markdown("## Part 2 — Gradient Descent: How AI Learns")
st.markdown("*The core optimization algorithm behind every AI model*")

tab2_concept, tab2_visual, tab2_code, tab2_ai, tab2_try = st.tabs(
    ["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use", "🎮 Try It"]
)

# ─── CONCEPT ─────────────────────────────────────────────────────────────────
with tab2_concept:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What Is Gradient Descent?

        Imagine you're blindfolded on a hilly landscape and you want to reach the lowest valley.
        You can't see, but you can **feel which way is downhill under your feet**.

        Each step, you:
        1. Feel the slope under you (compute the gradient)
        2. Take a step downhill (update your position)
        3. Repeat until you reach the bottom

        That's gradient descent. In AI:
        - The **landscape** is the loss function (measures how wrong the model is)
        - Your **position** is the model's weights (the numbers it learns)
        - The **goal** is the lowest valley (minimum loss = best model)

        ---
        ### The Update Rule

        At each step:
        ```
        new_weight = old_weight - learning_rate × gradient
        ```

        - **Gradient** = slope of loss at current weight
        - **Learning rate** = how big each step is
        - Minus sign = we go *downhill* (opposite of gradient direction)

        ---
        ### Why "Gradient"?

        In higher dimensions (multiple weights), the slope is a **vector** of partial derivatives.
        We call this vector the **gradient** — it points in the direction of steepest ascent.
        We go the *opposite* direction to descend.
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>The 3 Key Choices in GD</b><br/><br/>
        🔹 <b>Learning Rate (α)</b><br/>
        Too small → very slow<br/>
        Too large → overshoots!<br/>
        Just right → smooth descent<br/><br/>
        🔹 <b>Starting Point</b><br/>
        Matters for non-convex losses (multiple valleys)<br/><br/>
        🔹 <b>Loss Function</b><br/>
        The surface we're minimizing<br/>
        MSE, Cross-Entropy, etc.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="htb-insight">
        🎯 <b>Mini Glossary:</b><br/>
        <b>Epoch</b> = one full pass through training data<br/>
        <b>Batch</b> = subset of data used for one GD step<br/>
        <b>SGD</b> = Stochastic Gradient Descent (one sample at a time)<br/>
        <b>Adam</b> = smarter GD with adaptive learning rate
        </div>
        """, unsafe_allow_html=True)

    with st.expander("📚 Deeper: Partial Derivatives & Multivariable Gradient"):
        st.markdown(r"""
        Real neural networks have millions of weights: w₁, w₂, ..., wₙ.

        The **gradient** is:
        $$\nabla L = \left( \frac{\partial L}{\partial w_1}, \frac{\partial L}{\partial w_2}, \ldots \right)$$

        Each partial derivative $\frac{\partial L}{\partial w_i}$ says:
        "If I increase weight $w_i$ by a tiny amount, how much does the loss increase?"

        The update for each weight:
        $$w_i \leftarrow w_i - \alpha \cdot \frac{\partial L}{\partial w_i}$$

        PyTorch's `.backward()` computes all these automatically using the chain rule.
        """)

# ─── VISUAL ──────────────────────────────────────────────────────────────────
with tab2_visual:
    st.markdown("### Visual: Watch Gradient Descent Step by Step")

    v_col1, v_col2 = st.columns([1, 2])
    with v_col1:
        gd_func = st.selectbox("Loss surface:", ["x²", "(x-1)² + 0.5", "x⁴ - 4x² + 2"], key="gd_func_vis")
        x_start_vis = st.slider("Starting x:", -4.0, 4.0, 3.0, 0.1, key="gd_x_start_vis")
        lr_vis = st.select_slider(
            "Learning rate:", [0.01, 0.05, 0.1, 0.3, 0.5, 0.8, 1.0, 1.5],
            value=0.1, key="gd_lr_vis"
        )
        n_steps_vis = st.slider("Steps to show:", 1, 30, 10, key="gd_steps_vis")

    gd_funcs = {
        "x²":              (lambda x: x**2,          lambda x: 2*x),
        "(x-1)² + 0.5":   (lambda x: (x-1)**2 + 0.5, lambda x: 2*(x-1)),
        "x⁴ - 4x² + 2":  (lambda x: x**4 - 4*x**2 + 2, lambda x: 4*x**3 - 8*x),
    }

    f_gd, df_gd = gd_funcs[gd_func]

    # Run gradient descent
    path_x = [x_start_vis]
    x_cur = x_start_vis
    for _ in range(n_steps_vis):
        grad = df_gd(x_cur)
        x_cur = x_cur - lr_vis * grad
        x_cur = np.clip(x_cur, -6, 6)
        path_x.append(x_cur)

    path_y = [f_gd(xi) for xi in path_x]
    xs_gd  = np.linspace(-5, 5, 300)
    ys_gd  = f_gd(xs_gd)

    with v_col2:
        fig_gd = go.Figure()

        # Loss surface
        fig_gd.add_trace(go.Scatter(
            x=xs_gd, y=ys_gd, mode="lines", name="Loss surface",
            line=dict(color="#9fef00", width=3),
        ))

        # Path (gradient descent steps)
        fig_gd.add_trace(go.Scatter(
            x=path_x, y=path_y, mode="lines+markers", name="GD path",
            line=dict(color="#ff6b6b", width=2),
            marker=dict(color="#ff6b6b", size=8),
        ))

        # Annotate start and end
        fig_gd.add_trace(go.Scatter(
            x=[path_x[0]], y=[path_y[0]], mode="markers+text", name="Start",
            marker=dict(color="#FFB703", size=14, symbol="star"),
            text=["Start"], textposition="top center",
        ))
        fig_gd.add_trace(go.Scatter(
            x=[path_x[-1]], y=[path_y[-1]], mode="markers+text", name="Current",
            marker=dict(color="#06D6A0", size=14, symbol="diamond"),
            text=["Now"], textposition="top center",
        ))

        fig_gd.update_layout(
            title=f"Gradient Descent on {gd_func} | LR={lr_vis} | {n_steps_vis} steps",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=380,
            xaxis=dict(showgrid=True, gridcolor="#1e2d45", zeroline=True, zerolinecolor="#444"),
            yaxis=dict(showgrid=True, gridcolor="#1e2d45", zeroline=True, zerolinecolor="#444"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_gd, use_container_width=True)

    # Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Start x", f"{path_x[0]:.3f}")
    m2.metric("Final x", f"{path_x[-1]:.3f}")
    m3.metric("Start loss", f"{path_y[0]:.3f}")
    m4.metric("Final loss", f"{path_y[-1]:.3f}", delta=f"{path_y[-1]-path_y[0]:.3f}")

    # Warnings
    if lr_vis >= 1.0:
        st.warning("⚠️ Large learning rate! Notice the path overshooting — bouncing past the minimum. This is why tuning LR matters.")
    elif lr_vis <= 0.01:
        st.info("🐢 Very small learning rate — the model moves towards the minimum very slowly. Works but inefficient.")
    else:
        st.success("✅ Good learning rate — smooth, converging descent towards the minimum.")

# ─── CODE ────────────────────────────────────────────────────────────────────
with tab2_code:
    st.markdown("### Python: Gradient Descent from Scratch")
    st.code("""
import numpy as np
import matplotlib.pyplot as plt

# ── Define loss function and its derivative ──────────────────────────────
def loss(w):
    return w**2                  # Simplified: true minimum is at w=0

def gradient(w):
    return 2 * w                 # Derivative of w²

# ── Hyperparameters ──────────────────────────────────────────────────────
learning_rate = 0.1             # How big each step is
w = 3.0                         # Starting point (initial weight)
n_steps = 20                    # How many steps to take

# ── Gradient Descent Loop ─────────────────────────────────────────────────
history = [w]
for step in range(n_steps):
    grad = gradient(w)           # Step 1: compute gradient (slope)
    w = w - learning_rate * grad # Step 2: move against gradient (downhill)
    history.append(w)
    print(f"Step {step+1:2d} | w={w:.4f} | loss={loss(w):.4f} | grad={grad:.4f}")

# Output (first few):
# Step  1 | w=2.4000 | loss=5.7600 | grad=6.0000
# Step  2 | w=1.9200 | loss=3.6864 | grad=4.8000
# ...
# Step 20 | w=0.0388 | loss=0.0015 | grad=0.0776

# ── Plot the descent ──────────────────────────────────────────────────────
x = np.linspace(-3.5, 3.5, 200)
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(x, loss(x), 'b-', linewidth=2, label='Loss = w²')
plt.plot(history, [loss(w) for w in history], 'ro-', markersize=5, label='GD path')
plt.xlabel('weight w'); plt.ylabel('loss'); plt.legend(); plt.title('Gradient Descent Path')

plt.subplot(1, 2, 2)
plt.plot([loss(w) for w in history], 'g-o', markersize=4)
plt.xlabel('Step'); plt.ylabel('Loss'); plt.title('Loss Over Time')
plt.tight_layout(); plt.show()
""", language="python")

    st.markdown("### Gradient Descent in Real AI (PyTorch)")
    st.code("""
import torch
import torch.nn as nn

# A tiny neural network
model = nn.Linear(1, 1)          # 1 input → 1 output (y = w*x + b)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

# Fake training data: y = 2x + 1
X = torch.randn(100, 1)
y = 2 * X + 1 + 0.1 * torch.randn(100, 1)   # Add noise

# Training loop
for epoch in range(100):
    optimizer.zero_grad()          # Clear old gradients
    predictions = model(X)         # Forward pass (y_hat = w*x + b)
    loss = loss_fn(predictions, y) # Loss: how wrong are we?
    loss.backward()                # BACKPROP: compute all gradients
    optimizer.step()               # GRADIENT DESCENT: update weights

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: loss = {loss.item():.4f}")
""", language="python")

# ─── AI USE ──────────────────────────────────────────────────────────────────
with tab2_ai:
    st.markdown("### Gradient Descent Powers ALL of Modern AI")
    st.markdown("""
    <div class="htb-ai-box">
    🧠 When GPT-4, Gemini, or any language model "learns" from text, it runs
    gradient descent <b>billions of times</b>, adjusting billions of weights to reduce prediction loss.
    The math is identical to what you saw above — just at an incomprehensible scale.
    </div>
    """, unsafe_allow_html=True)

    ai_c1, ai_c2 = st.columns(2)
    with ai_c1:
        st.markdown("""
        **Applications:**

        | AI System | What GD Optimizes |
        |-----------|-------------------|
        | GPT / LLaMA | Predicting next token |
        | DALL-E / Stable Diffusion | Image generation quality |
        | AlphaGo | Game-winning strategy |
        | Netflix recs | User rating predictions |
        | Self-driving | Object detection accuracy |
        | Medical AI | Diagnosis confidence |
        """)
    with ai_c2:
        st.markdown("""
        **Common Variants Used in Practice:**

        - **SGD** — one random sample per step; noisy but fast
        - **Mini-batch GD** — small batches (e.g. 32 samples); balances noise vs speed
        - **Adam** — adaptive learning rate per weight; most popular
        - **RMSProp** — like Adam, adjusts learning rate based on recent gradients
        - **AdaGrad** — good for sparse features (NLP, recommendations)

        **Key insight**: All of these are just gradient descent with different tricks
        for choosing the step size and direction.
        """)

# ─── TRY IT ──────────────────────────────────────────────────────────────────
with tab2_try:
    st.markdown("### 🎮 Interactive Gradient Descent Lab")
    st.markdown("Experiment with different learning rates and see what happens!")

    col_ctrl, col_plot = st.columns([1, 2])
    with col_ctrl:
        try_func  = st.selectbox("Loss function:", list(gd_funcs.keys()), key="gd_try_func")
        try_lr    = st.slider("Learning rate:", 0.001, 2.0, 0.1, 0.001,
                              format="%.3f", key="gd_try_lr")
        try_start = st.slider("Starting point:", -5.0, 5.0, 3.0, 0.1, key="gd_try_start")
        try_steps = st.slider("Number of steps:", 1, 50, 20, key="gd_try_steps")

        st.markdown("---")
        st.markdown("**Predict first:**")
        pred = st.radio("What will happen?", [
            "Smooth descent to minimum",
            "Overshoot and bounce",
            "Barely move (too slow)",
            "Explode to infinity",
        ], key="gd_try_pred")

    f_try, df_try = gd_funcs[try_func]
    path_try = [try_start]
    x_t = try_start
    for _ in range(try_steps):
        g = df_try(x_t)
        x_t = x_t - try_lr * g
        x_t = np.clip(x_t, -20, 20)
        path_try.append(float(x_t))

    loss_hist = [f_try(xi) for xi in path_try]
    xs_try    = np.linspace(-5, 5, 300)

    with col_plot:
        fig_try = make_subplots(rows=1, cols=2,
                                subplot_titles=["Loss Surface + GD Path", "Loss vs. Steps"])

        fig_try.add_trace(go.Scatter(x=xs_try, y=f_try(xs_try), mode="lines",
                                     line=dict(color="#9fef00", width=3), name="Loss surface"), row=1, col=1)
        fig_try.add_trace(go.Scatter(x=path_try, y=loss_hist, mode="lines+markers",
                                     line=dict(color="#ff6b6b", width=2),
                                     marker=dict(size=6), name="GD path"), row=1, col=1)
        fig_try.add_trace(go.Scatter(x=[path_try[0]], y=[loss_hist[0]], mode="markers",
                                     marker=dict(color="#FFB703", size=12, symbol="star"),
                                     name="Start"), row=1, col=1)

        fig_try.add_trace(go.Scatter(x=list(range(len(loss_hist))), y=loss_hist,
                                     mode="lines+markers", line=dict(color="#06D6A0"),
                                     marker=dict(size=5), name="Loss over time"), row=1, col=2)

        fig_try.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=350, showlegend=False,
        )
        fig_try.update_xaxes(showgrid=True, gridcolor="#1e2d45")
        fig_try.update_yaxes(showgrid=True, gridcolor="#1e2d45")
        st.plotly_chart(fig_try, use_container_width=True)

    # Diagnose what happened
    final_loss = loss_hist[-1]
    init_loss  = loss_hist[0]
    if abs(final_loss) > 100 or np.isnan(final_loss):
        st.error("💥 The loss exploded! Learning rate is WAY too large. Try < 0.5")
    elif abs(path_try[-1] - path_try[-2]) < 0.001:
        st.success(f"✅ Converged! Final loss = {final_loss:.4f} — the model found the minimum.")
    elif final_loss < init_loss * 0.5:
        st.info(f"📉 Making progress! Loss dropped from {init_loss:.3f} → {final_loss:.3f}. Try more steps.")
    else:
        st.warning(f"⚠️ Not much progress. Check your learning rate or starting point.")


st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════
# SECTION 3: CHAIN RULE & BACKPROPAGATION INTUITION
# ═══════════════════════════════════════════════════════════════════════
st.markdown("## Part 3 — Chain Rule & Backpropagation (Intuition)")
st.markdown("*How does a neural network calculate gradients through many layers?*")

with st.expander("📖 Click to explore the Chain Rule & Backpropagation"):
    bp_c1, bp_c2 = st.columns(2)
    with bp_c1:
        st.markdown("""
        ### The Chain Rule (Simple Version)

        Imagine two gears connected together. Turn gear A → it turns gear B → gear B moves output C.

        If you want to know "how does turning A affect C?", you multiply the ratios:
        - How much does A affect B?
        - How much does B affect C?

        **Chain rule: `dC/dA = (dC/dB) × (dB/dA)`**

        ---
        ### In a Neural Network:

        ```
        Input → Layer 1 → Layer 2 → Output → Loss
        ```

        To update Layer 1's weights, we need:
        - How loss changes w.r.t. Output
        - How Output changes w.r.t. Layer 2
        - How Layer 2 changes w.r.t. Layer 1

        We **multiply these together** using the chain rule.

        This is **backpropagation** — computing gradients backwards through the network.
        """)
    with bp_c2:
        st.markdown("""
        ### Visual: Signal Flowing Backwards

        ```
        FORWARD PASS (prediction):
        Input → [w₁] → hidden → [w₂] → output → Loss

        BACKWARD PASS (learning):
        Loss gradient
            ↓ × dLoss/dOutput
        Output gradient
            ↓ × dOutput/dHidden
        Hidden gradient
            ↓ × dHidden/dInput
        Input gradient

        Each × is a chain rule multiplication!
        ```

        **Why this matters:**
        Even if your network has 100 layers, backprop efficiently computes
        ALL gradients in ONE backward pass using the chain rule.

        This is why deep learning became practical —
        efficient gradient computation at scale.
        """)

        st.markdown("""
        <div class="htb-ai-box">
        🔑 Key insight: PyTorch's <code>loss.backward()</code> runs this chain
        rule automatically. You never have to do it by hand.
        But understanding it helps you debug training failures.
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 4: PARTIAL DERIVATIVES — INTERACTIVE 3D
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 4 — Partial Derivatives: Multi-variable Loss Surfaces")
st.markdown("*Real AI models have millions of weights. The loss depends on ALL of them simultaneously.*")

tab_p1, tab_p2, tab_p3, tab_p4, tab_p5 = st.tabs(
    ["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use", "🎮 Try It"]
)

with tab_p1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What Is a Partial Derivative?

        When a function depends on multiple variables, the **partial derivative** tells
        us the slope in one direction while holding all others fixed.

        ```
        Loss(w₁, w₂) = w₁² + 2·w₂²

        ∂L/∂w₁ = 2·w₁   (pretend w₂ is a constant)
        ∂L/∂w₂ = 4·w₂   (pretend w₁ is a constant)
        ```

        Together, [∂L/∂w₁, ∂L/∂w₂] form the **gradient** — a vector pointing
        in the direction of steepest ascent on the loss surface.

        Gradient descent moves **opposite** to this vector.

        ---
        ### From 1D to Many Dimensions

        | Scenario | What we compute |
        |----------|----------------|
        | 1 weight | 1 derivative |
        | 2 weights | 2 partial derivatives |
        | GPT-4 (1.7 trillion weights) | 1.7 trillion partial derivatives |

        PyTorch computes all of them simultaneously via backpropagation.
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Gradient = vector of partials</b><br/><br/>
        ∇L = [∂L/∂w₁, ∂L/∂w₂, ..., ∂L/∂wₙ]<br/><br/>
        Points in the direction of steepest INCREASE.<br/><br/>
        Gradient descent moves OPPOSITE to it:<br/>
        <b>w ← w − α∇L</b><br/><br/>
        Each weight gets its own individual update.
        </div>
        """, unsafe_allow_html=True)

with tab_p2:
    st.markdown("### 2D Loss Surface — Gradient Descent in 2 Weights")

    col_ctrl, col_viz = st.columns([1, 2])
    with col_ctrl:
        surf_type = st.selectbox("Surface type:", [
            "Bowl (w₁² + 2w₂²)",
            "Elongated bowl (0.5w₁² + 5w₂²)",
            "Saddle (w₁² - w₂²)",
        ], key="pd_surf")
        w1_start = st.slider("Start w₁:", -3.0, 3.0, 2.5, 0.1, key="pd_w1")
        w2_start = st.slider("Start w₂:", -3.0, 3.0, -2.0, 0.1, key="pd_w2")
        lr_pd = st.slider("Learning rate:", 0.01, 0.4, 0.15, 0.01, key="pd_lr")
        n_steps_pd = st.slider("Steps:", 5, 60, 30, key="pd_steps")

    surf_funcs = {
        "Bowl (w₁² + 2w₂²)":           (lambda a, b: a**2 + 2*b**2,   lambda a, b: (2*a, 4*b)),
        "Elongated bowl (0.5w₁² + 5w₂²)": (lambda a, b: 0.5*a**2 + 5*b**2, lambda a, b: (a, 10*b)),
        "Saddle (w₁² - w₂²)":           (lambda a, b: a**2 - b**2,    lambda a, b: (2*a, -2*b)),
    }
    f_surf, grad_surf = surf_funcs[surf_type]

    # Run 2D gradient descent
    w1_h, w2_h = [w1_start], [w2_start]
    w1_c, w2_c = w1_start, w2_start
    for _ in range(n_steps_pd):
        g1, g2 = grad_surf(w1_c, w2_c)
        w1_c -= lr_pd * g1
        w2_c -= lr_pd * g2
        w1_c = np.clip(w1_c, -4, 4)
        w2_c = np.clip(w2_c, -4, 4)
        w1_h.append(w1_c); w2_h.append(w2_c)

    W1g, W2g = np.meshgrid(np.linspace(-3.5, 3.5, 60), np.linspace(-3.5, 3.5, 60))
    Zg = f_surf(W1g, W2g)
    loss_path = [f_surf(a, b) for a, b in zip(w1_h, w2_h)]

    with col_viz:
        fig_pd = make_subplots(rows=1, cols=2,
                                subplot_titles=["Contour map + GD path", "Loss over steps"])
        fig_pd.add_trace(go.Contour(x=np.linspace(-3.5,3.5,60), y=np.linspace(-3.5,3.5,60),
                                     z=Zg, colorscale="Viridis", showscale=False,
                                     contours=dict(start=Zg.min(), end=Zg.max(), size=(Zg.max()-Zg.min())/15)),
                          row=1, col=1)
        fig_pd.add_trace(go.Scatter(x=w1_h, y=w2_h, mode="lines+markers",
                                     line=dict(color="#ff6b6b", width=2),
                                     marker=dict(size=5), name="GD path"), row=1, col=1)
        fig_pd.add_trace(go.Scatter(x=[w1_h[0]], y=[w2_h[0]], mode="markers",
                                     marker=dict(color="#FFB703", size=14, symbol="star"),
                                     name="Start"), row=1, col=1)
        fig_pd.add_trace(go.Scatter(x=[w1_h[-1]], y=[w2_h[-1]], mode="markers",
                                     marker=dict(color="#06D6A0", size=12, symbol="diamond"),
                                     name="End"), row=1, col=1)
        fig_pd.add_trace(go.Scatter(x=list(range(len(loss_path))), y=loss_path,
                                     mode="lines", line=dict(color="#48CAE4", width=2),
                                     name="Loss"), row=1, col=2)
        fig_pd.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font=dict(color="#f0f6fc"), height=370, showlegend=False)
        fig_pd.update_xaxes(showgrid=True, gridcolor="#1e2d45")
        fig_pd.update_yaxes(showgrid=True, gridcolor="#1e2d45")
        st.plotly_chart(fig_pd, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Start loss", f"{loss_path[0]:.3f}")
    m2.metric("Final loss", f"{loss_path[-1]:.3f}")
    m3.metric("Reduction", f"{(1 - loss_path[-1]/(loss_path[0]+1e-9))*100:.1f}%")

    if surf_type.startswith("Saddle"):
        st.warning("⚠️ Saddle point: GD moves toward the center but that's not a minimum — it's a saddle! Real loss surfaces have many saddle points, which is why optimizers like Adam use momentum.")
    elif lr_pd > 0.3 and surf_type.startswith("Elongated"):
        st.warning("⚠️ Oscillating on the elongated bowl — this is why elongated/ill-conditioned loss surfaces are hard to optimize with standard SGD. Adam adapts the learning rate per dimension.")
    else:
        st.success("✅ Smoothly converging. Both weights update independently using their partial derivatives.")

with tab_p3:
    st.code("""
import numpy as np

# 2-variable loss: L(w1, w2) = w1² + 2·w2²
def L(w1, w2):      return w1**2 + 2*w2**2
def dL_dw1(w1, w2): return 2*w1    # partial w.r.t. w1
def dL_dw2(w1, w2): return 4*w2    # partial w.r.t. w2

# 2D Gradient Descent
w1, w2 = 3.0, -2.5    # starting weights
lr = 0.15

for step in range(20):
    g1 = dL_dw1(w1, w2)
    g2 = dL_dw2(w1, w2)
    w1 -= lr * g1       # each weight has its own update
    w2 -= lr * g2
    loss = L(w1, w2)
    if step % 5 == 0:
        print(f"Step {step:2d} | w1={w1:7.4f} | w2={w2:7.4f} | Loss={loss:.5f}")

# Step  0 | w1= 2.1000 | w2=-1.5000 | Loss=  8.9325
# ...
# Step 15 | w1= 0.0276 | w2= 0.0000 | Loss=  0.0008

# In PyTorch: ALL partials computed automatically
# optimizer.zero_grad()
# loss.backward()       ← computes ∂L/∂w for EVERY weight
# optimizer.step()      ← w -= lr * ∂L/∂w for each weight
""", language="python")

with tab_p4:
    st.markdown("""
    **Partial Derivatives in Real AI:**
    - GPT-4 has ~1.7 trillion weights → 1.7 trillion partial derivatives computed per step
    - Each layer contributes its own partial via the chain rule (backprop)
    - PyTorch's `autograd` tracks the computation graph to do this automatically
    - The gradient vector ∇L tells each weight: "move this much, in this direction"

    **Why elongated loss surfaces are hard:** If ∂L/∂w₁ is huge and ∂L/∂w₂ is tiny,
    a single learning rate fits neither well. Adam optimizer solves this by learning a
    different effective learning rate for each weight.
    """)

with tab_p5:
    st.markdown("### 🎮 Numerical Partial Derivative Calculator")
    colA, colB = st.columns(2)
    with colA:
        w1_calc = st.slider("w₁:", -3.0, 3.0, 1.5, 0.1, key="calc_w1")
        w2_calc = st.slider("w₂:", -3.0, 3.0, 1.0, 0.1, key="calc_w2")
    h_num = 1e-5
    L_val = w1_calc**2 + 2*w2_calc**2
    dL1   = ((w1_calc+h_num)**2 + 2*w2_calc**2 - L_val) / h_num
    dL2   = (w1_calc**2 + 2*(w2_calc+h_num)**2 - L_val) / h_num
    with colB:
        st.metric("L(w₁, w₂) = w₁² + 2w₂²", f"{L_val:.4f}")
        st.metric("∂L/∂w₁ (move w₁ this much↓)", f"{dL1:.4f}", delta=f"Exact: {2*w1_calc:.4f}")
        st.metric("∂L/∂w₂ (move w₂ this much↓)", f"{dL2:.4f}", delta=f"Exact: {4*w2_calc:.4f}")


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 5: RATE OF CHANGE
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 5 — Rate of Change in Real AI Systems")

with st.expander("📖 Rate of Change — the Physical Meaning"):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### Rate of Change = How Fast Things Change

        The derivative IS the rate of change. Here's how it appears concretely:

        | Context | Rate of change means... |
        |---------|------------------------|
        | Training loss | Loss falling by X per epoch |
        | Weight update | Weight shifting by X per step |
        | Model accuracy | Accuracy gaining X% per 1000 steps |
        | LR scheduler | Learning rate decaying by X per epoch |

        ### Instantaneous vs Average Rate of Change

        **Average:** `Δy/Δx = (y₂-y₁)/(x₂-x₁)` — over a range

        **Instantaneous:** `dy/dx` — at a single point (the derivative)

        In AI training, we track:
        - Average loss over an epoch
        - Instantaneous gradient at each step
        """)
    with col2:
        # Plot a training loss curve and annotate rate of change
        np.random.seed(5)
        steps_roc = np.arange(0, 200)
        loss_roc = 2.5 * np.exp(-steps_roc/50) + 0.3 + 0.05*np.random.randn(200)

        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=steps_roc, y=loss_roc, mode="lines",
                                      line=dict(color="#9fef00", width=2), name="Training loss"))
        # Annotate rate at two points
        for step, color in [(20, "#F72585"), (150, "#06D6A0")]:
            rate = (loss_roc[step+5] - loss_roc[step-5]) / 10
            fig_roc.add_annotation(x=step, y=loss_roc[step],
                                    text=f"Rate≈{rate:.3f}/step",
                                    showarrow=True, arrowhead=2, arrowcolor=color,
                                    font=dict(color=color, size=11), ax=40, ay=-30)
        fig_roc.update_layout(
            title="Training loss — rate of change tells us learning speed",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=300,
            xaxis=dict(showgrid=True, gridcolor="#1e2d45", title="Training step"),
            yaxis=dict(showgrid=True, gridcolor="#1e2d45", title="Loss"),
        )
        st.plotly_chart(fig_roc, use_container_width=True)
        st.caption("Near the start: steep negative rate (fast learning). Near the end: near-zero rate (converged).")


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# JUPYTER NOTEBOOK DOWNLOAD
# ══════════════════════════════════════════════════════════════════════
st.markdown("## 📓 Calculus Lab Notebook")
st.markdown("Download and run this Jupyter notebook to practice calculus with code:")

nb_cols = st.columns([2, 1])
with nb_cols[0]:
    st.markdown("""
    **The notebook includes:**
    - Plotting functions and tangent lines
    - Numerical derivatives from scratch
    - Finding minima/maxima
    - Building gradient descent step by step
    - 3D partial derivative surface
    - Coding challenges with TODO cells
    """)
with nb_cols[1]:
    try:
        with open("notebooks/calculus_lab.ipynb", "rb") as f:
            nb_bytes = f.read()
        st.download_button(
            label="⬇️ Download calculus_lab.ipynb",
            data=nb_bytes,
            file_name="calculus_lab.ipynb",
            mime="application/json",
            use_container_width=True,
        )
    except FileNotFoundError:
        st.warning("Run `python notebooks/generate_notebooks.py` first to create the notebook.")
    st.info("Open with: `jupyter notebook` or VS Code + Jupyter extension")

with st.expander("🆕 Never used Jupyter before? Here's how to set it up (click to open)"):
    st.markdown("""
    ### How to Open a Jupyter Notebook — Step by Step

    **Step 1 — Install Jupyter** (if you haven't yet):
    ```bash
    pip install notebook
    ```

    **Step 2 — Download the `.ipynb` file** using the button above.
    Save it somewhere easy to find, like your Desktop.

    **Step 3 — Open your terminal / command prompt.**
    - Windows: press `Win + R`, type `cmd`, press Enter
    - Mac: press `Cmd + Space`, type `terminal`, press Enter

    **Step 4 — Navigate to the folder where you saved the file:**
    ```bash
    cd Desktop
    ```

    **Step 5 — Start Jupyter:**
    ```bash
    jupyter notebook
    ```
    This opens a browser tab automatically.

    **Step 6 — Click the `.ipynb` file** in the browser to open it.

    **Step 7 — Run a cell** by clicking on it and pressing `Shift + Enter`.

    ---
    **Alternative: Use VS Code (easier for beginners)**
    1. Download VS Code for free at code.visualstudio.com
    2. Install the "Jupyter" extension (search in Extensions panel)
    3. Open the `.ipynb` file directly in VS Code
    4. Click the ▶ button next to each cell to run it

    ---
    **Alternative: Use Google Colab (no installation needed!)**
    1. Go to colab.research.google.com
    2. Click File → Upload notebook
    3. Upload the `.ipynb` file
    4. Run cells with `Shift + Enter` — works in any browser!
    """)

st.markdown("---")
st.markdown("### ✅ Calculus Checkpoint")
c1, c2, c3 = st.columns(3)
c1.success("Concept: Derivative = slope at a point. Tells direction to move.")
c2.success("Algorithm: Gradient descent = follow the slope downhill, step by step.")
c3.success("AI link: Every neural network trains using gradient descent + chain rule.")

# ── Navigation ────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### What's next?")
st.caption("You've learned how AI **learns**. Now see how it **represents data**.")
nav1, nav2, nav3 = st.columns([1, 4, 1])
with nav1:
    st.page_link("app.py", label="← Home")
with nav3:
    st.page_link("pages/2_Linear_Algebra.py", label="Linear Algebra →")
