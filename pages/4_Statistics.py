"""
Statistics for AI Engineering
================================
Topics: mean, median, variance, std dev, outliers, correlation, regression,
        train/test split, bias-variance, evaluation metrics
"""

import streamlit as st
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from theme import apply_theme
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

st.set_page_config(page_title="Statistics · AI Math Lab", page_icon="📊", layout="wide")

apply_theme()



st.markdown('''
<div class="htb-title-orange">&gt;_ Statistics for AI Engineering<span class="cursor" style="color:#ff9f43;">█</span></div>
<div style="color:#6e7c96;font-family:'JetBrains Mono',monospace;font-size:0.82rem;margin-top:0.3rem;">
// Before training, understand your data. Garbage in = garbage out.
</div>
''', unsafe_allow_html=True)
st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 1: DATA EXPLORATION BASICS
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 1 — Understanding Data: Mean, Variance, Outliers")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use", "🎮 Try It"]
)

with tab1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What Is Statistics?

        Before you train any AI model, you need to understand your data.
        Statistics is the toolkit for doing that.

        ---
        ### The Core Descriptive Statistics

        **Mean (Average):**
        ```
        mean = (x₁ + x₂ + ... + xₙ) / n
        ```
        The "center" of your data. Problem: sensitive to outliers.

        **Median:**
        Middle value when sorted. More robust to outliers than mean.

        **Variance (σ²):**
        ```
        variance = average of (each value - mean)²
        ```
        How spread out is your data? Large variance = wide spread.

        **Standard Deviation (σ):**
        ```
        std = √variance
        ```
        Same units as original data. "Average distance from the mean."

        ---
        ### Outliers

        **Outlier:** A value far from the rest of the data.

        Common detection: any value more than 3σ from the mean is suspicious.

        **Why outliers matter in AI:**
        - They distort model training
        - They make mean unreliable
        - They can indicate data errors OR rare important events (fraud!)

        ---
        ### Correlation vs Causation

        **Correlation:** Two variables tend to move together.
        - r = +1: perfectly positively correlated
        - r = 0: no linear relationship
        - r = -1: perfectly negatively correlated

        **Causation:** One variable CAUSES the other.

        > "Ice cream sales and drowning rates are correlated. Ice cream doesn't cause drowning."
        > Both are caused by hot weather (confounding variable).
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Quick Reference</b><br/><br/>
        📊 <b>Mean</b> — center, sensitive to outliers<br/><br/>
        📍 <b>Median</b> — middle value, robust<br/><br/>
        📏 <b>Variance</b> — average squared deviation<br/><br/>
        📐 <b>Std Dev</b> — √variance, same units<br/><br/>
        🔗 <b>Correlation</b> — how two vars move together<br/><br/>
        ⚠️ <b>Outlier</b> — value far from the rest
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="htb-insight">
        🧪 <b>AI Preprocessing Checklist:</b><br/>
        1. Check mean & std of each feature<br/>
        2. Visualize distributions<br/>
        3. Detect & handle outliers<br/>
        4. Check correlations<br/>
        5. Normalize if needed<br/><br/>
        Skip these steps → bad model performance
        </div>
        """, unsafe_allow_html=True)

with tab2:
    st.markdown("### Interactive Data Explorer")

    col_ctrl, col_viz = st.columns([1, 2])
    with col_ctrl:
        n_points = st.slider("Dataset size:", 20, 200, 80, 10, key="stats_n")
        noise    = st.slider("Noise (spread):", 0.1, 5.0, 1.5, 0.1, key="stats_noise")
        n_outliers = st.slider("Number of outliers:", 0, 10, 2, 1, key="stats_outliers")
        show_mean   = st.checkbox("Show mean", True, key="stats_show_mean")
        show_median = st.checkbox("Show median", True, key="stats_show_median")
        show_std    = st.checkbox("Show ±1 std dev", True, key="stats_show_std")

    np.random.seed(99)
    data = np.random.normal(5, noise, n_points)
    if n_outliers > 0:
        outlier_vals = np.random.choice([-3, 12, 15, -5, 18], n_outliers)
        data = np.concatenate([data, outlier_vals[:n_outliers]])
    np.random.shuffle(data)

    mean_val   = data.mean()
    median_val = np.median(data)
    std_val    = data.std()

    with col_viz:
        fig_stats = make_subplots(rows=2, cols=1, subplot_titles=["Data points", "Distribution"],
                                  row_heights=[0.35, 0.65])

        # Strip plot (jittered)
        jitter = np.random.uniform(-0.2, 0.2, len(data))
        is_out = np.abs(data - mean_val) > 3 * std_val
        fig_stats.add_trace(go.Scatter(
            x=data[~is_out], y=jitter[~is_out], mode="markers",
            marker=dict(color="#48CAE4", size=7, opacity=0.7),
            name="Data"), row=1, col=1)
        if is_out.any():
            fig_stats.add_trace(go.Scatter(
                x=data[is_out], y=jitter[is_out], mode="markers",
                marker=dict(color="#bd93f9", size=12, symbol="x"),
                name="Outliers"), row=1, col=1)

        if show_mean:
            fig_stats.add_vline(x=mean_val, line_color="#FFB703", line_width=2,
                                annotation_text=f"Mean={mean_val:.2f}", row=1, col=1)
        if show_median:
            fig_stats.add_vline(x=median_val, line_color="#ff9f43", line_width=2,
                                line_dash="dash", annotation_text=f"Median={median_val:.2f}", row=1, col=1)

        # Histogram
        fig_stats.add_trace(go.Histogram(
            x=data, nbinsx=30, name="Distribution",
            marker_color="#9fef00", opacity=0.7,
            histnorm=""), row=2, col=1)

        if show_std:
            fig_stats.add_vrect(x0=mean_val - std_val, x1=mean_val + std_val,
                                fillcolor="rgba(255,183,3,0.13)", line_width=0,
                                annotation_text="±1σ", row=2, col=1)
            fig_stats.add_vrect(x0=mean_val - 2*std_val, x1=mean_val + 2*std_val,
                                fillcolor="rgba(255,183,3,0.07)", line_width=0, row=2, col=1)

        fig_stats.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=500, showlegend=False,
        )
        fig_stats.update_xaxes(showgrid=True, gridcolor="#1e2d45")
        fig_stats.update_yaxes(showgrid=True, gridcolor="#1e2d45")
        st.plotly_chart(fig_stats, use_container_width=True)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Mean", f"{mean_val:.2f}")
    m2.metric("Median", f"{median_val:.2f}")
    m3.metric("Std Dev", f"{std_val:.2f}")
    m4.metric("Min", f"{data.min():.2f}")
    m5.metric("Max", f"{data.max():.2f}")

    if abs(mean_val - median_val) > std_val * 0.3:
        st.warning("⚠️ Mean and median are quite different — likely skewed data or outliers present. Outliers are pulling the mean away from the center.")

with tab3:
    st.code("""
import numpy as np
import pandas as pd

# ── Generate sample dataset ───────────────────────────────────────────
np.random.seed(42)
data = np.random.normal(loc=5.0, scale=1.5, size=100)

# Add some outliers (common in real data)
data = np.append(data, [15, -3, 20])

# ── Basic descriptive statistics ──────────────────────────────────────
print("Count:    ", len(data))
print("Mean:     ", data.mean().round(3))
print("Median:   ", np.median(data).round(3))
print("Std Dev:  ", data.std().round(3))
print("Variance: ", data.var().round(3))
print("Min/Max:  ", data.min().round(2), "/", data.max().round(2))

# ── Detect outliers using the 3σ rule ─────────────────────────────────
mean, std = data.mean(), data.std()
outliers = data[np.abs(data - mean) > 3 * std]
print("Outliers:", outliers.round(2))   # [15, 20]

# ── With pandas (most common in AI workflows) ─────────────────────────
df = pd.DataFrame({'value': data, 'category': np.random.choice(['A', 'B'], len(data))})
print(df['value'].describe())
# count    103.000000
# mean       5.156...
# std        2.058...
# min       -3.000000
# 25%        4.232...
# 50%        5.044... ← median
# 75%        6.117...
# max       20.000000

# ── Correlation ───────────────────────────────────────────────────────
x = np.array([1, 2, 3, 4, 5])
y = 2 * x + np.random.normal(0, 0.5, 5)   # y ≈ 2x + noise

r = np.corrcoef(x, y)[0, 1]
print(f"Pearson correlation r = {r:.3f}")   # ≈ 0.99 (strong positive)

# Feature correlation matrix (important before training!)
df2 = pd.DataFrame({'x1': x, 'x2': np.random.randn(5), 'y': y})
print(df2.corr())
""", language="python")

with tab4:
    st.markdown("""
    <div class="htb-ai-box">
    📊 <b>Exploratory Data Analysis (EDA)</b> — understanding your data with statistics — is the
    first step in any AI project. Bad data → bad model, no matter how sophisticated the algorithm.
    </div>
    """, unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        **Statistics in the AI Pipeline:**

        1. **Before training**: understand feature distributions, find outliers, check correlations
        2. **Feature engineering**: normalize (mean=0, std=1) so all features are on same scale
        3. **During training**: track loss statistics, gradient norms
        4. **After training**: evaluate with statistical metrics (accuracy, F1, AUC-ROC)
        5. **In production**: detect data drift (did the distribution change?)
        """)
    with c2:
        st.markdown("""
        **Feature Normalization:**
        ```python
        # Before: house sizes [1000, 2000, 1500]
        # income: [50000, 80000, 60000]
        # Model struggles: scales wildly different!

        # StandardScaler: (x - mean) / std
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        # Now: both features have mean=0, std=1
        # Model can learn weights fairly for both!
        ```

        **Why normalize?** Gradient descent converges MUCH faster when features are on the same scale.
        Without normalization, some weights get updated too much, others too little.
        """)

with tab5:
    st.markdown("### 🎮 Outlier Effect Experiment")
    st.markdown("See how adding/removing outliers changes the mean vs. median — and what this does to AI models.")

    col_exp1, col_exp2 = st.columns([1, 2])
    with col_exp1:
        base_size = st.slider("Dataset size:", 20, 100, 50, key="out_base")
        outlier_magnitude = st.slider("Outlier magnitude:", 3, 50, 20, key="out_mag")
        n_out = st.slider("Number of outliers:", 0, 10, 3, key="out_count")

    np.random.seed(7)
    base_data = np.random.normal(10, 2, base_size)
    outlier_data = np.random.choice([1, -1], n_out) * outlier_magnitude + 10
    full_data = np.concatenate([base_data, outlier_data]) if n_out > 0 else base_data

    with col_exp2:
        fig_out = go.Figure()
        x_sorted = np.sort(full_data)
        is_outlier = np.abs(full_data - 10) > 6

        fig_out.add_trace(go.Scatter(
            x=list(range(len(full_data[~is_outlier]))),
            y=full_data[~is_outlier],
            mode="markers", name="Normal data",
            marker=dict(color="#48CAE4", size=8),
        ))
        if is_outlier.any():
            fig_out.add_trace(go.Scatter(
                x=[len(full_data[~is_outlier]) + i for i in range(is_outlier.sum())],
                y=full_data[is_outlier],
                mode="markers", name="Outliers",
                marker=dict(color="#bd93f9", size=12, symbol="star"),
            ))

        fig_out.add_hline(y=full_data.mean(), line_color="#FFB703", line_width=2,
                           annotation_text=f"Mean = {full_data.mean():.2f}")
        fig_out.add_hline(y=np.median(full_data), line_color="#ff9f43", line_width=2, line_dash="dash",
                           annotation_text=f"Median = {np.median(full_data):.2f}")

        fig_out.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=320, legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_out, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Mean", f"{full_data.mean():.2f}")
    m2.metric("Median", f"{np.median(full_data):.2f}")
    m3.metric("Outlier pull on mean", f"{abs(full_data.mean() - np.median(full_data)):.2f}")

    if n_out > 0:
        st.warning(f"🚨 Outliers are pulling the mean to {full_data.mean():.2f} while the true center is near {np.median(full_data):.2f}. If you trained a model on this unprocessed data, it would be confused by the outliers!")


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 2: LINEAR REGRESSION
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 2 — Linear Regression: Finding Patterns in Data")

tab_r1, tab_r2, tab_r3, tab_r4, tab_r5 = st.tabs(
    ["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use", "🎮 Try It"]
)

with tab_r1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What Is Linear Regression?

        **Linear regression** finds the best straight line through data.

        > "Given house size, predict price."

        The line: `y = m × x + b`
        - **m** = slope (how much y changes per unit x)
        - **b** = intercept (y when x=0)

        **"Best" line** = the line that minimizes the total prediction error.

        ---
        ### How It Works (The Connection to Calculus!)

        1. Measure **residuals**: difference between prediction and truth
        2. Compute **loss** (Mean Squared Error): average of residuals²
        3. Use **gradient descent** to adjust m and b to minimize loss

        ```
        MSE = (1/n) × Σ (y_true - y_pred)²
        ```

        ---
        ### Train / Test Split

        One of the most important ideas in AI:

        - **Training set** (~80%): data the model learns from
        - **Test set** (~20%): data the model has NEVER seen

        Why? To measure if the model **generalizes** to new data,
        not just memorized the training examples.

        ---
        ### Bias vs Variance

        - **High bias** (underfitting): model too simple, misses the pattern
        - **High variance** (overfitting): model too complex, memorizes noise
        - **Sweet spot**: just complex enough to capture the real pattern
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Regression Variants in AI</b><br/><br/>
        📏 <b>Linear Regression</b><br/>
        Continuous output (price, temperature)<br/><br/>
        📊 <b>Logistic Regression</b><br/>
        Binary output (0 or 1, spam or not)<br/>
        Despite the name, it's a classifier!<br/><br/>
        🌳 <b>Polynomial Regression</b><br/>
        Curved relationships<br/><br/>
        🤖 <b>Neural Networks</b><br/>
        Many regression layers stacked<br/>
        Can fit any pattern
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="htb-insight">
        🎯 <b>Train/Test Rule:</b><br/>
        Never evaluate your model on the data it trained on!<br/><br/>
        Good training loss + bad test loss = OVERFITTING<br/>
        Bad training loss = UNDERFITTING<br/>
        Good both = 🎉
        </div>
        """, unsafe_allow_html=True)

with tab_r2:
    st.markdown("### Interactive Regression Demo")

    col_ctrl, col_viz = st.columns([1, 2])
    with col_ctrl:
        true_slope = st.slider("True relationship slope:", -3.0, 3.0, 1.5, 0.1, key="reg_slope")
        true_intercept = st.slider("True intercept:", -5.0, 5.0, 2.0, 0.5, key="reg_intercept")
        noise_reg = st.slider("Data noise:", 0.0, 5.0, 1.5, 0.1, key="reg_noise")
        n_reg = st.slider("Data points:", 10, 150, 50, 5, key="reg_n")
        show_residuals = st.checkbox("Show residuals", False, key="reg_residuals")
        show_split = st.checkbox("Show train/test split", True, key="reg_split")

    np.random.seed(42)
    X_reg = np.random.uniform(0, 10, n_reg)
    y_reg = true_slope * X_reg + true_intercept + np.random.normal(0, noise_reg, n_reg)

    # Fit regression line
    slope_fit, intercept_fit, r_value, p_value, _ = stats.linregress(X_reg, y_reg)
    y_pred_reg = slope_fit * X_reg + intercept_fit
    mse_reg = np.mean((y_reg - y_pred_reg)**2)
    r2 = r_value**2

    # Train/test split
    split = int(n_reg * 0.8)
    idx = np.argsort(X_reg)
    X_sorted, y_sorted, y_pred_sorted = X_reg[idx], y_reg[idx], y_pred_reg[idx]

    with col_viz:
        fig_reg = go.Figure()

        if show_split:
            train_idx = idx[:split]
            test_idx  = idx[split:]
            fig_reg.add_trace(go.Scatter(
                x=X_reg[train_idx], y=y_reg[train_idx], mode="markers",
                marker=dict(color="#48CAE4", size=8, opacity=0.8),
                name="Train data",
            ))
            fig_reg.add_trace(go.Scatter(
                x=X_reg[test_idx], y=y_reg[test_idx], mode="markers",
                marker=dict(color="#bd93f9", size=10, symbol="diamond"),
                name="Test data",
            ))
        else:
            fig_reg.add_trace(go.Scatter(
                x=X_reg, y=y_reg, mode="markers",
                marker=dict(color="#48CAE4", size=8, opacity=0.8),
                name="Data",
            ))

        # Regression line
        x_line = np.linspace(X_reg.min(), X_reg.max(), 100)
        y_line = slope_fit * x_line + intercept_fit
        fig_reg.add_trace(go.Scatter(
            x=x_line, y=y_line, mode="lines", name=f"Fit: y={slope_fit:.2f}x+{intercept_fit:.2f}",
            line=dict(color="#FFB703", width=3),
        ))

        # Residuals
        if show_residuals:
            for xi, yi, ypi in zip(X_reg, y_reg, y_pred_reg):
                fig_reg.add_shape(type="line", x0=xi, y0=yi, x1=xi, y1=ypi,
                                  line=dict(color="rgba(247,37,133,0.53)", width=1))

        fig_reg.update_layout(
            title=f"Linear Regression | R² = {r2:.3f} | MSE = {mse_reg:.3f}",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=400,
            xaxis=dict(showgrid=True, gridcolor="#1e2d45"),
            yaxis=dict(showgrid=True, gridcolor="#1e2d45"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_reg, use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fitted slope", f"{slope_fit:.3f}", delta=f"True: {true_slope:.1f}")
    m2.metric("Fitted intercept", f"{intercept_fit:.3f}", delta=f"True: {true_intercept:.1f}")
    m3.metric("R² (explained variance)", f"{r2:.3f}")
    m4.metric("MSE", f"{mse_reg:.3f}")

    if r2 > 0.9:
        st.success("🎯 Excellent fit! The model explains >90% of the variance.")
    elif r2 > 0.6:
        st.info("👍 Decent fit. Some unexplained variance — maybe add more features or use a non-linear model.")
    else:
        st.warning("⚠️ Poor fit. The linear model isn't capturing the pattern well.")

with tab_r3:
    st.code("""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ── Generate data ─────────────────────────────────────────────────────
np.random.seed(42)
n = 200

# Simulate: house price = 200 * area + 50000 + noise
area    = np.random.uniform(50, 200, n)   # house area (m²)
noise   = np.random.normal(0, 10000, n)   # random variation
price   = 200 * area + 50000 + noise      # true relationship

# ── Train/test split ──────────────────────────────────────────────────
X = area.reshape(-1, 1)   # sklearn needs 2D input
y = price

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# ── Fit linear regression ─────────────────────────────────────────────
model = LinearRegression()
model.fit(X_train, y_train)       # Learn slope and intercept

print(f"Slope (price per m²): {model.coef_[0]:.2f}")      # ≈ 200
print(f"Intercept: {model.intercept_:.2f}")                # ≈ 50000

# ── Evaluate on test set (data model never saw!) ──────────────────────
y_pred_train = model.predict(X_train)
y_pred_test  = model.predict(X_test)

train_mse = mean_squared_error(y_train, y_pred_train)
test_mse  = mean_squared_error(y_test, y_pred_test)
train_r2  = r2_score(y_train, y_pred_train)
test_r2   = r2_score(y_test, y_pred_test)

print(f"Train MSE: {train_mse:.0f}  | Train R²: {train_r2:.3f}")
print(f"Test  MSE: {test_mse:.0f}  | Test  R²: {test_r2:.3f}")
# If test_r2 << train_r2: overfitting!
# If both are low: underfitting!

# ── Predict a new house ───────────────────────────────────────────────
new_area = np.array([[120]])   # 120 m² house
predicted_price = model.predict(new_area)
print(f"Predicted price for 120m²: ${predicted_price[0]:,.0f}")
""", language="python")

with tab_r4:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        **Regression in AI Engineering:**

        | Task | Regression Model |
        |------|-----------------|
        | House price prediction | Multiple linear regression |
        | Stock forecasting | Time-series regression |
        | Age estimation from image | CNN + regression head |
        | Energy consumption prediction | Gradient boosted regression |
        | LLM training (loss minimization) | Regression on probability |

        **R² (R-squared):**
        - R² = 1.0 → perfect prediction
        - R² = 0.0 → model is no better than guessing the mean
        - R² < 0 → model is WORSE than guessing the mean (very bad!)
        """)
    with c2:
        st.markdown("""
        **The Overfitting/Underfitting Trade-off:**

        This is called the **bias-variance trade-off** — one of the most important
        concepts in all of machine learning.

        ```
        Model complexity:
        Too simple   → HIGH BIAS, low variance (underfitting)
        Just right   → balanced (good generalization)
        Too complex  → low bias, HIGH VARIANCE (overfitting)

        Signs of overfitting:
        - Train accuracy: 99%
        - Test accuracy:  65%
        → Model memorized training data

        Solution: regularization, dropout, early stopping,
                  more training data, simpler model
        ```
        """)

with tab_r5:
    st.markdown("### 🎮 Overfitting vs Underfitting Lab")
    st.markdown("See how model complexity affects train vs test performance — the core tension in all of ML!")

    col_l, col_r = st.columns([1, 2])
    with col_l:
        true_poly_deg = st.selectbox("True data relationship:", [1, 2, 3], index=1,
                                      format_func=lambda x: f"Degree {x}", key="ov_true")
        model_deg  = st.slider("Model complexity (polynomial degree):", 1, 10, 1, key="ov_deg")
        data_noise = st.slider("Data noise:", 0.1, 3.0, 1.0, 0.1, key="ov_noise")
        data_size  = st.slider("Training data size:", 10, 100, 30, 5, key="ov_size")

    np.random.seed(21)
    X_ov = np.random.uniform(-3, 3, data_size)
    # True relationship
    if true_poly_deg == 1:
        y_true = 1.5 * X_ov + 1
    elif true_poly_deg == 2:
        y_true = 0.5 * X_ov**2 - X_ov + 1
    else:
        y_true = 0.2 * X_ov**3 - X_ov + 1

    y_ov = y_true + np.random.normal(0, data_noise, data_size)

    # Test data (unseen)
    X_test_ov = np.linspace(-3, 3, 60)
    if true_poly_deg == 1:
        y_test_true = 1.5 * X_test_ov + 1
    elif true_poly_deg == 2:
        y_test_true = 0.5 * X_test_ov**2 - X_test_ov + 1
    else:
        y_test_true = 0.2 * X_test_ov**3 - X_test_ov + 1
    y_test_ov = y_test_true + np.random.normal(0, data_noise, 60)

    # Fit polynomial
    X_line = np.linspace(-3.5, 3.5, 200)
    try:
        coeffs    = np.polyfit(X_ov, y_ov, model_deg)
        y_fit_tr  = np.polyval(coeffs, X_ov)
        y_fit_ln  = np.polyval(coeffs, X_line)
        y_fit_te  = np.polyval(coeffs, X_test_ov)

        train_mse_ov = np.mean((y_ov - y_fit_tr)**2)
        test_mse_ov  = np.mean((y_test_ov - y_fit_te)**2)
    except Exception:
        train_mse_ov = test_mse_ov = 999.0
        y_fit_ln = X_line * 0

    with col_r:
        fig_ov = go.Figure()
        fig_ov.add_trace(go.Scatter(x=X_ov, y=y_ov, mode="markers",
                                    marker=dict(color="#48CAE4", size=8), name="Training data"))
        fig_ov.add_trace(go.Scatter(x=X_test_ov, y=y_test_ov, mode="markers",
                                    marker=dict(color="#bd93f9", size=6, opacity=0.5), name="Test data"))
        # True curve
        fig_ov.add_trace(go.Scatter(x=X_line, y=np.polyval(
            np.polyfit(X_test_ov, y_test_true, true_poly_deg), X_line),
            mode="lines", name="True relationship",
            line=dict(color="#ff9f43", width=2, dash="dash")))
        # Fitted model
        y_fit_clipped = np.clip(y_fit_ln, -20, 20)
        fig_ov.add_trace(go.Scatter(x=X_line, y=y_fit_clipped, mode="lines",
                                    name=f"Model (degree {model_deg})",
                                    line=dict(color="#FFB703", width=3)))

        fig_ov.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=350,
            xaxis=dict(showgrid=True, gridcolor="#1e2d45", range=[-4, 4]),
            yaxis=dict(showgrid=True, gridcolor="#1e2d45", range=[-15, 15]),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_ov, use_container_width=True)

    m1, m2 = st.columns(2)
    m1.metric("Train MSE", f"{min(train_mse_ov, 999):.3f}")
    m2.metric("Test MSE", f"{min(test_mse_ov, 999):.3f}",
              delta=f"{(test_mse_ov - train_mse_ov):.2f}" if test_mse_ov < 999 else "overflow")

    if test_mse_ov > 5 * train_mse_ov and train_mse_ov < 5:
        st.error("🚨 OVERFITTING! Model is memorizing training noise, not learning the real pattern. Test MSE >> Train MSE.")
    elif train_mse_ov > 3:
        st.warning("⚠️ UNDERFITTING: Model is too simple. It can't even fit the training data well.")
    else:
        st.success("✅ Good fit! Train and test performance are balanced.")


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 3: CORRELATION DEEP DIVE
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 3 — Correlation: How Variables Move Together")

tab_cor1, tab_cor2, tab_cor3, tab_cor4, tab_cor5 = st.tabs(
    ["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use", "🎮 Try It"]
)

with tab_cor1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What Is Correlation?

        **Pearson correlation coefficient r** measures the **linear relationship**
        between two variables. It ranges from -1 to +1:

        - **r = +1**: perfect positive linear relationship (as x goes up, y goes up proportionally)
        - **r = 0**: no linear relationship (knowing x tells you nothing about y)
        - **r = -1**: perfect negative linear relationship (as x goes up, y goes down proportionally)

        ### The Formula

        ```
        r = Σ[(xᵢ - x̄)(yᵢ - ȳ)] / (n × σₓ × σᵧ)
        ```

        Intuitively: measures whether x and y vary **together** (same direction)
        or **against** each other (opposite directions).

        ---
        ### ⚠️ Correlation ≠ Causation

        - Ice cream sales and drowning rates: **r ≈ 0.85** (hot weather causes both)
        - Shoe size and reading ability in children: **r ≈ 0.7** (age causes both)
        - Nicolas Cage movies and pool drownings: **r ≈ 0.67** (pure coincidence!)

        **In AI:** correlated features can cause problems —
        redundant features, multicollinearity in regression,
        misleading feature importance scores.
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Correlation Interpretation:</b><br/><br/>
        |r| > 0.9 → Very strong<br/>
        |r| > 0.7 → Strong<br/>
        |r| > 0.5 → Moderate<br/>
        |r| > 0.3 → Weak<br/>
        |r| < 0.3 → Negligible<br/><br/>
        <b>Other correlation types:</b><br/>
        • Spearman: rank-based, handles non-linear monotonic<br/>
        • Kendall: concordance of pairs<br/>
        • Point-biserial: continuous vs binary
        </div>
        """, unsafe_allow_html=True)

with tab_cor2:
    st.markdown("### Interactive Correlation Explorer")

    col_ctrl, col_viz = st.columns([1, 2])
    with col_ctrl:
        target_r  = st.slider("Target correlation r:", -1.0, 1.0, 0.7, 0.05, key="cor_r")
        n_cor     = st.slider("Sample size:", 30, 500, 150, 10, key="cor_n")
        add_outlier_cor = st.checkbox("Add outliers", False, key="cor_outlier")

    np.random.seed(42)
    x_cor  = np.random.normal(0, 1, n_cor)
    noise  = np.random.normal(0, np.sqrt(max(1 - target_r**2, 0.001)), n_cor)
    y_cor  = target_r * x_cor + noise

    if add_outlier_cor:
        x_cor = np.append(x_cor, [3.5, -3.5, 4.0])
        y_cor = np.append(y_cor, [-3.5, 3.5, -4.0])

    r_actual = np.corrcoef(x_cor, y_cor)[0, 1]
    m_fit    = np.polyfit(x_cor, y_cor, 1)
    x_line_cor = np.linspace(x_cor.min(), x_cor.max(), 100)

    with col_viz:
        fig_cor = go.Figure()
        fig_cor.add_trace(go.Scatter(x=x_cor, y=y_cor, mode="markers",
                                      marker=dict(color="#48CAE4", size=7, opacity=0.7), name="Data"))
        fig_cor.add_trace(go.Scatter(x=x_line_cor, y=np.polyval(m_fit, x_line_cor),
                                      mode="lines", line=dict(color="#bd93f9", width=2),
                                      name=f"Trend (r={r_actual:.3f})"))
        fig_cor.update_layout(
            title=f"Pearson r = {r_actual:.3f} | Target r = {target_r:.2f}",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=360,
            xaxis=dict(showgrid=True, gridcolor="#1e2d45", title="Variable X"),
            yaxis=dict(showgrid=True, gridcolor="#1e2d45", title="Variable Y"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_cor, use_container_width=True)

    m1, m2 = st.columns(2)
    m1.metric("Actual r", f"{r_actual:.4f}")
    m2.metric("r²  (variance explained)", f"{r_actual**2:.4f}",
               help="r² = fraction of variance in Y explained by X")

    strength = ("Very strong" if abs(r_actual) > 0.9 else "Strong" if abs(r_actual) > 0.7
                else "Moderate" if abs(r_actual) > 0.5 else "Weak" if abs(r_actual) > 0.3 else "Negligible")
    direction = "positive" if r_actual > 0.05 else "negative" if r_actual < -0.05 else "none"
    st.info(f"**Interpretation:** {strength} {direction} linear correlation. r² = {r_actual**2:.3f} means X explains {r_actual**2*100:.1f}% of variance in Y.")

with tab_cor3:
    st.code("""
import numpy as np
import pandas as pd

# ── Pearson correlation ───────────────────────────────────────────────
x = np.array([2, 4, 5, 7, 9, 10])
y = np.array([3, 6, 4, 8, 10, 12])

r = np.corrcoef(x, y)[0, 1]
print(f"Pearson r = {r:.4f}")   # 0.9571

# Manual calculation (to understand the formula)
x_centered = x - x.mean()
y_centered = y - y.mean()
r_manual = np.sum(x_centered * y_centered) / (len(x) * x.std() * y.std())
print(f"Manual r = {r_manual:.4f}")  # same!

# ── Feature correlation matrix (critical in ML) ───────────────────────
import pandas as pd
np.random.seed(42)
df = pd.DataFrame({
    'area':     np.random.uniform(50, 200, 100),
    'bedrooms': np.random.randint(1, 6, 100),
    'age':      np.random.uniform(0, 50, 100),
})
df['price'] = 250 * df['area'] + 15000 * df['bedrooms'] - 500 * df['age'] + \
              np.random.normal(0, 15000, 100)

corr_matrix = df.corr()
print("\\nFeature correlation matrix:")
print(corr_matrix.round(3))

# Features highly correlated with each other = multicollinearity
# Can hurt regression model stability
# Solution: remove one of the correlated features, or use regularization

# ── Spearman (rank-based) correlation ────────────────────────────────
from scipy.stats import spearmanr
x2 = np.array([1, 2, 3, 4, 5])
y2 = np.array([1, 4, 9, 16, 25])   # non-linear, but monotonic
print(f"\\nPearson  r = {np.corrcoef(x2,y2)[0,1]:.3f}")  # 0.975
r_sp, _ = spearmanr(x2, y2)
print(f"Spearman r = {r_sp:.3f}")   # 1.0 — perfect monotonic!
""", language="python")

with tab_cor4:
    st.markdown("""
    **Correlation in AI Engineering:**

    | Task | How correlation is used |
    |------|------------------------|
    | **Feature selection** | Remove features with r>0.95 to each other — they're redundant |
    | **Data analysis** | Understand which features predict the target before training |
    | **Model debugging** | If features are correlated, gradient updates can conflict |
    | **Recommendation systems** | User-user or item-item correlation = collaborative filtering |
    | **Anomaly detection** | Sudden change in feature correlations = data drift |
    | **NLP** | PMI (co-occurrence) is a correlation-like metric for word relationships |
    """)

with tab_cor5:
    st.markdown("### 🎮 Correlation Matrix Explorer")
    st.markdown("Upload or generate multi-feature data and explore correlations:")

    np.random.seed(7)
    n_feats = st.slider("Number of features:", 3, 8, 5, key="corr_feats")
    n_samp_cor = st.slider("Sample size:", 50, 500, 200, key="corr_samp")

    # Generate features with some correlations
    base = np.random.randn(n_samp_cor)
    features = {}
    for i in range(n_feats):
        r_to_base = np.random.uniform(-0.9, 0.9)
        noise_f   = np.random.normal(0, np.sqrt(max(1-r_to_base**2, 0.01)), n_samp_cor)
        features[f"feat_{i+1}"] = r_to_base * base + noise_f

    df_cor = pd.DataFrame(features)
    corr_df = df_cor.corr()

    fig_heatmap = go.Figure(go.Heatmap(
        z=corr_df.values,
        x=corr_df.columns, y=corr_df.columns,
        colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
        text=corr_df.values.round(2), texttemplate="%{text}",
        showscale=True,
    ))
    fig_heatmap.update_layout(
        title="Feature Correlation Matrix",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f0f6fc"), height=380,
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)

    # Warn about high correlations
    high_cor_pairs = []
    for i in range(n_feats):
        for j in range(i+1, n_feats):
            r_val = corr_df.iloc[i, j]
            if abs(r_val) > 0.7:
                high_cor_pairs.append((corr_df.columns[i], corr_df.columns[j], r_val))

    if high_cor_pairs:
        st.warning(f"⚠️ **High correlations detected** — consider removing one from each pair:\n" +
                   "\n".join(f"• {a} ↔ {b}: r={r:.2f}" for a, b, r in high_cor_pairs))
    else:
        st.success("✅ No highly correlated feature pairs. This dataset is safe to feed to a model without feature reduction.")


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 4: EVALUATION METRICS
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 4 — Evaluation Metrics: Is Your Model Actually Good?")
st.markdown("*Accuracy alone can lie. Here's the full toolkit.*")

tab_ev1, tab_ev2, tab_ev3, tab_ev4 = st.tabs(["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use"])

with tab_ev1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### Why Accuracy Isn't Enough

        Imagine a cancer detector. 99% of patients don't have cancer.
        A model that always says "no cancer" has **99% accuracy** — but is completely useless!

        You need metrics that measure what actually matters.

        ---
        ### The Confusion Matrix

        For binary classification (positive/negative):

        ```
                     Predicted +    Predicted -
        Actual +   [  TP (hit)   |  FN (miss)  ]
        Actual -   [  FP (alarm) |  TN (ok)    ]
        ```

        - **TP** True Positive: correctly predicted positive
        - **TN** True Negative: correctly predicted negative
        - **FP** False Positive: wrongly predicted positive (false alarm)
        - **FN** False Negative: wrongly predicted negative (missed case)

        ---
        ### The Key Metrics

        | Metric | Formula | Answers |
        |--------|---------|---------|
        | **Accuracy** | (TP+TN)/(all) | Overall, how often correct? |
        | **Precision** | TP/(TP+FP) | Of predicted positives, how many real? |
        | **Recall** | TP/(TP+FN) | Of actual positives, how many caught? |
        | **F1** | 2×P×R/(P+R) | Harmonic mean of P and R |
        | **AUC-ROC** | Area under ROC curve | Overall discrimination ability |
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>When to use which:</b><br/><br/>
        🩺 <b>Medical diagnosis</b><br/>
        → Maximize Recall (catch all cases, FN is deadly)<br/><br/>
        📧 <b>Spam filter</b><br/>
        → Balance Precision+Recall (FP = annoying, FN = spam reaches inbox)<br/><br/>
        💰 <b>Fraud detection</b><br/>
        → High Recall (catch fraud), check Precision (avoid blocking legit transactions)<br/><br/>
        📊 <b>Imbalanced data</b><br/>
        → Use F1 or AUC-ROC, NOT accuracy
        </div>
        """, unsafe_allow_html=True)

with tab_ev2:
    st.markdown("### Interactive Confusion Matrix & Metrics")

    col_ctrl, col_res = st.columns([1, 2])
    with col_ctrl:
        n_pos_total = st.slider("True positives in dataset:", 10, 200, 50, key="ev_npos")
        n_neg_total = st.slider("True negatives in dataset:", 10, 500, 200, key="ev_nneg")
        tpr_ev = st.slider("Recall (True Positive Rate):", 0.0, 1.0, 0.80, 0.01, key="ev_tpr")
        fpr_ev = st.slider("False Positive Rate:", 0.0, 0.5, 0.10, 0.01, key="ev_fpr")

    TP = int(tpr_ev * n_pos_total)
    FN = n_pos_total - TP
    FP = int(fpr_ev * n_neg_total)
    TN = n_neg_total - FP

    total = TP + TN + FP + FN
    accuracy_ev  = (TP + TN) / total
    precision_ev = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall_ev    = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1_ev        = 2 * precision_ev * recall_ev / (precision_ev + recall_ev + 1e-9)

    with col_res:
        cm_ev = np.array([[TP, FN], [FP, TN]])
        fig_cm = go.Figure(go.Heatmap(
            z=[[TP, FN], [FP, TN]],
            x=["Predicted Positive", "Predicted Negative"],
            y=["Actual Positive", "Actual Negative"],
            colorscale=[[0, "#1a2332"], [1, "#06D6A0"]],
            showscale=False,
            text=[[f"TP={TP}", f"FN={FN}"], [f"FP={FP}", f"TN={TN}"]],
            texttemplate="%{text}", textfont=dict(size=16),
        ))
        fig_cm.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=280,
            title="Confusion Matrix",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy",  f"{accuracy_ev:.3f}")
    m2.metric("Precision", f"{precision_ev:.3f}")
    m3.metric("Recall",    f"{recall_ev:.3f}")
    m4.metric("F1 Score",  f"{f1_ev:.3f}")

    # Highlight the danger of accuracy with imbalanced data
    if n_neg_total > 4 * n_pos_total:
        naive_acc = n_neg_total / total
        st.warning(f"""
        ⚠️ **Imbalanced dataset!** A naive model saying "always negative" would get
        **{naive_acc:.1%} accuracy** but F1 = 0.0. Accuracy is misleading here — use F1 or AUC-ROC.
        """)

with tab_ev3:
    st.code("""
import numpy as np
from sklearn.metrics import (confusion_matrix, accuracy_score,
                              precision_score, recall_score, f1_score,
                              roc_auc_score, roc_curve)

# ── Manual calculation from confusion matrix ──────────────────────────
TP, FP, FN, TN = 80, 20, 10, 190

accuracy  = (TP + TN) / (TP + TN + FP + FN)   # 0.90
precision = TP / (TP + FP)                      # 0.80
recall    = TP / (TP + FN)                      # 0.89
f1        = 2 * precision * recall / (precision + recall)  # 0.84

print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}  (of predicted spam, 80% truly spam)")
print(f"Recall:    {recall:.3f}  (caught 89% of actual spam)")
print(f"F1:        {f1:.3f}")

# ── With sklearn (real workflow) ──────────────────────────────────────
y_true = np.array([1,1,1,1,0,0,0,0,1,0])
y_pred = np.array([1,1,0,1,0,1,0,0,1,0])
y_prob = np.array([0.9,0.8,0.4,0.7,0.2,0.6,0.1,0.3,0.8,0.2])

print("\\nSklearn metrics:")
print(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
print(f"Precision: {precision_score(y_true, y_pred):.3f}")
print(f"Recall:    {recall_score(y_true, y_pred):.3f}")
print(f"F1:        {f1_score(y_true, y_pred):.3f}")
print(f"AUC-ROC:   {roc_auc_score(y_true, y_prob):.3f}")
# AUC = probability that model ranks a random positive ABOVE a random negative
# 0.5 = random, 1.0 = perfect

# ── Threshold sensitivity ─────────────────────────────────────────────
print("\\nEffect of decision threshold:")
for thresh in [0.3, 0.5, 0.7]:
    y_pred_t = (y_prob >= thresh).astype(int)
    p = precision_score(y_true, y_pred_t, zero_division=0)
    r = recall_score(y_true, y_pred_t, zero_division=0)
    print(f"  Threshold={thresh}: Precision={p:.2f}, Recall={r:.2f}")
# Lower threshold → more positives predicted → higher recall, lower precision
""", language="python")

with tab_ev4:
    st.markdown("""
    **Evaluation Metrics in Real AI Systems:**

    | System | Primary Metric | Why |
    |--------|---------------|-----|
    | **Cancer screening** | Recall (≥0.99) | Missing a case is catastrophic |
    | **Spam filter** | F1 + Precision | Users hate false alarms too |
    | **Fraud detection** | F1, AUC-ROC | Imbalanced (fraud is rare) |
    | **Search engine** | Precision@K, NDCG | Top results must be relevant |
    | **LLM quality** | Perplexity, BLEU, Human preference | Generation quality |
    | **Recommendation** | Hit Rate@10, NDCG@10 | Did user click the item? |
    | **Object detection** | mAP (mean Average Precision) | Across IoU thresholds |

    **AUC-ROC intuition:** If you randomly pick one positive and one negative example,
    AUC = probability your model scores the positive higher.
    AUC = 0.5 → coin flip. AUC = 1.0 → perfect separation.
    """)


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 5: SAMPLING
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 5 — Sampling: Getting Data That Represents Reality")

with st.expander("📖 Sampling — why it matters and how to do it right"):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### Why Sampling?

        You can never collect all possible data. You work with a **sample**
        and use it to estimate properties of the full **population**.

        The quality of your sample determines everything.

        ---
        ### Types of Sampling

        **Random sampling:** Every item equally likely to be chosen.
        Unbiased. Used for evaluation sets.

        **Stratified sampling:** Ensure all subgroups are proportionally represented.
        E.g., equal images of cats, dogs, birds.

        **Bootstrap:** Sample WITH replacement. Used to estimate uncertainty.

        ---
        ### Sampling Bias — the Silent Killer

        If your training data is a biased sample, your model learns bias.

        - ImageNet biased toward western countries → worse performance in other regions
        - Medical AI trained on male data → worse for women
        - Credit scoring on historical data → perpetuates historical discrimination
        """)
    with col2:
        # Interactive sampling demo
        pop_size = 5000
        np.random.seed(42)
        population_s = np.concatenate([
            np.random.normal(40, 8, int(pop_size * 0.6)),   # group A
            np.random.normal(65, 10, int(pop_size * 0.4)),  # group B
        ])
        pop_mean = population_s.mean()

        sample_n = st.slider("Sample size:", 10, 500, 50, key="samp_n")
        sample_s = np.random.choice(population_s, sample_n, replace=False)
        sample_mean = sample_s.mean()

        fig_samp = go.Figure()
        fig_samp.add_trace(go.Histogram(x=population_s, nbinsx=40, histnorm="probability density",
                                         name=f"Population (μ={pop_mean:.1f})", marker_color="#48CAE4", opacity=0.5))
        fig_samp.add_trace(go.Histogram(x=sample_s, nbinsx=20, histnorm="probability density",
                                         name=f"Sample n={sample_n} (x̄={sample_mean:.1f})", marker_color="#bd93f9", opacity=0.7))
        fig_samp.update_layout(barmode="overlay", paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#f0f6fc"),
                                height=280, legend=dict(bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_samp, use_container_width=True)
        st.metric("Estimation error", f"{abs(sample_mean - pop_mean):.3f}",
                   delta=f"True mean: {pop_mean:.2f}")


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# JUPYTER NOTEBOOK DOWNLOAD
# ══════════════════════════════════════════════════════════════════════
st.markdown("## 📓 Statistics Lab Notebook")
nb_cols = st.columns([2, 1])
with nb_cols[0]:
    st.markdown("""
    **The notebook includes:**
    - Descriptive statistics and outlier detection
    - Correlation analysis with scatterplots
    - Sampling from populations
    - Linear regression from scratch
    - Confusion matrix, accuracy, precision, recall, F1
    - AUC-ROC curve plotting
    - Coding challenges with TODO cells
    """)
with nb_cols[1]:
    try:
        with open("notebooks/statistics_lab.ipynb", "rb") as f:
            nb_bytes = f.read()
        st.download_button(
            label="⬇️ Download statistics_lab.ipynb",
            data=nb_bytes,
            file_name="statistics_lab.ipynb",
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
st.markdown("### ✅ Statistics Checkpoint")
c1, c2, c3 = st.columns(3)
c1.success("Descriptive stats: mean, median, std dev, variance describe your data before modeling.")
c2.success("Regression: finds the best line through data, minimizing squared error (MSE).")
c3.success("Train/test split: always evaluate on unseen data to detect overfitting.")
# ── Navigation ────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### What's next?")
st.caption("You've learned how to **evaluate AI**. Now apply everything in the Mini AI Lab.")
nav1, nav2, nav3 = st.columns([1, 4, 1])
with nav1:
    st.page_link("pages/3_Probability.py", label="← Probability")
with nav3:
    st.page_link("pages/5_Mini_AI_Lab.py", label="Mini AI Lab →")
