"""
Linear Algebra for AI Engineering
===================================
Topics: vectors, dot product, matrices, transformations, embeddings, cosine similarity
"""

import streamlit as st
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from theme import apply_theme
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Linear Algebra · AI Math Lab", page_icon="📐", layout="wide")

apply_theme()



st.markdown('''
<div class="htb-title-cyan">&gt;_ Linear Algebra for AI Engineering<span class="cursor" style="color:#00b4d8;">█</span></div>
<div style="color:#6e7c96;font-family:'JetBrains Mono',monospace;font-size:0.82rem;margin-top:0.3rem;">
// Vectors, matrices, transformations — the language data speaks
</div>
''', unsafe_allow_html=True)
st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 1: VECTORS
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 1 — Vectors: Data as Arrows")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use", "🎮 Try It"]
)

with tab1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What Is a Vector?

        A **vector** is just a list of numbers. That's it.

        ```python
        [3, 5]          # 2D vector (point on a plane)
        [1, 0, -2, 4]   # 4D vector (e.g., 4 features of a house)
        [0.2, 0.8, 0.1, ...]  # 768 numbers = a word embedding!
        ```

        But vectors aren't just lists — they have **direction** and **magnitude** (length).
        We visualize 2D vectors as arrows from the origin.

        ---
        ### Key Vector Properties

        **Magnitude (length):** How long is the arrow?
        ```
        ||v|| = √(v₁² + v₂²)   for v = [v₁, v₂]
        ```

        **Direction:** Where is it pointing? (the angle)

        **Addition:** [3,1] + [1,4] = [4,5] — tip-to-tail rule

        **Scalar multiplication:** 2 × [3,1] = [6,2] — stretches the arrow

        ---
        ### Why Lists of Numbers?

        Every "thing" in AI is represented as a vector:
        - A **house**: [area, bedrooms, price, location_score, ...]
        - A **word** "king": [0.23, -0.41, 0.89, 0.02, ...] (300 numbers)
        - An **image** 28×28: flattened into 784 numbers
        - A **user** on Netflix: their ratings across all shows
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Vector Operations</b><br/><br/>
        ➕ <b>Addition</b><br/>
        [a,b] + [c,d] = [a+c, b+d]<br/>
        <i>Combining effects</i><br/><br/>
        ✖️ <b>Scalar multiply</b><br/>
        3 × [a,b] = [3a, 3b]<br/>
        <i>Scaling magnitude</i><br/><br/>
        📏 <b>Magnitude</b><br/>
        ||v|| = √(v₁² + v₂²)<br/>
        <i>Length of arrow</i><br/><br/>
        🎯 <b>Dot Product</b><br/>
        v·w = v₁w₁ + v₂w₂<br/>
        <i>Similarity measure</i><br/><br/>
        📐 <b>Normalization</b><br/>
        v̂ = v / ||v||<br/>
        <i>Unit vector (length 1)</i>
        </div>
        """, unsafe_allow_html=True)

with tab2:
    st.markdown("### 2D Vector Visualizer")

    col_ctrl, col_viz = st.columns([1, 2])
    with col_ctrl:
        st.markdown("**Vector A (blue)**")
        ax = st.slider("A — x component:", -5.0, 5.0, 3.0, 0.1, key="va_x")
        ay = st.slider("A — y component:", -5.0, 5.0, 1.0, 0.1, key="va_y")
        st.markdown("**Vector B (red)**")
        bx = st.slider("B — x component:", -5.0, 5.0, 1.0, 0.1, key="vb_x")
        by = st.slider("B — y component:", -5.0, 5.0, 3.0, 0.1, key="vb_y")

        mag_a = np.sqrt(ax**2 + ay**2)
        mag_b = np.sqrt(bx**2 + by**2)
        dot   = ax*bx + ay*by
        cos_sim = dot / (mag_a * mag_b + 1e-9)
        angle_deg = np.degrees(np.arccos(np.clip(cos_sim, -1, 1)))

        st.markdown(f"""
        <div class="htb-card">
        <b>Vector A:</b> [{ax:.1f}, {ay:.1f}]<br/>
        <b>|A| = </b>{mag_a:.2f}<br/><br/>
        <b>Vector B:</b> [{bx:.1f}, {by:.1f}]<br/>
        <b>|B| = </b>{mag_b:.2f}<br/><br/>
        <b>Dot product A·B:</b> {dot:.2f}<br/>
        <b>Angle:</b> {angle_deg:.1f}°<br/>
        <b>Cosine similarity:</b> {cos_sim:.3f}
        </div>
        """, unsafe_allow_html=True)

        if cos_sim > 0.9:
            st.success("Very similar direction! (Nearly parallel)")
        elif cos_sim > 0.5:
            st.info("Moderately similar direction")
        elif cos_sim > -0.1:
            st.warning("Nearly perpendicular (unrelated)")
        else:
            st.error("Opposite directions!")

    with col_viz:
        fig_vec = go.Figure()

        # Grid
        for i in range(-5, 6):
            fig_vec.add_shape(type="line", x0=i, y0=-5.5, x1=i, y1=5.5,
                              line=dict(color="#2b3a55", width=1))
            fig_vec.add_shape(type="line", x0=-5.5, y0=i, x1=5.5, y1=i,
                              line=dict(color="#2b3a55", width=1))

        # Axes
        fig_vec.add_shape(type="line", x0=-5.5, y0=0, x1=5.5, y1=0,
                          line=dict(color="#555", width=1.5))
        fig_vec.add_shape(type="line", x0=0, y0=-5.5, x1=0, y1=5.5,
                          line=dict(color="#555", width=1.5))

        # Vector A
        fig_vec.add_annotation(x=ax, y=ay, ax=0, ay=0,
                                xref="x", yref="y", axref="x", ayref="y",
                                arrowhead=3, arrowsize=1.2, arrowwidth=3,
                                arrowcolor="#00b4d8", showarrow=True, text="")
        fig_vec.add_trace(go.Scatter(x=[ax], y=[ay], mode="markers+text",
                                     text=[f"A ({ax:.1f}, {ay:.1f})"],
                                     textposition="top right",
                                     marker=dict(color="#00b4d8", size=10), name="Vector A"))

        # Vector B
        fig_vec.add_annotation(x=bx, y=by, ax=0, ay=0,
                                xref="x", yref="y", axref="x", ayref="y",
                                arrowhead=3, arrowsize=1.2, arrowwidth=3,
                                arrowcolor="#ff6b6b", showarrow=True, text="")
        fig_vec.add_trace(go.Scatter(x=[bx], y=[by], mode="markers+text",
                                     text=[f"B ({bx:.1f}, {by:.1f})"],
                                     textposition="top right",
                                     marker=dict(color="#ff6b6b", size=10), name="Vector B"))

        # Sum vector A+B
        fig_vec.add_annotation(x=ax+bx, y=ay+by, ax=0, ay=0,
                                xref="x", yref="y", axref="x", ayref="y",
                                arrowhead=3, arrowsize=1, arrowwidth=2,
                                arrowcolor="#FFB703", showarrow=True, text="")
        fig_vec.add_trace(go.Scatter(x=[ax+bx], y=[ay+by], mode="markers+text",
                                     text=["A+B"],
                                     textposition="top right",
                                     marker=dict(color="#FFB703", size=8, symbol="diamond"),
                                     name="A+B"))
        # Tip-to-tail construction lines
        fig_vec.add_shape(type="line", x0=ax, y0=ay, x1=ax+bx, y1=ay+by,
                          line=dict(color="rgba(255,183,3,0.33)", width=1, dash="dot"))
        fig_vec.add_shape(type="line", x0=bx, y0=by, x1=ax+bx, y1=ay+by,
                          line=dict(color="rgba(255,183,3,0.33)", width=1, dash="dot"))

        # Origin
        fig_vec.add_trace(go.Scatter(x=[0], y=[0], mode="markers",
                                     marker=dict(color="white", size=8), name="Origin"))

        fig_vec.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=420,
            xaxis=dict(range=[-5.5, 5.5], showgrid=False, zeroline=False),
            yaxis=dict(range=[-5.5, 5.5], showgrid=False, zeroline=False, scaleanchor="x"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            title="2D Vector Visualizer (blue + red = gold arrow)",
        )
        st.plotly_chart(fig_vec, use_container_width=True)

with tab3:
    st.code("""
import numpy as np

# ── Creating vectors ───────────────────────────────────────────────────
a = np.array([3, 1])      # Vector A
b = np.array([1, 4])      # Vector B

# ── Basic operations ───────────────────────────────────────────────────
print("A + B =", a + b)               # [4, 5]
print("2 × A =", 2 * a)               # [6, 2]
print("|A| (magnitude) =", np.linalg.norm(a))   # 3.162...

# ── Dot product ───────────────────────────────────────────────────────
dot = np.dot(a, b)
print("A · B =", dot)                  # 3*1 + 1*4 = 7

# ── Cosine similarity ─────────────────────────────────────────────────
# Measures angle between vectors — 1 = identical direction, 0 = perpendicular
cos_sim = dot / (np.linalg.norm(a) * np.linalg.norm(b))
print("Cosine similarity:", cos_sim)   # 0.742 → moderately similar

# ── Normalization (unit vector) ────────────────────────────────────────
a_hat = a / np.linalg.norm(a)         # Length becomes 1, direction preserved
print("Normalized A:", a_hat)         # [0.949, 0.316]

# ── In AI: word embeddings ────────────────────────────────────────────
# "king" and "queen" as 4D embedding vectors (simplified)
king  = np.array([ 0.9,  0.8, -0.1,  0.3])
queen = np.array([ 0.7,  0.9,  0.2,  0.4])
man   = np.array([ 0.8, -0.8, -0.2,  0.1])

# Famous analogy: king - man + woman ≈ queen
# This works because similar concepts cluster in embedding space!
similarity = np.dot(king, queen) / (np.linalg.norm(king) * np.linalg.norm(queen))
print(f"king·queen similarity: {similarity:.3f}")  # High — they're related!
""", language="python")

with tab4:
    st.markdown("""
    <div class="htb-ai-box">
    📐 In AI, <b>everything is a vector</b>. Understanding vectors means understanding how AI "sees" the world.
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        **Vectors in Real AI:**

        | AI System | What's a Vector |
        |-----------|-----------------|
        | **Word2Vec / GPT** | Each word → 768-dim vector |
        | **CLIP (image-text)** | Images AND text in same vector space |
        | **Spotify recommendations** | Each song → audio feature vector |
        | **Face recognition** | Each face → 128-dim embedding |
        | **Netflix** | Each user's taste as vector |
        | **Fraud detection** | Each transaction as feature vector |

        **Cosine similarity** is used constantly in:
        - Semantic search ("find documents similar to this query")
        - Recommendation ("find users similar to this user")
        - Anomaly detection ("find vectors far from the normal cluster")
        """)
    with c2:
        st.markdown("""
        **The Embedding Revolution:**

        Before 2012, AI needed hand-crafted features.
        A human would decide: "let's measure height, weight, color..."

        With **neural embeddings**, the AI learns its own features automatically.
        It discovers that "king" and "queen" are similar,
        that "Paris" and "France" have the same relationship as "Berlin" and "Germany".

        It encodes this as **geometry in vector space**.

        ```
        king - man + woman ≈ queen
        Paris - France + Italy ≈ Rome
        ```

        These aren't programmed relationships — the model
        learned them from patterns in text. Pure linear algebra.
        """)

with tab5:
    st.markdown("### 🎮 Cosine Similarity Explorer")
    st.markdown("Compare how similar different vectors are — this is what AI uses to find related content.")

    n_dims = st.slider("Number of dimensions:", 2, 10, 3, key="cosim_dims")
    st.markdown("**Vector A:**")
    cols_a = st.columns(min(n_dims, 5))
    a_vals = []
    for i in range(n_dims):
        col = cols_a[i % 5]
        a_vals.append(col.slider(f"A[{i}]", -3.0, 3.0, float(np.random.choice([-2,-1,0,1,2])),
                                  0.1, key=f"cos_a_{i}"))

    st.markdown("**Vector B:**")
    cols_b = st.columns(min(n_dims, 5))
    b_vals = []
    for i in range(n_dims):
        col = cols_b[i % 5]
        b_vals.append(col.slider(f"B[{i}]", -3.0, 3.0, float(np.random.choice([-2,-1,0,1,2])),
                                  0.1, key=f"cos_b_{i}"))

    va = np.array(a_vals)
    vb = np.array(b_vals)
    dot_ab   = np.dot(va, vb)
    mag_a_cs = np.linalg.norm(va)
    mag_b_cs = np.linalg.norm(vb)
    cos_ab   = dot_ab / (mag_a_cs * mag_b_cs + 1e-9)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("|A|", f"{mag_a_cs:.3f}")
    m2.metric("|B|", f"{mag_b_cs:.3f}")
    m3.metric("A · B", f"{dot_ab:.3f}")
    m4.metric("Cosine similarity", f"{cos_ab:.3f}")

    interp = ("🟢 Very similar / parallel" if cos_ab > 0.8 else
              "🟡 Somewhat similar" if cos_ab > 0.4 else
              "⚪ Perpendicular / unrelated" if cos_ab > -0.2 else
              "🔴 Opposite directions")
    st.info(f"**Interpretation:** {interp}")

    # Show bar chart of components
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(x=[f"dim {i}" for i in range(n_dims)], y=a_vals,
                             name="Vector A", marker_color="#00b4d8"))
    fig_bar.add_trace(go.Bar(x=[f"dim {i}" for i in range(n_dims)], y=b_vals,
                             name="Vector B", marker_color="#ff6b6b"))
    fig_bar.update_layout(
        barmode="group", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f0f6fc"), height=250, legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig_bar, use_container_width=True)


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 2: MATRICES & TRANSFORMATIONS
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 2 — Matrices: Data Grids & Transformations")

tab_m1, tab_m2, tab_m3, tab_m4, tab_m5 = st.tabs(
    ["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use", "🎮 Try It"]
)

with tab_m1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What Is a Matrix?

        A matrix is a **2D grid of numbers** — rows and columns.

        ```
        A = [[1, 2, 3],    ← row 1
             [4, 5, 6],    ← row 2
             [7, 8, 9]]    ← row 3
        ```

        This is a 3×3 matrix (3 rows, 3 columns).

        ---
        ### Matrix × Vector = Transformation

        Multiplying a matrix by a vector **transforms** the vector:
        ```
        [[2, 0],   ×  [x]  =  [2x]
         [0, 3]]      [y]     [3y]
        ```

        This stretches x by 2 and y by 3. Every matrix encodes a transformation.

        ---
        ### Types of Transformations

        | Matrix | Effect |
        |--------|--------|
        | `[[2,0],[0,2]]` | Scale everything by 2 |
        | `[[0,-1],[1,0]]` | Rotate 90° |
        | `[[1,0.5],[0,1]]` | Shear |
        | `[[-1,0],[0,1]]` | Reflect across y-axis |

        ---
        ### Matrix Multiplication = Neural Network Forward Pass

        ```
        output = W × input + bias
        ```

        Where `W` is a weight matrix. This is literally what happens
        in every layer of a neural network!
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Matrix Shapes Matter</b><br/><br/>
        (m × n) × (n × p) = (m × p)<br/><br/>
        Inner dimensions must match!<br/><br/>
        <b>Example:</b><br/>
        (100 × 784) × (784 × 256)<br/>
        = (100 × 256)<br/><br/>
        Input: 100 images, 784 pixels each<br/>
        Weight: maps 784 → 256 features<br/>
        Output: 100 images, 256 features each<br/><br/>
        This is one layer of a neural network!
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="htb-insight">
        🔑 Key Insight:<br/>
        <b>Every neural network layer is a matrix multiplication</b>
        (plus a non-linear activation).<br/><br/>
        Deep learning = very many matrix multiplications stacked together.
        </div>
        """, unsafe_allow_html=True)

with tab_m2:
    st.markdown("### See How a Matrix Transforms 2D Space")

    col_ctrl, col_viz = st.columns([1, 2])
    with col_ctrl:
        transform_type = st.selectbox("Choose transformation:", [
            "Custom", "Scale", "Rotation", "Shear", "Reflection X", "Reflection Y"
        ], key="mat_transform")

        if transform_type == "Scale":
            sx = st.slider("Scale X:", 0.1, 3.0, 2.0, 0.1, key="mat_sx")
            sy = st.slider("Scale Y:", 0.1, 3.0, 0.5, 0.1, key="mat_sy")
            M = np.array([[sx, 0], [0, sy]])
        elif transform_type == "Rotation":
            angle = st.slider("Angle (degrees):", 0, 360, 45, 5, key="mat_angle")
            r = np.radians(angle)
            M = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        elif transform_type == "Shear":
            shear = st.slider("Shear amount:", -2.0, 2.0, 0.5, 0.1, key="mat_shear")
            M = np.array([[1, shear], [0, 1]])
        elif transform_type == "Reflection X":
            M = np.array([[1, 0], [0, -1]])
            st.info("Reflects across X-axis")
        elif transform_type == "Reflection Y":
            M = np.array([[-1, 0], [0, 1]])
            st.info("Reflects across Y-axis")
        else:  # Custom
            st.markdown("Matrix M:")
            mc1, mc2 = st.columns(2)
            m11 = mc1.number_input("M[0,0]", -3.0, 3.0, 1.0, 0.1, key="m11")
            m12 = mc2.number_input("M[0,1]", -3.0, 3.0, 0.5, 0.1, key="m12")
            m21 = mc1.number_input("M[1,0]", -3.0, 3.0, 0.0, 0.1, key="m21")
            m22 = mc2.number_input("M[1,1]", -3.0, 3.0, 1.0, 0.1, key="m22")
            M = np.array([[m11, m12], [m21, m22]])

        st.markdown(f"""
        **Matrix M:**
        ```
        [{M[0,0]:.2f}  {M[0,1]:.2f}]
        [{M[1,0]:.2f}  {M[1,1]:.2f}]
        ```
        **det(M) = {np.linalg.det(M):.3f}**
        """)
        if abs(np.linalg.det(M)) < 0.01:
            st.warning("Determinant ≈ 0: matrix collapses space to a line!")

    with col_viz:
        # Create grid points
        grid_pts = []
        for xi in np.linspace(-2, 2, 9):
            for yi in np.linspace(-2, 2, 9):
                grid_pts.append([xi, yi])
        grid_pts = np.array(grid_pts)
        transformed = (M @ grid_pts.T).T

        # Square outline
        square = np.array([[0,0],[1,0],[1,1],[0,1],[0,0]], dtype=float)
        sq_t   = (M @ square.T).T

        fig_mat = make_subplots(rows=1, cols=2, subplot_titles=["Original", "After Transform"])

        # Original grid points
        fig_mat.add_trace(go.Scatter(x=grid_pts[:,0], y=grid_pts[:,1], mode="markers",
                                     marker=dict(color="#00b4d8", size=5, opacity=0.5),
                                     name="Grid"), row=1, col=1)
        fig_mat.add_trace(go.Scatter(x=square[:,0], y=square[:,1], mode="lines",
                                     line=dict(color="#FFB703", width=3), name="Unit square"), row=1, col=1)

        # Transformed
        fig_mat.add_trace(go.Scatter(x=transformed[:,0], y=transformed[:,1], mode="markers",
                                     marker=dict(color="#ff6b6b", size=5, opacity=0.5),
                                     name="Transformed grid"), row=1, col=2)
        fig_mat.add_trace(go.Scatter(x=sq_t[:,0], y=sq_t[:,1], mode="lines",
                                     line=dict(color="#06D6A0", width=3), name="Transformed square"), row=1, col=2)

        all_x = np.concatenate([grid_pts[:,0], transformed[:,0]])
        all_y = np.concatenate([grid_pts[:,1], transformed[:,1]])
        lim = max(abs(all_x).max(), abs(all_y).max(), 2.5) + 0.5

        fig_mat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=380, showlegend=False,
        )
        fig_mat.update_xaxes(range=[-lim, lim], showgrid=True, gridcolor="#1e2d45", zeroline=True, zerolinecolor="#555")
        fig_mat.update_yaxes(range=[-lim, lim], showgrid=True, gridcolor="#1e2d45", zeroline=True, zerolinecolor="#555", scaleanchor="x")
        st.plotly_chart(fig_mat, use_container_width=True)

with tab_m3:
    st.code("""
import numpy as np

# ── Creating matrices ─────────────────────────────────────────────────
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

# ── Matrix operations ─────────────────────────────────────────────────
print("A + B =\\n", A + B)
print("A × B (matrix multiply) =\\n", A @ B)   # Use @ for matmul!

# Note: A @ B ≠ A * B (which is element-wise, rarely what you want)

# ── Matrix × vector ───────────────────────────────────────────────────
W = np.array([[2, 0], [0, 3]])     # Transformation matrix
v = np.array([1, 1])               # Input vector

output = W @ v                     # Apply transformation
print("W @ v =", output)           # [2, 3] — stretched!

# ── Neural network layer ──────────────────────────────────────────────
# One layer: output = activation(W @ input + bias)
def relu(x):
    return np.maximum(0, x)        # Most common activation

# Weight matrix: maps 4 inputs → 3 outputs
W_layer = np.random.randn(3, 4)   # Shape: (output_dim, input_dim)
b_layer = np.zeros(3)             # Bias: one per output

x_input = np.array([0.5, -0.2, 1.0, 0.8])   # 4 input features
z = W_layer @ x_input + b_layer              # Linear transformation
y = relu(z)                                  # Non-linear activation
print("Layer output:", y)

# ── Matrix properties ─────────────────────────────────────────────────
print("Transpose:\\n", A.T)
print("Determinant:", np.linalg.det(A))       # -2 (volume scaling)
eigenvalues, eigenvectors = np.linalg.eig(A)
print("Eigenvalues:", eigenvalues)            # [−0.37, 5.37]
""", language="python")

with tab_m4:
    st.markdown("""
    <div class="htb-ai-box">
    🧠 The forward pass of a neural network is a sequence of matrix multiplications.
    Understanding this means understanding what every `nn.Linear()` layer in PyTorch does.
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        **Matrices in AI:**

        | Component | Matrix Role |
        |-----------|-------------|
        | Neural network weights | Weight matrix W (learned) |
        | Attention in Transformers | QKᵀ similarity matrix |
        | Image convolution | Filter weights applied as matrices |
        | Word embeddings | Embedding lookup = matrix row selection |
        | PCA / dimensionality reduction | Projection matrix |
        | Graph neural networks | Adjacency matrix |
        """)
    with c2:
        st.markdown("""
        **The Transformer Attention Matrix:**
        ```python
        # Simplified self-attention
        Q = input @ W_q   # Queries matrix
        K = input @ W_k   # Keys matrix
        V = input @ W_v   # Values matrix

        # Attention scores: which tokens attend to which?
        scores = Q @ K.T / sqrt(d_k)
        weights = softmax(scores)      # Probability matrix!

        # Weighted combination of values
        output = weights @ V
        ```
        Every ChatGPT token is produced by this
        matrix computation running thousands of times.
        """)

with tab_m5:
    st.markdown("### 🎮 Matrix Multiplication Explorer")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Matrix A (2×3):**")
        a11 = st.number_input("A[0,0]", -5.0, 5.0, 1.0, 0.5, key="ma11")
        a12 = st.number_input("A[0,1]", -5.0, 5.0, 2.0, 0.5, key="ma12")
        a13 = st.number_input("A[0,2]", -5.0, 5.0, 3.0, 0.5, key="ma13")
        a21 = st.number_input("A[1,0]", -5.0, 5.0, 4.0, 0.5, key="ma21")
        a22 = st.number_input("A[1,1]", -5.0, 5.0, 5.0, 0.5, key="ma22")
        a23 = st.number_input("A[1,2]", -5.0, 5.0, 1.0, 0.5, key="ma23")
        MA = np.array([[a11,a12,a13],[a21,a22,a23]])

    with c2:
        st.markdown("**Matrix B (3×2):**")
        b11 = st.number_input("B[0,0]", -5.0, 5.0, 2.0, 0.5, key="mb11")
        b12 = st.number_input("B[0,1]", -5.0, 5.0, 3.0, 0.5, key="mb12")
        b21 = st.number_input("B[1,0]", -5.0, 5.0, 4.0, 0.5, key="mb21")
        b22 = st.number_input("B[1,1]", -5.0, 5.0, 5.0, 0.5, key="mb22")
        b31 = st.number_input("B[2,0]", -5.0, 5.0, 1.0, 0.5, key="mb31")
        b32 = st.number_input("B[2,1]", -5.0, 5.0, 2.0, 0.5, key="mb32")
        MB = np.array([[b11,b12],[b21,b22],[b31,b32]])

    result = MA @ MB
    st.markdown("**Result A × B (2×2):**")
    st.markdown(f"""
    ```
    [{result[0,0]:.1f}  {result[0,1]:.1f}]
    [{result[1,0]:.1f}  {result[1,1]:.1f}]
    ```
    *Shape: (2×3) × (3×2) → (2×2)*
    """)
    st.info("In a neural network: A could be 100 input samples, B is the weight matrix. Result = 100 transformed feature vectors.")


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 3: EMBEDDINGS & DIMENSIONALITY
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 3 — Embeddings: Putting Concepts in Vector Space")

with st.expander("📖 Embeddings Explained + Interactive Demo"):
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("""
        ### What Is an Embedding?

        An **embedding** is a learned representation of something (a word, user, product)
        as a dense vector of numbers.

        **Why?**
        - Computers can't understand "cat" directly
        - But they can understand a vector: `[0.3, -0.8, 0.1, ...]`
        - If similar things have similar vectors, the math works out

        **Word2Vec famous example:**
        ```
        vector("king") - vector("man") + vector("woman")
        ≈ vector("queen")
        ```

        This works because the embedding space captures **semantic relationships**
        as **geometric relationships** (directions and distances).

        ---
        ### How Embeddings Are Learned

        1. Start with random vectors
        2. Train model to predict context (next word, similar user, etc.)
        3. Model adjusts vectors so related things get closer
        4. After training: similar concepts have high cosine similarity
        """)
    with col2:
        # Simulate a small embedding space
        np.random.seed(42)
        words = ["king", "queen", "man", "woman", "cat", "dog", "paris", "france"]
        # Pre-defined embeddings that make semantic sense (2D projection)
        emb = np.array([
            [2.5,  1.8],   # king
            [2.3,  2.5],   # queen
            [2.0, -0.5],   # man
            [2.1,  0.2],   # woman
            [-2.0, -1.0],  # cat
            [-1.8, -1.3],  # dog
            [0.0,  3.0],   # paris
            [-0.5, 2.8],   # france
        ])
        colors = ["#6C63FF","#F72585","#6C63FF","#F72585","#48CAE4","#48CAE4","#06D6A0","#06D6A0"]

        fig_emb = go.Figure()
        fig_emb.add_trace(go.Scatter(
            x=emb[:,0], y=emb[:,1], mode="markers+text",
            text=words, textposition="top center",
            marker=dict(color=colors, size=14, line=dict(width=1, color="white")),
        ))
        # Draw similarity groups
        for group in [[0,1,2,3], [4,5], [6,7]]:
            pts = emb[group]
            c_x = pts[:,0].mean(); c_y = pts[:,1].mean()
            r = max(np.linalg.norm(pts - [c_x, c_y], axis=1)) + 0.2
            theta = np.linspace(0, 2*np.pi, 50)
            fig_emb.add_trace(go.Scatter(
                x=c_x + r*np.cos(theta), y=c_y + r*np.sin(theta),
                mode="lines", line=dict(color="rgba(255,255,255,0.13)", width=1), showlegend=False,
            ))

        fig_emb.update_layout(
            title="2D Embedding Space (similar concepts cluster together)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=350, showlegend=False,
            xaxis=dict(showgrid=True, gridcolor="#1e2d45"),
            yaxis=dict(showgrid=True, gridcolor="#1e2d45"),
        )
        st.plotly_chart(fig_emb, use_container_width=True)
        st.caption("Purple = royalty, blue = animals, green = places. Similar things are nearby in embedding space.")

st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 4: SCALARS
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 4 — Scalars: The Simplest Building Block")

with st.expander("📖 Scalars — single numbers that control everything"):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### What Is a Scalar?

        A **scalar** is a single real number. No direction. Just magnitude.

        In AI, scalars appear as:
        - Learning rate `α = 0.001`
        - Loss value `L = 2.347`
        - A model's confidence `P(cat) = 0.82`
        - Temperature parameter `T = 0.7`
        - Dropout rate `0.5`
        - L2 regularization weight `λ = 0.01`

        ### Scalars vs Vectors vs Matrices

        ```
        Scalar:   3.14            (0D — single number)
        Vector:   [1, 2, 3]       (1D — list of scalars)
        Matrix:   [[1,2],[3,4]]   (2D — grid of scalars)
        Tensor:   shape (64,3,28,28) (nD — image batch)
        ```

        Everything in deep learning is a tensor. Scalars are 0D tensors.
        """)
    with col2:
        st.markdown("""
        **Interactive: Scalar operations on a vector**
        """)
        scalar_val = st.slider("Scalar multiplier:", -3.0, 3.0, 2.0, 0.1, key="scalar_mult")
        base_vec = np.array([1.5, 1.0])
        scaled_vec = scalar_val * base_vec

        fig_sc = go.Figure()
        fig_sc.add_annotation(x=base_vec[0], y=base_vec[1], ax=0, ay=0,
                               xref="x", yref="y", axref="x", ayref="y",
                               arrowhead=3, arrowwidth=3, arrowcolor="#00b4d8",
                               showarrow=True, text="")
        fig_sc.add_trace(go.Scatter(x=[base_vec[0]], y=[base_vec[1]], mode="markers+text",
                                     text=["original"], textposition="top right",
                                     marker=dict(color="#00b4d8", size=10), name="v"))
        if abs(scalar_val) > 0.01:
            fig_sc.add_annotation(x=float(scaled_vec[0]), y=float(scaled_vec[1]), ax=0, ay=0,
                                   xref="x", yref="y", axref="x", ayref="y",
                                   arrowhead=3, arrowwidth=3, arrowcolor="#ff6b6b",
                                   showarrow=True, text="")
            fig_sc.add_trace(go.Scatter(x=[float(scaled_vec[0])], y=[float(scaled_vec[1])],
                                         mode="markers+text",
                                         text=[f"{scalar_val}×v"], textposition="top right",
                                         marker=dict(color="#ff6b6b", size=10), name=f"{scalar_val}v"))

        lim = max(abs(scaled_vec).max(), 2) + 0.5
        fig_sc.add_shape(type="line", x0=-lim, y0=0, x1=lim, y1=0, line=dict(color="#555"))
        fig_sc.add_shape(type="line", x0=0, y0=-lim, x1=0, y1=lim, line=dict(color="#555"))
        fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font=dict(color="#f0f6fc"), height=280, showlegend=False,
                              xaxis=dict(range=[-lim, lim], showgrid=True, gridcolor="#1e2d45"),
                              yaxis=dict(range=[-lim, lim], showgrid=True, gridcolor="#1e2d45", scaleanchor="x"))
        st.plotly_chart(fig_sc, use_container_width=True)
        st.caption(f"Scalar {scalar_val} × v = {scaled_vec.round(2)} — same direction {'(reversed!)' if scalar_val < 0 else ''}, different length")


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 5: BASIS VECTORS
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 5 — Basis Vectors: The Coordinate System Foundation")

tab_b1, tab_b2, tab_b3 = st.tabs(["📖 Concept", "👁️ Visual", "🎮 Try It"])

with tab_b1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What Are Basis Vectors?

        **Basis vectors** are the "ruler marks" of a coordinate system.
        Every other vector is built from them.

        In standard 2D:
        - **î** = [1, 0] — points right (x-direction)
        - **ĵ** = [0, 1] — points up (y-direction)

        Any vector [a, b] = a × î + b × ĵ

        ---
        ### Why They Matter in AI

        When a neural network applies a matrix transformation W,
        it's essentially **changing the basis** — redefining what
        "dimensions" mean in the data.

        Embeddings work by finding a good basis (coordinate system)
        where semantically similar items are nearby.

        PCA (Principal Component Analysis) finds the basis vectors
        that capture the most variance in your data — the directions
        that "matter most."
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Basis Properties:</b><br/><br/>
        ✅ Linearly independent<br/>
        (no basis vector is a combo of others)<br/><br/>
        ✅ Span the space<br/>
        (any point reachable by combining them)<br/><br/>
        In 2D: 2 basis vectors needed<br/>
        In 3D: 3 basis vectors needed<br/>
        In 768D: 768 basis vectors needed<br/><br/>
        <b>Transforming basis = transforming space</b>
        </div>
        """, unsafe_allow_html=True)

with tab_b2:
    st.markdown("### See How Changing Basis Changes the Coordinate System")

    colA, colB = st.columns([1, 2])
    with colA:
        st.markdown("**Basis vector î (x-axis direction):**")
        i1 = st.slider("î x:", -2.0, 2.0, 1.0, 0.1, key="basis_i1")
        i2 = st.slider("î y:", -2.0, 2.0, 0.0, 0.1, key="basis_i2")
        st.markdown("**Basis vector ĵ (y-axis direction):**")
        j1 = st.slider("ĵ x:", -2.0, 2.0, 0.0, 0.1, key="basis_j1")
        j2 = st.slider("ĵ y:", -2.0, 2.0, 1.0, 0.1, key="basis_j2")

        i_hat = np.array([i1, i2])
        j_hat = np.array([j1, j2])
        B = np.column_stack([i_hat, j_hat])
        det_B = np.linalg.det(B)

        st.markdown(f"""
        **Basis matrix:**
        ```
        B = [{i1:.1f}  {j1:.1f}]
            [{i2:.1f}  {j2:.1f}]
        ```
        det(B) = {det_B:.3f}
        """)
        if abs(det_B) < 0.05:
            st.error("Degenerate! det≈0 — basis vectors are parallel, space collapses to a line!")

    with colB:
        # Show how a grid transforms under the new basis
        fig_basis = go.Figure()

        # Standard grid points
        grid = [(i, j) for i in range(-3, 4) for j in range(-3, 4)]

        # Transform grid by basis
        std_pts = np.array([[g[0], g[1]] for g in grid])
        if abs(det_B) > 0.01:
            trans_pts = (B @ std_pts.T).T
        else:
            trans_pts = std_pts

        fig_basis.add_trace(go.Scatter(x=trans_pts[:,0], y=trans_pts[:,1], mode="markers",
                                        marker=dict(color="#00b4d8", size=6, opacity=0.5), name="Grid in new basis"))

        # Basis vectors
        for vec, color, name in [(i_hat, "#F72585", "î"), (j_hat, "#FFB703", "ĵ")]:
            fig_basis.add_annotation(x=float(vec[0]), y=float(vec[1]), ax=0, ay=0,
                                      xref="x", yref="y", axref="x", ayref="y",
                                      arrowhead=3, arrowwidth=3, arrowcolor=color,
                                      showarrow=True, text=f" {name}")

        lim_b = max(4, abs(trans_pts).max() + 1) if len(trans_pts) else 4
        lim_b = min(lim_b, 8)
        fig_basis.add_shape(type="line", x0=-lim_b, y0=0, x1=lim_b, y1=0, line=dict(color="#555"))
        fig_basis.add_shape(type="line", x0=0, y0=-lim_b, x1=0, y1=lim_b, line=dict(color="#555"))
        fig_basis.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                 font=dict(color="#f0f6fc"), height=380,
                                 xaxis=dict(range=[-lim_b, lim_b], showgrid=True, gridcolor="#1e2d45"),
                                 yaxis=dict(range=[-lim_b, lim_b], showgrid=True, gridcolor="#1e2d45", scaleanchor="x"),
                                 legend=dict(bgcolor="rgba(0,0,0,0)"),
                                 title="Grid transformed by your basis vectors")
        st.plotly_chart(fig_basis, use_container_width=True)

with tab_b3:
    st.markdown("### Decompose a vector in terms of basis")
    v_x = st.slider("Vector x:", -4.0, 4.0, 3.0, 0.1, key="bv_x")
    v_y = st.slider("Vector y:", -4.0, 4.0, 2.0, 0.1, key="bv_y")
    v = np.array([v_x, v_y])
    st.markdown(f"""
    **v = [{v_x}, {v_y}]**

    In standard basis (î=[1,0], ĵ=[0,1]):
    ```
    v = {v_x} × î + {v_y} × ĵ
      = {v_x} × [1,0] + {v_y} × [0,1]
      = {v_x*1:.1f},{v_x*0:.1f} + {v_y*0:.1f},{v_y*1:.1f}
      = [{v_x}, {v_y}] ✓
    ```
    Every vector you work with in AI is secretly this decomposition — just in high-dimensional space.
    """)


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# SECTION 6: EIGENVECTORS & EIGENVALUES
# ══════════════════════════════════════════════════════════════════════
st.markdown("## Part 6 — Eigenvectors & Eigenvalues: Special Directions")

tab_e1, tab_e2, tab_e3, tab_e4 = st.tabs(["📖 Concept", "👁️ Visual", "💻 Code", "🤖 AI Use"])

with tab_e1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### The Key Idea

        When a matrix M transforms vectors, **most vectors change direction**.

        **Eigenvectors** are the special vectors that DON'T change direction —
        they only get scaled.

        ```
        M × v = λ × v
        ```

        - **v** = eigenvector (direction unchanged)
        - **λ** = eigenvalue (how much it scales)

        ---
        ### Intuition: The Matrix as a Camera Lens

        Imagine M is a lens that distorts space. Most arrows get bent.
        But certain "special" directions pass straight through — only
        stretched or shrunk. Those are the eigenvectors.

        ---
        ### Real Numbers vs Complex

        If λ > 1: stretches the eigenvector
        If λ < 1: shrinks it
        If λ < 0: flips AND scales
        If λ = 0: collapses to the origin
        If λ is complex: rotation (not a real eigenvector)
        """)
    with col2:
        st.markdown("""
        <div class="htb-card">
        <b>Eigenvalues in AI:</b><br/><br/>
        📉 <b>PCA</b><br/>
        Eigenvectors = principal components<br/>
        Eigenvalues = variance explained<br/>
        Sort by eigenvalue → keep top-k → dimensionality reduction<br/><br/>
        🔍 <b>Graph Neural Networks</b><br/>
        Spectral GNNs use eigenvectors of the graph Laplacian<br/><br/>
        🧮 <b>Condition Number</b><br/>
        λmax / λmin = how hard a loss surface is to optimize<br/>
        High condition → Adam, not SGD
        </div>
        """, unsafe_allow_html=True)

with tab_e2:
    st.markdown("### Watch How a Matrix Treats Eigenvectors vs Regular Vectors")

    col_ctrl, col_viz = st.columns([1, 2])
    with col_ctrl:
        eig_mat_type = st.selectbox("Matrix:", [
            "Scale (diagonal)",
            "Symmetric",
            "Shear",
        ], key="eig_mat")

        if eig_mat_type == "Scale (diagonal)":
            eig_sx = st.slider("Scale x:", -3.0, 3.0, 2.0, 0.1, key="eig_sx")
            eig_sy = st.slider("Scale y:", -3.0, 3.0, 0.5, 0.1, key="eig_sy")
            M_eig = np.array([[eig_sx, 0], [0, eig_sy]])
        elif eig_mat_type == "Symmetric":
            eig_a = st.slider("M[0,0]:", -2.0, 3.0, 2.0, 0.1, key="eig_a")
            eig_b = st.slider("M[0,1]=M[1,0]:", -2.0, 2.0, 1.0, 0.1, key="eig_b")
            M_eig = np.array([[eig_a, eig_b], [eig_b, eig_a]])
        else:
            shear_amt = st.slider("Shear:", -2.0, 2.0, 1.0, 0.1, key="eig_shear")
            M_eig = np.array([[1, shear_amt], [0, 1]])

        eigvals, eigvecs = np.linalg.eig(M_eig)
        real_mask = np.isreal(eigvals)
        st.markdown(f"""
        **Matrix:**
        ```
        [{M_eig[0,0]:.1f}  {M_eig[0,1]:.1f}]
        [{M_eig[1,0]:.1f}  {M_eig[1,1]:.1f}]
        ```
        **Eigenvalues:** {eigvals.real.round(3)}
        """)

    with col_viz:
        fig_eig = go.Figure()
        fig_eig.add_shape(type="line", x0=-5, y0=0, x1=5, y1=0, line=dict(color="#333"))
        fig_eig.add_shape(type="line", x0=0, y0=-5, x1=0, y1=5, line=dict(color="#333"))

        colors_e = ["#48CAE4", "#F72585"]
        for i in range(min(2, len(eigvals))):
            if not np.isreal(eigvals[i]):
                continue
            lam = eigvals[i].real
            v   = eigvecs[:, i].real
            v_n = v / (np.linalg.norm(v) + 1e-9) * 2
            Mv  = M_eig @ v_n

            # Original eigenvector
            fig_eig.add_annotation(x=float(v_n[0]), y=float(v_n[1]), ax=0, ay=0,
                                    xref="x", yref="y", axref="x", ayref="y",
                                    arrowhead=2, arrowwidth=2, arrowcolor=colors_e[i],
                                    showarrow=True, text=f" v{i+1}")
            # Transformed (same direction)
            scale = min(abs(lam), 3.5) * np.sign(lam)
            Mv_plot = v_n / (np.linalg.norm(v_n)+1e-9) * scale * 2
            fig_eig.add_annotation(x=float(Mv_plot[0]), y=float(Mv_plot[1]), ax=0, ay=0,
                                    xref="x", yref="y", axref="x", ayref="y",
                                    arrowhead=2, arrowwidth=3, arrowcolor=colors_e[i],
                                    showarrow=True, text=f" M·v{i+1} (λ={lam:.2f})")

        # Random non-eigenvector for contrast
        rand_v = np.array([1.0, 0.5])
        rand_Mv = M_eig @ rand_v
        fig_eig.add_annotation(x=float(rand_v[0]), y=float(rand_v[1]), ax=0, ay=0,
                                xref="x", yref="y", axref="x", ayref="y",
                                arrowhead=2, arrowwidth=2, arrowcolor="gray",
                                showarrow=True, text=" random v")
        rand_Mv_c = np.clip(rand_Mv, -4.5, 4.5)
        fig_eig.add_annotation(x=float(rand_Mv_c[0]), y=float(rand_Mv_c[1]), ax=0, ay=0,
                                xref="x", yref="y", axref="x", ayref="y",
                                arrowhead=2, arrowwidth=2, arrowcolor="white",
                                showarrow=True, text=" M·v (rotated!)")

        fig_eig.update_layout(
            title="Eigenvectors only scale — random vectors also rotate",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f0f6fc"), height=420, showlegend=False,
            xaxis=dict(range=[-5, 5], showgrid=True, gridcolor="#1e2d45"),
            yaxis=dict(range=[-5, 5], showgrid=True, gridcolor="#1e2d45", scaleanchor="x"),
        )
        st.plotly_chart(fig_eig, use_container_width=True)

    st.info("🔑 Eigenvectors maintain their direction under the transformation. Only their length changes (by λ). Every other vector gets both stretched AND rotated.")

with tab_e3:
    st.code("""
import numpy as np

M = np.array([[3, 1],
              [0, 2]])

eigenvalues, eigenvectors = np.linalg.eig(M)
print("Eigenvalues:", eigenvalues)           # [3. 2.]
print("Eigenvectors (columns):")
print(eigenvectors.round(3))

# Verify: M @ v = λ × v
for i in range(2):
    lam = eigenvalues[i]
    v   = eigenvectors[:, i]
    Mv  = M @ v
    lv  = lam * v
    print(f"\\nEigen {i+1}: λ={lam}")
    print(f"  M @ v = {Mv.round(4)}")
    print(f"  λ × v = {lv.round(4)}  ← identical!")

# ── PCA: eigenvectors of the covariance matrix ────────────────────────
# Generate correlated 2D data
np.random.seed(42)
X = np.random.multivariate_normal([0,0], [[4, 2],[2, 2]], 200)

# Covariance matrix
cov = np.cov(X.T)
print("\\nCovariance matrix:\\n", cov.round(3))

# PCA: eigenvectors of cov = principal components
vals, vecs = np.linalg.eig(cov)
idx = np.argsort(vals)[::-1]     # sort by explained variance
vals, vecs = vals[idx], vecs[:, idx]
print("\\nPrincipal components (eigenvectors):")
print(vecs.round(3))
print("Explained variance (eigenvalues):", vals.round(3))
print(f"PC1 explains: {vals[0]/vals.sum()*100:.1f}% of variance")
""", language="python")

with tab_e4:
    st.markdown("""
    **Eigenvectors in Real AI Systems:**

    **PCA (Principal Component Analysis)**
    - Computes eigenvectors of the data covariance matrix
    - Sort by eigenvalue (largest = most important direction)
    - Keep top-k eigenvectors → reduce from 1000 dimensions to 50
    - Used to visualize high-dimensional embeddings (t-SNE also related)

    **Spectral Clustering & Graph Neural Networks**
    - Graph Laplacian eigenvectors reveal cluster structure
    - Each connected component has an eigenvalue near 0

    **Numerical Stability of Training**
    - The ratio λmax/λmin of the Hessian = "condition number"
    - High condition number → ill-conditioned optimization → use Adam not SGD

    **Attention Mechanism (Transformers)**
    - Attention weights form a matrix; its eigenvectors show dominant patterns
    - Used in mechanistic interpretability research to understand what models learn
    """)


st.markdown("---")


# ══════════════════════════════════════════════════════════════════════
# JUPYTER NOTEBOOK DOWNLOAD
# ══════════════════════════════════════════════════════════════════════
st.markdown("## 📓 Linear Algebra Lab Notebook")
nb_cols = st.columns([2, 1])
with nb_cols[0]:
    st.markdown("""
    **The notebook includes:**
    - Vector operations: magnitude, dot product, normalization
    - Basis vector decomposition
    - Matrix transformations with visual output
    - Cosine similarity — build a toy semantic search engine
    - Eigenvectors & PCA from scratch
    - Coding challenges with TODO cells
    """)
with nb_cols[1]:
    try:
        with open("notebooks/linear_algebra_lab.ipynb", "rb") as f:
            nb_bytes = f.read()
        st.download_button(
            label="⬇️ Download linear_algebra_lab.ipynb",
            data=nb_bytes,
            file_name="linear_algebra_lab.ipynb",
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
st.markdown("### ✅ Linear Algebra Checkpoint")
c1, c2, c3 = st.columns(3)
c1.success("Vectors: lists of numbers with direction and magnitude — everything in AI is a vector.")
c2.success("Matrices: grids of numbers that transform vectors — each neural network layer is W@x.")
c3.success("Embeddings: learned vectors where similar things are geometrically close.")
# ── Navigation ────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### What's next?")
st.caption("You've learned how AI **represents data**. Now see how it expresses **uncertainty**.")
nav1, nav2, nav3 = st.columns([1, 4, 1])
with nav1:
    st.page_link("pages/1_Calculus.py", label="← Calculus")
with nav3:
    st.page_link("pages/3_Probability.py", label="Probability →")
