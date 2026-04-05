"""
Run this script once to generate all 4 Jupyter notebooks.
Usage: python notebooks/generate_notebooks.py
"""

import json, os

OUT = os.path.dirname(__file__)

def md(text):
    return {"cell_type":"markdown","id":"m","metadata":{},"source":text.strip().splitlines(keepends=True)}

def code(text):
    return {"cell_type":"code","execution_count":None,"id":"c","metadata":{},"outputs":[],"source":text.strip().splitlines(keepends=True)}

def nb(cells):
    return {
        "nbformat":4,"nbformat_minor":5,
        "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                    "language_info":{"name":"python","version":"3.10.0"}},
        "cells": cells
    }

# ─────────────────────────────────────────────────────────────────────────────
# CALCULUS NOTEBOOK
# ─────────────────────────────────────────────────────────────────────────────
calc_cells = [
md("""# 🔢 Calculus for AI Engineering — Lab Notebook
### What you'll practice:
- Functions and plotting
- Numerical derivatives (slope at a point)
- Finding minima and maxima
- Gradient descent from scratch
- Partial derivatives on 3D surfaces

**Run each cell with Shift+Enter. Fill in the TODO sections.**
"""),

code("""# ── Setup: run this cell first ───────────────────────────────────────
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
plt.style.use('dark_background')
print("✅ Ready!")
"""),

md("""## 1. Functions and Rate of Change
A function f(x) maps each input x to an output y.
The **rate of change** = how much y changes when x changes by a small amount.
"""),

code("""# Define and plot a function
def f(x):
    return x**2 - 2*x + 1   # try changing this!

x = np.linspace(-3, 5, 200)
y = f(x)

plt.figure(figsize=(8,4))
plt.plot(x, y, 'b-', linewidth=2.5, label='f(x) = x² - 2x + 1')
plt.axhline(0, color='white', linewidth=0.5)
plt.axvline(0, color='white', linewidth=0.5)
plt.xlabel('x'); plt.ylabel('f(x)')
plt.title('My Function'); plt.legend(); plt.grid(alpha=0.3)
plt.show()

# Average rate of change between x=0 and x=2
x1, x2 = 0, 2
avg_rate = (f(x2) - f(x1)) / (x2 - x1)
print(f"Average rate of change from x={x1} to x={x2}: {avg_rate}")
"""),

md("""## 2. Derivatives — Slope at a Single Point
The derivative f'(x) = slope of the tangent line at x.
We can approximate it numerically using a very small h.
"""),

code("""# Numerical derivative
def derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

# Test: f(x) = x², so f'(x) = 2x
test_pts = [-2, -1, 0, 1, 2, 3]
for x in test_pts:
    slope = derivative(f, x)
    print(f"f'({x:2d}) ≈ {slope:7.3f}   (tangent slope at x={x})")
"""),

code("""# Plot function WITH tangent line at a chosen point
x_pt = 1.5   # ← CHANGE THIS to see different tangent lines

slope = derivative(f, x_pt)
y_pt  = f(x_pt)
x_tan = np.array([x_pt - 1.5, x_pt + 1.5])
y_tan = slope * (x_tan - x_pt) + y_pt   # tangent line equation

plt.figure(figsize=(9,5))
plt.plot(x, y, 'b-', linewidth=2.5, label='f(x)')
plt.plot(x_tan, y_tan, 'r--', linewidth=2, label=f'Tangent (slope={slope:.2f})')
plt.scatter([x_pt], [y_pt], color='yellow', s=120, zorder=5, label=f'Point x={x_pt}')
plt.legend(); plt.grid(alpha=0.3)
plt.title(f'Derivative at x={x_pt}: slope = {slope:.3f}')
plt.show()
"""),

md("""## 3. Minima and Maxima
Where slope = 0 → possible minimum or maximum.
AI uses this: training loss has a minimum. We find it with gradient descent.
"""),

code("""# Find zeros of derivative = candidate extrema
def f_bumpy(x):
    return x**3 - 6*x**2 + 9*x + 1

x = np.linspace(-0.5, 4.5, 400)
y = f_bumpy(x)
dy = np.array([derivative(f_bumpy, xi) for xi in x])

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(x, y, 'b-', lw=2, label='f(x)')

# Mark where slope ≈ 0
zero_crossings = np.where(np.diff(np.sign(dy)))[0]
for idx in zero_crossings:
    xi = x[idx]
    plt.axvline(xi, color='red', linestyle='--', alpha=0.7)
    plt.scatter([xi], [f_bumpy(xi)], color='red', s=100, zorder=5)
    print(f"Extremum at x ≈ {xi:.2f}, f(x) = {f_bumpy(xi):.2f}")

plt.title("f(x) with extrema marked"); plt.legend(); plt.grid(alpha=0.3)

plt.subplot(1,2,2)
plt.plot(x, dy, 'g-', lw=2, label="f'(x)")
plt.axhline(0, color='red', linestyle='--')
plt.title("Derivative f'(x) — zeros = extrema"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.show()
"""),

md("""## 4. Gradient Descent — AI's Learning Algorithm
Start at a point. Compute slope. Step downhill. Repeat.

**update rule:** x_new = x_old - learning_rate × slope
"""),

code("""def gradient_descent(f, df, x_start, learning_rate, n_steps):
    x = x_start
    history = [x]
    for _ in range(n_steps):
        grad = df(x)
        x = x - learning_rate * grad
        history.append(x)
    return history

# Loss function: a simple parabola
def loss(w):     return (w - 2)**2    # minimum at w=2
def dloss(w):    return 2*(w - 2)     # derivative

# ── TODO: try different learning rates ─────────────────────────────────
lr = 0.3        # ← try 0.01, 0.1, 0.3, 0.9, 1.1 — what happens?
start = -3.0    # ← try different starting points
steps = 25

path = gradient_descent(loss, dloss, start, lr, steps)
loss_history = [loss(w) for w in path]

w_range = np.linspace(-4, 7, 200)
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(w_range, loss(w_range), 'b-', lw=2)
plt.plot(path, [loss(w) for w in path], 'ro-', ms=5, label='GD path')
plt.scatter([path[0]],[loss(path[0])], marker='*', s=200, c='yellow', zorder=5, label='Start')
plt.scatter([path[-1]],[loss(path[-1])], marker='D', s=100, c='lime', zorder=5, label='End')
plt.xlabel('w'); plt.ylabel('loss'); plt.title(f'Gradient Descent (lr={lr})')
plt.legend(); plt.grid(alpha=0.3)

plt.subplot(1,2,2)
plt.plot(loss_history, 'g-o', ms=4)
plt.xlabel('Step'); plt.ylabel('Loss'); plt.title('Loss over time'); plt.grid(alpha=0.3)
plt.tight_layout(); plt.show()
print(f"Final w = {path[-1]:.4f}  (target = 2.0)  |  Final loss = {loss_history[-1]:.6f}")
"""),

md("""## 5. Partial Derivatives — Multi-variable Functions
In real AI, loss depends on MANY weights. We compute partial derivative for each.
"""),

code("""# 2-variable loss surface: L(w1, w2) = w1² + 2*w2²
def L(w1, w2):
    return w1**2 + 2*w2**2

# Partial derivatives
def dL_dw1(w1, w2):  return 2*w1    # treat w2 as constant
def dL_dw2(w1, w2):  return 4*w2    # treat w1 as constant

# 3D surface plot
W1, W2 = np.meshgrid(np.linspace(-3,3,50), np.linspace(-3,3,50))
Z = L(W1, W2)

fig = plt.figure(figsize=(12,5))
ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_surface(W1, W2, Z, cmap='viridis', alpha=0.8)
ax1.set_xlabel('w1'); ax1.set_ylabel('w2'); ax1.set_zlabel('Loss')
ax1.set_title('Loss Surface L(w1, w2)')

# Run 2D gradient descent on this surface
w1, w2 = 2.5, -2.5    # starting point
lr = 0.15
w1_hist, w2_hist = [w1], [w2]
for _ in range(30):
    g1 = dL_dw1(w1, w2)
    g2 = dL_dw2(w1, w2)
    w1 -= lr * g1
    w2 -= lr * g2
    w1_hist.append(w1); w2_hist.append(w2)

ax2 = fig.add_subplot(122)
cont = ax2.contourf(W1, W2, Z, levels=20, cmap='viridis')
plt.colorbar(cont, ax=ax2)
ax2.plot(w1_hist, w2_hist, 'r.-', ms=6, label='GD path')
ax2.scatter([w1_hist[0]],[w2_hist[0]], marker='*', s=200, c='yellow', zorder=5, label='Start')
ax2.scatter([0],[0], marker='D', s=150, c='lime', zorder=5, label='Minimum (0,0)')
ax2.set_xlabel('w1'); ax2.set_ylabel('w2')
ax2.set_title('Contour Map + GD Path'); ax2.legend()
plt.tight_layout(); plt.show()
"""),

md("""## 6. ✏️ Your Turn — Challenges

**Challenge A:** Change `f(x)` to `sin(x)` and find all its local minima between 0 and 10.

**Challenge B:** Implement gradient descent on `loss(w) = (w-3)^4 + 2*(w-3)^2`.
Does it converge? What learning rate works best?

**Challenge C:** Modify the 2D gradient descent to track and plot the loss at each step.
"""),

code("""# ── CHALLENGE A ──────────────────────────────────────────────────────
# Find all local minima of sin(x) between 0 and 10
# TODO: define f_sin, compute derivative, find zero crossings that are MINIMA

# def f_sin(x): return ...
# x = np.linspace(0, 10, 1000)
# dy = ...
# find minima where derivative crosses 0 from negative to positive
"""),

code("""# ── CHALLENGE B ──────────────────────────────────────────────────────
# Gradient descent on a trickier loss function
# TODO: define loss and its derivative, run GD, plot

# def hard_loss(w):  return (w-3)**4 + 2*(w-3)**2
# def d_hard(w):     return ...
# path = gradient_descent(hard_loss, d_hard, x_start=-2, learning_rate=???, n_steps=50)
"""),
]

# ─────────────────────────────────────────────────────────────────────────────
# LINEAR ALGEBRA NOTEBOOK
# ─────────────────────────────────────────────────────────────────────────────
linalg_cells = [
md("""# 📐 Linear Algebra for AI Engineering — Lab Notebook
### What you'll practice:
- Scalars, vectors, matrices
- Vector magnitude, normalization, dot product
- Basis vectors and what they mean
- Matrix transformations
- Cosine similarity (the AI similarity score)
- Eigenvectors and eigenvalues (visual intuition)

**Run each cell with Shift+Enter. Fill in TODO sections.**
"""),

code("""import numpy as np
import matplotlib.pyplot as plt
plt.style.use('dark_background')
print("✅ Ready!")
"""),

md("""## 1. Scalars, Vectors, Matrices
- **Scalar** = single number (a temperature, a price, a probability)
- **Vector** = list of numbers (a data point, a word embedding, a model input)
- **Matrix** = 2D grid of numbers (a dataset batch, model weights, an image)
"""),

code("""# Scalars
learning_rate = 0.01
temperature   = 98.6
probability   = 0.87
print("Scalars:", learning_rate, temperature, probability)

# Vectors
house_features = np.array([120, 3, 15, 250000])   # area, bedrooms, age, price
word_embedding = np.random.randn(768)              # typical BERT word vector
print(f"\\nHouse features: {house_features}")
print(f"Word embedding shape: {word_embedding.shape}")

# Matrices
weights = np.random.randn(4, 3)    # 4 input neurons → 3 output neurons
print(f"\\nWeight matrix (4×3):\\n{weights.round(2)}")
print(f"Shape: {weights.shape}")
"""),

md("""## 2. Vector Operations — the Building Blocks
"""),

code("""a = np.array([3.0, 1.0])
b = np.array([1.0, 4.0])

# Magnitude (length of vector)
mag_a = np.linalg.norm(a)
mag_b = np.linalg.norm(b)
print(f"|a| = {mag_a:.3f}")
print(f"|b| = {mag_b:.3f}")

# Normalization: shrink to unit length
a_hat = a / mag_a
print(f"\\nNormalized a: {a_hat.round(3)}  |  length = {np.linalg.norm(a_hat):.3f}")

# Dot product: measures alignment
dot = np.dot(a, b)
cos_sim = dot / (mag_a * mag_b)
angle   = np.degrees(np.arccos(np.clip(cos_sim, -1, 1)))
print(f"\\nDot product a·b = {dot}")
print(f"Cosine similarity = {cos_sim:.3f}")
print(f"Angle between vectors = {angle:.1f}°")

# Visualize
fig, ax = plt.subplots(figsize=(6,6))
ax.set_xlim(-0.5, 5); ax.set_ylim(-0.5, 5)
ax.axhline(0,color='gray',lw=0.5); ax.axvline(0,color='gray',lw=0.5)
ax.annotate('', xy=a, xytext=(0,0), arrowprops=dict(arrowstyle='->', color='cyan', lw=2))
ax.annotate('', xy=b, xytext=(0,0), arrowprops=dict(arrowstyle='->', color='magenta', lw=2))
ax.annotate('', xy=a+b, xytext=(0,0), arrowprops=dict(arrowstyle='->', color='gold', lw=2))
ax.text(*a+0.1, f'a={a}', color='cyan', fontsize=11)
ax.text(*b+0.1, f'b={b}', color='magenta', fontsize=11)
ax.text(*(a+b)+0.1, f'a+b={a+b}', color='gold', fontsize=11)
ax.grid(alpha=0.3); ax.set_aspect('equal')
ax.set_title(f'cos similarity={cos_sim:.2f}, angle={angle:.1f}°')
plt.show()
"""),

md("""## 3. Basis Vectors — The Foundation of All Space
Every vector is a combination of basis vectors.
Standard 2D basis: **i** = [1,0] (east) and **j** = [0,1] (north).

Any vector [3, 4] = 3 × **i** + 4 × **j**
"""),

code("""i_hat = np.array([1, 0])   # standard x-basis vector
j_hat = np.array([0, 1])   # standard y-basis vector

v = np.array([3, 4])
print(f"v = {v[0]}×i_hat + {v[1]}×j_hat = {v[0]*i_hat} + {v[1]*j_hat} = {v[0]*i_hat + v[1]*j_hat}")

fig, ax = plt.subplots(figsize=(6,6))
ax.set_xlim(-0.5, 4.5); ax.set_ylim(-0.5, 5)
ax.axhline(0,color='gray',lw=0.5); ax.axvline(0,color='gray',lw=0.5)

# Basis vectors
ax.annotate('', xy=i_hat, xytext=(0,0), arrowprops=dict(arrowstyle='->', color='red', lw=3))
ax.annotate('', xy=j_hat, xytext=(0,0), arrowprops=dict(arrowstyle='->', color='lime', lw=3))

# Components of v
ax.annotate('', xy=[3,0], xytext=(0,0), arrowprops=dict(arrowstyle='->', color='cyan', lw=2, linestyle='dashed'))
ax.annotate('', xy=[3,4], xytext=[3,0], arrowprops=dict(arrowstyle='->', color='cyan', lw=2, linestyle='dashed'))
ax.annotate('', xy=v, xytext=(0,0), arrowprops=dict(arrowstyle='->', color='white', lw=3))

ax.text(1.1, -0.3, 'î (x-basis)', color='red', fontsize=10)
ax.text(0.1, 1.1, 'ĵ (y-basis)', color='lime', fontsize=10)
ax.text(3.1, 2, 'v = [3,4]', color='white', fontsize=11)
ax.text(1.3, -0.3, '', color='cyan')
ax.grid(alpha=0.3); ax.set_aspect('equal')
ax.set_title('Basis vectors î and ĵ — every vector is their combination')
plt.show()

# ── TODO ─────────────────────────────────────────────────────────────────
# What is [2, -1] in terms of i_hat and j_hat?
# Print the decomposition
# my_v = np.array([2, -1])
# print(f"[2,-1] = ? × i_hat + ? × j_hat")
"""),

md("""## 4. Matrix Transformations
Multiplying a vector by a matrix = a linear transformation (rotation, scaling, shearing).
"""),

code("""def apply_and_plot(M, title):
    # Create grid of points
    pts = []
    for xi in np.linspace(-2, 2, 9):
        for yi in np.linspace(-2, 2, 9):
            pts.append([xi, yi])
    pts = np.array(pts)
    transformed = (M @ pts.T).T

    square = np.array([[0,0],[1,0],[1,1],[0,1],[0,0]], dtype=float)
    sq_t   = (M @ square.T).T

    fig, axes = plt.subplots(1, 2, figsize=(10,5))
    for ax, data_pts, sq, label in [
        (axes[0], pts, square, 'Original'),
        (axes[1], transformed, sq_t, 'Transformed')
    ]:
        ax.scatter(data_pts[:,0], data_pts[:,1], c='cyan', s=20, alpha=0.5)
        ax.plot(sq[:,0], sq[:,1], 'y-', lw=3)
        ax.axhline(0,color='gray',lw=0.5); ax.axvline(0,color='gray',lw=0.5)
        ax.set_xlim(-4,4); ax.set_ylim(-4,4); ax.set_aspect('equal')
        ax.grid(alpha=0.3); ax.set_title(label)
    fig.suptitle(title); plt.show()
    return transformed

# Scale x by 2, y by 0.5
M_scale = np.array([[2, 0], [0, 0.5]])
apply_and_plot(M_scale, f'Scaling\\n{M_scale}')

# Rotation 45°
angle = np.radians(45)
M_rot = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle),  np.cos(angle)]])
apply_and_plot(M_rot, f'Rotation 45°')

# ── TODO ─────────────────────────────────────────────────────────────────
# Try a shear matrix: M = [[1, 0.5], [0, 1]]
# What does it do to the square?
"""),

md("""## 5. Cosine Similarity — AI's Similarity Score
"""),

code("""def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

# Simulated word embeddings (normally 300-768 dimensions, simplified to 4 here)
embeddings = {
    "king":   np.array([ 0.9,  0.8, -0.1,  0.3]),
    "queen":  np.array([ 0.7,  0.9,  0.2,  0.4]),
    "man":    np.array([ 0.8, -0.8, -0.2,  0.1]),
    "woman":  np.array([ 0.6, -0.7,  0.3,  0.2]),
    "cat":    np.array([-0.5, -0.3,  0.9, -0.2]),
    "dog":    np.array([-0.4, -0.2,  0.8, -0.3]),
}

# All-pairs similarity
words = list(embeddings.keys())
print("Cosine Similarity Matrix:")
print(f"{'':8s}", "  ".join(f"{w:6s}" for w in words))
for w1 in words:
    row = [cosine_similarity(embeddings[w1], embeddings[w2]) for w2 in words]
    print(f"{w1:8s}", "  ".join(f"{s:6.3f}" for s in row))

# Famous analogy: king - man + woman ≈ ?
query = embeddings["king"] - embeddings["man"] + embeddings["woman"]
print("\\nking - man + woman → most similar to:")
sims = {w: cosine_similarity(query, embeddings[w]) for w in words}
for w, s in sorted(sims.items(), key=lambda x: -x[1]):
    print(f"  {w}: {s:.3f}")
"""),

md("""## 6. Eigenvectors & Eigenvalues — Visual Intuition
When a matrix transforms a vector, most vectors change direction.
**Eigenvectors** are special vectors that only scale — they DON'T rotate.
The **eigenvalue** tells you how much they scale.

In AI: PCA (dimensionality reduction) is built on eigenvectors.
"""),

code("""M = np.array([[3, 1], [0, 2]])   # our transformation matrix

# Compute eigenvectors and eigenvalues
eigenvalues, eigenvectors = np.linalg.eig(M)
print(f"Matrix M:\\n{M}")
print(f"\\nEigenvalues: {eigenvalues}")
print(f"Eigenvectors (columns):\\n{eigenvectors.round(3)}")

# Verify: M @ v = λ × v for each eigenvector
for i in range(len(eigenvalues)):
    lam = eigenvalues[i]
    v   = eigenvectors[:, i]
    Mv  = M @ v
    print(f"\\nEigenvector {i+1}: {v.round(3)}")
    print(f"  M @ v  = {Mv.round(3)}")
    print(f"  λ × v  = {(lam * v).round(3)}  ← same! only scaled, not rotated")

# Visual: compare how M transforms eigenvectors vs random vectors
fig, ax = plt.subplots(figsize=(8,8))
ax.set_xlim(-5,5); ax.set_ylim(-5,5)
ax.axhline(0,color='gray',lw=0.5); ax.axvline(0,color='gray',lw=0.5)
ax.grid(alpha=0.3); ax.set_aspect('equal')

colors_eig = ['cyan','magenta']
for i in range(2):
    v   = eigenvectors[:, i].real
    lam = eigenvalues[i].real
    Mv  = M @ v
    # Original eigenvector
    ax.annotate('', xy=v, xytext=(0,0),
                arrowprops=dict(arrowstyle='->', color=colors_eig[i], lw=2))
    ax.text(*v+0.1, f'v{i+1}', color=colors_eig[i], fontsize=12)
    # Transformed (same direction, different length)
    ax.annotate('', xy=Mv, xytext=(0,0),
                arrowprops=dict(arrowstyle='->', color=colors_eig[i], lw=3, linestyle='dashed'))
    ax.text(*Mv+0.1, f'M·v{i+1} (λ={lam:.1f})', color=colors_eig[i], fontsize=10)

# Random vector for contrast
rand_v = np.array([1.0, 1.0])
rand_Mv = M @ rand_v
ax.annotate('', xy=rand_v, xytext=(0,0), arrowprops=dict(arrowstyle='->', color='gray', lw=2))
ax.annotate('', xy=rand_Mv, xytext=(0,0), arrowprops=dict(arrowstyle='->', color='white', lw=2, linestyle='dotted'))
ax.text(*rand_v+0.1, 'random v', color='gray', fontsize=10)
ax.text(*rand_Mv+0.1, 'M·v (rotated!)', color='white', fontsize=10)

ax.set_title('Eigenvectors only scale. Random vectors rotate too.')
plt.show()
"""),

md("""## 7. ✏️ Your Turn — Challenges

**Challenge A:** Create a 3D vector [1, 2, 3] and:
- Compute its magnitude
- Normalize it
- Compute cosine similarity with [3, 2, 1]

**Challenge B:** Apply a rotation matrix (90°) to the unit square and plot it.

**Challenge C:** Find eigenvectors of the matrix [[2, 1], [1, 2]] and verify they're orthogonal.
"""),

code("""# ── CHALLENGE A ──────────────────────────────────────────────────────
v3 = np.array([1, 2, 3])
u3 = np.array([3, 2, 1])

# TODO:
# magnitude = ...
# normalized = ...
# similarity = ...
# print results
"""),

code("""# ── CHALLENGE B ──────────────────────────────────────────────────────
# 90° rotation matrix: [[cos90, -sin90], [sin90, cos90]] = [[0, -1], [1, 0]]
M_90 = np.array([[0, -1], [1, 0]])

# TODO: apply M_90 to the unit square corners [[0,0],[1,0],[1,1],[0,1]]
# square = np.array([[0,0],[1,0],[1,1],[0,1],[0,0]])
# rotated = (M_90 @ square.T).T
# plot original and rotated
"""),

code("""# ── CHALLENGE C ──────────────────────────────────────────────────────
M_sym = np.array([[2, 1], [1, 2]])
# TODO: compute eigenvalues/eigenvectors
# verify the two eigenvectors are orthogonal (dot product = 0)
# vals, vecs = np.linalg.eig(M_sym)
"""),
]

# ─────────────────────────────────────────────────────────────────────────────
# PROBABILITY NOTEBOOK
# ─────────────────────────────────────────────────────────────────────────────
prob_cells = [
md("""# 🎲 Probability for AI Engineering — Lab Notebook
### What you'll practice:
- Basic probability simulation
- Independence of events
- Conditional probability and Bayes' theorem
- Distributions (Bernoulli, Binomial, Normal)
- Expected value
- Building a simple Naive Bayes spam classifier

**Run each cell with Shift+Enter. Fill in TODO sections.**
"""),

code("""import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
plt.style.use('dark_background')
np.random.seed(42)
print("✅ Ready!")
"""),

md("""## 1. Basic Probability Simulation
Probability = fraction of times an event occurs over many trials.
"""),

code("""def simulate_probability(p_true, n_trials):
    outcomes = np.random.random(n_trials) < p_true
    cumulative_p = np.cumsum(outcomes) / np.arange(1, n_trials+1)
    return cumulative_p

p = 0.7     # ← try different values (0.1, 0.5, 0.9)
n = 5000

cum_p = simulate_probability(p, n)

plt.figure(figsize=(9,4))
plt.plot(cum_p, color='cyan', lw=1.5, label='Observed P')
plt.axhline(p, color='red', linestyle='--', lw=2, label=f'True P = {p}')
plt.xlabel('Trials'); plt.ylabel('Observed probability')
plt.title('Law of Large Numbers'); plt.legend(); plt.grid(alpha=0.3)
plt.show()
print(f"After {n} trials: observed P = {cum_p[-1]:.4f}  (true = {p})")
"""),

md("""## 2. Independence
Two events A and B are **independent** if knowing A happened tells you nothing about B.

**P(A and B) = P(A) × P(B)** — only when independent.

Example: two separate coin flips are independent.
Two cards drawn WITHOUT replacement are NOT independent.
"""),

code("""# Test independence: two separate coin flips
n = 100_000
p_h = 0.5   # P(heads) for each fair coin

flip1 = np.random.random(n) < p_h
flip2 = np.random.random(n) < p_h

p_both_heads = (flip1 & flip2).mean()
print(f"P(H1) = {flip1.mean():.4f}")
print(f"P(H2) = {flip2.mean():.4f}")
print(f"P(H1 AND H2) observed  = {p_both_heads:.4f}")
print(f"P(H1) × P(H2) expected = {flip1.mean() * flip2.mean():.4f}")
print(f"Close? {'✅ Yes — independent!' if abs(p_both_heads - flip1.mean()*flip2.mean()) < 0.01 else '❌ No'}")

# Non-independent: drawing from deck
deck = np.array([0]*26 + [1]*26)   # 0=red, 1=black, 52 cards

def draw_two_without_replacement():
    np.random.shuffle(deck)
    return deck[0], deck[1]

draws = [draw_two_without_replacement() for _ in range(50_000)]
p_first_red  = np.mean([d[0]==0 for d in draws])
p_second_red = np.mean([d[1]==0 for d in draws])
p_both_red   = np.mean([d[0]==0 and d[1]==0 for d in draws])
expected_if_independent = p_first_red * p_second_red

print(f"\\nCard draws (without replacement):")
print(f"P(1st red)           = {p_first_red:.4f}")
print(f"P(2nd red)           = {p_second_red:.4f}")
print(f"P(both red) observed = {p_both_red:.4f}")
print(f"P(both red) if indep = {expected_if_independent:.4f}  ← different! not independent")
"""),

md("""## 3. Conditional Probability and Bayes' Theorem
**P(A | B)** = probability of A GIVEN that B has happened.

**Bayes' Theorem:**
P(A | B) = P(B | A) × P(A) / P(B)

Real AI use: "Given this email contains 'buy now', what's P(spam)?"
"""),

code("""# Bayes' theorem: spam filter
P_spam = 0.30             # 30% of all emails are spam (prior)
P_buy_given_spam = 0.80   # 80% of spam contains 'buy now'
P_buy_given_ham  = 0.10   # 10% of legit emails contain 'buy now'

# P('buy now' in email) — total probability
P_buy = P_buy_given_spam * P_spam + P_buy_given_ham * (1 - P_spam)
print(f"P(email contains 'buy now') = {P_buy:.3f}")

# Bayes: P(spam | buy now)
P_spam_given_buy = (P_buy_given_spam * P_spam) / P_buy
print(f"P(spam | 'buy now')         = {P_spam_given_buy:.3f}")
print(f"  → {P_spam_given_buy*100:.1f}% likely spam just from seeing 'buy now'")

# Visualize as a probability update
fig, axes = plt.subplots(1, 3, figsize=(12,4))
axes[0].bar(['spam','ham'], [P_spam, 1-P_spam], color=['red','green'])
axes[0].set_title('Prior: P(spam)'); axes[0].set_ylim(0,1)

axes[1].bar(['in spam','in ham'], [P_buy_given_spam, P_buy_given_ham], color=['orange','blue'])
axes[1].set_title("Likelihood: P('buy now' | class)"); axes[1].set_ylim(0,1)

axes[2].bar(['spam','ham'], [P_spam_given_buy, 1-P_spam_given_buy], color=['red','green'])
axes[2].set_title("Posterior: P(class | 'buy now')"); axes[2].set_ylim(0,1)

for ax in axes:
    ax.grid(alpha=0.3)
plt.suptitle("Bayes' Theorem Visualization", fontsize=13)
plt.tight_layout(); plt.show()

# ── TODO ─────────────────────────────────────────────────────────────────
# What if the email also contains 'FREE'?
# P(FREE | spam) = 0.9, P(FREE | ham) = 0.05
# Update P(spam) using Bayes again with the new evidence.
# (This is exactly how Naive Bayes classifiers work!)
"""),

md("""## 4. Distributions
"""),

code("""fig, axes = plt.subplots(1, 3, figsize=(14,4))

# Bernoulli — single trial, binary outcome
p_bern = 0.7
samples_bern = np.random.binomial(1, p_bern, 1000)
axes[0].bar([0,1], [(samples_bern==0).mean(), (samples_bern==1).mean()],
            color=['blue','red'], alpha=0.8)
axes[0].set_xticks([0,1]); axes[0].set_xticklabels(['Failure','Success'])
axes[0].axhline(1-p_bern, color='cyan', linestyle='--', label='True P(0)')
axes[0].axhline(p_bern, color='orange', linestyle='--', label='True P(1)')
axes[0].set_title(f'Bernoulli(p={p_bern})'); axes[0].legend()

# Normal / Gaussian
mu, sigma = 0, 1
samples_norm = np.random.normal(mu, sigma, 5000)
axes[1].hist(samples_norm, bins=50, density=True, color='cyan', alpha=0.7)
x_pdf = np.linspace(-4, 4, 200)
axes[1].plot(x_pdf, stats.norm.pdf(x_pdf, mu, sigma), 'r-', lw=3, label='True PDF')
for k, alpha in [(1,'±1σ(68%)'),(2,'±2σ(95%)')]:
    axes[1].axvline(k, color='yellow', alpha=0.5, linestyle='--')
    axes[1].axvline(-k, color='yellow', alpha=0.5, linestyle='--')
axes[1].set_title(f'Normal(μ={mu}, σ={sigma})'); axes[1].legend()

# Softmax (categorical distribution — what AI classifiers output)
def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

logits = np.array([2.5, 1.0, 0.3, -0.5, 1.8])
classes = ['cat','dog','bird','fish','rabbit']
probs = softmax(logits)
axes[2].bar(classes, probs, color=['cyan','magenta','yellow','green','orange'])
axes[2].set_title('Softmax Output\n(valid probability distribution)')
axes[2].set_ylabel('Probability')
for i, p in enumerate(probs):
    axes[2].text(i, p+0.01, f'{p:.3f}', ha='center', fontsize=9)

plt.tight_layout(); plt.show()
"""),

md("""## 5. Build a Simple Naive Bayes Spam Classifier
"""),

code("""# Minimal Naive Bayes classifier from scratch
# Training data: (text, label) pairs
emails = [
    ("buy now free discount offer", "spam"),
    ("click here win prize money", "spam"),
    ("free free free limited offer", "spam"),
    ("buy cheap pills online", "spam"),
    ("meeting tomorrow at 3pm", "ham"),
    ("can you review my code", "ham"),
    ("lunch at noon?", "ham"),
    ("please send the report", "ham"),
    ("hi how are you doing", "ham"),
]

# Count word frequencies per class
from collections import defaultdict

word_counts = {"spam": defaultdict(int), "ham": defaultdict(int)}
class_counts = {"spam": 0, "ham": 0}

for text, label in emails:
    class_counts[label] += 1
    for word in text.split():
        word_counts[label][word] += 1

total_spam_words = sum(word_counts["spam"].values())
total_ham_words  = sum(word_counts["ham"].values())
total_emails = len(emails)
vocab_size = len(set(w for text,_ in emails for w in text.split()))

P_spam_prior = class_counts["spam"] / total_emails
P_ham_prior  = class_counts["ham"]  / total_emails

def classify(text):
    words = text.lower().split()
    log_p_spam = np.log(P_spam_prior)
    log_p_ham  = np.log(P_ham_prior)
    for word in words:
        # Laplace smoothing: add 1 to avoid zero probability
        p_word_spam = (word_counts["spam"][word] + 1) / (total_spam_words + vocab_size)
        p_word_ham  = (word_counts["ham"][word]  + 1) / (total_ham_words  + vocab_size)
        log_p_spam += np.log(p_word_spam)
        log_p_ham  += np.log(p_word_ham)
    total = np.logaddexp(log_p_spam, log_p_ham)
    p_spam = np.exp(log_p_spam - total)
    return p_spam, "spam" if p_spam > 0.5 else "ham"

# Test
test_messages = [
    "free money click here",
    "meeting at 3pm tomorrow",
    "buy now limited offer",
    "can you send the file",
]
print("Naive Bayes Classifier Results:")
print("-" * 45)
for msg in test_messages:
    p, label = classify(msg)
    bar = "█" * int(p*20) + "░" * (20-int(p*20))
    print(f"'{msg[:25]:25s}' → {label.upper():4s} P(spam)={p:.3f} [{bar}]")
"""),

md("""## 6. ✏️ Your Turn — Challenges

**Challenge A:** Simulate rolling 2 dice 100,000 times. What's P(sum = 7)? Compare to theoretical.

**Challenge B:** Implement Bayes' theorem for a medical test:
- Disease prevalence: 1%
- Test sensitivity (P(positive | disease)): 95%
- Test specificity (P(negative | healthy)): 90%
- If you test positive, what's P(you have the disease)?

**Challenge C:** Add the word "urgent" to the training data as spam. Retrain and test.
"""),

code("""# ── CHALLENGE A ──────────────────────────────────────────────────────
# Roll 2 dice 100,000 times, plot sum distribution
n = 100_000
# TODO:
# die1 = np.random.randint(1, 7, n)
# die2 = ...
# sums = ...
# p_sum_7 = ...
# plot histogram of sums
"""),

code("""# ── CHALLENGE B ──────────────────────────────────────────────────────
# Medical test: Bayes' theorem
P_disease = 0.01          # 1% prevalence
P_pos_given_disease = 0.95  # sensitivity
P_pos_given_healthy = 0.10  # 1 - specificity

# TODO: compute P(disease | positive test) using Bayes
# P_pos = ...
# P_disease_given_pos = ...
# print the result and explain it
"""),
]

# ─────────────────────────────────────────────────────────────────────────────
# STATISTICS NOTEBOOK
# ─────────────────────────────────────────────────────────────────────────────
stats_cells = [
md("""# 📊 Statistics for AI Engineering — Lab Notebook
### What you'll practice:
- Descriptive statistics (mean, median, variance, std)
- Outlier detection
- Correlation and its visualization
- Sampling from populations
- Linear regression from scratch
- Train/test split
- Evaluation metrics: accuracy, precision, recall, F1, AUC-ROC

**Run each cell with Shift+Enter. Fill in TODO sections.**
"""),

code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, classification_report,
                              roc_curve, auc, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
plt.style.use('dark_background')
np.random.seed(42)
print("✅ Ready!")
"""),

md("""## 1. Descriptive Statistics
"""),

code("""# Generate sample dataset
data = np.random.normal(loc=50, scale=10, size=200)
data = np.append(data, [95, 100, -5])  # add outliers

mean_val   = data.mean()
median_val = np.median(data)
std_val    = data.std()
var_val    = data.var()

print(f"N        = {len(data)}")
print(f"Mean     = {mean_val:.2f}")
print(f"Median   = {median_val:.2f}  ← {'robust to outliers, stays near center' if abs(mean_val-median_val)>2 else 'close to mean'}")
print(f"Std Dev  = {std_val:.2f}  (average distance from mean)")
print(f"Variance = {var_val:.2f}  (= std²)")
print(f"Min/Max  = {data.min():.1f} / {data.max():.1f}")

# Detect outliers: outside mean ± 3σ
outlier_mask = np.abs(data - mean_val) > 3 * std_val
print(f"\\nOutliers (>3σ from mean): {data[outlier_mask].round(1)}")

fig, axes = plt.subplots(1, 2, figsize=(11,4))
axes[0].hist(data, bins=30, color='cyan', alpha=0.7)
axes[0].axvline(mean_val,   color='red',   lw=2, linestyle='--', label=f'Mean={mean_val:.1f}')
axes[0].axvline(median_val, color='lime',  lw=2, linestyle='--', label=f'Median={median_val:.1f}')
axes[0].axvspan(mean_val-std_val, mean_val+std_val, alpha=0.15, color='yellow', label='±1σ')
axes[0].legend(); axes[0].set_title('Distribution'); axes[0].grid(alpha=0.3)

axes[1].scatter(range(len(data)), np.sort(data), c=np.where(outlier_mask,'red','cyan'), s=15)
axes[1].axhline(mean_val+3*std_val, color='red', linestyle='--', lw=1, label='+3σ')
axes[1].axhline(mean_val-3*std_val, color='red', linestyle='--', lw=1, label='-3σ')
axes[1].set_title('Sorted Data — red = outliers'); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()
"""),

md("""## 2. Correlation — How Two Variables Move Together
r = +1: perfect positive, r = 0: unrelated, r = -1: perfect negative
"""),

code("""def make_correlated(r, n=300):
    # Generate two variables with a target Pearson correlation r
    x = np.random.normal(0, 1, n)
    noise = np.random.normal(0, np.sqrt(1 - r**2), n)
    y = r * x + noise
    return x, y

fig, axes = plt.subplots(1, 4, figsize=(16,4))
for ax, r_target in zip(axes, [0.95, 0.5, 0.0, -0.85]):
    x, y = make_correlated(r_target)
    r_actual = np.corrcoef(x, y)[0,1]
    ax.scatter(x, y, alpha=0.4, s=15, color='cyan')
    # Regression line
    m, b = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, m*x_line+b, 'r-', lw=2)
    ax.set_title(f'r = {r_actual:.2f}')
    ax.grid(alpha=0.3)

plt.suptitle('Correlation: from perfect positive to strong negative', fontsize=12)
plt.tight_layout(); plt.show()

# ── TODO ─────────────────────────────────────────────────────────────────
# Generate data where x = house area, y = price (positive correlation)
# and compute correlation coefficient
# area  = np.random.uniform(50, 200, 200)
# price = 250 * area + 20000 + np.random.normal(0, 10000, 200)
# r = np.corrcoef(area, price)[0, 1]
# print(f"Area-Price correlation: r = {r:.3f}")
"""),

md("""## 3. Sampling — From Population to Dataset
In AI: you never have all data. You work with a sample.
The sample statistics estimate the population parameters.
"""),

code("""# Population: all possible house prices (imagined as normal dist)
population_mean = 300_000
population_std  = 80_000
population_size = 1_000_000
population = np.random.normal(population_mean, population_std, population_size)

sample_sizes = [10, 50, 200, 1000, 5000]
sample_means = []
sample_stds  = []

for n in sample_sizes:
    sample = np.random.choice(population, n, replace=False)
    sample_means.append(sample.mean())
    sample_stds.append(sample.std())

fig, axes = plt.subplots(1, 2, figsize=(11,4))
axes[0].semilogx(sample_sizes, sample_means, 'co-', ms=8, label='Sample mean')
axes[0].axhline(population_mean, color='red', linestyle='--', lw=2, label=f'True mean={population_mean:,}')
axes[0].set_xlabel('Sample size'); axes[0].set_title('Sample Mean vs True Mean')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].semilogx(sample_sizes, sample_stds, 'mo-', ms=8, label='Sample std')
axes[1].axhline(population_std, color='red', linestyle='--', lw=2, label=f'True std={population_std:,}')
axes[1].set_xlabel('Sample size'); axes[1].set_title('Sample Std vs True Std')
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.suptitle('Larger samples → better estimates of true population parameters')
plt.tight_layout(); plt.show()
print("Larger samples → estimates get closer to true population values.")
"""),

md("""## 4. Linear Regression from Scratch
"""),

code("""# Generate data: house price prediction
n = 150
area  = np.random.uniform(50, 200, n)
price = 250 * area + 20000 + np.random.normal(0, 12000, n)

# Train/test split
X_tr, X_te, y_tr, y_te = train_test_split(area, price, test_size=0.2, random_state=42)

# Fit regression line (numpy least squares)
coeffs = np.polyfit(X_tr, y_tr, 1)
slope, intercept = coeffs
print(f"Fitted: price = {slope:.1f} × area + {intercept:.0f}")
print(f"True:   price = 250     × area + 20000")

y_pred_tr = np.polyval(coeffs, X_tr)
y_pred_te = np.polyval(coeffs, X_te)

train_r2 = r2_score(y_tr, y_pred_tr)
test_r2  = r2_score(y_te, y_pred_te)
train_mse = mean_squared_error(y_tr, y_pred_tr)
test_mse  = mean_squared_error(y_te, y_pred_te)

print(f"\\nTrain R² = {train_r2:.3f}  |  Train RMSE = {np.sqrt(train_mse):,.0f}")
print(f"Test  R² = {test_r2:.3f}  |  Test  RMSE = {np.sqrt(test_mse):,.0f}")

x_line = np.linspace(40, 210, 100)
plt.figure(figsize=(9,5))
plt.scatter(X_tr, y_tr, alpha=0.6, s=25, color='cyan',    label='Train')
plt.scatter(X_te, y_te, alpha=0.8, s=40, color='magenta', marker='D', label='Test')
plt.plot(x_line, np.polyval(coeffs, x_line), 'r-', lw=2.5, label=f'Fit (R²={test_r2:.2f})')
plt.xlabel('Area (m²)'); plt.ylabel('Price ($)')
plt.title('House Price Linear Regression'); plt.legend(); plt.grid(alpha=0.3)
plt.show()
"""),

md("""## 5. Evaluation Metrics — How Good Is Your Model?
For **classification** models, you need more than just accuracy.
"""),

code("""# Generate binary classification data
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=500, n_features=10, random_state=42,
                            weights=[0.7, 0.3])   # imbalanced: 70% class 0

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(random_state=42)
model.fit(X_tr, y_tr)
y_pred = model.predict(X_te)
y_prob = model.predict_proba(X_te)[:, 1]

# ── Confusion Matrix ─────────────────────────────────────────────────
cm = confusion_matrix(y_te, y_pred)
TN, FP, FN, TP = cm.ravel()
print(f"Confusion Matrix:")
print(f"  True Negative  (TN): {TN}  ← correct 'no'")
print(f"  False Positive (FP): {FP}  ← wrongly said 'yes'")
print(f"  False Negative (FN): {FN}  ← missed a 'yes'")
print(f"  True Positive  (TP): {TP}  ← correct 'yes'")

accuracy  = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP) if (TP+FP)>0 else 0
recall    = TP / (TP + FN) if (TP+FN)>0 else 0
f1        = 2 * precision * recall / (precision + recall) if (precision+recall)>0 else 0

print(f"\\nAccuracy  = {accuracy:.3f}  (fraction correct overall)")
print(f"Precision = {precision:.3f}  (of predicted positives, how many truly positive?)")
print(f"Recall    = {recall:.3f}  (of true positives, how many did we catch?)")
print(f"F1 Score  = {f1:.3f}  (harmonic mean of precision and recall)")
print(f"\\n{classification_report(y_te, y_pred)}")

fig, axes = plt.subplots(1, 2, figsize=(12,5))

# Confusion matrix heatmap
im = axes[0].imshow(cm, cmap='Blues')
axes[0].set_xticks([0,1]); axes[0].set_yticks([0,1])
axes[0].set_xticklabels(['Predicted 0','Predicted 1'])
axes[0].set_yticklabels(['Actual 0','Actual 1'])
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, cm[i,j], ha='center', va='center', fontsize=18, color='black' if cm[i,j]>cm.max()/2 else 'white')
axes[0].set_title('Confusion Matrix')

# ROC Curve
fpr, tpr, _ = roc_curve(y_te, y_prob)
roc_auc = auc(fpr, tpr)
axes[1].plot(fpr, tpr, 'cyan', lw=2, label=f'AUC = {roc_auc:.3f}')
axes[1].plot([0,1],[0,1],'r--', label='Random (AUC=0.5)')
axes[1].set_xlabel('False Positive Rate'); axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curve'); axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout(); plt.show()
print(f"AUC = {roc_auc:.3f}  (1.0 = perfect, 0.5 = random, higher = better)")
"""),

md("""## 6. ✏️ Your Turn — Challenges

**Challenge A:** Generate two datasets: one with high variance, one with low.
Compute std dev for each. When would high variance be a problem in AI?

**Challenge B:** Find the correlation between years_experience and salary in this data,
then fit a regression line and predict salary for 8 years experience.

**Challenge C:** The model above uses default threshold 0.5.
Try threshold = 0.3 and 0.7. How do precision and recall change?
"""),

code("""# ── CHALLENGE A ──────────────────────────────────────────────────────
# Two datasets: same mean, different spread
narrow = np.random.normal(50, 2, 500)
wide   = np.random.normal(50, 15, 500)
# TODO: compute and print std for each
# plot histograms side by side
"""),

code("""# ── CHALLENGE B ──────────────────────────────────────────────────────
experience = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
salary     = np.array([45, 50, 55, 58, 65, 70, 75, 80, 88, 95]) * 1000

# TODO:
# r = np.corrcoef(experience, salary)[0,1]
# coeffs = np.polyfit(experience, salary, 1)
# predicted_8_years = np.polyval(coeffs, 8)
"""),

code("""# ── CHALLENGE C ──────────────────────────────────────────────────────
# Try different decision thresholds
# y_prob already computed above from logistic regression

for threshold in [0.3, 0.5, 0.7]:
    y_pred_t = (y_prob >= threshold).astype(int)
    TP_t = ((y_pred_t == 1) & (y_te == 1)).sum()
    FP_t = ((y_pred_t == 1) & (y_te == 0)).sum()
    FN_t = ((y_pred_t == 0) & (y_te == 1)).sum()
    precision_t = TP_t / (TP_t + FP_t + 1e-9)
    recall_t    = TP_t / (TP_t + FN_t + 1e-9)
    # TODO: print precision and recall for each threshold
    # Observe: lower threshold → higher recall, lower precision. Why?
    pass
"""),
]

# ─────────────────────────────────────────────────────────────────────────────
# WRITE NOTEBOOKS
# ─────────────────────────────────────────────────────────────────────────────
notebooks = {
    "calculus_lab.ipynb":      nb(calc_cells),
    "linear_algebra_lab.ipynb": nb(linalg_cells),
    "probability_lab.ipynb":   nb(prob_cells),
    "statistics_lab.ipynb":    nb(stats_cells),
}

for filename, content in notebooks.items():
    path = os.path.join(OUT, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=1, ensure_ascii=False)
    print(f"✅ Created {filename}")

print("\nAll notebooks generated!")
