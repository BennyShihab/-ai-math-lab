"""
AI Math for AI Engineering — Interactive Visual Lab
====================================================
Home page.
"""

import streamlit as st
import plotly.graph_objects as go
import numpy as np
from theme import apply_theme, htb_header, htb_badge, HTB_GREEN, HTB_CYAN, HTB_PURPLE, HTB_ORANGE, HTB_RED, HTB_YELLOW, HTB_TEXT, CHART_DEFAULTS

st.set_page_config(
    page_title="AI Math Lab",
    page_icon="🧮",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding:2.5rem 0 1.5rem 0;">
  <div style="font-family:'JetBrains Mono',monospace;color:#2b3a55;font-size:0.85rem;
              letter-spacing:2px;margin-bottom:0.5rem;">// SYSTEM INITIALISED — AI MATH LAB v2.0</div>
  <div style="font-family:'JetBrains Mono',monospace;font-size:2.8rem;font-weight:900;
              line-height:1.1;margin-bottom:0.6rem;">
    <span style="color:#9fef00;">AI Math</span>
    <span style="color:#f0f6fc;"> for AI Engineering</span>
  </div>
  <div style="font-family:'JetBrains Mono',monospace;font-size:1rem;color:#a4b1cd;
              margin-bottom:0.3rem;">
    <span style="color:#2b3a55;">&gt;&nbsp;</span>Interactive Visual Lab — Learn by Doing, Not Memorising
  </div>
  <div style="height:3px;width:220px;background:linear-gradient(90deg,#9fef00,transparent);
              border-radius:2px;margin-top:1rem;"></div>
</div>
""", unsafe_allow_html=True)

st.info(
    "**New here? Start with Calculus** — pages end with a button to take you to the next one. "
    "Move sliders, run simulations, read code, and understand *why* the math exists.",
    icon="🧮",
)

with st.expander("✅  What do you need to know before starting?", expanded=False):
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        ### You only need basic arithmetic:
        - Adding, subtracting, multiplying, dividing ✓
        - What a negative number is ✓
        - What a graph (x and y axis) looks like ✓

        **That's it.** Everything else is explained from scratch.
        """)
    with col_b:
        st.markdown("""
        ### You do NOT need:
        - Prior knowledge of calculus or algebra ✗
        - University-level math ✗
        - Previous programming experience ✗

        **If you can read a bar chart, you can learn this.**
        """)
    st.success("Every concept starts with a plain-English explanation before any formula appears.")

st.markdown("---")

# ── Why math? ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style="font-family:'JetBrains Mono',monospace;font-size:1.3rem;font-weight:700;
            color:#f0f6fc;margin-bottom:1rem;">
  <span style="color:#2b3a55;">//&nbsp;</span>Why Does AI Engineering Need Math?
</div>
""", unsafe_allow_html=True)

c1, c2 = st.columns([3, 2])
with c1:
    st.markdown("""
    <div class="htb-card">
    When you build an AI system — chatbot, image classifier, recommendation engine, fraud detector —
    you're building <b style="color:#f0f6fc;">systems that learn</b>.
    Systems that find patterns in millions of data points, correct their own mistakes, and produce confident predictions.
    <br/><br/>
    That learning process is entirely driven by <b style="color:#9fef00;">four pillars of mathematics</b>:
    <br/><br/>
    <span style="color:#9fef00;">▸ Calculus</span>
    <span style="color:#a4b1cd;"> — teaches the model how to reduce its errors (gradient descent)</span><br/>
    <span style="color:#00b4d8;">▸ Linear Algebra</span>
    <span style="color:#a4b1cd;"> — the language of data: every image, sentence, user = a vector</span><br/>
    <span style="color:#bd93f9;">▸ Probability</span>
    <span style="color:#a4b1cd;"> — models express uncertainty: "87% confident this is a cat"</span><br/>
    <span style="color:#ff9f43;">▸ Statistics</span>
    <span style="color:#a4b1cd;"> — understand your data and evaluate whether your model actually works</span><br/><br/>
    <span style="color:#6e7c96;font-size:0.9rem;">You don't need a PhD. You need intuition + practice + visual understanding. That's what this lab provides.</span>
    </div>
    """, unsafe_allow_html=True)

with c2:
    topics = ["Calculus", "Linear Algebra", "Probability", "Statistics"]
    usage  = [92, 98, 85, 88]
    colors = [HTB_GREEN, HTB_CYAN, HTB_PURPLE, HTB_ORANGE]

    fig = go.Figure(go.Bar(
        x=usage, y=topics,
        orientation="h",
        marker_color=colors,
        marker_line_width=0,
        text=[f"{u}% of AI projects" for u in usage],
        textposition="inside",
        insidetextanchor="middle",
        textfont=dict(family="JetBrains Mono, monospace", size=11, color="#0d1321"),
    ))
    fig.update_layout(
        title=dict(text="Usage in real AI projects", font=dict(color="#a4b1cd", size=12, family="JetBrains Mono")),
        **{k: v for k, v in CHART_DEFAULTS.items() if k not in ("xaxis", "yaxis")},
        xaxis=dict(showgrid=False, showticklabels=False, range=[0, 105]),
        yaxis=dict(showgrid=False, tickfont=dict(family="JetBrains Mono", size=11, color="#a4b1cd")),
        margin=dict(l=10, r=10, t=40, b=10),
        height=240,
        bargap=0.35,
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ── Module cards ──────────────────────────────────────────────────────────────
st.markdown("""
<div style="font-family:'JetBrains Mono',monospace;font-size:1.3rem;font-weight:700;
            color:#f0f6fc;margin-bottom:1.2rem;">
  <span style="color:#2b3a55;">//&nbsp;</span>Learning Modules
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

MODULE_CARDS = [
    (col1, "#9fef00", "01", "Calculus",
     [("Optimization","green"),("Backprop","green")],
     "Teaches the model how to improve by computing <em>which direction to move</em> to reduce errors.",
     "derivative · gradient · gradient descent · chain rule"),
    (col2, "#00b4d8", "02", "Linear Algebra",
     [("Vectors","cyan"),("Embeddings","cyan")],
     "Every word, image, user is a vector. Matrix multiplication <em>is</em> the neural network.",
     "vectors · matrices · dot product · transformations"),
    (col3, "#bd93f9", "03", "Probability",
     [("Uncertainty","purple"),("Prediction","purple")],
     "Models say '87% confident'. That confidence is probability in action.",
     "distributions · Bayes · softmax · sampling"),
    (col4, "#ff9f43", "04", "Statistics",
     [("Evaluation","orange"),("Data","orange")],
     "Understand your data and evaluate whether your model actually works.",
     "mean · variance · regression · bias-variance"),
]

for col, color, num, name, badges, desc, keywords in MODULE_CARDS:
    with col:
        badge_html = "".join(
            f'<span class="htb-badge badge-{c}" style="margin-bottom:4px;">{t}</span>'
            for t, c in badges
        )
        st.markdown(f"""
        <div class="htb-card" style="border-top:2px solid {color};min-height:230px;">
          <div style="display:flex;align-items:center;gap:0.7rem;margin-bottom:0.7rem;">
            <span style="font-family:'JetBrains Mono',monospace;font-size:1.8rem;font-weight:900;
                         color:{color};opacity:0.35;">{num}</span>
            <span style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;font-weight:800;
                         color:#f0f6fc;">{name}</span>
          </div>
          <div style="margin-bottom:0.7rem;">{badge_html}</div>
          <div style="color:#a4b1cd;font-size:0.87rem;line-height:1.5;margin-bottom:0.8rem;">{desc}</div>
          <div style="color:#6e7c96;font-family:'JetBrains Mono',monospace;font-size:0.72rem;
                      border-top:1px solid #2b3a55;padding-top:0.5rem;">{keywords}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ── Pipeline diagram ──────────────────────────────────────────────────────────
st.markdown("""
<div style="font-family:'JetBrains Mono',monospace;font-size:1.3rem;font-weight:700;
            color:#f0f6fc;margin-bottom:1.2rem;">
  <span style="color:#2b3a55;">//&nbsp;</span>How All 4 Connect in One AI Pipeline
</div>
""", unsafe_allow_html=True)

def hex_to_rgba(hex_color, alpha=0.18):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"

pipeline_fig = go.Figure()
steps = [
    ("Raw Data\nimages · text · numbers", 0.06, "#06D6A0", "Statistics\nunderstands data"),
    ("Vectors & Matrices\nembeddings · weights",  0.28, HTB_CYAN,   "Linear Algebra\nrepresents data"),
    ("Prediction\noutput probabilities",          0.50, HTB_PURPLE, "Probability\nexpresses confidence"),
    ("Loss & Gradient\nerror signal",             0.72, HTB_GREEN,  "Calculus\ncomputes improvement"),
    ("Updated Weights\nbetter model",             0.92, HTB_ORANGE, "Repeat until\nmodel converges"),
]

for label, x, color, math_label in steps:
    pipeline_fig.add_shape(
        type="rect", x0=x-0.085, x1=x+0.085, y0=0.28, y1=0.72,
        fillcolor=hex_to_rgba(color, 0.15),
        line=dict(color=color, width=1.5),
    )
    pipeline_fig.add_annotation(
        x=x, y=0.50, text=label, showarrow=False,
        font=dict(color="#f0f6fc", size=9.5, family="JetBrains Mono"),
        align="center",
    )
    pipeline_fig.add_annotation(
        x=x, y=0.11, text=f"<i>{math_label}</i>", showarrow=False,
        font=dict(color=color, size=8.5, family="JetBrains Mono"),
        align="center",
    )

arrow_x, arrow_y, head_x, head_y = [], [], [], []
for i in range(len(steps) - 1):
    xs = steps[i][1] + 0.085
    xe = steps[i+1][1] - 0.085
    arrow_x += [xs, xe, None]
    arrow_y += [0.50, 0.50, None]
    head_x.append(xe)
    head_y.append(0.50)

pipeline_fig.add_trace(go.Scatter(
    x=arrow_x, y=arrow_y, mode="lines",
    line=dict(color="rgba(159,239,0,0.3)", width=1.5),
    showlegend=False, hoverinfo="skip",
))
pipeline_fig.add_trace(go.Scatter(
    x=head_x, y=head_y, mode="markers",
    marker=dict(symbol="arrow-right", size=10, color="rgba(159,239,0,0.5)"),
    showlegend=False, hoverinfo="skip",
))
pipeline_fig.update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,19,33,0.5)",
    xaxis=dict(visible=False, range=[0,1]),
    yaxis=dict(visible=False, range=[0,1]),
    height=195, margin=dict(l=0, r=0, t=8, b=8),
    showlegend=False,
)
st.plotly_chart(pipeline_fig, use_container_width=True)

st.markdown("---")

# ── How to use ────────────────────────────────────────────────────────────────
st.markdown("""
<div style="font-family:'JetBrains Mono',monospace;font-size:1.3rem;font-weight:700;
            color:#f0f6fc;margin-bottom:1.2rem;">
  <span style="color:#2b3a55;">//&nbsp;</span>How to Use This Lab
</div>
""", unsafe_allow_html=True)

u1, u2, u3 = st.columns(3)
with u1:
    st.markdown("""
    <div class="htb-card" style="border-top:2px solid #9fef00;">
    <div style="font-family:'JetBrains Mono',monospace;font-weight:700;color:#9fef00;
                margin-bottom:0.8rem;">STUDY ORDER</div>
    <div style="color:#a4b1cd;font-size:0.87rem;line-height:2;">
    <span style="color:#2b3a55;">01&nbsp;</span> Home — this overview<br/>
    <span style="color:#9fef00;">02&nbsp;</span> Calculus — how AI learns<br/>
    <span style="color:#00b4d8;">03&nbsp;</span> Linear Algebra — how data is stored<br/>
    <span style="color:#bd93f9;">04&nbsp;</span> Probability — how AI is uncertain<br/>
    <span style="color:#ff9f43;">05&nbsp;</span> Statistics — how to evaluate AI<br/>
    <span style="color:#ff6b6b;">06&nbsp;</span> Mini AI Lab — all concepts live<br/>
    <span style="color:#a4b1cd;">07&nbsp;</span> How Together — the big picture<br/>
    <span style="color:#ffcc02;">08&nbsp;</span> Practice Mode — test yourself<br/>
    <span style="color:#9fef00;">09&nbsp;</span> Glossary — look up any term
    </div>
    </div>
    """, unsafe_allow_html=True)

with u2:
    st.markdown("""
    <div class="htb-card" style="border-top:2px solid #00b4d8;">
    <div style="font-family:'JetBrains Mono',monospace;font-weight:700;color:#00b4d8;
                margin-bottom:0.8rem;">5-LAYER STRUCTURE</div>
    <div style="color:#a4b1cd;font-size:0.87rem;line-height:2.1;">
    <span style="color:#9fef00;">📖</span> <b style="color:#f0f6fc;">Concept</b> — plain English explanation<br/>
    <span style="color:#9fef00;">👁</span> <b style="color:#f0f6fc;">Visual</b> — see it with interactive graphs<br/>
    <span style="color:#9fef00;">💻</span> <b style="color:#f0f6fc;">Code</b> — Python that makes it real<br/>
    <span style="color:#9fef00;">🤖</span> <b style="color:#f0f6fc;">AI Use</b> — where it appears in real AI<br/>
    <span style="color:#9fef00;">🎮</span> <b style="color:#f0f6fc;">Try It</b> — change inputs, explore!
    </div>
    </div>
    """, unsafe_allow_html=True)

with u3:
    st.markdown("""
    <div class="htb-card" style="border-top:2px solid #bd93f9;">
    <div style="font-family:'JetBrains Mono',monospace;font-weight:700;color:#bd93f9;
                margin-bottom:0.8rem;">LEARNING TIPS</div>
    <div style="color:#a4b1cd;font-size:0.87rem;line-height:1.9;">
    <span style="color:#9fef00;">▸</span> <b style="color:#f0f6fc;">Don't skip "Try It"</b> — that's where understanding clicks<br/><br/>
    <span style="color:#9fef00;">▸</span> Change one slider at a time, observe what changes<br/><br/>
    <span style="color:#9fef00;">▸</span> Read the code — it's simpler than you think<br/><br/>
    <span style="color:#9fef00;">▸</span> Use expanders for deeper dives<br/><br/>
    <span style="color:#9fef00;">▸</span> Download notebooks to practice coding
    </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Stats row ─────────────────────────────────────────────────────────────────
stat_cols = st.columns(4)
stats = [
    ("INTERACTIVE DEMOS", "25+", HTB_GREEN),
    ("CONCEPTS COVERED",  "40+", HTB_CYAN),
    ("AI USE CASES",      "30+", HTB_PURPLE),
    ("PRACTICE QUESTIONS","32",  HTB_ORANGE),
]
for col, (label, value, color) in zip(stat_cols, stats):
    with col:
        st.markdown(f"""
        <div style="background:#1a2332;border:1px solid #2b3a55;border-top:2px solid {color};
                    border-radius:6px;padding:0.9rem 1.2rem;text-align:center;">
          <div style="font-family:'JetBrains Mono',monospace;font-size:2rem;font-weight:900;
                      color:{color};">{value}</div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#6e7c96;
                      letter-spacing:1.5px;text-transform:uppercase;margin-top:0.2rem;">{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ── Start CTA ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style="font-family:'JetBrains Mono',monospace;font-size:1.3rem;font-weight:700;
            color:#f0f6fc;margin-bottom:1.2rem;">
  <span style="color:#2b3a55;">//&nbsp;</span>Ready? Initialise Training.
</div>
""", unsafe_allow_html=True)

cta1, cta2, cta3 = st.columns(3)
with cta1:
    st.page_link("pages/1_Calculus.py", label="🚀 Start with Calculus →", use_container_width=True)
with cta2:
    st.page_link("pages/8_Glossary.py", label="📖  Browse the Glossary", use_container_width=True)
with cta3:
    st.page_link("pages/7_Practice_Mode.py", label="🎮  Jump to Practice Mode", use_container_width=True)

st.markdown("""
<br/>
<div style="text-align:center;font-family:'JetBrains Mono',monospace;font-size:0.72rem;
            color:#2b3a55;letter-spacing:1px;">
  BUILT WITH STREAMLIT · NUMPY · PLOTLY · PANDAS · SCIPY<br/>
  <span style="color:#9fef00;">// MATH IS NOT ABOUT MEMORISING FORMULAS — IT'S ABOUT UNDERSTANDING SYSTEMS.</span>
</div>
""", unsafe_allow_html=True)
