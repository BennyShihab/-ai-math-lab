# AI Math for AI Engineering — Interactive Visual Lab

> **Learn the math behind AI by doing, not memorising.**  
> A fully interactive Streamlit web app covering Calculus, Linear Algebra, Probability, and Statistics — built for complete beginners who want to understand how AI actually works.

![Python](https://img.shields.io/badge/Python-3.9%2B-9fef00?style=flat-square&logo=python&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31%2B-9fef00?style=flat-square&logo=streamlit&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-9fef00?style=flat-square)

---

## What Is This?

This is a visual, hands-on math lab designed for anyone who wants to get into AI engineering but finds the math intimidating. Every concept is taught across **5 layers**:

| Layer | What it does |
|-------|-------------|
| 📖 **Concept** | Plain-English explanation — no jargon |
| 👁 **Visual** | Interactive graphs you can manipulate |
| 💻 **Code** | Real Python showing the math in action |
| 🤖 **AI Use** | Where this exact concept appears in real AI |
| 🎮 **Try It** | Sliders and inputs to experiment freely |

---

## Modules

| # | Module | Topics Covered |
|---|--------|---------------|
| 01 | 🔢 **Calculus** | Derivatives, gradient descent, chain rule, partial derivatives, rate of change |
| 02 | 📐 **Linear Algebra** | Vectors, matrices, dot product, transformations, embeddings, eigenvectors |
| 03 | 🎲 **Probability** | Distributions, Bayes' theorem, independence, softmax, conditional probability |
| 04 | 📊 **Statistics** | Descriptive stats, regression, correlation, overfitting, evaluation metrics |
| 05 | 🧪 **Mini AI Lab** | Linear regression trainer, neural network trace, similarity search, classification demo |
| 06 | 🔗 **How Together** | Full AI pipeline walkthrough connecting all 4 math pillars |
| 07 | 🎮 **Practice Mode** | 32 interactive questions with score tracking |
| 08 | 📖 **Glossary** | 60+ terms defined in plain English, searchable |

---

## Prerequisites

You only need:
- Basic arithmetic (add, subtract, multiply, divide)
- Ability to read a bar chart

No calculus, no university math, no prior programming experience required.

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/ai-math-lab.git
cd ai-math-lab
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate the Jupyter notebooks

```bash
cd notebooks
python generate_notebooks.py
cd ..
```

### 4. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501` automatically.

---

## Project Structure

```
ai_math_lab/
├── app.py                      # Home page
├── theme.py                    # Shared HackTheBox-inspired design system
├── requirements.txt
├── .streamlit/
│   └── config.toml             # Dark theme config
├── pages/
│   ├── 1_Calculus.py
│   ├── 2_Linear_Algebra.py
│   ├── 3_Probability.py
│   ├── 4_Statistics.py
│   ├── 5_Mini_AI_Lab.py
│   ├── 6_How_Together.py
│   ├── 7_Practice_Mode.py
│   └── 8_Glossary.py
└── notebooks/
    ├── generate_notebooks.py   # Run this to create .ipynb files
    ├── calculus_lab.ipynb
    ├── linear_algebra_lab.ipynb
    ├── probability_lab.ipynb
    └── statistics_lab.ipynb
```

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| [Streamlit](https://streamlit.io) | Web app framework |
| [Plotly](https://plotly.com/python/) | Interactive charts |
| [NumPy](https://numpy.org) | Numerical computing |
| [Pandas](https://pandas.pydata.org) | Data manipulation |
| [SciPy](https://scipy.org) | Statistical functions |

---

## Design

The UI is inspired by [HackTheBox](https://hackthebox.com) — dark terminal aesthetic with neon green accents, monospace typography, and a hacker-lab feel. Implemented via a shared `theme.py` design system applied across all pages.

---

## License

MIT — free to use, modify, and share.
