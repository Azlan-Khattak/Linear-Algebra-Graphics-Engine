# 2D/3D Linear Algebra Graphics & Transformation Engine

[![CI](https://github.com/Azlan-Khattak/Linear-Algebra-Graphics-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Azlan-Khattak/Linear-Algebra-Graphics-Engine/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![React 18 + TypeScript](https://img.shields.io/badge/React_18-TypeScript-61DAFB?logo=react&logoColor=black)
![Three.js](https://img.shields.io/badge/Three.js-R3F-000000?logo=three.js&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

> **Live Demo:** `[Add your deployed Vercel / Render URL here]`

<!-- Hero Demo GIF Placeholder -->
> **Hero Demo GIF:** `[docs/hero-demo.gif]`  
> _Tip: Record a 60fps demo directly inside the app via **Top Bar → Export → Record Animated WebM**, then convert with `ffmpeg -i la-engine-2d-animation.webm docs/hero-demo.gif`._

A portfolio-grade, full-stack **2D & 3D linear algebra graphics studio** built with **FastAPI (Python)** and **React + TypeScript + Vite + Tailwind CSS + HTML5 Canvas + Three.js (React Three Fiber)**, strictly grounded in **Chapters 1 and 2** of:

> **David C. Lay, Steven R. Lay, & Judi J. McDonald**,  
> *Linear Algebra and Its Applications* (5th Edition).

Every core algorithm—elementary row operations, partial vs. naive pivoting, exact rational arithmetic ($\mathbb{Q}$ via `fractions.Fraction`), $PA = LU$ factorization with forward/back substitution, elementary matrix factorization $A = E_1^{-1}\cdots E_k^{-1}$, Gauss-Jordan inversion $[M \mid I] \sim [I \mid M^{-1}]$, rectangular cross-dimension maps, matrix powers $M^k$ & migration equilibria via $\text{Nul}(M - I)$, $\text{Col}(A)$ / $\text{Nul}(A)$ bases, Rank Theorem, and the Invertible Matrix Theorem (IMT)—is implemented **100% from scratch** in [`backend/app/la_core.py`](backend/app/la_core.py) with **zero calls** to `numpy.linalg` or `scipy.linalg` and **zero Chapter 3+ concepts**.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Client["Frontend (React + TypeScript + Vite + Tailwind)"]
        UI["TopBar + Sidebar + PipelinePanel (Undo/Redo, Mute, Groups)"]
        C2D["Canvas2D (60fps HTML5 Canvas: Basis Drag, LinComb, Pivot Pin, M^k, Non-Linear)"]
        V3D["Viewport3D (Three.js R3F: Camera Snaps, Parallel Solution Set, Split Camera)"]
        RECT["RectangularView (3x2 R^2->R^3 & 2x3 R^3->R^2 Fibers)"]
        MI["MathInspector (6 Tabs: Matrices, IMT, RREF/Rational, Vertices, Precision Lab, LU)"]
        FALLBACK["Static Preset Snapshots (Cold-Start Fallback) + Export Studio (PNG/WebM/SVG/MD)"]
    end

    subgraph Gateway["Reverse Proxy & REST API"]
        NGX["Nginx (IPv4 + IPv6 :8080) / Vite Dev Proxy"]
        API["FastAPI + Pydantic v2 + X-Process-Time-Ms Middleware (:8000)"]
    end

    subgraph Kernel["From-Scratch Lay Ch. 1-2 Math Kernel (Zero numpy.linalg)"]
        CORE["la_core.py (RREF, Rational Q, PA=LU, Elementary E_i, Inverse, Subspaces, IMT)"]
        TRANS["transforms.py (2D 3x3 & 3D 4x4 Homogeneous, Perspective P, Rectangular, M^k, Non-Linear)"]
        SHAPES["shapes.py (Built-ins + Polygon, SVG Path & 3D .OBJ Parsers)"]
    end

    UI <--> NGX
    C2D <--> UI
    V3D <--> UI
    RECT <--> NGX
    MI <--> NGX
    FALLBACK -.-> UI
    NGX <-->|Typed JSON REST| API
    API --> CORE
    API --> TRANS
    API --> SHAPES
```

---

## Key Features

- **60fps Interactive 2D Studio (`Canvas2D.tsx`):** Colorblind-safe Okabe-Ito palette, deforming grid, **Shift-snapping** (0.5 increments), draggable basis handles $T(\mathbf{e}_1), T(\mathbf{e}_2)$, **Linear Combination & Solution-Set Mode** (oblique column grid, draggable target $\mathbf{b}$, parallelogram rule, and free-variable slider $t$ along $\mathbf{p} + t\mathbf{v}_h$), **Draggable Pivot Pin** $\mathbf{p}$ for 3-step conjugation sandwiches $T(\mathbf{p})LT(-\mathbf{p})$, **Matrix Powers Trail ($M^k$)** with Sec. 1.10 Migration Equilibrium, and **Linear vs. Non-Linear Comparison Overlay** (Sec. 1.8).
- **Interactive 3D Scene & Split-Screen Perspective (`Viewport3D.tsx`):** React Three Fiber scene with floating camera snap controls (`XY`, `XZ`, `YZ`, `Iso`, `Reset`), 3D basis vectors, **3D Parallel Solution-Set** ($\text{Nul}(A)$ + translated $\mathbf{p} + \text{Nul}(A)$ with live slider), 3D $M^k$ trails, camera frustum & projection rays from $(0, 0, d)$, and live **2D Camera Screen ($z = 0$)**.
- **Cross-Dimension Rectangular Mapping (`RectangularView.tsx`):** Interactive $3 \times 2$ ($\mathbb{R}^2 \to \mathbb{R}^3$ embedded plane with test point $\mathbf{b}$, *1-to-1, never onto*) and $2 \times 3$ ($\mathbb{R}^3 \to \mathbb{R}^2$ projection with highlighted collapsing $\text{Nul}(A)$ fiber slider, *onto, never 1-to-1*).
- **6-Tab KaTeX Mathematical Inspector (`MathInspector.tsx`):**
  1. **Matrices & Inverse:** Composite $M$, partitioned blocks ($A$, $\mathbf{b}$), Gauss-Jordan $M^{-1}$, commutator comparison, and **bidirectional column hover cross-highlighting** with the 2D/3D canvas.
  2. **Theorems & Subspaces (Ch. 1–2):** Rank Theorem, geometric collapse explanation, $\text{Col}(A)$ / $\text{Nul}(A)$ bases, IMT checklist, and interactive $A\mathbf{x} = \mathbf{b}$ solver.
  3. **Step-by-Step RREF Trace:** Inspect `RREF of A`, `Inverse [A | I]`, or `Inverse [M | I]` in **Float64 or Exact Rational ($\mathbb{Q}$)** mode, plus one-click **"Load Elementary Matrices into Pipeline"** ($A = E_1^{-1}\cdots E_k^{-1}$).
  4. **Vertex Data Matrices ($D \to D'$):** Full coordinate tables with **bidirectional vertex hover pulsing** + 3D perspective dehomogenization.
  5. **Precision Lab (Sec 1.2):** Three-way comparison of **Naive Float64**, **Partial-Pivoting Float64**, and **Exact Rational ($\mathbb{Q}$) Ground Truth** on tiny-pivot systems.
  6. **LU Factorization (Sec 2.5):** Explicit $PA = LU$ with partial pivoting, interactive 2-stage triangular solve ($L\mathbf{y} = P\mathbf{b}$, $U\mathbf{x} = \mathbf{y}$), and **Multi-RHS Flop Race Chart** ($k = 1\text{–}500$).
- **Non-Destructive Pipeline & UX Power Features:** Inline click-to-edit step cards, Mute/Bypass toggles (Eye icon), collapsible step groups (Pivot Sandwiches & Elementary Decompositions), App-level Undo/Redo (`Ctrl+Z` / `Ctrl+Shift+Z`), global keyboard shortcuts (`Space`, `R`, `G`, `?`), reduced-motion mode, responsive `<1024px` inspector drawer, cold-start preset fallback snapshots, and **Export Studio** (PNG, 60fps WebM, clean 2D SVG, Markdown/LaTeX Report Card).

---

## Textbook Mapping (Lay 5th Edition — Chapters 1 & 2)

| Lay Section | Concept | Backend Implementation | Frontend Feature |
| :--- | :--- | :--- | :--- |
| **Sec 1.1–1.2** | Elementary row operations, partial vs. naive pivoting, REF/RREF, exact rational $\mathbb{Q}$ arithmetic, flop counts | `rref_with_steps()`, `rref_rational_with_trace()`, `compare_pivoting_precision()` | **Tab 3: RREF Trace (Float64 / Exact $\mathbb{Q}$)** & **Tab 5: Precision Lab** |
| **Sec 1.3–1.5** | Linear combinations, span, $A\mathbf{x} = \mathbf{b}$, homogeneous systems, parametric vector form $\mathbf{p} + t\mathbf{v}_h$ | `solve_linear_system()`, `span_check()`, `null_space_basis()` | **2D Linear Comb. Overlay**, **3D Parallel Solution Set**, & **Tab 2** |
| **Sec 1.7** | Linear independence of columns & dependence relations | `analyze_matrix()`, `linear_independence_check()` | **Tab 2: Theorems & Subspaces** |
| **Sec 1.8–1.9** | Linear transformations $T(\mathbf{x}) = A\mathbf{x}$, non-linear axiom counterexamples, standard matrices, 1-to-1 & onto | `transforms.py`, `evaluate_nonlinear_comparison()`, `evaluate_rectangular_map()` | **Draggable Basis Handles**, **Non-Linear Compare**, & **Rectangular Mode** |
| **Sec 1.10** | Discrete linear models & 2-region population migration equilibrium via $(M - I)\mathbf{x} = \mathbf{0}$ | `iterate_matrix_powers()`, `get_migration_preset()` | **Iterate $M^k$ Trail** & **Sec 1.10 Migration Preset** |
| **Sec 2.1** | Matrix composition $M = A_k \cdots A_1$, matrix powers $M^k$, non-commutativity ($AB \neq BA$) | `compose_transforms()`, `compose_reversed()`, `iterate_matrix_powers()` | **PipelinePanel** (`Swap Order`) & **Tab 1** |
| **Sec 2.2–2.3** | Inverse via $[M \mid I] \sim [I \mid M^{-1}]$, elementary matrices $A = E_1^{-1}\cdots E_k^{-1}$, Shoes-and-Socks, IMT | `matrix_inverse()`, `inverse_rational()`, `decompose_to_elementary_matrices()` | **Inverse Undo**, **Load Elementary Matrices**, **Tab 1–3** |
| **Sec 2.4** | Partitioned (block) matrices: linear block $A$, translation $\mathbf{b}$, bottom row $[\mathbf{0}^T \quad 1]$ | `partition_homogeneous_matrix()` | **Tab 1: Partitioned Block Form** |
| **Sec 2.5** | $PA = LU$ factorization, forward substitution $L\mathbf{y} = P\mathbf{b}$, back substitution $U\mathbf{x} = \mathbf{y}$, multi-RHS flops | `lu_factorization()`, `solve_via_lu()`, `lu_flop_benchmark()` | **Tab 6: LU Factorization & Multi-RHS Flop Race** |
| **Sec 2.7** | Data matrices $D$, homogeneous coordinates, pivot conjugation $T(\mathbf{p})LT(-\mathbf{p})$, 3D perspective onto $z = 0$ | `shapes.py`, `transform_about_point()`, `apply_perspective_projection()` | **Pivot Pin Sandwich**, **Viewport3D Split Camera**, & **Tab 4** |
| **Sec 2.8–2.9** | Subspaces $\text{Col}(A)$ & $\text{Nul}(A)$, bases, Rank Theorem ($\text{rank } A + \dim \text{Nul } A = n$), rank collapse | `column_space_basis()`, `null_space_basis()` | **Subspace Overlays**, **Rectangular Mode**, & **Challenges** |

---

## Engineering Rigor & Automated Verification

- **Strict Academic AST Guardrail (`backend/tests/test_la_core.py`):** Every CI run parses the AST of every file in `backend/app/` and fails immediately if any `numpy.linalg` or `scipy.linalg` import or `.linalg` attribute access exists.
- **Property-Based Invariant Fuzzing (`backend/tests/test_properties.py`):** Uses **Hypothesis** across hundreds of generated square, rectangular, and rank-deficient matrices to verify RREF idempotence, row-equivalence invariance, Rank-Nullity, Shoes-and-Socks $(AB)^{-1} = B^{-1}A^{-1}$, exact $PA = LU$ triangular structure & solves, elementary matrix reconstruction $\lVert A - \prod E_i^{-1} \rVert_{\infty} < 10^{-9}$, and zero-roundoff $\mathbb{Q}$ rational inverses.
- **API Safety & Performance Instrumentation:** Pydantic v2 enforces pipeline step caps ($\le 25$), iteration bounds ($1 \le k \le 20$), rational dimension caps ($\le 8\times 8$, HTTP `422`), upload limits ($\le 512\text{ KB}$, HTTP `413`), and attaches `X-Process-Time-Ms` headers to every response.
- **Playwright E2E & Docker Compose CI (`.github/workflows/ci.yml`):** Automated GitHub Actions workflow runs `ruff`, `pytest` + Hypothesis, `tsc --noEmit`, `vite build`, headless Chromium Playwright smoke tests (asserting zero console/page errors), and a full `docker compose up --build` health + Nginx reverse-proxy verification.

---

## Mathematical Foundations

### 1. Homogeneous Coordinates & Partitioned Block Matrices (Sec 2.4 & 2.7)

```math
M = \begin{bmatrix}
A & \mathbf{b} \\
\mathbf{0}^T & 1
\end{bmatrix}, \qquad
M \begin{bmatrix}
\mathbf{x} \\
1
\end{bmatrix} = \begin{bmatrix}
A\mathbf{x} + \mathbf{b} \\
1
\end{bmatrix}
```

### 2. LU Factorization with Partial Pivoting (Sec 2.5)

```math
P A = L U \quad \Longrightarrow \quad L\mathbf{y} = P\mathbf{b} \;\;\text{(forward)},\qquad U\mathbf{x} = \mathbf{y} \;\;\text{(backward)}
```

### 3. Elementary Matrix Decomposition (Sec 1.2 & 2.2)

```math
E_k \cdots E_2 E_1 A = I_n \quad \Longrightarrow \quad A = E_1^{-1} E_2^{-1} \cdots E_k^{-1}
```

### 4. 3D Perspective Projection (Sec 2.7)

```math
P = \begin{bmatrix}
1 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 \\
0 & 0 & 0 & 0 \\
0 & 0 & -1/d & 1
\end{bmatrix}, \qquad
(x^{\ast}, y^{\ast}, 0) = \left( \frac{x}{1 - z/d},\; \frac{y}{1 - z/d},\; 0 \right)
```

---

## Local Development

### Option A: 1-Command Docker Compose
```bash
docker compose up --build
```
- Frontend (Nginx IPv4 & IPv6): `http://localhost:8080`
- Backend OpenAPI Docs: `http://localhost:8000/docs`

### Option B: Manual Local Dev (FastAPI + Vite)

**1. Start FastAPI Backend (`http://127.0.0.1:8000`):**
```bash
cd backend
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**2. Start React + Vite Frontend (`http://localhost:5173`):**
```bash
cd frontend
npm install
npm run dev
```

### Running All Checks Locally
```bash
# Backend: lint, AST guard, unit tests, API integration, Hypothesis property fuzzing
cd backend && ruff check . && pytest -v

# Frontend: TypeScript check, production build, and Playwright E2E smoke tests
cd frontend && npx tsc --noEmit && npm run build
npx playwright test
```

---

## License

This project is licensed under the [MIT License](LICENSE).
