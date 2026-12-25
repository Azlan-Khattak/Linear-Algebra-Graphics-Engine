# 2D/3D Linear Algebra Graphics & Transformation Engine

A full-stack, interactive **2D & 3D linear algebra graphics laboratory** built with **FastAPI (Python)** and **React + TypeScript + Vite + Tailwind CSS + HTML5 Canvas + Three.js (React Three Fiber)**, strictly grounded in **Chapters 1 and 2** of:

> **David C. Lay, Steven R. Lay, & Judi J. McDonald**,  
> *Linear Algebra and Its Applications* (5th Edition).

Every core algorithm—elementary row operations, partial vs. naive pivoting, REF/RREF with flop counting, parametric vector solutions of $A\mathbf{x} = \mathbf{b}$, Gauss-Jordan inversion $[M \mid I] \sim [I \mid M^{-1}]$, $\text{Col}(A)$ and $\text{Nul}(A)$ bases, Rank Theorem verification, and the Invertible Matrix Theorem (IMT)—is implemented **100% from scratch** in [`backend/app/la_core.py`](backend/app/la_core.py) with **zero calls** to `numpy.linalg` or `scipy.linalg` and **zero Chapter 3+ concepts**.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Frontend["Frontend (React + TypeScript + Vite + Tailwind)"]
        UI["TopBar + ControlSidebar + PipelinePanel"]
        C2D["Canvas2D (60fps HTML5 Canvas + Draggable Basis)"]
        V3D["Viewport3D (React Three Fiber + Split Camera Screen)"]
        MI["MathInspector (KaTeX + IMT + RREF + Precision Lab)"]
        CH["ChallengesDrawer + URL State Codec"]
    end

    subgraph Backend["Backend (FastAPI + Pydantic v2)"]
        API["REST API (/api/evaluate, /solve, /parse, /precision-lab, /challenges)"]
        CORE["la_core.py (From-Scratch RREF, Partial/Naive Pivoting, Inverse, Subspaces)"]
        TRANS["transforms.py (2D 3x3 & 3D 4x4 Homogeneous, Perspective P)"]
        SHAPES["shapes.py (Built-ins + Polygon, SVG Path & 3D .OBJ Parsers)"]
    end

    UI <-->|Typed JSON REST| API
    C2D -->|Local 60fps Tween & Basis Drag| UI
    V3D -->|Local 60fps Tween| UI
    MI <--> API
    CH <--> API
    API --> CORE
    API --> TRANS
    API --> SHAPES
```

---

## Key Features

- **60fps Interactive 2D Canvas (`Canvas2D.tsx`):** Smooth pan/zoom, deforming coordinate grid, shaded transformed unit square, hover vertex tooltips, `Col(A)` / `Nul(A)` subspace overlays, and **directly draggable basis vector handles** $T(\mathbf{e}_1), T(\mathbf{e}_2)$.
- **Interactive 3D Scene & Split-Screen Perspective (`Viewport3D.tsx`):** React Three Fiber viewport with orbit controls, 3D basis vectors, 3D subspace planes/lines, camera frustum & projection rays from $(0, 0, d)$, and a live **2D Camera Screen ($z = 0$)** split-screen.
- **Pipeline Composition & Timeline Scrubber (`PipelinePanel.tsx`):** Drag-and-drop or button reordering (`↑`, `↓`, `✕`), `Swap Order` ($AB \neq BA$), reversed-order amber overlay, and a 60fps Play/Pause timeline scrubber animating $I \to A_1 \to A_2 A_1 \to \cdots \to M$.
- **5-Tab KaTeX Mathematical Inspector (`MathInspector.tsx`):**
  1. **Matrices & Inverse:** Composite $M$, partitioned blocks ($A$, $\mathbf{b}$), Gauss-Jordan $M^{-1}$ with flop count, forward vs. reversed difference, and 3D perspective matrix $P$.
  2. **Theorems & Subspaces (Ch. 1–2):** Rank Theorem, geometric rank collapse explanation, $\text{Col}(A)$ and $\text{Nul}(A)$ bases, IMT checklist, and interactive $A\mathbf{x} = \mathbf{b}$ / Span solver.
  3. **Step-by-Step RREF Trace:** Inspect `RREF of A`, `Inverse [A | I]`, or `Inverse [M | I]` with per-step flop counts and selectable **Partial** vs. **Naive** pivoting.
  4. **Vertex Data Matrices ($D \to D'$):** Full coordinate tables plus 3D perspective dehomogenization ($w = 1 - z/d$, $x^{\ast}$, $y^{\ast}$).
  5. **Precision Lab (Sec 1.2):** Side-by-side floating-point experiment comparing Naive vs. Partial Pivoting residuals $\lVert A\mathbf{x} - \mathbf{b} \rVert_{\infty}$ on ill-conditioned tiny-pivot systems.
- **Custom Geometry Import:** Load 2D custom polygons, **2D SVG paths** (`.svg`), or **3D Wavefront `.obj` wireframes**.
- **Interactive Lay Ch. 1–2 Challenges & Shareable URLs:** 5 backend-validated mini-challenges in `ChallengesDrawer.tsx` plus 1-click Share Link URL serialization (`?mode=2d&ops=...`) and Dark/Light mode.

---

## Repository Layout

```text
Linear-Algebra-Graphics-Engine/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py          # FastAPI app, CORS, /health, OpenAPI metadata
│   │   ├── routes.py        # REST endpoints (/evaluate, /solve, /parse, /precision-lab, /challenges)
│   │   ├── schemas.py       # Strict Pydantic v2 request/response schemas
│   │   ├── la_core.py       # From-scratch RREF (partial/naive), flop counts, inverse, subspaces, IMT
│   │   ├── transforms.py    # 2D (3x3) & 3D (4x4) homogeneous matrices, perspective P, presets, challenges
│   │   └── shapes.py        # Built-in shapes + polygon, SVG path, & 3D .obj wireframe parsers
│   ├── tests/
│   │   ├── test_la_core.py  # Unit tests + AST zero-.linalg guardrail + pivoting precision tests
│   │   └── test_api.py      # FastAPI TestClient integration tests for all endpoints
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.ts
│   │   ├── types/linearAlgebra.ts
│   │   ├── utils/
│   │   │   ├── mathLocal.ts
│   │   │   └── urlState.ts
│   │   ├── components/
│   │   │   ├── TopBar.tsx
│   │   │   ├── ControlSidebar.tsx
│   │   │   ├── Canvas2D.tsx
│   │   │   ├── Viewport3D.tsx
│   │   │   ├── PipelinePanel.tsx
│   │   │   ├── MathInspector.tsx
│   │   │   ├── MathBlock.tsx
│   │   │   └── ChallengesDrawer.tsx
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
├── .github/workflows/ci.yml # Automated backend (pytest + ruff) & frontend (tsc + build) CI
├── docker-compose.yml       # 1-command full-stack runner
├── LICENSE                  # MIT License
└── README.md
```

---

## Textbook Mapping (Lay 5th Edition — Chapters 1 & 2)

| Lay Section | Concept | Backend Implementation | Frontend Feature |
| :--- | :--- | :--- | :--- |
| **Sec 1.1–1.2** | Elementary row operations, partial vs. naive pivoting, REF/RREF, pivots, flop counts | `rref_with_steps()`, `compare_pivoting_precision()` | **Tab 3: RREF Trace** & **Tab 5: Precision Lab** |
| **Sec 1.3–1.5** | Linear combinations, $\text{Span}\lbrace \mathbf{a}_1, \dots, \mathbf{a}_n \rbrace$, $A\mathbf{x} = \mathbf{b}$, parametric vector form | `solve_linear_system()`, `span_check()`, `null_space_basis()` | **Tab 2: Test Span & Solve $Ax = b$** |
| **Sec 1.7** | Linear independence of columns & dependence relations | `analyze_matrix()`, `linear_independence_check()` | **Tab 2: Theorems & Subspaces** |
| **Sec 1.8–1.9** | Linear transformations $T(\mathbf{x}) = A\mathbf{x}$, standard matrices, $T(\mathbf{e}_i)$, one-to-one & onto | `transforms.py`, `analyze_matrix()` | **Canvas2D Draggable Basis Handles** & **Tab 2** |
| **Sec 2.1** | Matrix composition $M = A_k \cdots A_1$ & non-commutativity ($AB \neq BA$) | `compose_transforms()`, `compose_reversed()`, `commutator_check()` | **PipelinePanel** (`Swap Order`) & **Tab 1** |
| **Sec 2.2–2.3** | Inverse via $[M \mid I] \sim [I \mid M^{-1}]$, Shoes-and-Socks, Invertible Matrix Theorem | `matrix_inverse()`, `verify_inverse_undo()`, `analyze_matrix()` | **Apply Inverse Undo**, **Tab 1**, **Tab 2**, & **Tab 3** |
| **Sec 2.4** | Partitioned (block) matrices: linear block $A$, translation $\mathbf{b}$, bottom row $[\mathbf{0}^T \quad 1]$ | `partition_homogeneous_matrix()` | **Tab 1: Partitioned Block Form** |
| **Sec 2.7** | Data matrices $D$, homogeneous coordinates, SVG/OBJ wireframes, 3D perspective onto $z = 0$ from $(0, 0, d)$ | `shapes.py`, `perspective_projection_matrix()`, `apply_perspective_projection()` | **Viewport3D Split Camera Screen** & **Tab 4** |
| **Sec 2.8–2.9** | Subspaces $\text{Col}(A)$ & $\text{Nul}(A)$, bases, Rank Theorem ($\text{rank } A + \dim \text{Nul } A = n$), rank collapse | `column_space_basis()`, `null_space_basis()` | **Subspace Overlays**, **Tab 2**, & **Challenges** |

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

### 2. Right-to-Left Composition & Non-Commutativity (Sec 2.1)

```math
M = A_k \cdots A_2 A_1 \quad \Longrightarrow \quad M D = A_k(\cdots(A_2(A_1 D))\cdots)
```

### 3. Inversion via Elementary Row Operations (Sec 2.2–2.3)

```math
[M \mid I] \quad \sim \quad [I \mid M^{-1}]
```

### 4. 3D Perspective Projection (Sec 2.7)

```math
P = \begin{bmatrix}
1 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 \\
0 & 0 & 0 & 0 \\
0 & 0 & -1/d & 1
\end{bmatrix}, \qquad
P \begin{bmatrix}
x \\
y \\
z \\
1
\end{bmatrix} = \begin{bmatrix}
x \\
y \\
0 \\
1 - z/d
\end{bmatrix}
```

```math
(x^{\ast}, y^{\ast}, 0) = \left( \frac{x}{1 - z/d},\; \frac{y}{1 - z/d},\; 0 \right)
```

---

## Local Development

### Option A: 1-Command Docker Compose
```bash
docker compose up --build
```
- Frontend: `http://localhost:8080`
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
Vite automatically proxies `/api/*` and `/health` to `http://127.0.0.1:8000`.

### Running Tests & Linting
```bash
# Backend tests (includes AST zero-.linalg check + FastAPI TestClient suite) & ruff lint
cd backend
pytest -v
ruff check .

# Frontend TypeScript check & production build
cd frontend
npx tsc --noEmit
npm run build
```

---

## Deployment Guide

- **Backend (Render / Railway / Fly.io):** Deploy `backend/` with start command `uvicorn app.main:app --host 0.0.0.0 --port $PORT` and set `CORS_ORIGINS` to your frontend domain.
- **Frontend (Vercel / Netlify):** Deploy `frontend/` with build command `npm run build`, output directory `dist`, and environment variable `VITE_API_BASE_URL=https://<your-backend-url>`.

---

## License

This project is licensed under the [MIT License](LICENSE).
