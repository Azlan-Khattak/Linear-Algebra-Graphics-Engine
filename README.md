# 2D/3D Linear Algebra Graphics & Transformation Engine

An interactive **2D and 3D computer graphics transformation laboratory** built in Python with **Streamlit**, **Plotly**, and **NumPy**, strictly grounded in **Chapters 1 and 2** of:

> **David C. Lay, Steven R. Lay, & Judi J. McDonald**,  
> *Linear Algebra and Its Applications* (5th Edition).

Every core algorithm—elementary row operations with partial pivoting, Echelon Form (REF), Reduced Row Echelon Form (RREF), linear system solving in parametric vector form, Gauss-Jordan matrix inversion $[A \mid I] \sim [I \mid A^{-1}]$, $\text{Col } A$ and $\text{Nul } A$ basis construction, Rank Theorem verification, and Invertible Matrix Theorem (IMT) diagnostics—is implemented **100% from scratch** in [`src/la_core.py`](src/la_core.py) with **zero calls** to `numpy.linalg` or `scipy.linalg` and **zero Chapter 3+ concepts**.

---

## Project Structure

```text
Linear-Algebra-Graphics-Engine/
├── .streamlit/
│   └── config.toml      # Clean academic light theme & Streamlit UI configuration
├── src/
│   ├── __init__.py      # Public exports for core linear algebra utilities
│   ├── la_core.py       # From-scratch RREF (with step trace), inverse, Col/Nul bases, IMT diagnostics
│   ├── transforms.py    # 2D (3x3) & 3D (4x4) homogeneous matrices, composition, perspective projection
│   └── shapes.py        # 2D & 3D wireframe data matrices D and edge lists + custom polygon parser
├── tests/
│   └── test_la_core.py  # Pytest suite validating math against NumPy & enforcing zero .linalg in src/app
├── app.py               # Interactive Streamlit + Plotly web application
├── requirements.txt     # streamlit, numpy, plotly, pytest
├── LICENSE              # MIT License
└── README.md            # Mathematical breakdown, Lay Ch. 1–2 mapping, setup, & demo script
```

---

## User Interface Overview

The app is organized around a clean 3-step workflow (**Configure → Visualize & Reorder → Inspect Math**):

- **Top Header & Quick Demo Presets:** One-click buttons for `Non-Commutativity`, `Exact Inverse Undo`, `Rank Collapse`, `3D Perspective`, and `Reset All`.
- **Sidebar Controls:**
  1. **Workspace & Shape** (`2D` / `3D` mode, built-in shapes including Lay's Letter "N" and 3D House, plus custom 2D polygon input).
  2. **Add Transformation** (rotation, translation, scaling, shear, reflection, projection, custom 2D/3D matrix, and parameter sliders).
  3. **Display & Inverse Controls** (`Apply Inverse Undo (M⁻¹)`, `Show Basis Vectors` and `Show Col(A) / Nul(A)` in 2D and 3D, `Show Warped Grid` in 2D, and `Show Perspective Projection` + `Camera Distance d` in 3D).
- **Primary Visual Stage:** Interactive Plotly 2D/3D canvas alongside the **Active Pipeline** card (with `↑`, `↓`, `✕` reordering, `Swap Order`, reversed-order overlay toggle, compact matrix equation $M = A_k \cdots A_1$, and `Rank` / `Nullity` / `Invertible` metrics).
- **4-Tab Mathematical Inspector:**
  - **Tab 1 — Matrices & Inverse:** Composite matrix $M$, partitioned blocks ($A$ and $\mathbf{b}$), and inverse $M^{-1}$ (or singular-matrix alert).
  - **Tab 2 — Theorems & Subspaces (Ch. 1–2):** Invertible Matrix Theorem checklist, `Col(A)` and `Nul(A)` basis vectors, Rank Theorem check, and plain-English geometric interpretation.
  - **Tab 3 — Step-by-Step RREF Trace:** Numbered elementary row-operation steps for $A$ or $[M \mid I]$.
  - **Tab 4 — Vertex Data Matrices ($D \to D'$):** Side-by-side tables comparing original vertices $D$ and transformed vertices $D' = MD$ (plus projected coordinates when 3D perspective is active).

---

## Textbook Mapping (Lay 5th Edition — Chapters 1 & 2)

| Lay Section | Concept | Implementation in Engine | Where to Explore in UI |
| :--- | :--- | :--- | :--- |
| **Sec 1.1–1.2** | Elementary row operations (**Interchange**, **Scaling**, **Replacement**), partial pivoting, REF, RREF, pivot positions & pivot columns | `rref_with_steps()` in `src/la_core.py` | **Tab 3: Step-by-Step RREF Trace** |
| **Sec 1.3–1.4** | Vector equations, linear combinations, $\text{Span}\lbrace \mathbf{a}_1, \dots, \mathbf{a}_n \rbrace$, matrix-vector product $A\mathbf{x} = \mathbf{b}$ | `solve_linear_system()` (plus `span_check()` helper) in `src/la_core.py` | **Tab 2: Theorems & Subspaces** |
| **Sec 1.5** | Homogeneous systems $A\mathbf{x} = \mathbf{0}$ and parametric vector form $\mathbf{x} = \mathbf{p} + \sum x_j \mathbf{v}_j$ | `solve_linear_system()`, `null_space_basis()` in `src/la_core.py` | **Tab 2: Theorems & Subspaces** |
| **Sec 1.7** | Linear independence of columns & explicit linear dependence relations | `analyze_matrix()` (plus `linear_independence_check()` helper) in `src/la_core.py` | **Tab 2: Theorems & Subspaces** |
| **Sec 1.8–1.9** | Linear transformations $T(\mathbf{x}) = A\mathbf{x}$, standard matrices in $\mathbb{R}^2$, images of $\mathbf{e}_1, \mathbf{e}_2$, one-to-one & onto | `transforms.py` + `analyze_matrix()` in `src/la_core.py` | **Visual Stage** (basis vectors) & **Tab 2** |
| **Sec 2.1** | Matrix multiplication, composite transforms $M = A_k \cdots A_2 A_1$, and non-commutativity ($AB \neq BA$) | `compose_transforms()`, `compose_reversed()`, `commutator_check()` | **Preset: Non-Commutativity**, **Active Pipeline**, & **Tab 1** |
| **Sec 2.2** | Matrix inverse via $[A \mid I] \sim [I \mid A^{-1}]$ and Shoes-and-Socks Theorem $(A_k \cdots A_1)^{-1} = A_1^{-1} \cdots A_k^{-1}$ | `matrix_inverse()` in `src/la_core.py`; `verify_inverse_undo()` in `src/transforms.py` | **Preset: Exact Inverse Undo**, **Tab 1**, & **Tab 3** |
| **Sec 2.3** | Invertible Matrix Theorem (IMT) — Chapter 2 statements | `analyze_matrix()` IMT checklist in `src/la_core.py` | **Tab 2: Theorems & Subspaces** |
| **Sec 2.4** | Partitioned (block) matrices: $M$ with linear block $A$, translation $\mathbf{b}$, and bottom row $[\mathbf{0}^T \quad 1]$ | `partition_homogeneous_matrix()` in `src/la_core.py` | **Tab 1: Matrices & Inverse** |
| **Sec 2.7** | Object data matrices $D$, homogeneous coordinates in $\mathbb{R}^3$ & $\mathbb{R}^4$, composite 3D transforms, and perspective projection onto $z = 0$ from $(0, 0, d)$ | `src/shapes.py` + `perspective_projection_matrix()`, `apply_perspective_projection()` | **Preset: 3D Perspective** & **Tab 4: Vertex Data Matrices** |
| **Sec 2.8–2.9** | Subspaces $\text{Col } A$ & $\text{Nul } A$, bases, dimension, Rank Theorem ($\text{rank } A + \dim \text{Nul } A = n$), geometric rank collapse | `column_space_basis()`, `null_space_basis()`, `_describe_geometric_collapse()` | **Preset: Rank Collapse** & **Tab 2** |

---

## Mathematical Foundations

### 1. Homogeneous Coordinates & Partitioned Block Matrices (Sec 2.4 & 2.7)
In $\mathbb{R}^2$, ordinary linear maps $T(\mathbf{x}) = A\mathbf{x}$ always fix the origin ($T(\mathbf{0}) = \mathbf{0}$), so translation $\mathbf{x} \mapsto \mathbf{x} + \mathbf{b}$ is **not linear** in $\mathbb{R}^2$. By embedding each 2D point $(x, y)$ as $[x, y, 1]^T \in \mathbb{R}^3$ (and each 3D point $(x, y, z)$ as $[x, y, z, 1]^T \in \mathbb{R}^4$), every affine transformation becomes a single **partitioned matrix multiplication**:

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

An entire wireframe object with $V$ vertices is stored as an **Object Data Matrix** $D$ (size $3 \times V$ in 2D, $4 \times V$ in 3D), and transforming all $V$ vertices at once is a single matrix product $D' = M D$.

### 2. Composition Order & Non-Commutativity (Sec 2.1)
Applying transformations in sequence $T_1, T_2, \dots, T_k$ multiplies matrices from **right to left**:

```math
M = A_k \cdots A_2 A_1 \quad \Longrightarrow \quad M D = A_k(\cdots(A_2(A_1 D))\cdots)
```

Because matrix multiplication is generally **non-commutative** ($BA \neq AB$), reversing the pipeline order produces a visibly different transformed shape.

### 3. Inversion via Elementary Row Operations (Sec 2.2–2.3)
To undo a composite transformation $M$, we row-reduce the augmented matrix $[M \mid I]$ using only **Interchange**, **Scaling**, and **Replacement** with partial pivoting:

```math
[M \mid I] \quad \sim \quad [I \mid M^{-1}]
```

By the **Invertible Matrix Theorem (Sec 2.3)**, this succeeds if and only if $M$ has a pivot in every column ($\text{rank } M = n$). For singular transformations (such as projections), a column lacks a pivot, $\text{Nul } A$ is nontrivial, geometric **rank collapse** occurs, and no inverse exists.

### 4. 3D Perspective Projection (Sec 2.7)
From a viewer (center of projection) located at $(0, 0, d)$ on the positive $z$-axis ($d > 0$), every 3D point $(x, y, z)$ is projected onto the viewing plane $z = 0$ via:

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

Dividing by the 4th homogeneous coordinate $w = 1 - z/d$ recovers the 2D screen coordinates:

```math
(x^{\ast}, y^{\ast}, 0) = \left( \frac{x}{1 - z/d},\; \frac{y}{1 - z/d},\; 0 \right)
```

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Azlan-Khattak/Linear-Algebra-Graphics-Engine.git
cd Linear-Algebra-Graphics-Engine
```

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the Interactive Streamlit Application
```bash
streamlit run app.py
```

### 4. Run the Automated Test Suite
```bash
pytest -v
```
The test suite cross-validates our from-scratch RREF, rank, linear solver, and matrix inverse algorithms against `numpy.linalg` (inside `tests/` only) and programmatically verifies via AST inspection that zero `.linalg` calls exist in `src/` or `app.py`.

---

## 5-Minute Viva / Presentation Demo Script

1. **Non-Commutativity ($AB \neq BA$, 1 min):**
   - Click the **Non-Commutativity** preset (which automatically enables **Overlay reversed order (AB vs BA)** in the Active Pipeline card).
   - Click **Swap Order** to show the shape landing in a different location, then open **Tab 1** to inspect the composite matrix $M$ and its partitioned blocks $A$ and $\mathbf{b}$.
2. **Exact Inverse Undo & Gauss-Jordan Trace (1 min):**
   - Click **Exact Inverse Undo** to overlay $M^{-1}(MD)$ cleanly on top of the original shape $D$.
   - Open **Tab 3 (Step-by-Step RREF Trace)** to step through $[M \mid I] \sim [I \mid M^{-1}]$ using elementary row operations.
3. **Geometric Rank Collapse & IMT Failure (1.5 min):**
   - Click **Rank Collapse** to flatten the 2D shape onto a line.
   - Toggle **Apply Inverse Undo (M⁻¹)** to show why singular matrices cannot be inverted.
   - Open **Tab 2 (Theorems & Subspaces)** to inspect `Col(A)`, `Nul(A)`, the Rank Theorem ($\text{rank } A + \dim \text{Nul } A = n$), and the Invertible Matrix Theorem checklist.
4. **3D Perspective Projection (1.5 min):**
   - Click **3D Perspective** and adjust the **Camera Distance $d$** slider in the sidebar to demonstrate real-time foreshortening.
   - Open **Tab 4 (Vertex Data Matrices)** to compare original vertices $D$, transformed vertices $D' = MD$, and projected screen coordinates.

---

## License

This project is licensed under the [MIT License](LICENSE).
