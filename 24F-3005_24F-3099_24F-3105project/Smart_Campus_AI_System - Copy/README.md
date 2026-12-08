# Smart Campus AI Decision Support and Automation System
**Course:** AL2002 – Artificial Intelligence – Lab (Fall 2026)  
**Department:** Software Engineering (Section 5A1)

---

## 1. Project Overview
The **Smart Campus AI Decision Support and Automation System** is a unified, modular intelligent service desk designed for a university campus. Instead of running isolated algorithm demos, the platform accepts structured campus requests from **Students**, **Instructors**, and **Staff**, validates and normalizes inputs, routes each request through the appropriate AI pipeline, and aggregates module outputs into a single explainable response.

### Integrated AI Paradigms
1. **Input & Preprocessing (`src/preprocessing.py`)**: Validates required fields, normalizes values, builds a canonical request object, and encodes the fixed-order 7-feature vector ($x_1 \dots x_7$) for neural priority prediction.
2. **Request Router (`src/router.py`)**: The control-flow brain that selects the exact execution pipeline based on `request_type`:
   - `Navigation_Only` $\rightarrow$ Search & Navigation $\rightarrow$ Final Response
   - `Eligibility_Check` $\rightarrow$ Logic / KB $\rightarrow$ Final Response
   - `Booking_or_Scheduling` $\rightarrow$ Logic / KB $\rightarrow$ (Gate) $\rightarrow$ CSP Scheduler $\rightarrow$ (Optional Search) $\rightarrow$ Final Response
   - `Urgent_Service_Request` $\rightarrow$ ANN Priority $\rightarrow$ Logic / KB $\rightarrow$ (Gate) $\rightarrow$ CSP / Search $\rightarrow$ Final Response
   - `Full_Service_Request` $\rightarrow$ ANN Priority $\rightarrow$ Logic / KB $\rightarrow$ (Gate) $\rightarrow$ CSP Scheduler $\rightarrow$ Search & Navigation $\rightarrow$ Final Response
3. **ANN Priority Module (`src/ann_priority.py`)**:
   - **Binary Classifier (Perceptron)**: 7 inputs + bias predicting binary urgency $\{0, 1\}$.
   - **Multiclass Classifier (MLP)**: Exact `7 -> 4 -> 3 -> 4` neural network (`Hidden Layer 1: 4 units`, `Hidden Layer 2: 3 units`, `Output Layer: Urgent, High, Normal, Low`).
   - *Design Rule*: ANN predicts priority **only**; it never grants access or bypasses Logic/KB validation.
4. **Logic / Knowledge Base Module (`src/logic_kb.py`)**:
   - Forward-chaining First-Order Logic (FOL) & Propositional Logic inference engine with variable unification.
   - Implements facts (`Teaches(DrKhan, AI)`, `Enrolled(Ali, AI)`, `Student(Sara)`, `Student(Ali)`, `Completed(Ali, ProgrammingFundamentals)`) and rules (`R1`–`R4` + role authorization rules).
   - Acts as a strict gatekeeper prior to CSP scheduling.
5. **CSP Scheduler (`src/csp_scheduler.py`)**:
   - Solves conflict-free scheduling across groups `G1..G6` using **Backtracking Search** enhanced with **MRV** (Minimum Remaining Values), **DH** (Degree Heuristic), **LCV** (Least Constraining Value), and **Forward Checking**.
   - Enforces all binary inequality (`!=`), examiner clash, supervisor clash, and directed precedence (`G4 < G3`) constraints.
6. **Search & Navigation Module (`src/search_navigation.py`)**:
   - Models the 13-node, 19-edge unweighted and weighted campus maps.
   - **Operational Policy**: Uses **BFS** for unweighted paths, **$A^*$** (with Euclidean heuristic from `(x, y)` node coordinates) for weighted paths, and **UCS** as a weighted fallback without heuristics.
   - **Comparison / Demo Algorithms**: Also includes **DFS**, **DLS**, **IDS**, **Bidirectional Search**, **Greedy Best-First Search**, and **RBFS**.
7. **Final Response & Integration Layer (`src/response_layer.py`)**:
   - Combines priority predictions, logical entailment proofs, CSP assignments, and navigation paths into an explainable report.

---

## 2. Prerequisites & Environment Setup
- **Python Version**: Python **3.8 or higher** (Python 3.10+ recommended).
- **External Dependencies**: **None!** Built 100% using Python's built-in standard library (`json`, `math`, `heapq`, `collections`, `random`, `os`, `sys`, `copy`).

Verify your Python installation by opening a terminal/command prompt and running:
```bash
python --versiond