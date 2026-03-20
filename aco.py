import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time
import random

st.set_page_config(page_title="ACO TSP Lab", layout="wide")

# ============================================================
# ACO FUNCTION (same as before)
# ============================================================

def run_aco(distance_matrix,
            n_ants,
            n_iterations,
            alpha,
            beta,
            rho,
            Q=1,
            algo="AS"):

    n = len(distance_matrix)
    pheromone = np.ones((n, n))

    best_cost = float('inf')
    best_path = None
    cost_history = []

    tau_max = 1
    tau_min = 0.01

    def path_length(path):
        return sum(distance_matrix[path[i]][path[i+1]] for i in range(len(path)-1)) + distance_matrix[path[-1]][path[0]]

    def probability(i, visited):
        probs = []
        for j in range(n):
            if j not in visited:
                tau = pheromone[i][j] ** alpha
                eta = (1 / (distance_matrix[i][j] + random.uniform(0, 0.1))) ** beta
                probs.append((j, tau * eta))

        total = sum(p[1] for p in probs)
        probs = [(j, p/total) for j, p in probs]
        return probs

    start_time = time.time()

    for _ in range(n_iterations):
        all_paths = []
        all_costs = []

        for _ in range(n_ants):
            path = [random.randint(0, n-1)]

            while len(path) < n:
                probs = probability(path[-1], path)
                cities = [p[0] for p in probs]
                probabilities = [p[1] for p in probs]

                next_city = np.random.choice(cities, p=probabilities)
                path.append(next_city)

            cost = path_length(path)
            all_paths.append(path)
            all_costs.append(cost)

            if cost < best_cost:
                best_cost = cost
                best_path = path

        pheromone *= (1 - rho)

        if algo == "AS":
            for k in range(n_ants):
                path = all_paths[k]
                cost = all_costs[k]

                for i in range(n):
                    a = path[i]
                    b = path[(i+1) % n]
                    pheromone[a][b] += Q / cost
                    pheromone[b][a] += Q / cost

        elif algo == "MMAS":
            best_idx = np.argmin(all_costs)
            path = all_paths[best_idx]
            cost = all_costs[best_idx]

            for i in range(n):
                a = path[i]
                b = path[(i+1) % n]
                pheromone[a][b] += Q / cost
                pheromone[b][a] += Q / cost

            pheromone = np.clip(pheromone, tau_min, tau_max)

        if len(cost_history) == 0:
            cost_history.append(best_cost)
        else:
            cost_history.append(min(cost_history[-1], best_cost))

    end_time = time.time()
    best_path = list(map(int, best_path))

    return best_path, best_cost, cost_history, end_time - start_time


# ============================================================
# UI
# ============================================================

st.title("🐜 ACO TSP Dashboard")

# Sidebar
st.sidebar.header("⚙️ Parameters")

n_ants = st.sidebar.slider("Ants", 3, 50, 10)
n_iterations = st.sidebar.slider("Iterations", 10, 300, 100)
alpha = st.sidebar.slider("Alpha", 0.5, 5.0, 1.0)
beta = st.sidebar.slider("Beta", 1.0, 10.0, 2.0)
rho = st.sidebar.slider("Evaporation", 0.1, 0.9, 0.5)

# ============================================================
# RANDOM MATRIX
# ============================================================

st.subheader("📌 Distance Matrix")

num_cities = st.number_input("Number of Cities", 3, 15, 7)

def generate_random_matrix(n):
    mat = np.random.randint(5, 30, size=(n, n))
    mat = (mat + mat.T) // 2
    np.fill_diagonal(mat, 0)
    return mat

if "matrix_text" not in st.session_state:
    mat = generate_random_matrix(num_cities)
    st.session_state.matrix_text = "\n".join(" ".join(map(str, row)) for row in mat)

if st.button("🎲 Generate Random Matrix"):
    mat = generate_random_matrix(num_cities)
    st.session_state.matrix_text = "\n".join(" ".join(map(str, row)) for row in mat)

matrix_input = st.text_area("Edit Matrix", st.session_state.matrix_text, height=200)

def parse_matrix(text):
    return np.array([list(map(float, row.split())) for row in text.strip().split("\n")])

# ============================================================
# RUN
# ============================================================

if st.button("🚀 Run ACO"):

    distance_matrix = parse_matrix(matrix_input)

    # Run both
    as_path, as_cost, as_hist, as_time = run_aco(distance_matrix, n_ants, n_iterations, alpha, beta, rho, algo="AS")
    mmas_path, mmas_cost, mmas_hist, mmas_time = run_aco(distance_matrix, n_ants, n_iterations, alpha, beta, rho, algo="MMAS")

    # ====================================================
    # METRICS
    # ====================================================

    col1, col2 = st.columns(2)

    col1.metric("AS Cost", round(as_cost, 2))
    col2.metric("MMAS Cost", round(mmas_cost, 2))

    col1.write(f"Path: {as_path}")
    col2.write(f"Path: {mmas_path}")

    col1.write(f"Time: {round(as_time,4)} sec")
    col2.write(f"Time: {round(mmas_time,4)} sec")

    # ====================================================
    # GRAPH 1: Convergence
    # ====================================================

    st.subheader("📈 Convergence")

    fig1 = plt.figure()
    plt.plot(as_hist, label="AS")
    plt.plot(mmas_hist, label="MMAS")
    plt.legend()
    plt.xlabel("Iterations")
    plt.ylabel("Cost")
    plt.grid()

    st.pyplot(fig1)

    # ====================================================
    # GRAPH 2: Cost Comparison
    # ====================================================

    st.subheader("📊 Final Cost Comparison")

    fig2 = plt.figure()
    plt.bar(["AS", "MMAS"], [as_cost, mmas_cost])
    plt.ylabel("Cost")

    st.pyplot(fig2)

    # ====================================================
    # GRAPH 3: Time Comparison
    # ====================================================

    st.subheader("⏱️ Time Comparison")

    fig3 = plt.figure()
    plt.bar(["AS", "MMAS"], [as_time, mmas_time])
    plt.ylabel("Time (sec)")

    st.pyplot(fig3)

    # ====================================================
    # INTERPRETATION
    # ====================================================

    st.subheader("🧠 Analysis")

    if mmas_cost <= as_cost:
        st.success("MMAS performed better or equal in cost.")
    else:
        st.info("AS performed better in this run.")

    if mmas_time <= as_time:
        st.success("MMAS is faster.")
    else:
        st.info("AS is faster.")