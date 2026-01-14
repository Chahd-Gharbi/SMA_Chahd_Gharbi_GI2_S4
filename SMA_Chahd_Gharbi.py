import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------
# 1. Define the objective function
# -----------------------------
def sphere(x):
    x = np.array(x)  # ensure it's a numpy array
    return np.sum(x**2)

# -----------------------------
# 2. SMA parameters
# -----------------------------
dim = 1  # 1D for visualization
pop_size = 10
max_iter = 50
lb = -5
ub = 5

# -----------------------------
# 3. Initialize population
# -----------------------------
population = np.random.uniform(lb, ub, (pop_size, dim))
fitness = np.array([sphere(ind) for ind in population])

# Record best solution for plotting
best_history = []

# -----------------------------
# 4. SMA Optimization Loop
# -----------------------------
positions_history = [population.copy()]  # for animation

for iteration in range(max_iter):
    # Evaluate fitness
    fitness = np.array([sphere(ind) for ind in population])
    sorted_idx = np.argsort(fitness)
    population = population[sorted_idx]
    fitness = fitness[sorted_idx]
    
    best_solution = population[0].copy()
    best_history.append(best_solution)
    
    # Calculate weights
    weights = np.tanh(np.abs(fitness - np.mean(fitness)))
    
    # Update positions
    for i in range(pop_size):
        r = np.random.rand()
        if r < 0.5:
            population[i] += weights[i] * (np.random.rand(dim) * (best_solution - population[i]))
        else:
            population[i] -= weights[i] * (np.random.rand(dim) * (best_solution - population[i]))
        
        # Boundary control
        population[i] = np.clip(population[i], lb, ub)
    
    positions_history.append(population.copy())

# -----------------------------
# 5. Animation of SMA movement
# -----------------------------
fig, ax = plt.subplots()
x = np.linspace(lb, ub, 200)
y = np.array([sphere([xi]) for xi in x])  # wrap xi in list to match 1D input

points, = ax.plot([], [], 'ro', label='Slime Moulds')
ax.plot(x, y, 'b-', label='Sphere Function')
ax.set_xlim(lb, ub)
ax.set_ylim(0, np.max(y))
ax.set_xlabel('x')
ax.set_ylabel('f(x)')
ax.set_title('SMA Optimization Visualization')
ax.legend()

def update(frame):
    pos = positions_history[frame]
    points.set_data(pos[:,0], [sphere(p) for p in pos])
    return points,

anim = FuncAnimation(fig, update, frames=len(positions_history), interval=200)
anim.save('SMA_animation.gif', writer='pillow')
plt.show()

# -----------------------------
# 6. Compare SMA vs Random Sampling
# -----------------------------
# Random search baseline
np.random.seed(0)
random_pop = np.random.uniform(lb, ub, (max_iter, pop_size, dim))
best_random = []

for i in range(max_iter):
    fitness_rand = np.array([sphere(ind) for ind in random_pop[i]])
    best_random.append(np.min(fitness_rand))

# SMA best fitness
best_sma = [sphere(b) for b in best_history]

# Plot comparison
plt.figure()
plt.plot(best_sma, label='SMA Best Fitness', color='red')
plt.plot(best_random, label='Random Search Best Fitness', color='blue')
plt.xlabel('Iteration')
plt.ylabel('Fitness')
plt.title('SMA vs Random Search Comparison')
plt.legend()
plt.grid()
plt.show()
