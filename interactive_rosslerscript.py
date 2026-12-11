# %%
import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
import plotly.graph_objects as go
from ipywidgets import interact, FloatSlider, FloatLogSlider

# %%
def rossler(t, state, a, b, c):
    x, y, z = state

    dx = -y - z
    dy = x + a*y
    dz = b + z*(x-c)

    return [dx, dy, dz]

# %%
def solve_rossler(a, b, c, T=200):

    initial = [1, 1, 1]

    t_eval = np.linspace(0, T, 10000)

    solution = solve_ivp(
        rossler,
        [0, T],
        initial,
        args=(a, b, c),
        t_eval=t_eval
    )

    return solution.y

# %%
def plot_rossler(a=0.2, b=0.2, c=5.7):

    x, y, z = solve_rossler(a, b, c)

    fig = go.Figure(data=[
        go.Scatter3d(
            x=x[2000:],
            y=y[2000:],
            z=z[2000:],
            mode='lines',
            line=dict(
                color=np.arange(len(x[2000:])),
                colorscale='Viridis',
                width=3
            )
        )
    ])

    fig.update_layout(
        title=f"Rössler Attractor (a={a}, b={b}, c={c})",
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z'
        ),
        width=850,
        height=650
    )

    fig.show()

# %%
interact(
    plot_rossler,

    a=FloatSlider(
        value=0.2,
        min=0.05,
        max=0.5,
        step=0.01,
        description='a'
    ),

    b=FloatSlider(
        value=0.2,
        min=0.05,
        max=0.5,
        step=0.01,
        description='b'
    ),

    c=FloatSlider(
        value=5.7,
        min=2,
        max=10,
        step=0.1,
        description='c'
    )
);

# %%
def compare_trajectories(a=0.2, b=0.2, c=5.7, epsilon=1e-8):

    T = 100
    t_eval = np.linspace(0, T, 5000)

    initial1 = [1, 1, 1]
    initial2 = [1 + epsilon, 1, 1]

    sol1 = solve_ivp(
        rossler, [0, T], initial1,
        args=(a, b, c), t_eval=t_eval
    )

    sol2 = solve_ivp(
        rossler, [0, T], initial2,
        args=(a, b, c), t_eval=t_eval
    )

    return t_eval, sol1.y, sol2.y

# %%
def sensitivity_demo(c=5.7, epsilon=1e-8):

    t, sol1, sol2 = compare_trajectories(c=c, epsilon=epsilon)

    distance = np.sqrt(np.sum((sol1-sol2)**2, axis=0))

    fig = plt.figure(figsize=(13, 5))

    # 3D trajectory plot
    ax1 = fig.add_subplot(121, projection='3d')

    ax1.plot(sol1[0], sol1[1], sol1[2],
             label='Initial condition 1')

    ax1.plot(sol2[0], sol2[1], sol2[2],
             '--', label='Initial condition 2')

    ax1.set_title('Two Nearby Trajectories')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.legend()

    # Distance plot
    ax2 = fig.add_subplot(122)

    ax2.semilogy(t, distance)
    ax2.set_title('Distance Between Trajectories')
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Distance (log scale)')
    ax2.grid()

    plt.tight_layout()
    plt.show()

# %%
interact(
    sensitivity_demo,

    c=FloatSlider(
        value=5.7, min=4, max=8,
        step=0.1, description='c'
    ),

    epsilon=FloatLogSlider(
        value=1e-8,
        base=10,
        min=-10,
        max=-4,
        step=0.1,
        description='epsilon'
    )
    
);

# %%
def poincare_data(a=0.2, b=0.2, c=5.7):

    t = np.linspace(0, 300, 30000)

    sol = solve_ivp(
        rossler,
        [0, 300],
        [1, 1, 1],
        args=(a, b, c),
        t_eval=t
    )

    x, y, z = sol.y

    # Find crossings of y=0 in the positive direction
    crossings = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]

    # Interpolate x at each crossing
    crossing_x = []

    for i in crossings:
        fraction = -y[i] / (y[i+1] - y[i])

        xc = x[i] + fraction*(x[i+1] - x[i])
        crossing_x.append(xc)

    return np.array(crossing_x[5:])

# %%
def poincare_plot(c=5.7):

    points = poincare_data(c=c)

    plt.figure(figsize=(7, 6))

    plt.scatter(
        points[:-1],
        points[1:],
        s=12
    )

    plt.xlabel(r'$x_n$')
    plt.ylabel(r'$x_{n+1}$')
    plt.title('Poincaré Return Map')

    plt.grid()
    plt.show()

# %%
interact(
    poincare_plot,
    c=FloatSlider(
        value=5.7,
        min=2,
        max=8,
        step=0.1,
        description='c'
    )
);

# %%
def bifurcation_data():

    a = 0.2
    b = 0.2

    c_values = np.linspace(2, 8, 150)

    all_c = []
    all_x = []

    for c in c_values:

        t = np.linspace(0, 180, 5000)

        sol = solve_ivp(
            rossler,
            [0, 180],
            [1, 1, 1],
            args=(a, b, c),
            t_eval=t
        )

        x = sol.y[0]

        # Remove transient
        x = x[1000:]

        # Find local maxima
        maxima = np.where(
            (x[1:-1] > x[:-2]) &
            (x[1:-1] > x[2:])
        )[0] + 1

        all_c.extend([c] * len(maxima))
        all_x.extend(x[maxima])

    return all_c, all_x

# %%
c_points, x_points = bifurcation_data()

plt.figure(figsize=(10, 6))

plt.scatter(c_points, x_points, s=0.5)

plt.xlabel('Parameter c')
plt.ylabel('Local maxima of x')
plt.title('Rössler Bifurcation Diagram')

plt.grid(alpha=0.3)
plt.show()


