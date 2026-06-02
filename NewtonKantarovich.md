
 ```python
### Listing 1: Linear equation `y'' + y = 0` with FD comparison

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

def cheb_matrix(N):
    """Generate Chebyshev nodes and differentiation matrix D."""
    if N == 0: return np.zeros((1,1)), np.array([1])
    
    # Chebyshev-Gauss-Lobatto nodes on interval [1, -1]
    x = np.cos(np.pi * np.arange(N + 1) / N)
    
    # Coefficients c_i (2 for boundaries, 1 for interior nodes)
    c = np.ones(N + 1)
    c[0], c[N] = 2, 2
    c = c * (-1)**np.arange(N + 1)
    
    # Construction of matrix D 
    X = np.tile(x, (N + 1, 1))
    dX = X - X.T
    D = np.outer(c, 1/c) / (dX + np.eye(N + 1))
    D = D - np.diag(np.sum(D, axis=1))
    
    return D, x

def solve_fd_linear(N):
    """Resolution by finite differences order 2."""
    x = np.linspace(-1, 1, N + 1)
    h = 2.0 / N
    n = N + 1
    A = np.zeros((n, n))
    for i in range(1, n-1):
        A[i, i-1] = 1 / h**2
        A[i, i]   = -2 / h**2 + 1
        A[i, i+1] = 1 / h**2
    A[0, 0] = 1
    A[-1, -1] = 1
    b = np.zeros(n)
    b[0] = 1
    y = np.linalg.solve(A, b)
    return x, y

def exact_solution(x):
    return np.sin(x + 1) / np.sin(2)

# ====================================================================
# 1. SOLUTION COMPARISON PLOT
# ====================================================================
N = 20
D, x_cheb = cheb_matrix(N)
D2 = D @ D
L = D2 + np.eye(N + 1)
f = np.zeros(N + 1)
L[0, :] = 0; L[0, 0] = 1; f[0] = 1
L[N, :] = 0; L[N, N] = 1; f[N] = 0
y_cheb = np.linalg.solve(L, f)

x_fd, y_fd = solve_fd_linear(N)

x_fine = np.linspace(-1, 1, 100)
y_exact = exact_solution(x_fine)

plt.figure(figsize=(10, 6))
plt.plot(x_cheb, y_cheb, 'ro-', label='Chebyshev Collocation (N=15)', markersize=6)
plt.plot(x_fd, y_fd, 'bs--', label='Finite Differences (N=15)', markersize=6)
plt.plot(x_fine, y_exact, 'k-', label='Exact Solution', alpha=0.7, linewidth=2)
plt.legend()
plt.grid(True)
plt.title("Comparison: Chebyshev vs FD for $y''+y=0$")
plt.show()

# ====================================================================
# 2. ERROR CONVERGENCE PLOT (L∞ norm)
# ====================================================================
N_range = [4, 6, 8, 10, 12, 14, 15]
errors_cheb = []
errors_fd = []

for N in N_range:
    D, x = cheb_matrix(N)
    D2 = D @ D
    L = D2 + np.eye(N + 1)
    f = np.zeros(N + 1)
    L[0, :] = 0; L[0, 0] = 1; f[0] = 1
    L[N, :] = 0; L[N, N] = 1; f[N] = 0
    y = np.linalg.solve(L, f)
    y_ex = exact_solution(x)
    errors_cheb.append(np.max(np.abs(y - y_ex)))
    
    x_fd, y_fd = solve_fd_linear(N)
    y_ex_fd = exact_solution(x_fd)
    errors_fd.append(np.max(np.abs(y_fd - y_ex_fd)))

plt.figure(figsize=(10, 6))
plt.semilogy(N_range, errors_cheb, 'ro-', linewidth=2, markersize=8, label='Chebyshev')
plt.semilogy(N_range, errors_fd, 'bs--', linewidth=2, markersize=8, label='Finite Differences')
plt.xlabel('Number of points N', fontsize=12)
plt.ylabel('L∞ error', fontsize=12)
plt.title('Convergence: Chebyshev (spectral) vs FD (order 2)')
plt.grid(True, alpha=0.5)
plt.legend()
plt.show()

# ====================================================================
# 3. RESIDUAL ANALYSIS (Inter-node quality certificate)
# ====================================================================
N_res = 15
D_cheb, x_cheb_r = cheb_matrix(N_res)
D2_r = D_cheb @ D_cheb
L_r = D2_r + np.eye(N_res + 1)
f_r = np.zeros(N_res + 1)
L_r[0, :] = 0; L_r[0, 0] = 1; f_r[0] = 1
L_r[N_res, :] = 0; L_r[N_res, N_res] = 1; f_r[N_res] = 0
y_cheb_r = np.linalg.solve(L_r, f_r)

x_fd_r, y_fd_r = solve_fd_linear(N_res)

# Sort Chebyshev nodes for interpolation (they are decreasing)
idx_sort = np.argsort(x_cheb_r)
x_cheb_sorted = x_cheb_r[idx_sort]
y_cheb_sorted = y_cheb_r[idx_sort]

x_fine_r = np.linspace(-1, 1, 500)
spline_cheb = CubicSpline(x_cheb_sorted, y_cheb_sorted)
y_cheb_fine = spline_cheb(x_fine_r)
spline_fd = CubicSpline(x_fd_r, y_fd_r)
y_fd_fine = spline_fd(x_fine_r)

# Compute residuals: y'' + y
h_fine = x_fine_r[1] - x_fine_r[0]
y_cheb_fine_deriv2 = np.gradient(np.gradient(y_cheb_fine, h_fine), h_fine)
y_fd_fine_deriv2 = np.gradient(np.gradient(y_fd_fine, h_fine), h_fine)
residual_cheb = y_cheb_fine_deriv2 + y_cheb_fine
residual_fd = y_fd_fine_deriv2 + y_fd_fine

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(x_fine_r, residual_cheb, 'b-', linewidth=0.8)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel('x')
plt.ylabel('Residual')
plt.title(f'Chebyshev Residual (N={N_res})')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(x_fine_r, residual_fd, 'b-', linewidth=0.8)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel('x')
plt.ylabel('Residual')
plt.title(f'FD Residual (N={N_res})')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"\nResidual Statistics (N={N_res}):")
print(f"Chebyshev: mean={np.mean(residual_cheb):.2e}, std={np.std(residual_cheb):.2e}, max={np.max(np.abs(residual_cheb)):.2e}")
print(f"FD:        mean={np.mean(residual_fd):.2e}, std={np.std(residual_fd):.2e}, max={np.max(np.abs(residual_fd)):.2e}")
print(f"\nGain Chebyshev/FD: {np.max(np.abs(residual_fd))/np.max(np.abs(residual_cheb)):.0f}x")
```


    
![png](output_0_0.png)
    



    
![png](output_0_1.png)
    



    
![png](output_0_2.png)
    


    
    Residual Statistics (N=15):
    Chebyshev: mean=1.49e-03, std=2.49e-02, max=4.99e-01
    FD:        mean=9.72e-05, std=2.46e-02, max=4.92e-01
    
    Gain Chebyshev/FD: 1x
    


```python
### Listing 2: Construction of differentiation matrices

def cheb_nodes(N):
    """Generate Chebyshev-Gauss-Lobatto nodes."""
    return np.cos(np.pi * np.arange(N + 1) / N)

def cheb_diff_matrix(N):
    """Create Chebyshev differentiation matrix."""
    if N == 0:
        return np.zeros((1, 1)), np.ones(1)
    
    x = cheb_nodes(N)
    c = np.ones(N + 1)
    c[0] = 2
    c[N] = 2
    c = c * (-1)**np.arange(N + 1)
    
    X = np.tile(x, (N + 1, 1))
    dX = X - X.T
    
    D = np.outer(c, 1/c) / (dX + np.eye(N + 1))
    D = D - np.diag(np.sum(D, axis=1))
    return D, x

# Example solution: y'' + y = 0, y(1) = 1, y(-1) = 0
N = 15  # Number of nodes
D, x = cheb_diff_matrix(N)
D2 = D @ D  # Second derivative

# Operator L = D^2 + I
L = D2 + np.eye(N + 1)

# Right-hand side (f(x) = 0)
f = np.zeros(N + 1)

# Imposition of boundary conditions:
# y(1) = 1  => index 0 in Chebyshev grid (cos(0)=1)
# y(-1) = 0 => index N in Chebyshev grid (cos(pi)=-1)
L[0, :] = 0
L[0, 0] = 1
f[0] = 1

L[N, :] = 0
L[N, N] = 1
f[N] = 0

# Solve linear system
y = np.linalg.solve(L, f)

print("X nodes:", x[:5])
print("Y values:", y[:5])

```

    X nodes: [1.         0.9781476  0.91354546 0.80901699 0.66913061]
    Y values: [1.         1.00976137 1.03578244 1.06869255 1.09443736]
    


```python
### Listing 3: Nonlinear equation `y'' - y² = -(x⁴ + 2)` with FD comparison

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

def cheb(N):
    """Generate differentiation matrix D and Chebyshev points."""
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.ones(N + 1); c[0] = 2.0; c[N] = 2.0
    c = c * (-1.0)**np.arange(N + 1)
    X = np.tile(x, (N + 1, 1))
    dX = X - X.T
    D = np.outer(c, 1.0/c) / (dX + np.eye(N + 1))
    D = D - np.diag(np.sum(D, axis=1))
    return D, x

def solve_cheb_nonlinear(N, verbose=False):
    """Solve y'' - y^2 = -(x^4 + 2) with y(±1) = -1 using Chebyshev."""
    D, x = cheb(N)
    D2 = D @ D
    y = np.zeros(N + 1)
    
    if verbose:
        print(f"{'Iter':<15} | {'Residual (L-inf norm)':<20}")
        print("-" * 35)
    
    for i in range(15):
        F = D2 @ y - y**2 + x**4 + 2
        J = D2 - 2.0 * np.diag(y)
        
        F[0] = y[0] + 1.0
        F[N] = y[N] + 1.0
        J[0, :] = 0; J[0, 0] = 1.0
        J[N, :] = 0; J[N, N] = 1.0
        
        dy = np.linalg.solve(J, -F)
        y += dy
        residual = np.linalg.norm(dy, np.inf)
        
        if verbose:
            print(f"{i+1:<15} | {residual:.2e}")
        
        if residual < 1e-12:
            if verbose:
                print("\nConvergence achieved!")
            break
    
    return x, y

def solve_fd_nonlinear(N):
    """Solve y'' - y^2 = -(x^4 + 2) with y(±1) = -1 using finite differences."""
    x = np.linspace(-1, 1, N + 1)
    h = 2.0 / N
    n = N + 1
    
    # Laplacian matrix
    A = np.zeros((n, n))
    for i in range(1, n-1):
        A[i, i-1] = 1 / h**2
        A[i, i]   = -2 / h**2
        A[i, i+1] = 1 / h**2
    
    y = np.zeros(n)
    
    for _ in range(20):
        F = A @ y - y**2 + x**4 + 2
        J = A - 2.0 * np.diag(y)
        
        F[0] = y[0] + 1.0
        F[-1] = y[-1] + 1.0
        J[0, :] = 0; J[0, 0] = 1.0
        J[-1, :] = 0; J[-1, -1] = 1.0
        
        dy = np.linalg.solve(J, -F)
        y += dy
        if np.linalg.norm(dy, np.inf) < 1e-12:
            break
    
    return x, y

def exact_solution(x):
    return -x**2

# ====================================================================
# 1. SOLUTION COMPARISON PLOT
# ====================================================================
N = 15
x_cheb, y_cheb = solve_cheb_nonlinear(N, verbose=True)
x_fd, y_fd = solve_fd_nonlinear(N)
x_exact = np.linspace(-1, 1, 100)
y_exact = exact_solution(x_exact)

plt.figure(figsize=(10, 6))
plt.plot(x_cheb, y_cheb, 'ro-', label='Chebyshev Collocation (N=15)', markersize=6)
plt.plot(x_fd, y_fd, 'bs--', label='Finite Differences (N=15)', markersize=6)
plt.plot(x_exact, y_exact, 'k-', label='Exact $y=-x^2$', alpha=0.7, linewidth=2)
plt.legend()
plt.grid(True)
plt.title("Comparison: Chebyshev vs FD for $y''-y^2=-(x^4+2)$")
plt.show()

# ====================================================================
# 2. ERROR CONVERGENCE PLOT (L∞ norm)
# ====================================================================
N_range = [4, 6, 8, 10, 12, 14, 15, 16, 18, 20]
errors_cheb = []
errors_fd = []

for N in N_range:
    x_cheb, y_cheb = solve_cheb_nonlinear(N, verbose=False)
    y_ex = exact_solution(x_cheb)
    errors_cheb.append(np.max(np.abs(y_cheb - y_ex)))
    
    x_fd, y_fd = solve_fd_nonlinear(N)
    y_ex_fd = exact_solution(x_fd)
    errors_fd.append(np.max(np.abs(y_fd - y_ex_fd)))

plt.figure(figsize=(10, 6))
plt.semilogy(N_range, errors_cheb, 'ro-', linewidth=2, markersize=8, label='Chebyshev')
plt.semilogy(N_range, errors_fd, 'bs--', linewidth=2, markersize=8, label='Finite Differences')
plt.xlabel('Number of points N', fontsize=12)
plt.ylabel('L∞ error', fontsize=12)
plt.title('Convergence: Chebyshev (spectral) vs FD (order 2)')
plt.grid(True, alpha=0.5)
plt.legend()
plt.show()

# ====================================================================
# 3. RESIDUAL ANALYSIS (Inter-node quality certificate)
# ====================================================================
N_res = 15
x_cheb_r, y_cheb_r = solve_cheb_nonlinear(N_res, verbose=False)
x_fd_r, y_fd_r = solve_fd_nonlinear(N_res)

# Sort Chebyshev nodes for interpolation
idx_sort = np.argsort(x_cheb_r)
x_cheb_sorted = x_cheb_r[idx_sort]
y_cheb_sorted = y_cheb_r[idx_sort]

x_fine = np.linspace(-1, 1, 500)
spline_cheb = CubicSpline(x_cheb_sorted, y_cheb_sorted)
y_cheb_fine = spline_cheb(x_fine)
spline_fd = CubicSpline(x_fd_r, y_fd_r)
y_fd_fine = spline_fd(x_fine)

# Compute residuals: y'' - y^2 + (x^4 + 2) = 0
h_fine = x_fine[1] - x_fine[0]
y_cheb_fine_deriv2 = np.gradient(np.gradient(y_cheb_fine, h_fine), h_fine)
y_fd_fine_deriv2 = np.gradient(np.gradient(y_fd_fine, h_fine), h_fine)
residual_cheb = y_cheb_fine_deriv2 - y_cheb_fine**2 + x_fine**4 + 2
residual_fd = y_fd_fine_deriv2 - y_fd_fine**2 + x_fine**4 + 2

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(x_fine, residual_cheb, 'b-', linewidth=0.8)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel('x')
plt.ylabel('Residual')
plt.title(f'Chebyshev Residual (N={N_res})')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(x_fine, residual_fd, 'b-', linewidth=0.8)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel('x')
plt.ylabel('Residual')
plt.title(f'FD Residual (N={N_res})')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"\nResidual Statistics (N={N_res}):")
print(f"Chebyshev: mean={np.mean(residual_cheb):.2e}, std={np.std(residual_cheb):.2e}, max={np.max(np.abs(residual_cheb)):.2e}")
print(f"FD:        mean={np.mean(residual_fd):.2e}, std={np.std(residual_fd):.2e}, max={np.max(np.abs(residual_fd)):.2e}")
print(f"\nGain Chebyshev/FD: {np.max(np.abs(residual_fd))/np.max(np.abs(residual_cheb)):.0f}x")
```

    Iter            | Residual (L-inf norm)
    -----------------------------------
    1               | 1.00e+00
    2               | 3.28e-02
    3               | 5.56e-04
    4               | 1.26e-07
    5               | 6.99e-15
    
    Convergence achieved!
    


    
![png](output_2_1.png)
    



    
![png](output_2_2.png)
    



    
![png](output_2_3.png)
    


    
    Residual Statistics (N=15):
    Chebyshev: mean=6.00e-03, std=7.05e-02, max=1.00e+00
    FD:        mean=6.00e-03, std=7.05e-02, max=1.00e+00
    
    Gain Chebyshev/FD: 1x
    


```python
# ====================================================================
# COMPLETE PROGRAM: BRATU EQUATION WITH DIRICHLET CONDITIONS
# ====================================================================
# Equation: y'' + λ exp(y) = 0, with y(-1) = y(1) = 0
# Objective: Find the solution and the critical λ (bifurcation)
# ====================================================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve

def cheb(N):
    """Generate Chebyshev differentiation matrix and nodes."""
    if N == 0:
        return np.array([1.0]), np.array([1.0])
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.ones(N + 1)
    c[0], c[N] = 2.0, 2.0
    c = c * (-1.0)**np.arange(N + 1)
    X = np.tile(x, (N + 1, 1))
    dX = X - X.T
    D = np.outer(c, 1.0/c) / (dX + np.eye(N + 1))
    D = D - np.diag(np.sum(D, axis=1))
    return D, x


# ====================================================================
# PART 1: SOLVING BRATU FOR A GIVEN λ (DIRICHLET)
# ====================================================================

def solve_bratu_dirichlet(N, lam, tol=1e-14, max_iter=50, verbose=True):
    """
    Solves the Bratu equation: y'' + λ exp(y) = 0
    Dirichlet conditions: y(-1) = y(1) = 0
    
    Parameters:
        N: number of points (N+1 nodes)
        lam: parameter λ
        tol: tolerance for Newton
        max_iter: maximum number of iterations
        verbose: display iterations
    
    Returns:
        x: Chebyshev grid
        y: numerical solution
        converged: boolean indicating if Newton converged
    """
    D, x = cheb(N)
    D2 = D @ D
    
    # Initialization: good solution for small λ (y ≈ 0)
    # For larger λ, use negative initialization
    if lam < 2.0:
        y = np.zeros(N + 1)
    else:
        y = -4.0 * (1.0 - x**2)  # parabolic shape
    
    if verbose:
        print(f"\nλ = {lam:.4f}")
        print(f"{'Iter':<10} | {'Residual (L-inf)':<20}")
        print("-" * 35)
    
    for i in range(max_iter):
        # Operator F(y) = y'' + λ exp(y)
        F = D2 @ y + lam * np.exp(y)
        
        # Jacobian J = D² + λ diag(exp(y))
        J = D2 + lam * np.diag(np.exp(y))
        
        # Dirichlet boundary conditions: y(±1)=0
        F[0] = y[0] - 0.0
        F[N] = y[N] - 0.0
        
        J[0, :] = 0.0
        J[0, 0] = 1.0
        J[N, :] = 0.0
        J[N, N] = 1.0
        
        # Newton correction
        dy = np.linalg.solve(J, -F)
        y += dy
        
        residual = np.linalg.norm(dy, np.inf)
        
        if verbose:
            print(f"{i+1:<10} | {residual:.2e}")
        
        if residual < tol:
            if verbose:
                print("Convergence achieved!\n")
            return x, y, True
    
    if verbose:
        print("Warning: Newton did not converge!\n")
    return x, y, False


# ====================================================================
# PART 2: SEARCH FOR CRITICAL λ (BIFURCATION)
# ====================================================================

def find_critical_lambda(N, lam_min=0.0, lam_max=5.0, tol=1e-12, max_iter=80, verbose=True):
    """
    Finds the critical λ (bifurcation) by dichotomy.
    When λ exceeds λ_critical, the solution explodes (y(0) → +∞).
    
    Returns:
        lambda_critical: critical value
        solutions: dictionary of solutions for different λ values
    """
    solutions = {}
    
    if verbose:
        print("=" * 60)
        print("SEARCH FOR CRITICAL λ BY DICHOTOMY")
        print("=" * 60)
        print(f"{'λ_min':<12} | {'λ_max':<12} | {'λ_mid':<12} | {'y_max':<12} | {'Status':<15}")
        print("-" * 65)
    
    for it in range(max_iter):
        lam_mid = (lam_min + lam_max) / 2.0
        x, y, converged = solve_bratu_dirichlet(N, lam_mid, verbose=False)
        
        y_max = np.max(np.abs(y))
        solutions[lam_mid] = (x.copy(), y.copy())
        
        if verbose:
            status = "Converged" if converged else "Not converged"
            print(f"{lam_min:<12.6f} | {lam_max:<12.6f} | {lam_mid:<12.6f} | {y_max:<12.4f} | {status:<15}")
        
        # Divergence criterion: solution too large (> 10) or Newton not converged
        if y_max > 10.0 or not converged:
            lam_max = lam_mid
        else:
            lam_min = lam_mid
        
        if (lam_max - lam_min) < tol:
            break
    
    lambda_critical = (lam_min + lam_max) / 2.0
    
    if verbose:
        print("-" * 65)
        print(f"\nλ_critical ≈ {lambda_critical:.6f}")
        print("(Theoretical value is approximately 3.513830719)")
        print("=" * 60)
    
    return lambda_critical, solutions


# ====================================================================
# PART 3: SPECTRAL CONVERGENCE ANALYSIS
# ====================================================================

def spectral_convergence_bratu(lam_fixed=0.8):
    """
    Analyzes the convergence of the Chebyshev method as a function of N.
    Uses an artificially constructed exact solution.
    """
    print("\n" + "=" * 60)
    print("SPECTRAL CONVERGENCE ANALYSIS")
    print("=" * 60)
    
    N_range = [6, 8, 10, 12, 14, 15]
    errors = []
    
    print(f"\nλ fixed = {lam_fixed}")
    print(f"{'N':<8} | {'Max error':<15} | {'Convergence rate':<15}")
    print("-" * 42)
    
    # Reference solution with N=80
    x_ref, y_ref, _ = solve_bratu_dirichlet(80, lam_fixed, verbose=False)
    # Sort reference nodes in ascending order
    idx_ref = np.argsort(x_ref)
    x_ref_sorted = x_ref[idx_ref]
    y_ref_sorted = y_ref[idx_ref]
    from scipy.interpolate import CubicSpline
    spline_ref = CubicSpline(x_ref_sorted, y_ref_sorted)
    
    prev_error = None
    for N in N_range:
        x_num, y_num, converged = solve_bratu_dirichlet(N, lam_fixed, verbose=True)
        
        # Sort numerical nodes in ascending order
        idx_num = np.argsort(x_num)
        x_num_sorted = x_num[idx_num]
        y_num_sorted = y_num[idx_num]
        
        # Interpolation on sorted nodes
        y_exact_ref = spline_ref(x_num_sorted)
        error = np.linalg.norm(y_num_sorted - y_exact_ref, np.inf)
        errors.append(error)
        
        if prev_error is not None and error > 0:
            conv_rate = np.log(prev_error / error) / np.log(2)
            print(f"{N:<8} | {error:.2e}       | {conv_rate:.2f}")
        else:
            print(f"{N:<8} | {error:.2e}       | {'—':<15}")
        prev_error = error
    
    # Convergence plot
    plt.figure(figsize=(8, 5))
    plt.semilogy(N_range, errors, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Number of points N', fontsize=12)
    plt.ylabel('Max error (L-inf)', fontsize=12)
    plt.title(f'Spectral convergence - Bratu Dirichlet (λ = {lam_fixed})', fontsize=14)
    plt.grid(True, alpha=0.5)
    plt.axhline(1e-14, color='r', linestyle='--', label='Machine epsilon')
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    return N_range, errors


# ====================================================================
# PART 4: VISUALIZATION OF SOLUTIONS FOR DIFFERENT λ
# ====================================================================

def plot_bratu_solutions(solutions, lambda_critical):
    """
    Plots Bratu solutions for different λ values.
    """
    plt.figure(figsize=(10, 6))
    
    # Sort solutions by λ
    lambdas = sorted(solutions.keys())
    colors = plt.cm.viridis(np.linspace(0, 1, len(lambdas)))
    
    for lam, (x, y) in sorted(solutions.items()):
        color = colors[lambdas.index(lam)]
        plt.plot(x, y, '-', color=color, linewidth=1.5, label=f'λ = {lam:.4f}')
    
    plt.axhline(0, color='black', linestyle='-', linewidth=0.5)
    plt.axvline(-1, color='gray', linestyle='--', linewidth=0.5)
    plt.axvline(1, color='gray', linestyle='--', linewidth=0.5)
    
    plt.xlabel('x', fontsize=12)
    plt.ylabel('y(x)', fontsize=12)
    plt.title(f'Bratu equation: y\'\' + λ exp(y) = 0\nλ_critical ≈ {lambda_critical:.6f}', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.tight_layout()
    plt.show()


def plot_solution_for_lambda(N, lam):
    """Plots the solution for a specific λ value."""
    x, y, converged = solve_bratu_dirichlet(N, lam, verbose=True)
    
    if converged:
        plt.figure(figsize=(8, 5))
        plt.plot(x, y, 'ro-', linewidth=2, markersize=6, label=f'λ = {lam}')
        plt.axhline(0, color='black', linestyle='-', linewidth=0.5)
        plt.xlabel('x', fontsize=12)
        plt.ylabel('y(x)', fontsize=12)
        plt.title(f'Bratu solution with λ = {lam}', fontsize=14)
        plt.grid(True, alpha=0.5)
        
        # Add solution information
        plt.annotate(f'max(y) = {np.max(y):.4f}\nmin(y) = {np.min(y):.4f}', 
                     xy=(0.05, 0.95), xycoords='axes fraction',
                     verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    return x, y


# ====================================================================
# PART 5: COMPARISON WITH FINITE DIFFERENCES (DIRICHLET)
# ====================================================================

def solve_bratu_fd_dirichlet(N, lam):
    """Solves Bratu using finite differences (Dirichlet)."""
    x = np.linspace(-1, 1, N + 1)
    h = 2.0 / N
    
    y = np.zeros(N + 1)
    
    for _ in range(10):
        # Second derivative matrix
        main_diag = -2 * np.ones(N + 1) / h**2
        off_diag = np.ones(N) / h**2
        D2 = np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
        
        F = D2 @ y + lam * np.exp(y)
        J = D2 + lam * np.diag(np.exp(y))
        
        # Dirichlet: y(±1)=0
        F[0] = y[0]
        F[N] = y[N]
        J[0, :] = 0
        J[0, 0] = 1
        J[N, :] = 0
        J[N, N] = 1
        
        dy = np.linalg.solve(J, -F)
        y += dy
        if np.linalg.norm(dy, np.inf) < 1e-14:
            break
    
    return x, y


def comparison_cheb_fd(lam=0.8):
    """Compares Chebyshev and finite differences methods."""
    print("\n" + "=" * 60)
    print("COMPARISON CHEBYSHEV vs FINITE DIFFERENCES")
    print("=" * 60)
    
    N_range = np.arange(3, 20, 2)
    err_cheb = []
    err_fd = []
    
    # Reference solution (large N)
    x_ref, y_ref, _ = solve_bratu_dirichlet(80, lam, verbose=False)
    # Sort reference nodes in ascending order
    idx_ref = np.argsort(x_ref)
    x_ref_sorted = x_ref[idx_ref]
    y_ref_sorted = y_ref[idx_ref]
    from scipy.interpolate import CubicSpline
    spline_ref = CubicSpline(x_ref_sorted, y_ref_sorted)
    
    for N in N_range:
        # Chebyshev
        x_cheb, y_cheb, _ = solve_bratu_dirichlet(N, lam, verbose=True)
        # Sort Chebyshev nodes
        idx_cheb = np.argsort(x_cheb)
        x_cheb_sorted = x_cheb[idx_cheb]
        y_cheb_sorted = y_cheb[idx_cheb]
        y_ref_cheb = spline_ref(x_cheb_sorted)
        err_cheb.append(np.linalg.norm(y_cheb_sorted - y_ref_cheb, np.inf))
        
        # Finite differences (already sorted since linspace)
        x_fd, y_fd = solve_bratu_fd_dirichlet(N, lam)
        y_ref_fd = spline_ref(x_fd)
        err_fd.append(np.linalg.norm(y_fd - y_ref_fd, np.inf))
        
        print(f"N={N:3d} | Cheb Error: {err_cheb[-1]:.2e} | FD Error: {err_fd[-1]:.2e}")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.semilogy(N_range, err_cheb, 'ro-', linewidth=2, markersize=8, label='Chebyshev (Spectral)')
    plt.semilogy(N_range, err_fd, 'bs--', linewidth=2, markersize=8, label='Finite Differences (Order 2)')
    plt.xlabel('Number of points N', fontsize=12)
    plt.ylabel('Max error (L-inf)', fontsize=12)
    plt.title(f'Chebyshev vs FD comparison for Bratu (λ = {lam})', fontsize=14)
    plt.grid(True, alpha=0.5)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.show()


# ====================================================================
# MAIN EXECUTION
# ====================================================================

if __name__ == "__main__":
    
    print("\n" + "#" * 60)
    print("#" + " " * 58 + "#")
    print("#" + "   BRATU EQUATION: y'' + λ exp(y) = 0, y(±1) = 0" + " " * 4 + "#")
    print("#" + " " * 58 + "#")
    print("#" * 60)
    
    # Parameters
    N = 50  # Number of points for analysis
    lam_test = 0.8  # λ value for tests
    
    # ===== 1. Solution for a given λ =====
    print("\n" + "=" * 60)
    print("1. SOLUTION FOR A GIVEN λ")
    print("=" * 60)
    plot_solution_for_lambda(N, lam_test)
    
    # ===== 2. Search for critical λ =====
    lambda_critical, solutions = find_critical_lambda(N, lam_min=0.0, lam_max=5.0, verbose=True)
    
    # ===== 3. Visualization of solutions =====
    print("\n" + "=" * 60)
    print("2. VISUALIZATION OF SOLUTIONS FOR DIFFERENT λ")
    print("=" * 60)
    plot_bratu_solutions(solutions, lambda_critical)
    
    # ===== 4. Solution near critical λ =====
    print("\n" + "=" * 60)
    print("3. SOLUTION NEAR THE CRITICAL λ")
    print("=" * 60)
    plot_solution_for_lambda(N, lambda_critical * 0.95)
    
    # ===== 5. Spectral convergence analysis =====
    spectral_convergence_bratu(lam_test)
    
    # ===== 6. Chebyshev vs Finite Differences comparison =====
    comparison_cheb_fd(lam_test)
```

    
    ############################################################
    #                                                          #
    #   BRATU EQUATION: y'' + λ exp(y) = 0, y(±1) = 0    #
    #                                                          #
    ############################################################
    
    ============================================================
    1. SOLUTION FOR A GIVEN λ
    ============================================================
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.98e-01
    2          | 1.37e-01
    3          | 1.19e-02
    4          | 9.95e-05
    5          | 6.96e-09
    6          | 3.86e-14
    7          | 6.23e-15
    Convergence achieved!
    
    


    
![png](output_3_1.png)
    


    ============================================================
    SEARCH FOR CRITICAL λ BY DICHOTOMY
    ============================================================
    λ_min        | λ_max        | λ_mid        | y_max        | Status         
    -----------------------------------------------------------------
    0.000000     | 5.000000     | 2.500000     | 95.2229      | Not converged  
    0.000000     | 2.500000     | 1.250000     | 0.2883       | Not converged  
    0.000000     | 1.250000     | 0.625000     | 0.4580       | Converged      
    0.625000     | 1.250000     | 0.937500     | 37.6381      | Not converged  
    0.625000     | 0.937500     | 0.781250     | 0.7027       | Converged      
    0.781250     | 0.937500     | 0.859375     | 0.9564       | Converged      
    0.859375     | 0.937500     | 0.898438     | 1.0778       | Not converged  
    0.859375     | 0.898438     | 0.878906     | 1.2023       | Not converged  
    0.859375     | 0.878906     | 0.869141     | 1.0228       | Not converged  
    0.859375     | 0.869141     | 0.864258     | 0.9864       | Converged      
    0.864258     | 0.869141     | 0.866699     | 1.0035       | Converged      
    0.866699     | 0.869141     | 0.867920     | 1.0129       | Converged      
    0.867920     | 0.869141     | 0.868530     | 1.0178       | Converged      
    0.868530     | 0.869141     | 0.868835     | 1.0203       | Converged      
    0.868835     | 0.869141     | 0.868988     | 1.0215       | Converged      
    0.868988     | 0.869141     | 0.869064     | 1.0222       | Converged      
    0.869064     | 0.869141     | 0.869102     | 1.0225       | Converged      
    0.869102     | 0.869141     | 0.869122     | 1.0226       | Converged      
    0.869122     | 0.869141     | 0.869131     | 1.0227       | Converged      
    0.869131     | 0.869141     | 0.869136     | 1.0228       | Converged      
    0.869136     | 0.869141     | 0.869138     | 1.0228       | Converged      
    0.869138     | 0.869141     | 0.869139     | 1.0228       | Not converged  
    0.869138     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Not converged  
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Not converged  
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Not converged  
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    0.869139     | 0.869139     | 0.869139     | 1.0228       | Converged      
    -----------------------------------------------------------------
    
    λ_critical ≈ 0.869139
    (Theoretical value is approximately 3.513830719)
    ============================================================
    
    ============================================================
    2. VISUALIZATION OF SOLUTIONS FOR DIFFERENT λ
    ============================================================
    


    
![png](output_3_3.png)
    


    
    ============================================================
    3. SOLUTION NEAR THE CRITICAL λ
    ============================================================
    
    λ = 0.8257
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 6.27e-01
    2          | 1.69e-01
    3          | 2.25e-02
    4          | 4.63e-04
    5          | 1.98e-07
    6          | 4.05e-14
    7          | 5.81e-14
    8          | 2.06e-14
    9          | 2.20e-14
    10         | 1.69e-14
    11         | 4.30e-14
    12         | 2.24e-14
    13         | 3.34e-14
    14         | 8.48e-15
    Convergence achieved!
    
    


    
![png](output_3_5.png)
    


    
    ============================================================
    SPECTRAL CONVERGENCE ANALYSIS
    ============================================================
    
    λ fixed = 0.8
    N        | Max error       | Convergence rate
    ------------------------------------------
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.98e-01
    2          | 1.37e-01
    3          | 1.20e-02
    4          | 1.01e-04
    5          | 7.16e-09
    6          | 1.39e-16
    Convergence achieved!
    
    6        | 1.29e-04       | —              
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.98e-01
    2          | 1.37e-01
    3          | 1.19e-02
    4          | 9.95e-05
    5          | 6.97e-09
    6          | 7.24e-16
    Convergence achieved!
    
    8        | 7.94e-06       | 4.02
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.98e-01
    2          | 1.37e-01
    3          | 1.19e-02
    4          | 9.95e-05
    5          | 6.96e-09
    6          | 1.30e-15
    Convergence achieved!
    
    10       | 2.35e-07       | 5.08
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.98e-01
    2          | 1.37e-01
    3          | 1.19e-02
    4          | 9.95e-05
    5          | 6.96e-09
    6          | 2.30e-15
    Convergence achieved!
    
    12       | 1.46e-08       | 4.00
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.98e-01
    2          | 1.37e-01
    3          | 1.19e-02
    4          | 9.95e-05
    5          | 6.96e-09
    6          | 2.66e-15
    Convergence achieved!
    
    14       | 8.60e-09       | 0.77
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.91e-01
    2          | 1.35e-01
    3          | 1.17e-02
    4          | 9.79e-05
    5          | 6.85e-09
    6          | 2.02e-15
    Convergence achieved!
    
    15       | 1.32e-08       | -0.62
    


    
![png](output_3_7.png)
    


    
    ============================================================
    COMPARISON CHEBYSHEV vs FINITE DIFFERENCES
    ============================================================
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 4.29e-01
    2          | 5.92e-02
    3          | 1.61e-03
    4          | 1.24e-06
    5          | 7.39e-13
    6          | 9.81e-17
    Convergence achieved!
    
    N=  3 | Cheb Error: 5.31e-02 | FD Error: 1.07e-01
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.37e-01
    2          | 1.19e-01
    3          | 1.01e-02
    4          | 7.93e-05
    5          | 4.94e-09
    6          | 2.85e-16
    Convergence achieved!
    
    N=  5 | Cheb Error: 7.22e-04 | FD Error: 3.26e-02
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.66e-01
    2          | 1.28e-01
    3          | 1.11e-02
    4          | 9.22e-05
    5          | 6.41e-09
    6          | 3.32e-16
    Convergence achieved!
    
    N=  7 | Cheb Error: 3.87e-05 | FD Error: 1.61e-02
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.78e-01
    2          | 1.31e-01
    3          | 1.14e-02
    4          | 9.52e-05
    5          | 6.66e-09
    6          | 2.89e-15
    Convergence achieved!
    
    N=  9 | Cheb Error: 1.23e-06 | FD Error: 9.64e-03
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.85e-01
    2          | 1.33e-01
    3          | 1.16e-02
    4          | 9.66e-05
    5          | 6.75e-09
    6          | 9.95e-16
    Convergence achieved!
    
    N= 11 | Cheb Error: 5.62e-08 | FD Error: 6.42e-03
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.88e-01
    2          | 1.34e-01
    3          | 1.17e-02
    4          | 9.74e-05
    5          | 6.81e-09
    6          | 8.38e-16
    Convergence achieved!
    
    N= 13 | Cheb Error: 7.22e-09 | FD Error: 4.58e-03
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.91e-01
    2          | 1.35e-01
    3          | 1.17e-02
    4          | 9.79e-05
    5          | 6.85e-09
    6          | 2.02e-15
    Convergence achieved!
    
    N= 15 | Cheb Error: 1.32e-08 | FD Error: 3.43e-03
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.92e-01
    2          | 1.35e-01
    3          | 1.18e-02
    4          | 9.82e-05
    5          | 6.87e-09
    6          | 5.64e-15
    Convergence achieved!
    
    N= 17 | Cheb Error: 1.40e-08 | FD Error: 2.67e-03
    
    λ = 0.8000
    Iter       | Residual (L-inf)    
    -----------------------------------
    1          | 5.93e-01
    2          | 1.36e-01
    3          | 1.18e-02
    4          | 9.85e-05
    5          | 6.89e-09
    6          | 1.16e-14
    7          | 3.36e-15
    Convergence achieved!
    
    N= 19 | Cheb Error: 9.12e-09 | FD Error: 2.14e-03
    


    
![png](output_3_9.png)
    



```python

```
