#!/usr/bin/env python3
"""
ME 541 Course Project - Large Rotation Torsion of a Circular Shaft
Name  : Kundan Yadav
Roll  : 254103108
=============================================================================
Python conversion of improved_mine_cc.m
"""

import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------
#  SECTION 1: INPUT PARAMETERS
# -----------------------------------------------------------------------
print('============================================================\n')

R   = float(input('Enter the radius of shaft (a): '))
L   = float(input('Enter the length of shaft (L): '))
a   = float(input('Enter twist per unit length α (e.g. 0.01, 0.1, 0.5): '))
YM  = float(input("Enter Young's modulus E (e.g. 200e9 for steel): "))
nu  = float(input('Enter Poisson\'s ratio ν (e.g. 0.3): '))

# --- Material point selection ---
r_pt     = float(input('Enter radial coord of material point (r < R): '))
theta_pt = float(input('Enter θ for material point (radians, e.g. pi/4): '))
l_pt     = float(input('Enter z-coordinate of material point (z < L): '))

print('\n--- Inputs Recorded ---')
print(f'R={R:.4f}  L={L:.4f}  α={a:.4f}  E={YM:.4e}  ν={nu:.4f}')
print(f'Material point: (r={r_pt:.4f}, θ={theta_pt:.4f}, z={l_pt:.4f})\n')

# -----------------------------------------------------------------------
#  SECTION 2: LAME PARAMETERS
# -----------------------------------------------------------------------
lam = (YM * nu) / ((1 + nu) * (1 - 2 * nu))
mu  = YM / (2 * (1 + nu))
G   = mu  # Shear modulus

print('Lamé Parameters:')
print(f'  λ = {lam:.6e}')
print(f'  μ = G = {mu:.6e}\n')

# -----------------------------------------------------------------------
#  SECTION 3: KINEMATICS AT MATERIAL POINT
# -----------------------------------------------------------------------
# Reference (Cartesian)
X = r_pt * np.cos(theta_pt)
Y = r_pt * np.sin(theta_pt)
Z = l_pt

print('--- Reference Configuration (Cartesian) ---')
print(f'  X = {X:.6f},  Y = {Y:.6f},  Z = {Z:.6f}\n')

# Current configuration (deformation map)
x = X * np.cos(a * Z) - Y * np.sin(a * Z)
y = X * np.sin(a * Z) + Y * np.cos(a * Z)
z = Z

print('--- Current Configuration (Cartesian) ---')
print(f'  x = {x:.6f},  y = {y:.6f},  z = {z:.6f}\n')

# Displacement
u_x = x - X
u_y = y - Y
u_z = z - Z
print('--- Displacement Vector ---')
print(f'  ux = {u_x:.6f},  uy = {u_y:.6f},  uz = {u_z:.6f}\n')

# -----------------------------------------------------------------------
#  SECTION 4: DEFORMATION GRADIENT (Numerical + Analytical)
# -----------------------------------------------------------------------
def deform(Xp, Yp, Zp):
    return np.array([
        Xp * np.cos(a * Zp) - Yp * np.sin(a * Zp),
        Xp * np.sin(a * Zp) + Yp * np.cos(a * Zp),
        Zp
    ])

h = 1e-6
x0 = deform(X, Y, Z)
F_num = np.column_stack([
    (deform(X + h, Y, Z) - x0) / h,
    (deform(X, Y + h, Z) - x0) / h,
    (deform(X, Y, Z + h) - x0) / h
])

# Analytical
F_exact = np.array([
    [np.cos(a * Z), -np.sin(a * Z), -a * y],
    [np.sin(a * Z),  np.cos(a * Z),  a * x],
    [0,              0,              1    ]
])

print('--- Deformation Gradient (Numerical) ---')
print(F_num)
print('--- Deformation Gradient (Analytical) ---')
print(F_exact)

err_F = np.linalg.norm(F_num - F_exact, 'fro')
print(f'Frobenius norm of error |F_num - F_exact| = {err_F:.2e}\n')

# -----------------------------------------------------------------------
#  SECTION 5: KINEMATIC QUANTITIES
# -----------------------------------------------------------------------
J   = np.linalg.det(F_exact)
C   = F_exact.T @ F_exact       # Right Cauchy-Green
B   = F_exact @ F_exact.T       # Left  Cauchy-Green
E   = 0.5 * (C - np.eye(3))     # Green-Lagrange strain
GD  = F_exact - np.eye(3)       # Displacement gradient grad(u)
eps = 0.5 * (GD + GD.T)         # Infinitesimal strain

print('--- Jacobian ---')
print(f'  J = det(F) = {J:.6f}  (J=1 means isochoric / volume-preserving)\n')

print('--- Right Cauchy-Green Tensor C = F^T F ---')
print(C)
print('--- Left  Cauchy-Green Tensor B = F F^T ---')
print(B)
print('--- Green-Lagrange Strain E ---')
print(E)
print('--- Infinitesimal Strain ε ---')
print(eps)

# -----------------------------------------------------------------------
#  SECTION 6: STRESS COMPUTATION
# -----------------------------------------------------------------------
# Direction vectors at material point
e_theta = np.array([-np.sin(theta_pt), np.cos(theta_pt), 0])
e_z     = np.array([0, 0, 1])

# -- Model 1: Small-strain linear elasticity --
sigma1 = lam * np.trace(eps) * np.eye(3) + 2 * mu * eps
szth1  = e_z @ sigma1 @ e_theta
szz1   = sigma1[2, 2]

print('--- Model 1: Small-Strain Cauchy Stress σ ---')
print(sigma1)
print(f'  Torsional shear  σ_zθ = {szth1:.6e}')
print(f'  Axial normal     σ_zz = {szz1:.6e}\n')

# -- Model 2: Finite-strain (2nd P-K pushed forward) --
S      = lam * np.trace(E) * np.eye(3) + 2 * mu * E
sigma2 = (1 / J) * F_exact @ S @ F_exact.T
szth2  = e_z @ sigma2 @ e_theta
szz2   = sigma2[2, 2]

print('--- Model 2: Finite-Strain 2nd P-K Stress S ---')
print(S)
print('--- Model 2: Cauchy Stress σ (pushed forward) ---')
print(sigma2)
print(f'  Torsional shear  σ_zθ = {szth2:.6e}')
print(f'  Axial normal     σ_zz = {szz2:.6e}\n')

# -----------------------------------------------------------------------
#  SECTION 7: TORQUE VIA GAUSS QUADRATURE (cross-section at z = l_pt)
# -----------------------------------------------------------------------
print('--- Gauss Quadrature Torque Integration ---')

gp = [-np.sqrt(3 / 5), 0, np.sqrt(3 / 5)]
w  = [5 / 9, 8 / 9, 5 / 9]

T1 = 0.0
T2 = 0.0

for i in range(3):
    for j in range(3):
        r_g  = (R / 2) * (gp[i] + 1)
        th_g = np.pi * (gp[j] + 1)

        Xg = r_g * np.cos(th_g)
        Yg = r_g * np.sin(th_g)
        Zg = l_pt
        xg = Xg * np.cos(a * Zg) - Yg * np.sin(a * Zg)
        yg = Xg * np.sin(a * Zg) + Yg * np.cos(a * Zg)

        Fg = np.array([
            [np.cos(a * Zg), -np.sin(a * Zg), -a * yg],
            [np.sin(a * Zg),  np.cos(a * Zg),  a * xg],
            [0,               0,               1     ]
        ])
        Jg = np.linalg.det(Fg)

        GDg  = Fg - np.eye(3)
        epsg = 0.5 * (GDg + GDg.T)
        Cg   = Fg.T @ Fg
        Eg   = 0.5 * (Cg - np.eye(3))

        s1g = lam * np.trace(epsg) * np.eye(3) + 2 * mu * epsg
        Sg  = lam * np.trace(Eg) * np.eye(3)   + 2 * mu * Eg
        s2g = (1 / Jg) * Fg @ Sg @ Fg.T

        e_th_g = np.array([-np.sin(th_g), np.cos(th_g), 0])
        e_zz   = np.array([0, 0, 1])

        szth1g = e_zz @ s1g @ e_th_g
        szth2g = e_zz @ s2g @ e_th_g

        Jac = (R / 2) * np.pi
        T1 += w[i] * w[j] * r_g**2 * szth1g * Jac
        T2 += w[i] * w[j] * r_g**2 * szth2g * Jac

print(f'  Torque T (Model 1 - Small Strain)  = {T1:.6e}')
print(f'  Torque T (Model 2 - Finite Strain) = {T2:.6e}\n')

# -----------------------------------------------------------------------
#  SECTION 8: CLASSICAL TORSION (Saint-Venant)
# -----------------------------------------------------------------------
Jp    = 0.5 * np.pi * R**4
tau_r = G * a * r_pt
T_c   = G * Jp * a

print('--- Classical (Saint-Venant) Torsion ---')
print(f'  G  = {G:.6e}')
print(f'  Jp = {Jp:.6e}')
print(f'  τ(r) at r=r_pt = {tau_r:.6e}')
print(f'  Torque T_classical = {T_c:.6e}\n')

# -----------------------------------------------------------------------
#  SECTION 9: PERCENT DIFFERENCES
# -----------------------------------------------------------------------
pc1 = abs((T1 - T_c) / T_c) * 100
pc2 = abs((T2 - T_c) / T_c) * 100

print('--- Torque Comparison ---')
print(f'  {"T classical:":<40} {T_c:.6e}')
print(f'  {"T Model 1 (small strain):":<40} {T1:.6e}  ({pc1:.2f} % diff vs classical)')
print(f'  {"T Model 2 (finite strain):":<40} {T2:.6e}  ({pc2:.2f} % diff vs classical)')
print()

# -----------------------------------------------------------------------
#  SECTION 10: RADIAL STRESS PROFILES (for comparison with FEM)
# -----------------------------------------------------------------------
print('--- Generating radial stress profiles (σ_zθ and σ_zz vs r) ---')

Nr     = 50
r_vec  = np.linspace(0, R, Nr)
theta0 = theta_pt
Z0     = l_pt

szth1_r = np.zeros(Nr)
szth2_r = np.zeros(Nr)
szz1_r  = np.zeros(Nr)
szz2_r  = np.zeros(Nr)
tau_cl  = np.zeros(Nr)

for k in range(Nr):
    rv = r_vec[k]
    Xv = rv * np.cos(theta0)
    Yv = rv * np.sin(theta0)
    Zv = Z0
    xv = Xv * np.cos(a * Zv) - Yv * np.sin(a * Zv)
    yv = Xv * np.sin(a * Zv) + Yv * np.cos(a * Zv)

    Fv = np.array([
        [np.cos(a * Zv), -np.sin(a * Zv), -a * yv],
        [np.sin(a * Zv),  np.cos(a * Zv),  a * xv],
        [0,               0,               1     ]
    ])
    Jv = np.linalg.det(Fv)

    GDv  = Fv - np.eye(3)
    epsv = 0.5 * (GDv + GDv.T)
    Cv   = Fv.T @ Fv
    Ev   = 0.5 * (Cv - np.eye(3))

    s1v = lam * np.trace(epsv) * np.eye(3) + 2 * mu * epsv
    Sv  = lam * np.trace(Ev) * np.eye(3)   + 2 * mu * Ev
    s2v = (1 / Jv) * Fv @ Sv @ Fv.T

    e_tv = np.array([-np.sin(theta0), np.cos(theta0), 0])
    ezz  = np.array([0, 0, 1])

    szth1_r[k] = ezz @ s1v @ e_tv
    szth2_r[k] = ezz @ s2v @ e_tv
    szz1_r[k]  = s1v[2, 2]
    szz2_r[k]  = s2v[2, 2]
    tau_cl[k]  = G * a * rv

# -----------------------------------------------------------------------
#  SECTION 11: TORQUE vs TWIST CURVE
# -----------------------------------------------------------------------
alpha_vec = np.linspace(0, 0.5, 30)
T1_vec = np.zeros_like(alpha_vec)
T2_vec = np.zeros_like(alpha_vec)
Tc_vec = np.zeros_like(alpha_vec)

for ia, av in enumerate(alpha_vec):
    T1v = 0.0
    T2v = 0.0
    for i in range(3):
        for j in range(3):
            r_g  = (R / 2) * (gp[i] + 1)
            th_g = np.pi * (gp[j] + 1)
            Xg = r_g * np.cos(th_g)
            Yg = r_g * np.sin(th_g)
            Zg = l_pt
            xg = Xg * np.cos(av * Zg) - Yg * np.sin(av * Zg)
            yg = Xg * np.sin(av * Zg) + Yg * np.cos(av * Zg)
            Fg = np.array([
                [np.cos(av * Zg), -np.sin(av * Zg), -av * yg],
                [np.sin(av * Zg),  np.cos(av * Zg),  av * xg],
                [0,                0,                1      ]
            ])
            Jg  = np.linalg.det(Fg)
            GDg = Fg - np.eye(3)
            epsg = 0.5 * (GDg + GDg.T)
            Cg  = Fg.T @ Fg
            Eg  = 0.5 * (Cg - np.eye(3))
            s1g = lam * np.trace(epsg) * np.eye(3) + 2 * mu * epsg
            Sg  = lam * np.trace(Eg) * np.eye(3)   + 2 * mu * Eg
            s2g = (1 / Jg) * Fg @ Sg @ Fg.T
            eth = np.array([-np.sin(th_g), np.cos(th_g), 0])
            ez2 = np.array([0, 0, 1])
            T1v += w[i] * w[j] * r_g**2 * (ez2 @ s1g @ eth) * (R / 2) * np.pi
            T2v += w[i] * w[j] * r_g**2 * (ez2 @ s2g @ eth) * (R / 2) * np.pi
    T1_vec[ia] = T1v
    T2_vec[ia] = T2v
    Tc_vec[ia] = G * (0.5 * np.pi * R**4) * av

# -----------------------------------------------------------------------
#  SECTION 12: PLOTS
# -----------------------------------------------------------------------
plt.figure('Torsional Shear Stress vs Radius')
plt.plot(r_vec, szth1_r, 'b-',  linewidth=1.8, label='Model 1 (Small strain)')
plt.plot(r_vec, szth2_r, 'r--', linewidth=1.8, label='Model 2 (Finite strain)')
plt.plot(r_vec, tau_cl,  'k:',  linewidth=1.8, label=r'Classical $\tau = G\alpha r$')
plt.xlabel('r (m)')
plt.ylabel(r'$\sigma_{z\theta}$ (Pa)')
plt.title(rf'Torsional Shear Stress vs Radius  ($\alpha$={a:.3f})')
plt.legend(loc='upper left')
plt.grid(True)
plt.savefig('plot_shear_stress_vs_r.png')

plt.figure('Axial Normal Stress vs Radius')
plt.plot(r_vec, szz1_r, 'b-',  linewidth=1.8, label='Model 1 (Small strain)')
plt.plot(r_vec, szz2_r, 'r--', linewidth=1.8, label='Model 2 (Finite strain)')
plt.axhline(0, color='k', linestyle=':', linewidth=1.2, label=r'Classical $\sigma_{zz}=0$')
plt.xlabel('r (m)')
plt.ylabel(r'$\sigma_{zz}$ (Pa)')
plt.title(rf'Axial Normal Stress vs Radius  ($\alpha$={a:.3f})')
plt.legend(loc='best')
plt.grid(True)
plt.savefig('plot_axial_stress_vs_r.png')

plt.figure('Torque vs Twist')
plt.plot(alpha_vec, T1_vec, 'b-',  linewidth=1.8, label='Model 1 (Small strain)')
plt.plot(alpha_vec, T2_vec, 'r--', linewidth=1.8, label='Model 2 (Finite strain)')
plt.plot(alpha_vec, Tc_vec, 'k:',  linewidth=1.8, label=r'Classical $T = GJ_p\alpha$')
plt.xlabel(r'$\alpha$ (rad/m)')
plt.ylabel('Torque T (N·m)')
plt.title('Torque vs Twist per Unit Length')
plt.legend(loc='upper left')
plt.grid(True)
plt.savefig('plot_torque_vs_twist.png')

print('\nAll plots saved as PNG files.')

# -----------------------------------------------------------------------
#  SECTION 13: SUMMARY TABLE (for Report)
# -----------------------------------------------------------------------
print('\n============================================================')
print('                     SUMMARY TABLE')
print('============================================================')
print(f'{"Quantity":<35}  {"Model 1":>15}  {"Model 2":>15}  {"Classical":>15}')
print(f'{"σ_zθ at material point (Pa)":<35}  {szth1:15.4e}  {szth2:15.4e}  {tau_r:15.4e}')
print(f'{"σ_zz at material point (Pa)":<35}  {szz1:15.4e}  {szz2:15.4e}  {"N/A":>15}')
print(f'{"Torque T (N·m)":<35}  {T1:15.4e}  {T2:15.4e}  {T_c:15.4e}')
print(f'{"J = det(F)":<35}  {J:15.4f}  {J:15.4f}  {"1.000":>15}')
print('============================================================\n')

print('Code execution complete.')
