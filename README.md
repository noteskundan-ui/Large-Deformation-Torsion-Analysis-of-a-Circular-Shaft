# Large-Deformation Torsion Analysis of a Circular Shaft

**ME 541 Continuum Mechanics, course project, IIT Guwahati** · Kundan Yadav

A Python solver that models **large-angle (finite) torsion** of a circular shaft from first principles of continuum mechanics. It compares small-strain and finite-strain stress predictions with classical Saint-Venant torsion, and shows where linear theory starts to break down as the twist grows.

## What the solver does

| Step | Quantity |
|---|---|
| Kinematics | Exact torsion deformation map; displacement vector at any material point (r, θ, z) |
| Deformation gradient **F** | Analytical form, cross-checked against a finite-difference approximation (Frobenius-norm error) |
| Strain measures | Jacobian J = det F (volume preservation), right / left Cauchy-Green tensors **C**, **B**, Green-Lagrange strain **E**, infinitesimal strain **ε** |
| Stress (3 models) | **Model 1:** small-strain linear elasticity · **Model 2:** finite-strain St. Venant–Kirchhoff (2nd Piola-Kirchhoff stress pushed forward to Cauchy stress) · **Classical:** Saint-Venant τ = Gαr |
| Torque | Cross-section integration with **3×3 Gauss quadrature**; percentage difference from the classical torque |
| Sweeps | Radial profiles of σ<sub>zθ</sub> and σ<sub>zz</sub>, and a torque-vs-twist curve for α = 0 → 0.5 |

## Key results

- For small twist, all three models agree, which confirms the implementation.
- At high twist angles, the finite-strain model **diverges from linear theory**. It predicts a non-zero axial normal stress σ<sub>zz</sub> (a Poynting-type effect), which classical theory misses.
- Stress results were validated against **ANSYS** finite-element simulations within **5% error**.

## How to run

```bash
pip install numpy matplotlib
python Continuum.py
```

The script asks for the shaft radius and length, twist per unit length α, Young's modulus, Poisson's ratio, and a material point (r, θ, z). It prints all tensors and torques, and saves the plots as PNG files, for example `plot_shear_stress_vs_r.png`.

## Tech
Python · NumPy · Matplotlib · Continuum Mechanics · Finite-Strain Theory · Gauss Quadrature · ANSYS (validation)
