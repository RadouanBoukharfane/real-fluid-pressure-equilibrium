"""Viscous-profile model: convergence with the number of steps, and control with Gamma (zero defect expected)."""
import shock_model as M
for T,PR in((230,2.),(230,4.),(120,1.5),(120,2.9814),(120,4.)):
    for g,n in((True,250),(True,500),(True,1000),(True,2000),(False,1000)):print(n,end=' ');M.pred(T,PR,g,n)
