# ph_res_solve_davies.py
import numpy as np
from numba import njit


@njit(cache=True)
def solve_davies_newton(
    log_species_base,   # 1D array: log_k_base + log_comp @ S_T
    z_liq,              # 1D array: liquid species charges (length idx_liq_end)
    davies_multiplier,  # 1D array: Delta(z^2) multipliers (length idx_liq_end)
    idx_liq_end,
    A_davies,
    b_davies,
    I_max=1.0,
    I_bail=50.0,
    max_iters=50,
    tol=1e-11,
):
    """
    Solve G(D) = D - D_calc(I(D)) = 0 for the Davies activity term D using
    safeguarded 1D Newton-bisection with smooth I_eff saturation.

    Returns (davies_term, I_val, converged).
    """
    sqrt_I_max = np.sqrt(I_max)
    D_lo = 0.0
    D_hi = A_davies * sqrt_I_max / (1.0 + sqrt_I_max)
    D = 0.5 * (D_lo + D_hi)

    ln10 = np.log(10.0)

    for _ in range(max_iters):
        I_val = 0.0
        dI_dD = 0.0
        overflow = False

        # Sum only charged liquid species to prevent inf * 0.0 = NaN
        for idx in range(idx_liq_end):
            z = z_liq[idx]
            if z != 0.0:
                log_sp = log_species_base[idx] + davies_multiplier[idx] * D
                if log_sp > 200.0:
                    overflow = True
                    break
                c = 10.0**log_sp
                z2_c = (z * z) * c
                I_val += 0.5 * z2_c
                dI_dD += 0.5 * ln10 * davies_multiplier[idx] * z2_c

        if overflow or not np.isfinite(I_val) or I_val > I_bail:
            return 0.0, I_val, False

        if I_val > 1e-12:
            t_val = np.tanh(I_val / I_max)
            I_eff = I_max * t_val
            sqrt_I = np.sqrt(I_eff)
            D_calc = A_davies * sqrt_I / (1.0 + sqrt_I) - b_davies * I_eff
            dD_dIeff = A_davies / (2.0 * sqrt_I * (1.0 + sqrt_I)**2) - b_davies
            dDcalc_dI = dD_dIeff * (1.0 - t_val * t_val)
        else:
            D_calc = 0.0
            dDcalc_dI = 0.0

        G = D - D_calc
        if abs(G) < tol or (D_hi - D_lo) < 1e-13:
            return D_calc, I_val, True

        # Shrink the guaranteed bracket around the sign change
        if G < 0.0:
            D_lo = D
        else:
            D_hi = D

        # Newton step, falling back to bisection if flat or outside (D_lo, D_hi)
        dG_dD = 1.0 - dDcalc_dI * dI_dD
        if abs(dG_dD) > 1e-12:
            D_new = D - G / dG_dD
        else:
            D_new = 0.5 * (D_lo + D_hi)

        if not (D_lo < D_new < D_hi):
            D_new = 0.5 * (D_lo + D_hi)
        D = D_new

    return 0.0, 0.0, False