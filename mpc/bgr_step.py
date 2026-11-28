# -*- coding: utf-8 -*-

import numpy as np

from mpc_config import BGR_PARAMS

DEFAULT_PARAMS = BGR_PARAMS

def bgr_step(S_g, S_s, R, G, W, params, t_day, ET_value=None):

    S_g, S_s, R, G, W, t_day = np.broadcast_arrays(
        np.asarray(S_g, dtype=float),
        np.asarray(S_s, dtype=float),
        np.asarray(R, dtype=float),
        np.asarray(G, dtype=float),
        np.asarray(W, dtype=float),
        np.asarray(t_day, dtype=float),
    )

    L = params['L']
    S_g_max = (params['theta_f'] - params['theta_w']) * params['h']
    S_s_max = params['S_s_max']
    alpha = params['alpha']
    A = params['A']
    B = params['B']
    T_p = params['T_p']
    P_max = A + B

    P_irr = params.get('P_irr', P_max)

    if ET_value is None:
        ET = np.full_like(S_g, params['ET'], dtype=float)
    else:
        ET = np.broadcast_to(np.asarray(ET_value, dtype=float),
                             S_g.shape).astype(float, copy=True)

    P_eff = np.maximum(0.0, R - L)

    S_g_wet = S_g + P_eff
    I_s = np.maximum(0.0, S_g_wet - S_g_max)
    S_g_wet = S_g_wet - I_s

    ET_g = np.minimum(ET, S_g_wet)
    S_g_next = S_g_wet - ET_g

    ET_s_avail = np.maximum(0.0, ET - ET_g)
    ET_s = np.minimum(ET_s_avail, S_s + I_s)

    I_r = np.maximum(0.0, ET - ET_g - ET_s)
    V = S_s + I_s - ET_s

    G_act = np.minimum(G, V)

    is_wet = P_eff > 0
    W_act = np.where(is_wet, 0.0, np.minimum(W, V - G_act))
    O = np.where(is_wet, np.maximum(0.0, V - G_act - S_s_max), 0.0)

    S_s_next = V - G_act - W_act - O
    S_g_next = np.clip(S_g_next, 0.0, S_g_max)
    S_s_next = np.clip(S_s_next, 0.0, S_s_max)

    P_t = A * np.sin(2.0 * np.pi * t_day / T_p) + B
    B_t = P_t * G_act - P_irr * I_r - alpha * P_max * O

    diag = {
        'P_eff': P_eff,
        'I_s': I_s,
        'S_g_wet': S_g_wet,
        'ET_g': ET_g,
        'ET_s': ET_s,
        'I_r': I_r,
        'V': V,
        'G_act': G_act,
        'W_act': W_act,
        'O': O,
        'P_t': P_t,
        'P_max': P_max,
        'P_irr': P_irr,
        'B_t': B_t,
        'ET_used': ET,
        'is_wet': is_wet,
    }
    return S_g_next, S_s_next, diag
