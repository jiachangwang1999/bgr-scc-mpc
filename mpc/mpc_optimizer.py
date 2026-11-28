# -*- coding: utf-8 -*-

import os

import numpy as np
from bgr_step import bgr_step
import mpc_config as CFG

_TIEBREAK_MODE = os.environ.get("MPC_TIEBREAK", "").strip().lower()
if not _TIEBREAK_MODE:
    _TIEBREAK_MODE = str(getattr(CFG, "TIEBREAK", "last")).strip().lower()
_TIEBREAK_LAST = _TIEBREAK_MODE in ("last", "max")
_TIEBREAK_MINPOS = _TIEBREAK_MODE in ("minpos", "min_pos", "pos")
_TIEBREAK_ON = _TIEBREAK_LAST or _TIEBREAK_MINPOS
_TIEBREAK_TOL = float(os.environ.get("MPC_TIEBREAK_TOL",
                                     getattr(CFG, "TIEBREAK_TOL", 1e-6)))

def _pick_policy(E_2d, Ws):

    if not _TIEBREAK_ON:
        return E_2d.argmax(axis=1)
    E = np.asarray(E_2d, dtype=float)
    Ws = np.asarray(Ws, dtype=float)
    mx = E.max(axis=1, keepdims=True)
    tol = _TIEBREAK_TOL * np.maximum(1.0, np.abs(mx))
    tie = E >= (mx - tol)
    if _TIEBREAK_LAST:
        Wt = np.where(tie, Ws[None, :], -np.inf)
        target = Wt.max(axis=1, keepdims=True)
        return np.argmax(tie & (Ws[None, :] >= target - 1e-9), axis=1).astype(int)
    Wt = np.where(tie & (Ws[None, :] > 1e-9), Ws[None, :], np.inf)
    target = Wt.min(axis=1, keepdims=True)
    has_pos = np.isfinite(target[:, 0])
    sel = (tie & (Ws[None, :] > 1e-9) & np.isfinite(target)
           & (Ws[None, :] >= target - 1e-9))
    out = np.argmax(sel, axis=1).astype(int)
    if not has_pos.all():
        out = np.where(has_pos, out, np.argmax(tie, axis=1))
    return out.astype(int)

def _pick_row(E_row, Ws):

    return int(_pick_policy(np.asarray(E_row, dtype=float)[None, :], Ws)[0])

S_GRID = np.linspace(0.0, CFG.S_S_MAX, int(CFG.DP_S_GRID_N))

def action_grid(params, delta_G=None, delta_W=None):

    if delta_G is None:
        delta_G = params.get('delta_G', 1.0)
    if delta_W is None:
        delta_W = params.get('delta_W', 10.0)
    G_grid = np.arange(0, params['G_max'] + 1e-9, delta_G)
    W_grid = np.arange(0, params['W_max'] + 1e-9, delta_W)
    Gs = np.repeat(G_grid, len(W_grid))
    Ws = np.tile(W_grid, len(G_grid))
    return Gs, Ws

def _dp_layer(S_g0, S_s_in, R_nodes, w_nodes, Gs, Ws, params, t_day,
              ET_val, V_next=None):

    S_s_b = np.asarray(S_s_in, dtype=float)[:, None, None]   # (nS,1,1)
    G_b = np.asarray(Gs, dtype=float)[None, :, None]         # (1,nA,1)
    W_b = np.asarray(Ws, dtype=float)[None, :, None]
    R_b = np.asarray(R_nodes, dtype=float)[None, None, :]     # (1,1,nQ)

    _Sg_next, Ss_next, diag = bgr_step(
        S_g0, S_s_b, R_b, G_b, W_b, params, t_day, ET_value=ET_val)

    w = np.asarray(w_nodes, dtype=float)[None, None, :]
    E_B = (diag['B_t'] * w).sum(axis=2)                      # (nS,nA)
    if V_next is None:
        E = E_B
    else:
        cont = np.interp(np.asarray(Ss_next).ravel(),
                         S_GRID, np.asarray(V_next, dtype=float)
                         ).reshape(np.shape(Ss_next))
        E = E_B + (cont * w).sum(axis=2)
    return E.max(axis=1), E, E_B, Ss_next, diag

def backward_dp(S_g0, S_s0, nodes, params, t_day_start, lead_days=4,
                ET_seq=None, ET_terminal=None, S_g_seq=None,
                terminal=None, terminal_price=None,
                delta_G=None, delta_W=None, day_offsets=None, verbose=False):

    terminal = CFG.DP_TERMINAL if terminal is None else terminal

    if len(nodes) != lead_days:
        raise ValueError(f"nodes must have length {lead_days}, got {len(nodes)}")
    if day_offsets is None:
        day_offsets = list(range(lead_days))
    else:
        day_offsets = [int(x) for x in day_offsets]
        if len(day_offsets) != lead_days:
            raise ValueError(f"day_offsets must have length {lead_days}, "
                             f"got {len(day_offsets)}")
        if day_offsets[0] != 0:
            raise ValueError(f"day_offsets[0] must be 0, got {day_offsets[0]}")
    if ET_seq is None:
        ET_seq = np.full(lead_days, params['ET'], dtype=float)
    else:
        ET_seq = np.asarray(ET_seq, dtype=float)
        if ET_seq.shape != (lead_days,):
            raise ValueError(f"ET_seq must have shape ({lead_days},), got {ET_seq.shape}")
    if ET_terminal is None:
        ET_terminal = float(ET_seq[-1])

    if S_g_seq is None:
        S_g_seq = np.empty(lead_days + 1, dtype=float)
        S_g_seq[0] = float(S_g0)
        for k in range(lead_days):
            Rk, wk = nodes[k]
            R_bar = float((np.asarray(Rk, dtype=float)
                           * np.asarray(wk, dtype=float)).sum())
            sg_nxt = bgr_step(S_g_seq[k], 0.0, R_bar, 0.0, 0.0, params,
                              t_day_start + day_offsets[k],
                              ET_value=float(ET_seq[k]))[0]
            S_g_seq[k + 1] = float(np.asarray(sg_nxt))
    else:
        S_g_seq = np.asarray(S_g_seq, dtype=float)
        if S_g_seq.shape != (lead_days + 1,):
            raise ValueError(
                f"S_g_seq must have shape ({lead_days + 1},), got {S_g_seq.shape}")

    Gs, Ws = action_grid(params, delta_G, delta_W)
    nS = len(S_GRID)

    if terminal == "none":
        V_next = np.zeros(nS)
        _price = 0.0
    elif terminal == "min_price":
        _price = (float(terminal_price) if terminal_price is not None
                  else float(params['B'] - params['A']))
        V_next = _price * S_GRID
    elif terminal == "ramp":

        _top = (float(terminal_price) if terminal_price is not None
                else float(params.get('P_irr', params['A'] + params['B'])))
        _smax = float(params['S_s_max'])
        V_next = _top * (S_GRID - S_GRID ** 2 / (2.0 * _smax))
        _price = _top
    elif terminal == "ramp_sale":

        _top = float(params.get('P_irr', params['A'] + params['B']))
        _smax = float(params['S_s_max'])
        _t_last = int(t_day_start) + int(day_offsets[-1])
        _bot = float(params['A'] * np.sin(2.0 * np.pi * _t_last / params['T_p'])
                     + params['B'])
        if _bot > _top:
            _bot = _top
        V_next = _top * S_GRID + (_bot - _top) * S_GRID ** 2 / (2.0 * _smax)
        _price = _top
    else:
        raise ValueError(f"unknown terminal: {terminal!r}"
                         f" (expected 'min_price' / 'none' / 'ramp' / 'ramp_sale')")

    # ---------------- V_{H-1} ... V_1 ----------------
    layers = {}
    for k in range(lead_days - 1, 0, -1):
        R_k, w_k = nodes[k]
        V_next, E_k, _, _, _ = _dp_layer(
            S_g_seq[k], S_GRID, R_k, w_k, Gs, Ws, params,
            t_day_start + day_offsets[k],
            float(ET_seq[k]), V_next)
        layers[k] = {"V": V_next, "E": E_k,
                     "policy": _pick_policy(E_k, Ws),
                     "n_nodes": len(R_k)}
    V1 = V_next                                     # = V_1

    R_0, w_0 = nodes[0]
    _, E_0, E_B0, _, _ = _dp_layer(
        S_g_seq[0], np.array([S_s0], dtype=float), R_0, w_0, Gs, Ws, params,
        t_day_start + day_offsets[0], float(ET_seq[0]), V1)
    E0 = E_0[0]                                     # (nA,)
    best = _pick_row(E0, Ws)

    dV1 = np.gradient(V1, S_GRID)
    dv1_at_s0 = float(np.interp(S_s0, S_GRID, dV1))
    if verbose:
        pass

    return {
        'G_0': float(Gs[best]),
        'W_0': float(Ws[best]),
        'expected_J': float(E0[best]),
        'expected_J_B': float(E_B0[0, best]),

        'dV1_dSs': dv1_at_s0,
        'V_1_at_s0': float(np.interp(S_s0, S_GRID, V1)),
        'terminal': terminal,
        'terminal_price': float(_price),
        'n_nodes': [len(n[0]) for n in nodes],
        'n_actions': len(Gs),
        'best_idx': best,
        'action_values': E0,
        'actions_G': Gs,
        'actions_W': Ws,
        'S_g_seq': S_g_seq,
        'dv1_grid': dV1,
        'V1_grid': V1,
    }

def terminal_value_lambda(params, t_last):

    tv = params.get("terminal_water_value", 0.0)
    if tv is None:
        return 0.0
    if isinstance(tv, str):
        if tv != "price":
            raise ValueError(
                f"unknown terminal_water_value: {tv!r} (must be 'price' or a number)")
        return float(params["A"] * np.sin(2.0 * np.pi * t_last / params["T_p"])
                     + params["B"])
    return float(tv)

def mpc_optimize_one_step(S_g0, S_s0, rain_forecast, params, t_day_start,
                          lead_days=4,
                          delta_G=None, delta_W=None,
                          ET_forecast=None,
                          verbose=False):

    L = params['L']
    G_max = params['G_max']
    W_max = params['W_max']

    if delta_G is None:
        delta_G = params.get('delta_G', 1.0)
    if delta_W is None:
        delta_W = params.get('delta_W', 10.0)

    G_grid = np.arange(0, G_max + 1e-9, delta_G)
    W_grid = np.arange(0, W_max + 1e-9, delta_W)

    rain_forecast = np.asarray(rain_forecast, dtype=np.float32)
    if rain_forecast.ndim == 1:
        rain_forecast = rain_forecast[:, None]
    M = rain_forecast.shape[1]

    if ET_forecast is None:
        ET_arr = None
    else:
        ET_arr = np.asarray(ET_forecast, dtype=np.float32)
        assert ET_arr.shape == (lead_days,), \
            f"ET_forecast must have shape ({lead_days},), got {ET_arr.shape}"

    rf_mean = rain_forecast.mean(axis=1)
    wet_flags = rf_mean > L

    valid_pairs = []
    for k in range(lead_days):
        if wet_flags[k]:
            W_k = np.array([0.0])
        else:
            W_k = W_grid
        G_mesh, W_mesh = np.meshgrid(G_grid, W_k, indexing='ij')
        valid_pairs.append(np.column_stack([G_mesh.flatten(), W_mesh.flatten()]))

    n_options = [len(p) for p in valid_pairs]
    total_combos = int(np.prod(n_options))
    total_states = total_combos * M

    if verbose:
        print(f"  lead_days={lead_days}, M={M}")

    if total_states > 5e8:
        raise ValueError(
            f"enumeration too large: {total_states:,}. "
            f"Increase delta_G / delta_W, or reduce lead_days."
        )

    # ============================================================

    # ============================================================
    pairs_0 = valid_pairs[0]
    n_0 = len(pairs_0)

    S_g = np.full((n_0, M), S_g0, dtype=np.float32)
    S_s = np.full((n_0, M), S_s0, dtype=np.float32)

    G_0 = pairs_0[:, 0][:, None]       # (n_0, 1)
    W_0 = pairs_0[:, 1][:, None]
    R_0 = np.broadcast_to(rain_forecast[0], (n_0, M)).astype(np.float32)
    t_0 = np.full((n_0, M), t_day_start, dtype=np.float32)

    ET_0 = None if ET_arr is None else ET_arr[0]

    S_g, S_s, diag = bgr_step(S_g, S_s, R_0, G_0, W_0, params, t_0,
                              ET_value=ET_0)
    cum_B = diag['B_t'].astype(np.float32)

    # ============================================================

    # ============================================================
    for k in range(1, lead_days):
        pairs_k = valid_pairs[k]
        n_k = len(pairs_k)
        n_prev = S_g.shape[0]

        S_g_ext = np.repeat(S_g, n_k, axis=0)
        S_s_ext = np.repeat(S_s, n_k, axis=0)
        cum_B_ext = np.repeat(cum_B, n_k, axis=0)

        G_k = np.tile(pairs_k[:, 0], n_prev)[:, None]
        W_k = np.tile(pairs_k[:, 1], n_prev)[:, None]

        R_k = np.broadcast_to(rain_forecast[k],
                              (n_prev * n_k, M)).astype(np.float32)
        t_k = np.full((n_prev * n_k, M), t_day_start + k, dtype=np.float32)

        ET_k = None if ET_arr is None else ET_arr[k]

        S_g, S_s, diag = bgr_step(S_g_ext, S_s_ext, R_k, G_k, W_k, params, t_k,
                                  ET_value=ET_k)
        cum_B = cum_B_ext + diag['B_t'].astype(np.float32)

    # ============================================================

    # ============================================================

    expected_J_B = cum_B.mean(axis=1)         # (n_total,)

    lambda_t = terminal_value_lambda(params, t_day_start + lead_days - 1)
    if lambda_t != 0.0:
        expected_J = expected_J_B + lambda_t * S_s.mean(axis=1)
    else:
        expected_J = expected_J_B

    best_idx = int(np.argmax(expected_J))
    best_J = float(expected_J[best_idx])

    best_indices = []
    remaining = best_idx
    for k in range(lead_days - 1, -1, -1):
        n_k = n_options[k]
        idx_k = remaining % n_k
        remaining = remaining // n_k
        best_indices.append(idx_k)
    best_indices = best_indices[::-1]

    full_seq = []
    for k in range(lead_days):
        idx_k = best_indices[k]
        G_k_opt = float(valid_pairs[k][idx_k, 0])
        W_k_opt = float(valid_pairs[k][idx_k, 1])
        full_seq.append((G_k_opt, W_k_opt))

    return {
        'G_0': full_seq[0][0],
        'W_0': full_seq[0][1],
        'expected_J': best_J,
        'expected_J_B': float(expected_J_B[best_idx]),
        'lambda_t': float(lambda_t),
        'S_s_end': float(S_s[best_idx].mean()),
        'full_sequence': full_seq,
        'n_options': n_options,
        'total_combos': total_combos,
    }
