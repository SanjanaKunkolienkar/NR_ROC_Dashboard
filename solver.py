# solver.py
import numpy as np

V_slack = 1.0
P_spec = -2.0
Q_spec = -1.0

def power_mismatch(Vm, Va, G, B):
    P = Vm * V_slack * (G * np.cos(Va) + B * np.sin(Va)) - Vm**2 * G
    Q = Vm * V_slack * (G * np.sin(Va) - B * np.cos(Va)) + Vm**2 * B
    return np.array([P_spec - P, Q_spec - Q])

def jacobian(Vm, Va, G, B):
    dP_dVm = V_slack * (G * np.cos(Va) + B * np.sin(Va)) - 2 * Vm * G
    dP_dVa = -Vm * V_slack * (G * np.sin(Va) - B * np.cos(Va))
    dQ_dVm = V_slack * (G * np.sin(Va) - B * np.cos(Va)) + 2 * Vm * B
    dQ_dVa = Vm * V_slack * (G * np.cos(Va) + B * np.sin(Va))
    return np.array([[dP_dVm, dP_dVa], [dQ_dVm, dQ_dVa]])

def honest_NR_trace(Vm0, Va0, G, B, tol=1e-6, max_iter=20):
    Vm, Va = Vm0, Va0
    trace = [(Vm, Va)]
    for _ in range(max_iter):
        mis = power_mismatch(Vm, Va, G, B)
        if np.linalg.norm(mis) < tol:
            return trace, True
        J = jacobian(Vm, Va, G, B)
        try:
            dx = np.linalg.solve(J, mis)
        except np.linalg.LinAlgError:
            return trace, False
        Vm += dx[0]
        Va += dx[1]
        trace.append((Vm, Va))
    return trace, False
