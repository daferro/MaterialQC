# ============================================== #
#  Práctica 3 · La molécula H2+ y el método      #
#  variacional lineal (CLOA)                      #
# ============================================== #
# Unidades atómicas en todo el módulo (distancias en a0, energías en Eh).
# Los protones están en z = -R/2 (A) y z = +R/2 (B).
from   functools         import lru_cache
import numpy             as np
import matplotlib.pyplot as plt
from   scipy.linalg      import eigh
from   scipy.optimize    import minimize_scalar, minimize

import qc_general as qg
from   qc_constants import HARTREE_EV, a_0

C = qg.COLORES
BOHR_A = a_0*1e10

# Referencia de núcleos fijos (Fernández y Garcia, 2021): mínimo de la curva
R_REF, U_REF = 1.997193319969992, -0.602634619106540
# Energía exacta a R = 2.0 a0 (energía electrónica -1.1026342 Eh + 1/R)
U_EXACTA_R2 = -1.1026342144949 + 0.5


def u_exacta(R):
    """Energía exacta disponible solo para R = 2 a0 (None en otro caso)."""
    return U_EXACTA_R2 if abs(R-2.0) < 1e-9 else None


# ============================================= #
#        Resolución del problema secular         #
# ============================================= #
def resolver_secular(H, S, umbral=1e-8):
    """H c = W S c ; elimina combinaciones casi linealmente dependientes."""
    s, V = eigh(S)
    keep = s > umbral*s[-1]
    if np.all(keep):
        W, c = eigh(H, S)
    else:
        X = V[:, keep]/np.sqrt(s[keep])
        W, Q = eigh(X.T@H@X)
        c = X@Q
    for k in range(c.shape[1]):
        if c[np.argmax(np.abs(c[:, k])), k] < 0: c[:, k] *= -1
    return W, c, s, int(np.sum(keep))


# ============================================= #
#   1. Base mínima: integrales analíticas        #
# ============================================= #
def base_minima(R, zeta=1.0):
    """Dos 1s (exponente zeta) centrados en los núcleos; integrales analíticas."""
    p   = zeta*R
    Sab = np.exp(-p)*(1+p+p*p/3)
    J   = (np.expm1(-2*p) + p*np.exp(-2*p))/R          # <1sA|-1/rB|1sA>
    K   = -zeta*np.exp(-p)*(1+p)                       # <1sA|-1/rA|1sB>
    S   = np.array([[1, Sab], [Sab, 1]])
    T   = np.array([[zeta**2/2, -zeta**2*Sab/2 - zeta*K], [-zeta**2*Sab/2 - zeta*K, zeta**2/2]])
    V   = np.array([[-zeta + J, 2*K], [2*K, -zeta + J]])
    H   = T + V + S/R
    W, c, s, rango = resolver_secular(H, S)
    return dict(R=R, zeta=zeta, S=S, T=T, V=V, H=H, W=W, c=c, J=J, K=K)


def autocomprobacion_integrales():
    b = base_minima(2.0, 1.0)
    qg.autocomprobacion("Autocomprobación 1 · Base mínima a R = 2 a₀ (ζ = 1)", [
        dict(clave="S_R2", texto="Integral de solapamiento $S_{AB}$", valor=b["S"][0, 1], atol=0.002,
             pista="S = e^{−R}(1 + R + R²/3)."),
        dict(clave="HAA_R2", texto="$H_{AA}$", valor=b["H"][0, 0], unidades="Eₕ", atol=0.002,
             pista="H_AA = −1/2 + J + 1/R, con J = −1/R + e^{−2R}(1 + 1/R)."),
        dict(clave="HAB_R2", texto="$H_{AB}$", valor=b["H"][0, 1], unidades="Eₕ", atol=0.002,
             pista="H_AB = (−1/2 + 1/R)·S + K, con K = −e^{−R}(1 + R). ¿Cuánto vale −1/2 + 1/R para R = 2?"),
        dict(clave="Ug_R2", texto="Energía del estado $\\sigma_g$, $U_g$", valor=b["W"][0], unidades="Eₕ",
             atol=0.002, pista="U_g = (H_AA + H_AB)/(1 + S)."),
        dict(clave="Uu_R2", texto="Energía del estado $\\sigma_u$, $U_u$", valor=b["W"][1], unidades="Eₕ",
             atol=0.002, pista="U_u = (H_AA − H_AB)/(1 − S)."),
    ])


# ---- valores de las funciones de base ----
def _sto(tipo, zc, zeta, rho, z):
    dz = z - zc
    r  = np.hypot(rho, dz)
    if tipo == "1s":
        return np.sqrt(zeta**3/np.pi)*np.exp(-zeta*r)
    if tipo == "2pz":
        return np.sqrt(zeta**5/np.pi)*dz*np.exp(-zeta*r)
    raise ValueError(tipo)


def _sto_grad(tipo, zc, zeta, rho, z):
    """Devuelve (valor, d/drho, d/dz)."""
    dz = z - zc
    r  = np.hypot(rho, dz)
    e  = np.exp(-zeta*r)
    if tipo == "1s":
        N = np.sqrt(zeta**3/np.pi)
        f = N*e
        return f, -zeta*rho/r*f, -zeta*dz/r*f
    N = np.sqrt(zeta**5/np.pi)
    f = N*dz*e
    return f, -zeta*rho/r*f, N*e*(1 - zeta*dz*dz/r)


def orbital(base, c, rho, z):
    return sum(ci*_sto(t, zc, ze, rho, z) for ci, (t, zc, ze) in zip(c, base))


def base_nombres(R, zeta=1.0):
    return [("1s", -R/2, zeta), ("1s", R/2, zeta)]


# ============================================= #
#      Integrales numéricas (cuadratura)         #
# ============================================= #
@lru_cache(maxsize=8)
def _gl(orden):
    return np.polynomial.legendre.leggauss(orden)


def _tramos(fronteras, orden):
    x, w = _gl(orden)
    xs, ws = [], []
    for a, b in zip(fronteras[:-1], fronteras[1:]):
        if b-a > 1e-12:
            xs.append((a+b)/2 + (b-a)*x/2); ws.append((b-a)*w/2)
    return np.concatenate(xs), np.concatenate(ws)


def malla(R, centros, zeta_min, orden=24, margen=16.0):
    """Malla (rho, z) con cuadratura de Gauss-Legendre por tramos; el volumen es 2·pi·rho·drho·dz."""
    ext   = margen/zeta_min
    zmax  = max(R/2, np.max(np.abs(centros))) + ext
    rb    = np.unique(np.array([0, .1, .3, 1, 3, 7, 12, margen])/zeta_min)
    zb    = np.unique(np.r_[-zmax, zmax, -R/2, R/2, centros, np.arange(-np.ceil(zmax), np.ceil(zmax)+1)])
    zb    = zb[(zb >= -zmax) & (zb <= zmax)]
    rho, wr = _tramos(rb, orden)
    z,   wz = _tramos(zb, orden)
    rr, zz  = np.meshgrid(rho, z, indexing="ij")
    return rr, zz, 2*np.pi*rr*np.outer(wr, wz)


def secular_numerico(base, R, orden=24, margen=16.0, grid=None):
    """Matrices S, T, V y H (= T + V + S/R) para una base de STO sobre el eje."""
    if grid is None:
        grid = malla(R, [b[1] for b in base], min(b[2] for b in base), orden, margen)
    rr, zz, W = grid
    pot = -1/np.hypot(rr, zz+R/2) - 1/np.hypot(rr, zz-R/2)
    val = [_sto_grad(t, zc, ze, rr, zz) for (t, zc, ze) in base]
    n = len(base)
    S, T, V = (np.zeros((n, n)) for _ in range(3))
    for i in range(n):
        for j in range(i, n):
            fi, fj = val[i], val[j]
            S[i, j] = S[j, i] = np.sum(W*fi[0]*fj[0])
            T[i, j] = T[j, i] = 0.5*np.sum(W*(fi[1]*fj[1] + fi[2]*fj[2]))
            V[i, j] = V[j, i] = np.sum(W*fi[0]*fj[0]*pot)
    H = T + V + S/R
    Wn, c, s, rango = resolver_secular(H, S)
    return dict(R=R, base=base, S=S, T=T, V=V, H=H, W=Wn, c=c, autovalores_S=s, rango=rango)


# ============================================= #
#   Orbitales y curva de energía (base mínima)   #
# ============================================= #
def plot_orbitales(R=2.0):
    b = base_minima(R)
    base = base_nombres(R)
    zz1 = np.linspace(-R/2-4, R/2+4, 600)
    xs = np.linspace(-3.2, 3.2, 161); zs = np.linspace(-R/2-3.2, R/2+3.2, 201)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1.3, 1, 1]})
    for k, (nom, col, ls) in enumerate([(r"$\sigma_g$", C[0], "-"), (r"$\sigma_u^*$", C[1], "--")]):
        c = b["c"][:, k]
        ax[0].plot(zz1, orbital(base, c, 0.0, zz1), color=col, ls=ls, label=f"{nom}: U = {b['W'][k]:+.4f} Eₕ")
        psi = orbital(base, c, np.abs(X), Z)
        lim = np.max(np.abs(psi))
        cs = ax[k+1].contourf(Z, X, psi, levels=np.linspace(-lim, lim, 21), cmap="RdBu_r")
        ax[k+1].contour(Z, X, psi, levels=[0], colors="k", linewidths=1)
        ax[k+1].plot([-R/2, R/2], [0, 0], "ko", ms=5)
        ax[k+1].set(aspect="equal", xlabel=r"$z/a_0$", ylabel=r"$x/a_0$", title=f"orbital {nom} (plano xz)")
        ax[k+1].grid(False)
    for zc in (-R/2, R/2): ax[0].axvline(zc, color="0.5", ls=":")
    ax[0].axhline(0, color="0.4", lw=0.8)
    ax[0].set(xlabel=r"$z/a_0$ (sobre el eje)", ylabel=r"$\psi$ / $a_0^{-3/2}$", title=f"R = {R:.2f} a₀")
    ax[0].legend(fontsize=9)
    qg.mostrar(fig)
    print(f"S = {b['S'][0,1]:.4f} ; coeficientes σg: c_A = c_B = {b['c'][0,0]:.4f} = 1/√(2+2S) ;"
          f" σu: c_A = −c_B = {abs(b['c'][0,1]):.4f} = 1/√(2−2S)")


def panel_orbitales():
    qg.panel(plot_orbitales, {"R": qg.deslizador(2.0, 0.5, 6.0, 0.1, "Distancia R / a₀")}, "orbitales_H2plus")


def _minimo(f, a=1.0, b=4.0):
    o = minimize_scalar(f, bounds=(a, b), method="bounded", options={"xatol": 1e-7})
    return float(o.x), float(o.fun)


def zeta_optima(R):
    return _minimo(lambda z: base_minima(R, z)["W"][0], 0.6, 2.5)


def curva_energia(con_zeta_optima=False):
    Rs = np.linspace(0.6, 8.0, 160)
    Ug = np.array([base_minima(R)["W"][0] for R in Rs])
    Uu = np.array([base_minima(R)["W"][1] for R in Rs])
    Re1, Ue1 = _minimo(lambda R: base_minima(R)["W"][0])
    fig, ax = plt.subplots(figsize=(9.5, 5), constrained_layout=True)
    ax.plot(Rs, Ug, color=C[0], label=r"$\sigma_g$, base mínima ($\zeta=1$)")
    ax.plot(Rs, Uu, color=C[1], ls="--", label=r"$\sigma_u^*$, base mínima ($\zeta=1$)")
    filas = [["base mínima, ζ = 1", f"{Re1:.3f}", f"{Re1*BOHR_A:.3f}", f"{Ue1:.5f}", f"{(-0.5-Ue1)*HARTREE_EV:.2f}"]]
    if con_zeta_optima:
        Uz = np.array([zeta_optima(R)[1] for R in Rs])
        Re2, Ue2 = _minimo(lambda R: zeta_optima(R)[1])
        ax.plot(Rs, Uz, color=C[2], label=r"$\sigma_g$, $\zeta$ optimizado a cada R")
        filas.append(["base mínima, ζ optimizado", f"{Re2:.3f}", f"{Re2*BOHR_A:.3f}", f"{Ue2:.5f}",
                      f"{(-0.5-Ue2)*HARTREE_EV:.2f}"])
    ax.plot(R_REF, U_REF, "k*", ms=13, label="mínimo exacto (referencia)")
    ax.axhline(-0.5, color="0.4", ls=":", label=r"H(1s) + H$^+$")
    ax.set(xlabel=r"$R/a_0$", ylabel=r"$U = E_{\rm el}+1/R$ / $E_h$", ylim=(-0.65, 0.15), xlim=(0.6, 8),
           title="Curvas de energía potencial del H₂⁺")
    ax.legend(fontsize=9)
    qg.mostrar(fig)
    filas.append(["exacta (núcleos fijos)", f"{R_REF:.3f}", f"{R_REF*BOHR_A:.3f}", f"{U_REF:.5f}",
                  f"{(-0.5-U_REF)*HARTREE_EV:.2f}"])
    qg.tabla(["Modelo", "Rₑ / a₀", "Rₑ / Å", "U(Rₑ) / Eₕ", "Dₑ / eV"], filas)


# ============================================= #
#     2. Una función 1s en el centro del enlace   #
# ============================================= #
def comparar_1s_central(R=2.0, z0=0.0):
    b2 = base_nombres(R)
    b3 = b2 + [("1s", z0, 1.0)]
    grid = malla(R, [-R/2, R/2, z0], 1.0)
    d, t = secular_numerico(b2, R, grid=grid), secular_numerico(b3, R, grid=grid)
    return d, t


def mostrar_1s_central(R=2.0):
    d, t = comparar_1s_central(R)
    np.set_printoptions(precision=5, suppress=True)
    print("Matriz de solapamiento S (A, B, centro):\n", t["S"])
    print("Matriz H (Eₕ):\n", t["H"])
    c = t["c"][:, 0]
    print("Coeficientes del estado fundamental (c_A, c_B, c_0):", np.round(c, 5))
    Uex = u_exacta(R)
    if Uex is None:
        qg.tabla([f"Base (R = {R} a₀, ζ = 1)", "U / Eₕ"],
                 [["1sA + 1sB (integrales analíticas)", f"{base_minima(R)['W'][0]:.6f}"],
                  ["1sA + 1sB (integrales numéricas)", f"{d['W'][0]:.6f}"],
                  ["1sA + 1sB + 1s(centro)", f"{t['W'][0]:.6f}"]])
        print("(La referencia exacta solo está disponible para R = 2 a₀.)")
    else:
        qg.tabla(["Base (R = 2 a₀, ζ = 1)", "U / Eₕ", "error frente a la exacta / Eₕ"],
                 [["1sA + 1sB (integrales analíticas)", f"{base_minima(R)['W'][0]:.6f}", f"{base_minima(R)['W'][0]-Uex:+.6f}"],
                  ["1sA + 1sB (integrales numéricas)", f"{d['W'][0]:.6f}", f"{d['W'][0]-Uex:+.6f}"],
                  ["1sA + 1sB + 1s(centro)", f"{t['W'][0]:.6f}", f"{t['W'][0]-Uex:+.6f}"],
                  ["exacta", f"{Uex:.6f}", "0"]])
    return t


def autocomprobacion_coeficientes(t):
    c = t["c"][:, 0]
    qg.autocomprobacion("Autocomprobación 2 · ¿Son los coeficientes probabilidades?", [
        dict(clave="suma_c2", texto="$c_A^2+c_B^2+c_0^2$ (con los coeficientes de arriba)", valor=float(np.sum(c**2)),
             atol=0.003, pista="Eleva al cuadrado cada coeficiente y suma; compáralo con 1."),
        dict(clave="cSc", texto="$\\mathbf c^{\\rm T}\\mathbf S\\,\\mathbf c=\\sum_{ij}c_iS_{ij}c_j$", valor=float(c@t["S"]@c),
             atol=0.003, pista="No olvides los términos cruzados 2c_A c_B S_AB + 2c_A c_0 S_A0 + 2c_B c_0 S_B0."),
    ])


def barrido_posicion(R=2.0, n=21):
    zs = np.linspace(-0.98*R/2, 0.98*R/2, n)
    U  = np.array([comparar_1s_central(R, z)[1]["W"][0] for z in zs])
    U2 = base_minima(R)["W"][0]
    fig, ax = plt.subplots(figsize=(8.5, 4.0), constrained_layout=True)
    ax.plot(zs, U, "o-", color=C[0], ms=4, label="3 funciones")
    ax.axhline(U2, color=C[1], ls="--", label="2 funciones")
    for zc in (-R/2, R/2): ax.axvline(zc, color="0.5", ls=":")
    ax.set(xlabel=r"posición de la tercera función $z_0/a_0$", ylabel=r"$U/E_h$",
           title=f"¿Dónde ayuda más una 1s adicional? (R = {R} a₀)")
    ax.legend()
    qg.mostrar(fig)
    print(f"Mayor descenso: z0 = {zs[np.argmin(U)]:+.3f} a₀, ΔU = {U.min()-U2:+.5f} Eₕ")


# ============================================= #
#         3. Optimización del exponente          #
# ============================================= #
def plot_zeta(R=2.0):
    zs = np.linspace(0.7, 1.8, 200)
    W  = np.array([base_minima(R, z)["W"][0] for z in zs])
    zo, Wo = zeta_optima(R)
    fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
    ax.plot(zs, W, color=C[2])
    ax.plot(1.0, base_minima(R, 1.0)["W"][0], "o", color=C[1], ms=8, label="ζ = 1 (átomo de H)")
    ax.plot(zo, Wo, "o", color=C[0], ms=8, label=f"óptimo: ζ = {zo:.4f}")
    if u_exacta(R) is not None:
        ax.axhline(u_exacta(R), color="0.3", ls=":", label="exacta")
    ax.set(xlabel=r"$\zeta$", ylabel=r"$U/E_h$", title=f"Base mínima con exponente variable (R = {R} a₀)")
    ax.legend()
    qg.mostrar(fig)
    print(f"ζ óptimo = {zo:.4f} ;  U = {Wo:.6f} Eₕ ;  Dₑ(R = {R}) = −0.5 − U = {(-0.5-Wo):.5f} Eₕ")


def autocomprobacion_enlace():
    zo, Wo = zeta_optima(2.0)
    qg.autocomprobacion("Autocomprobación 3 · Energía de enlace con ζ optimizado (R = 2 a₀)", [
        dict(clave="De_zeta", texto="$D_e=E({\\rm H}+{\\rm H^+})-U$", valor=(-0.5-Wo)*HARTREE_EV, unidades="eV",
             rtol=0.01, pista="E(H + H⁺) = −0.5 Eₕ; 1 Eₕ = 27.211 eV."),
        dict(clave="De_kJ", texto="La misma energía por mol", valor=(-0.5-Wo)*2625.4996, unidades="kJ/mol",
             rtol=0.01, pista="1 Eₕ = 2625.5 kJ/mol."),
    ])


# ============================================= #
#        4. Funciones de polarización (2pσ)      #
# ============================================= #
def base_polarizada(R, zeta_s, zeta_p):
    return [("1s", -R/2, zeta_s), ("1s", R/2, zeta_s), ("2pz", -R/2, zeta_p), ("2pz", R/2, zeta_p)]


def energia_polarizada(R, zeta_s, zeta_p):
    return secular_numerico(base_polarizada(R, zeta_s, zeta_p), R, orden=20)


@lru_cache(maxsize=4)
def optimo_polarizado(R=2.0):
    f = lambda v: energia_polarizada(R, v[0], v[1])["W"][0]
    o = minimize(f, x0=[1.25, 1.5], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8})
    return float(o.x[0]), float(o.x[1]), float(o.fun)


def plot_polarizacion(zeta_p=1.5, R=2.0):
    zs_opt, zp_opt, U_opt = optimo_polarizado(R)
    res = energia_polarizada(R, zs_opt, zeta_p)
    base = res["base"]; c = res["c"][:, 0]
    bmin = base_minima(R, zeta_optima(R)[0])
    xs = np.linspace(-2.6, 2.6, 131); zs = np.linspace(-R/2-2.6, R/2+2.6, 171)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    rho_pol = orbital(base, c, np.abs(X), Z)**2
    rho_min = orbital(base_nombres(R, bmin["zeta"]), bmin["c"][:, 0], np.abs(X), Z)**2
    dif = rho_pol - rho_min
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True,
                           gridspec_kw={"width_ratios": [1, 1, 1.05]})
    zp = np.linspace(0.8, 3.0, 23)
    Up = [energia_polarizada(R, zs_opt, z)["W"][0] for z in zp]
    ax[0].plot(zp, Up, "o-", color=C[3], ms=4)
    ax[0].plot(zeta_p, res["W"][0], "x", color="k", ms=11, mew=2.5)
    ax[0].axhline(bmin["W"][0], color=C[2], ls="--", label="sin 2p (ζ optimizado)")
    if u_exacta(R) is not None:
        ax[0].axhline(u_exacta(R), color="0.3", ls=":", label="exacta")
    ax[0].set(xlabel=r"exponente de las 2p, $\zeta_p$", ylabel=r"$U/E_h$",
              title=f"1s (ζ = {zs_opt:.3f}) + 2pσ")
    ax[0].legend(fontsize=9)
    cs = ax[1].contourf(Z, X, rho_pol, levels=20, cmap="viridis")
    ax[1].plot([-R/2, R/2], [0, 0], "wo", ms=4)
    ax[1].set(aspect="equal", xlabel=r"$z/a_0$", ylabel=r"$x/a_0$", title="densidad con polarización")
    lim = np.max(np.abs(dif))
    ax[2].contourf(Z, X, dif, levels=np.linspace(-lim, lim, 21), cmap="RdBu_r")
    ax[2].plot([-R/2, R/2], [0, 0], "ko", ms=4)
    ax[2].set(aspect="equal", xlabel=r"$z/a_0$", title="diferencia de densidad (rojo: gana)")
    for a in ax[1:]: a.grid(False)
    qg.mostrar(fig)
    print(f"ζ_p = {zeta_p:.2f}:  U = {res['W'][0]:.6f} Eₕ ;  coeficientes (1sA, 1sB, 2pzA, 2pzB) = {np.round(c, 4)}")
    print(f"Óptimo conjunto: ζ_s = {zs_opt:.3f}, ζ_p = {zp_opt:.3f}, U = {U_opt:.6f} Eₕ")


def panel_polarizacion():
    qg.panel(plot_polarizacion, {"zeta_p": qg.deslizador(1.5, 0.8, 3.0, 0.05, "Exponente de las 2p, ζ_p")},
             "polarizacion")


# ============================================= #
#                 5. Resumen                     #
# ============================================= #
def resumen(R=2.0):
    if u_exacta(R) is None:
        print("El resumen compara con la energía exacta, disponible solo para R = 2 a₀."); return
    U1 = base_minima(R)["W"][0]
    U2 = comparar_1s_central(R)[1]["W"][0]
    zo, U3 = zeta_optima(R)
    zs, zp, U4 = optimo_polarizado(R)
    filas = []
    for nom, n, U in [("1sA + 1sB, ζ = 1", 2, U1), ("1sA + 1sB + 1s(centro), ζ = 1", 3, U2),
                      (f"1sA + 1sB, ζ = {zo:.3f}", 2, U3), (f"1s (ζ = {zs:.3f}) + 2pσ (ζ = {zp:.3f})", 4, U4),
                      ("exacta", "—", U_EXACTA_R2)]:
        rec = "—" if n == "—" else f"{100*(U-(-0.5))/(U_EXACTA_R2-(-0.5)):.1f}"
        filas.append([nom, n, f"{U:.5f}", f"{U-U_EXACTA_R2:+.5f}", f"{(-0.5-U)*HARTREE_EV:.2f}", rec])
    qg.tabla(["Función de prueba (R = 2 a₀)", "nº funciones", "U / Eₕ", "error / Eₕ", "Dₑ(R=2) / eV",
              "% de la energía de enlace exacta"], filas)


def casi_duplicada(R=2.0):
    """La tercera 1s se acerca al núcleo B: mejora de energía y dependencia lineal."""
    U2 = base_minima(R)["W"][0]
    filas = []
    for f in (0.5, 0.9, 0.99, 0.999, 0.99999, 1.0):
        d, t = comparar_1s_central(R, f*R/2)
        filas.append([f"{f*R/2:.5f}", f"{R/2-f*R/2:.5f}", f"{t['autovalores_S'][0]:.1e}", t["rango"],
                      f"{t['W'][0]-U2:+.6f}"])
    qg.tabla(["z₀ / a₀", "distancia al núcleo B / a₀", "menor autovalor de S", "funciones independientes",
              "ΔU frente a 2 funciones / Eₕ"], filas)


# ============================================= #
#   Panel: desplazar la tercera 1s a lo largo    #
#   del eje y ver densidad y energía             #
# ============================================= #
Z0_EXTRA = 2.5     # a0 que la función puede alejarse por fuera de cada núcleo


@lru_cache(maxsize=4)
def _barrido_completo(R=2.0, n=101):
    zs = np.linspace(-R/2-Z0_EXTRA, R/2+Z0_EXTRA, n) + 1e-3    # evita caer justo en un núcleo
    U  = np.array([comparar_1s_central(R, z)[1]["W"][0] for z in zs])
    return zs, U


def _componentes(res):
    c = res["c"][:, 0]
    T, V = float(c@res["T"]@c), float(c@res["V"]@c)
    return T, V, 1/res["R"], T+V+1/res["R"]


def plot_densidad_z0(z0=0.0, R=2.0):
    d, t = comparar_1s_central(R, z0)
    zs, Us = _barrido_completo(R)
    U2, U3 = d["W"][0], t["W"][0]
    zz = np.linspace(-R/2-Z0_EXTRA-1.0, R/2+Z0_EXTRA+1.0, 900)
    rho2 = orbital(d["base"], d["c"][:, 0], 0.0, zz)**2
    rho3 = orbital(t["base"], t["c"][:, 0], 0.0, zz)**2
    fig = plt.figure(figsize=(13.5, 6.4), constrained_layout=True)
    gs  = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
    a1, a2, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    a1.plot(zz, rho2, color=C[1], ls="--", label="2 funciones (1s$_A$ + 1s$_B$)")
    a1.plot(zz, rho3, color=C[0], label="3 funciones")
    a2.plot(zz, rho3-rho2, color=C[2]); a2.axhline(0, color="0.4", lw=0.8)
    a2.fill_between(zz, rho3-rho2, 0, where=(rho3 > rho2), color=C[3], alpha=0.25, label="gana densidad")
    a2.fill_between(zz, rho3-rho2, 0, where=(rho3 < rho2), color=C[0], alpha=0.20, label="pierde densidad")
    for a in (a1, a2):
        for zc in (-R/2, R/2): a.axvline(zc, color="0.5", ls=":", lw=1)
        a.axvline(z0, color=C[3], lw=1.5, alpha=0.8)
    ymax = 1.08*max(rho2.max(), rho3.max())
    a1.plot([-R/2, R/2], [0, 0], "ko", ms=7, clip_on=False, zorder=5)
    a1.plot(z0, 0, "^", color=C[3], ms=11, clip_on=False, zorder=6, label="centro de la 3.ª función")
    a1.set(ylim=(0, ymax), ylabel=r"$\rho(z)=|\phi|^2$ / $a_0^{-3}$",
           title=f"Densidad electrónica sobre el eje internuclear (z₀ = {z0:+.2f} a₀)")
    a1.legend(fontsize=8.5, loc="upper right")
    lim = 1.1*max(np.max(np.abs(rho3-rho2)), 1e-4)
    a2.set(ylim=(-lim, lim), xlabel=r"$z/a_0$", ylabel=r"$\rho_3-\rho_2$ / $a_0^{-3}$",
           title="Cambio de densidad al añadir la 3.ª función")
    a2.legend(fontsize=8.5, loc="upper right")
    a3.plot(zs, Us, color=C[0], label="3 funciones")
    a3.axhline(U2, color=C[1], ls="--", label="2 funciones")
    Uex = u_exacta(R)
    if Uex is not None:
        a3.axhline(Uex, color="k", ls=":", label="energía exacta")
    a3.plot(z0, U3, "o", color=C[3], ms=10, zorder=5)
    for zc in (-R/2, R/2): a3.axvline(zc, color="0.5", ls=":", lw=1)
    ymin = (Uex-0.004) if Uex is not None else (min(Us)-0.002)
    a3.set(xlabel=r"posición de la 3.ª función $z_0/a_0$", ylabel=r"$U$ / $E_h$",
           ylim=(ymin, U2+0.004), title=f"Energía frente a la posición (R = {R} a₀)")
    a3.legend(fontsize=9, loc="center right")
    qg.mostrar(fig)
    if Uex is not None:
        rec = 100*(U2-U3)/(U2-Uex)
        print(f"U(2 funciones) = {U2:.6f} Eₕ   U(3 funciones) = {U3:.6f} Eₕ   U(exacta) = {Uex:.6f} Eₕ")
        print(f"Descenso de energía = {U3-U2:+.6f} Eₕ  →  se recupera el {rec:.1f} % de la diferencia con la exacta")
    else:
        print(f"U(2 funciones) = {U2:.6f} Eₕ   U(3 funciones) = {U3:.6f} Eₕ   (referencia exacta disponible solo para R = 2 a₀)")
        print(f"Descenso de energía = {U3-U2:+.6f} Eₕ")
    c = t["c"][:, 0]
    print(f"Coeficientes (c_A, c_B, c_0) = ({c[0]:+.4f}, {c[1]:+.4f}, {c[2]:+.4f})   "
          f"funciones independientes: {t['rango']}   menor autovalor de S: {t['autovalores_S'][0]:.1e}")
    if t["rango"] < 3:
        print("⚠️ La 3.ª función coincide con una de las que ya había: no amplía el espacio de búsqueda.")
    T2, V2, N2, E2 = _componentes(d); T3, V3, N3, E3 = _componentes(t)
    qg.tabla(["Base", "T / Eₕ", "V_ne / Eₕ", "V_nn = 1/R / Eₕ", "U / Eₕ"],
             [["2 funciones", f"{T2:+.5f}", f"{V2:+.5f}", f"{N2:+.5f}", f"{E2:+.5f}"],
              ["3 funciones", f"{T3:+.5f}", f"{V3:+.5f}", f"{N3:+.5f}", f"{E3:+.5f}"],
              ["diferencia", f"{T3-T2:+.5f}", f"{V3-V2:+.5f}", "0", f"{E3-E2:+.5f}"]])


def panel_densidad_z0(R=2.0):
    _barrido_completo(R)          # se calcula una sola vez (unos segundos)
    qg.panel(lambda z0: plot_densidad_z0(z0, R), {
        "z0": qg.deslizador(0.0, -R/2-Z0_EXTRA, R/2+Z0_EXTRA, 0.05, "Posición de la 3.ª función z₀ / a₀",
                            formato=".2f")}, "densidad_tercera_funcion")
