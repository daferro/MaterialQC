# ============================================== #
#  Práctica 1 · Sistemas mecanocuánticos         #
#  sencillos: caja, oscilador y efecto túnel     #
# ============================================== #
import numpy             as np
import matplotlib.pyplot as plt
from   scipy.linalg      import eigh_tridiagonal
from   scipy.optimize    import brentq
from   scipy.special     import erfc

import qc_general as qg
from   qc_constants import h, hbar, c_0, m_e, m_u, EV, CM1, ANG, NM, NA, MASAS

C = qg.COLORES


# ============================================= #
#   Resolución numérica de la ecuación de        #
#   Schrödinger en una dimensión                 #
# ============================================= #
def resolver_1d(V_eV, x, masa, nlev=6, unidad=ANG):
    """Diferencias finitas: -hbar^2/(2m) psi'' + V psi = E psi.

    x      : puntos INTERIORES de una malla uniforme (psi = 0 en los extremos)
    V_eV   : potencial en esos puntos, en eV
    masa   : en kg ;  unidad: metros por unidad de x (Å por defecto)
    Devuelve energías (eV) y funciones normalizadas (unidad^-1/2)."""
    dx = (x[1]-x[0])
    t  = hbar**2/(2*masa*(dx*unidad)**2)/EV          # eV
    diagonal  = 2*t + np.asarray(V_eV, float)
    adyacente = -t*np.ones(len(x)-1)
    E, vec = eigh_tridiagonal(diagonal, adyacente, select="i", select_range=(0, nlev-1))
    psi = vec/np.sqrt(dx)
    for j in range(psi.shape[1]):                      # convenio de signo
        k = np.argmax(np.abs(psi[:, j]) > 0.3*np.max(np.abs(psi[:, j])))
        if psi[k, j] < 0: psi[:, j] *= -1
    return E, psi


# ============================================= #
#           1. Partícula en una caja             #
# ============================================= #
def E_caja(n, a_nm, masa=m_e):
    """Energía (eV) del nivel n de una caja de longitud a (nm)."""
    return n**2*h**2/(8*masa*(a_nm*NM)**2)/EV


def psi_caja(n, x_nm, a_nm):
    return np.sqrt(2/a_nm)*np.sin(n*np.pi*x_nm/a_nm)


def autocomprobacion_caja():
    E1  = E_caja(1, 1.0)
    lam = h*c_0/((E_caja(2, 1.0)-E1)*EV)/NM
    qg.autocomprobacion("Autocomprobación 1 · Electrón en una caja de 1.0 nm", [
        dict(clave="E1", texto="Energía del estado fundamental, $E_1$", valor=E1,
             unidades="eV", rtol=0.01, pista="E_1 = h²/(8 m a²); pasa de J a eV dividiendo por 1.602·10⁻¹⁹."),
        dict(clave="lam12", texto="Longitud de onda absorbida en la transición 1 → 2", valor=lam,
             unidades="nm", rtol=0.01, pista="ΔE = E_2 − E_1 = 3E_1 y λ = hc/ΔE."),
    ])


def plot_caja(n=1, a_nm=1.0):
    nmax = max(6, n)
    x    = np.linspace(0, a_nm, 600)
    En   = np.array([E_caja(k, a_nm) for k in range(1, nmax+1)])
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True,
                           gridspec_kw={"width_ratios": [0.6, 1, 1]})
    for k in range(1, nmax+1):
        ax[0].hlines(En[k-1], 0, 1, color=C[0] if k == n else "0.6", lw=2.5 if k == n else 1.2)
        ax[0].text(1.05, En[k-1], f"n={k}", va="center", fontsize=8 if nmax > 8 else 9)
    ax[0].set(xlim=(0, 1.45), xticks=[], ylabel="E / eV", title=f"Niveles (a = {a_nm:.2f} nm)")
    ax[0].grid(False)
    ps = psi_caja(n, x, a_nm)
    nodos = np.arange(1, n)*a_nm/n
    for eje in ax[1:]:
        for xx in nodos: eje.axvline(xx, color="0.6", ls=":", lw=1)
        eje.axvline(0, color="k", lw=3); eje.axvline(a_nm, color="k", lw=3)
    ax[1].plot(x, ps, color=C[0]); ax[1].axhline(0, color="0.4", lw=0.8)
    ax[1].set(xlabel="x / nm", ylabel=r"$\psi_n$ / nm$^{-1/2}$", title=f"Función de onda, n = {n}")
    ax[2].plot(x, ps**2, color=C[1]); ax[2].fill_between(x, ps**2, color=C[1], alpha=0.15)
    ax[2].set(xlabel="x / nm", ylabel=r"$|\psi_n|^2$ / nm$^{-1}$", title="Densidad de probabilidad (····· nodos)")
    qg.mostrar(fig)
    print(f"a = {a_nm:.2f} nm  ·  E_{n} = {En[n-1]:.4f} eV  ·  nodos interiores: {n-1}")
    print(f"Separación E_{n+1} − E_{n} = {E_caja(n+1, a_nm)-En[n-1]:.4f} eV")


def panel_caja():
    qg.panel(plot_caja, {"n": qg.deslizador(1, 1, 15, 1, "Número cuántico n", entero=True),
                         "a_nm": qg.deslizador(1.0, 0.3, 3.0, 0.05, "Longitud de la caja a / nm")},
             "caja_1D")


# ---- validación del método numérico con la caja ----
def caja_numerica(N=50, a_nm=1.0, nlev=8):
    x = np.linspace(0, a_nm, N+2)[1:-1]                 # N puntos interiores
    E, _ = resolver_1d(np.zeros(N), x, m_e, nlev=min(nlev, N-1), unidad=NM)
    return E


def plot_caja_numerica(N=50):
    a = 1.0
    nlev = 8
    En = caja_numerica(N, a, nlev)
    Ea = np.array([E_caja(k, a) for k in range(1, len(En)+1)])
    err = 100*(En-Ea)/Ea
    Ns = np.unique(np.geomspace(10, 1000, 25).astype(int))
    e1 = [100*(caja_numerica(k, a, 2)[0]/E_caja(1, a)-1) for k in Ns]
    e5 = [100*abs(caja_numerica(k, a, 5)[4]/E_caja(5, a)-1) for k in Ns if k > 6]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0), constrained_layout=True)
    ax[0].bar(np.arange(1, len(En)+1), np.abs(err), color=C[0])
    ax[0].set(xlabel="n", ylabel="|error relativo| / %", title=f"Error de cada nivel con N = {N} puntos")
    ax[1].loglog(Ns, np.abs(e1), "o-", color=C[0], label="n = 1")
    ax[1].loglog([k for k in Ns if k > 6], e5, "s-", color=C[1], label="n = 5")
    ax[1].axvline(N, color="0.4", ls=":")
    ax[1].set(xlabel="Número de puntos N", ylabel="|error relativo| / %", title="Convergencia con la malla")
    ax[1].legend()
    qg.mostrar(fig)
    qg.tabla(["n", "E exacta / eV", "E numérica / eV", "error / %"],
             [[k+1, f"{Ea[k]:.5f}", f"{En[k]:.5f}", f"{err[k]:+.3f}"] for k in range(len(En))])


def panel_caja_numerica():
    qg.panel(plot_caja_numerica, {"N": qg.deslizador(50, 10, 400, 5, "Puntos de la malla N", entero=True)},
             "caja_numerica")


# ============================================= #
#     2. Modelo de electrón libre (FEMO)         #
# ============================================= #
# Datos experimentales recogidos en los apuntes de Química Física II
# (V. Luaña, Universidad de Oviedo, tema L02): número de onda de la
# primera transición pi -> pi* de polienos conjugados.
FEMO_DATOS = [("eteno", 2, 61500.), ("butadieno", 4, 46080.), ("hexatrieno", 6, 39750.),
              ("octatetraeno", 8, 32900.), ("vitamina A", 10, 30490.)]
D_CC = 1.40   # Å


def nu_femo(N, delta=D_CC/2, d=D_CC):
    """Número de onda (cm^-1) HOMO -> LUMO; caja a = (N-1)·d + 2·delta (Å)."""
    a  = ((N-1)*d + 2*delta)*ANG
    dE = h**2*(N+1)/(8*m_e*a**2)
    return dE/CM1


def autocomprobacion_femo():
    nu  = nu_femo(4)
    lam = 1e7/nu
    qg.autocomprobacion("Autocomprobación 2 · Butadieno en el modelo FEMO (a = 4 × 1.40 Å)", [
        dict(clave="lam_but", texto="Longitud de onda HOMO → LUMO", valor=lam, unidades="nm", rtol=0.01,
             pista="Con N = 4 electrones π, HOMO n = 2 y LUMO n = 3; ΔE = 5h²/(8 m a²)."),
        dict(clave="dE_but", texto="Energía de esa transición", valor=nu*CM1/EV, unidades="eV", rtol=0.01),
    ])


def plot_femo(delta=0.70):
    Ns   = np.array([d[1] for d in FEMO_DATOS])
    nexp = np.array([d[2] for d in FEMO_DATOS])
    ncal = np.array([nu_femo(N, delta) for N in Ns])
    err  = 100*(ncal-nexp)/nexp
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    NN = np.linspace(2, 12, 200)
    ax[0].plot(NN, [nu_femo(k, delta)/1000 for k in NN], color=C[0], label="FEMO")
    ax[0].plot(Ns, nexp/1000, "o", color=C[1], ms=8, label="experimental")
    ax[0].set(xlabel="Número de carbonos N", ylabel=r"$\tilde\nu$ / 10$^3$ cm$^{-1}$",
              title=f"Primera banda π→π*  (δ = {delta:.2f} Å)")
    ax[0].legend()
    ax[1].bar([d[0] for d in FEMO_DATOS], err, color=[C[2] if abs(e) < 10 else C[3] for e in err])
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(ylabel="error relativo / %", title="FEMO − experimental")
    ax[1].tick_params(axis="x", rotation=25)
    qg.mostrar(fig)
    qg.tabla(["Molécula", "N", "a / Å", "ν̃ FEMO / cm⁻¹", "ν̃ exp / cm⁻¹", "λ FEMO / nm", "λ exp / nm", "error / %"],
             [[n, N, f"{(N-1)*D_CC+2*delta:.2f}", f"{c:.0f}", f"{e:.0f}", f"{1e7/c:.0f}", f"{1e7/e:.0f}", f"{er:+.1f}"]
              for (n, N, e), c, er in zip(FEMO_DATOS, ncal, err)])


def panel_femo():
    qg.panel(plot_femo, {"delta": qg.deslizador(0.70, 0.0, 2.5, 0.05, "Extensión en cada extremo δ / Å")},
             "femo")


def _elegir(opciones, defecto, que):
    """Muestra una lista numerada (opciones: [(nombre, descripción)]) y pide elegir una.
    Acepta el número o el nombre. Sin entrada interactiva, devuelve el valor por defecto."""
    nombres = [n for n, _ in opciones]
    print(f"{que}:")
    for i, (n, desc) in enumerate(opciones, 1):
        print(f"  {i}. {n:<13s} {desc}")
    if qg.ESTATICO:
        print(f"Ejecución sin interacción: se usa {defecto}.")
        return defecto
    while True:
        try:
            r = input("Escribe el número (o el nombre) y pulsa Intro: ").strip()
        except Exception:                      # sin entrada interactiva disponible
            print(f"No se puede preguntar: se usa {defecto}.")
            return defecto
        if r.isdigit() and 1 <= int(r) <= len(nombres):
            return nombres[int(r)-1]
        alias = {k.lower(): v for k, v in ALIAS.items()}
        for n in nombres:
            if r.lower() == n.lower() or alias.get(r.lower()) == n:
                return n
        print(f"«{r}» no está en la lista. Escribe un número del 1 al {len(nombres)}.")


def _elegir_molecula_femo():
    return _elegir([(n, f"(N = {N:2d}, ν̃ exp = {e:.0f} cm⁻¹)") for n, N, e in FEMO_DATOS],
                   "butadieno", "Moléculas disponibles para calibrar el modelo")


def calibrar_femo(molecula=None):
    """Calibra δ con la molécula indicada; si no se indica, la pregunta."""
    datos = {d[0]: d for d in FEMO_DATOS}
    if molecula is None:
        molecula = _elegir_molecula_femo()
        print()
    if molecula not in datos:
        print("Elige una de:", ", ".join(datos)); return
    _, N, nexp = datos[molecula]
    # δ puede ser negativo, pero la caja debe tener longitud positiva: a = (N-1)·d_CC + 2δ > 0
    delta_min = -(N-1)*D_CC/2 + 1e-3
    delta = brentq(lambda dd: nu_femo(N, dd)-nexp, delta_min, 6.0)
    print(f"Calibración con {molecula}: δ = {delta:.3f} Å (caja a = {(N-1)*D_CC+2*delta:.2f} Å)")
    if delta < 0:
        print("⚠️ δ < 0: la caja es más corta que la cadena de carbonos. El parámetro ya no tiene "
              "sentido físico: está compensando un defecto del modelo.")
    filas = []
    for n, Nk, e in FEMO_DATOS:
        papel = "calibración" if n == molecula else "predicción"
        if (Nk-1)*D_CC + 2*delta <= 0:      # con δ muy negativo, la caja de una cadena corta no existe
            filas.append([n, papel, "— (a ≤ 0)", f"{e:.0f}", "—"])
            continue
        c = nu_femo(Nk, delta)
        filas.append([n, papel, f"{c:.0f}", f"{e:.0f}", f"{100*(c-e)/e:+.1f}"])
    qg.tabla(["Molécula", "Papel", "ν̃ FEMO / cm⁻¹", "ν̃ exp / cm⁻¹", "error / %"], filas)
    return delta


# ============================================= #
#           3. Oscilador armónico (HCl)          #
# ============================================= #
K_HCL = 516.0   # N/m, constante de fuerza armónica de H35Cl (aprox.)
ISOTOPOLOGOS = {"H³⁵Cl": ("H", "Cl35"), "D³⁵Cl": ("D", "Cl35"), "H³⁷Cl": ("H", "Cl37")}
# nombres alternativos sin superíndices ni subíndices (más fáciles de escribir)
ALIAS = {"HCl": "H³⁵Cl", "H35Cl": "H³⁵Cl", "DCl": "D³⁵Cl", "D35Cl": "D³⁵Cl", "H37Cl": "H³⁷Cl",
         "NH3": "NH₃", "ND3": "ND₃"}


def _nombre(x):
    return ALIAS.get(x, x)


def masa_reducida(par):
    m1, m2 = MASAS[par[0]], MASAS[par[1]]
    return m1*m2/(m1+m2)*m_u


def nu_oscilador(k=K_HCL, mu=None):
    """Número de onda armónico (cm^-1)."""
    if mu is None: mu = masa_reducida(ISOTOPOLOGOS["H³⁵Cl"])
    return np.sqrt(k/mu)/(2*np.pi)/(c_0*100)


def autocomprobacion_oscilador():
    nu  = nu_oscilador()
    zpe = 0.5*nu*CM1*NA/1000
    qg.autocomprobacion("Autocomprobación 3 · H³⁵Cl como oscilador armónico (k = 516 N/m)", [
        dict(clave="nu_hcl", texto="Número de onda de vibración $\\tilde\\nu$", valor=nu, unidades="cm⁻¹",
             rtol=0.01, pista="ν = (1/2π)·√(k/μ), con μ en kg; ν̃ = ν/c con c en cm/s."),
        dict(clave="zpe_hcl", texto="Energía de punto cero (molar)", valor=zpe, unidades="kJ/mol",
             rtol=0.015, pista="E_0 = hν/2 por molécula; multiplica por N_A."),
    ])


def _oscilador(isotopo, nlev=10):
    mu = masa_reducida(ISOTOPOLOGOS[_nombre(isotopo)])
    x  = np.linspace(-0.9, 0.9, 2402)[1:-1]                    # Å
    V  = 0.5*K_HCL*(x*ANG)**2/EV                                # eV
    E, psi = resolver_1d(V, x, mu, nlev=nlev)
    return x, V, E, psi, mu


def prob_prohibida(x, psi_v, xt):
    """Probabilidad fuera de los puntos de retroceso (±xt): integral trapezoidal
    de |ψ|² interpolada en ±xt, para no depender de dónde caen los puntos de la malla."""
    dens = psi_v**2
    acum = np.concatenate(([0.0], np.cumsum(0.5*(dens[1:]+dens[:-1])*np.diff(x))))
    dentro = np.interp(xt, x, acum) - np.interp(-xt, x, acum)
    return 1 - dentro/acum[-1]


def plot_oscilador(v=0, isotopo="H³⁵Cl"):
    isotopo = _nombre(isotopo)
    x, V, E, psi, mu = _oscilador(isotopo)
    eV_cm = EV/CM1
    Ev  = E[v]
    xt  = np.sqrt(2*Ev*EV/K_HCL)/ANG                            # puntos de retroceso, Å
    p   = psi[:, v]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    ax[0].plot(x, V*eV_cm, color="k")
    esc = 0.4*(E[1]-E[0])*eV_cm
    for k in range(min(v+3, len(E))):
        ax[0].hlines(E[k]*eV_cm, -np.sqrt(2*E[k]*EV/K_HCL)/ANG, np.sqrt(2*E[k]*EV/K_HCL)/ANG,
                     color=C[0] if k == v else "0.7", lw=1.2)
    ax[0].plot(x, Ev*eV_cm + esc*p/np.max(np.abs(p)), color=C[0])
    ax[0].set(xlim=(-0.7, 0.7), ylim=(0, (E[min(v+2, len(E)-1)]+0.3*(E[1]-E[0]))*eV_cm),
              xlabel=r"$x = r - r_e$ / Å", ylabel=r"$E/hc$ / cm$^{-1}$", title=f"{isotopo}: niveles y $\\psi_{{{v}}}$")
    dens = p**2
    ax[1].plot(x, dens, color=C[1], label=r"cuántica $|\psi_v|^2$")
    fuera = np.abs(x) > xt
    ax[1].fill_between(x, dens, where=fuera, color=C[3], alpha=0.35, label="región clásicamente prohibida")
    dentro = np.abs(x) < xt*0.999
    pcl = np.zeros_like(x); pcl[dentro] = 1/(np.pi*np.sqrt(xt**2-x[dentro]**2))
    ax[1].plot(x[dentro], pcl[dentro], color="0.35", ls="--", lw=1.4, label="clásica")
    ax[1].axvline(-xt, color="0.4", ls=":"); ax[1].axvline(xt, color="0.4", ls=":")
    ax[1].set(xlim=(-0.7, 0.7), ylim=(0, 1.25*np.max(dens)), xlabel=r"$x$ / Å",
              ylabel=r"densidad / Å$^{-1}$", title=f"v = {v}")
    ax[1].legend(loc="upper right", fontsize=9)
    qg.mostrar(fig)
    nu = nu_oscilador(mu=mu)
    print(f"E_{v}/hc numérica = {Ev*eV_cm:.2f} cm⁻¹ ; (v+½)ν̃ analítica = {(v+0.5)*nu:.2f} cm⁻¹")
    print(f"Puntos de retroceso clásicos: x = ±{xt:.4f} Å")
    print(f"Probabilidad en la región clásicamente prohibida: {100*prob_prohibida(x, p, xt):.2f} %")


def panel_oscilador():
    qg.panel(plot_oscilador, {"v": qg.deslizador(0, 0, 8, 1, "Número cuántico v", entero=True),
                              "isotopo": qg.selector(list(ISOTOPOLOGOS), "H³⁵Cl", "Molécula")},
             "oscilador")


def tabla_oscilador(isotopo=None, vmax=6):
    """Niveles y probabilidad en la región prohibida; si no se indica el isotopólogo, lo pregunta."""
    if isotopo is None:
        isotopo = _elegir([("H³⁵Cl", "(H con ³⁵Cl)"), ("D³⁵Cl", "(deuterio con ³⁵Cl)"), ("H³⁷Cl", "(H con ³⁷Cl)")],
                          "H³⁵Cl", "Isotopólogos disponibles")
        print(f"\nIsotopólogo: {isotopo}")
    isotopo = _nombre(isotopo)
    x, V, E, psi, mu = _oscilador(isotopo)
    nu = nu_oscilador(mu=mu)
    eV_cm = EV/CM1
    filas = []
    for v in range(vmax+1):
        xt = np.sqrt(2*E[v]*EV/K_HCL)/ANG
        filas.append([v, f"{E[v]*eV_cm:.2f}", f"{(v+0.5)*nu:.2f}",
                      f"{(E[v+1]-E[v])*eV_cm:.2f}" if v+1 < len(E) else "—",
                      f"{100*prob_prohibida(x, psi[:, v], xt):.2f}"])
    qg.tabla(["v", "E/hc numérica / cm⁻¹", "(v+½)ν̃ / cm⁻¹", "E(v+1) − E(v) / cm⁻¹", "P(prohibida) / %"], filas)


# ============================================= #
#        4. Efecto túnel: barrera finita         #
# ============================================= #
PARTICULAS = {"electrón": m_e, "H (protón)": MASAS["H"]*m_u, "D (deuterón)": MASAS["D"]*m_u}


def T_aproximada(E, V0, a, m):
    """Fórmula aproximada (kappa·a >> 1). E, V0 en J; a en m; m en kg."""
    kappa = np.sqrt(2*m*(V0-E))/hbar
    return 16*(E/V0)*(1-E/V0)*np.exp(-2*kappa*a)


def T_exacta(E, V0, a, m):
    """Barrera rectangular, E < V0."""
    kappa = np.sqrt(2*m*(V0-E))/hbar
    with np.errstate(over="ignore"):
        s = np.sinh(kappa*a)
    return 1/(1 + V0**2*s**2/(4*E*(V0-E)))


def autocomprobacion_stm():
    kappa = np.sqrt(2*m_e*4.5*EV)/hbar
    factor = np.exp(2*kappa*1*ANG)
    qg.autocomprobacion("Autocomprobación 4 · Microscopio de efecto túnel (φ = V₀ − E = 4.5 eV)", [
        dict(clave="kappa", texto="Constante de decaimiento κ del electrón", valor=kappa*ANG,
             unidades="Å⁻¹", rtol=0.01, pista="κ = √(2 m_e (V₀−E))/ħ; pasa los eV a J."),
        dict(clave="factor_stm", texto="Factor en que aumenta T si la punta se acerca 1 Å", valor=factor,
             unidades="", rtol=0.02, pista="T ∝ exp(−2κa): el cociente es exp(2κ·Δa)."),
    ])


def plot_barrera(V0_kJ=40.0, E_rel=0.5, a_A=0.5):
    V0 = V0_kJ*1000/NA
    E  = E_rel*V0
    aa = np.linspace(0.05, 3.0, 300)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    filas = []
    for (nom, m), col in zip(PARTICULAS.items(), C):
        with np.errstate(divide="ignore", under="ignore"):
            ax[0].plot(aa, np.log10(T_exacta(E, V0, aa*ANG, m)), color=col, label=f"{nom} (exacta)")
            ax[0].plot(aa, np.log10(T_aproximada(E, V0, aa*ANG, m)), color=col, ls="--", lw=1.3)
        kappa = np.sqrt(2*m*(V0-E))/hbar
        Te, Ta = T_exacta(E, V0, a_A*ANG, m), T_aproximada(E, V0, a_A*ANG, m)
        filas.append([nom, f"{kappa*ANG:.3f}", f"{kappa*a_A*ANG:.2f}", f"{Te:.3e}", f"{Ta:.3e}"])
    ax[0].axvline(a_A, color="0.4", ls=":")
    ax[0].set(xlabel="anchura de la barrera a / Å", ylabel=r"$\log_{10} T$", ylim=(-40, 0.5),
              title=f"V₀ = {V0_kJ:.0f} kJ/mol ({V0/EV:.2f} eV), E = {E_rel:.2f}·V₀  (– – aproximada)")
    ax[0].legend(fontsize=9, loc="lower left")
    # esquema de la barrera
    xs = np.array([-1.5, 0, 0, a_A, a_A, a_A+1.5])
    ax[1].plot(xs, [0, 0, V0_kJ, V0_kJ, 0, 0], color="k")
    ax[1].axhline(E_rel*V0_kJ, color=C[1], ls="--", label="energía de la partícula")
    ax[1].fill_between([0, a_A], 0, V0_kJ, color="0.85")
    ax[1].set(xlabel="x / Å", ylabel="V / kJ mol⁻¹", title="Barrera rectangular", ylim=(0, 1.3*V0_kJ))
    ax[1].legend(loc="upper right")
    qg.mostrar(fig)
    qg.tabla(["Partícula", "κ / Å⁻¹", "κa", "T exacta", "T aproximada"], filas)
    TH, TD = T_exacta(E, V0, a_A*ANG, PARTICULAS["H (protón)"]), T_exacta(E, V0, a_A*ANG, PARTICULAS["D (deuterón)"])
    print(f"Cociente T(H)/T(D) = {TH/TD:.3g}")


def panel_barrera():
    qg.panel(plot_barrera, {
        "V0_kJ": qg.deslizador(40.0, 5.0, 100.0, 1.0, "Altura V₀ / kJ mol⁻¹"),
        "E_rel": qg.deslizador(0.50, 0.05, 0.95, 0.05, "E / V₀"),
        "a_A":   qg.deslizador(0.50, 0.10, 3.00, 0.05, "Anchura a / Å")}, "barrera")


# ============================================= #
#   5. Doble pozo: inversión del amoniaco        #
# ============================================= #
X0_NH3  = 0.3814                    # Å, posición de los mínimos (modelo docente)
REF_NH3 = 0.793                     # cm^-1, desdoblamiento de inversión (valor redondeado)
REF_ND3 = 0.053                     # cm^-1


def mu_inversion(isotopo="NH₃"):
    isotopo = _nombre(isotopo)
    mX = MASAS["H"] if isotopo == "NH₃" else MASAS["D"]
    mN = MASAS["N"]
    return 3*mX*mN/(3*mX+mN)*m_u


def _doble_pozo(V0_cm, isotopo="NH₃", nlev=4, L=1.3, N=1400):
    x = np.linspace(-L, L, N+2)[1:-1]
    V = V0_cm*((x/X0_NH3)**2-1)**2*CM1/EV
    E, psi = resolver_1d(V, x, mu_inversion(isotopo), nlev=nlev)
    return x, V*EV/CM1, E*EV/CM1, psi


def desdoblamiento(V0_cm, isotopo="NH₃"):
    E = _doble_pozo(V0_cm, isotopo, nlev=2)[2]
    return E[1]-E[0]


# altura de barrera efectiva que reproduce el desdoblamiento de NH3
V0_NH3 = brentq(lambda v: desdoblamiento(v)-REF_NH3, 800.0, 6000.0, xtol=1e-3)


def autocomprobacion_nh3():
    tau = 1/(c_0*100*REF_NH3)*1e12
    qg.autocomprobacion("Autocomprobación 5 · Inversión del NH₃ (Δ = 0.793 cm⁻¹)", [
        dict(clave="nu_nh3", texto="Frecuencia de la transición entre los dos niveles", valor=c_0*100*REF_NH3/1e9,
             unidades="GHz", rtol=0.01, pista="ν = c·Δν̃, con c en cm/s."),
        dict(clave="tau_nh3", texto="Periodo de inversión τ = h/ΔE", valor=tau, unidades="ps", rtol=0.01,
             pista="τ = 1/ν."),
    ])


def plot_doble_pozo(V0_cm=None, isotopo="NH₃"):
    isotopo = _nombre(isotopo)
    if V0_cm is None: V0_cm = round(V0_NH3)
    x, V, E, psi = _doble_pozo(V0_cm, isotopo)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    ax[0].plot(x, V, color="k")
    for k in range(4):
        ax[0].axhline(E[k], color=C[k], lw=1.2, ls="-" if k % 2 == 0 else "--",
                      label=f"E$_{k}$/hc = {E[k]:.2f} cm$^{{-1}}$")
    ax[0].set(ylim=(0, 1.75*max(V0_cm, E[3])), xlabel="coordenada de inversión x / Å",
              ylabel=r"$E/hc$ / cm$^{-1}$", title=f"{isotopo}: V₀ = {V0_cm:.0f} cm⁻¹")
    ax[0].legend(fontsize=8, loc="upper center", ncol=2)
    for k, col in zip(range(2), C):
        ax[1].plot(x, psi[:, k], color=col, ls="-" if k == 0 else "--",
                   label=r"$\psi_0$ (simétrica)" if k == 0 else r"$\psi_1$ (antisimétrica)")
    ax[1].axvline(0, color="0.5", ls=":")
    ax[1].set(xlabel="x / Å", ylabel=r"$\psi$ / Å$^{-1/2}$", title="Los dos niveles más bajos")
    ax[1].legend(fontsize=9)
    qg.mostrar(fig)
    d01, d23 = E[1]-E[0], E[3]-E[2]
    print(f"Desdoblamiento Δ01 = {d01:.4f} cm⁻¹ ({d01*c_0*100/1e9:.3f} GHz) ; Δ23 = {d23:.3f} cm⁻¹")
    print(f"Periodo de inversión τ = h/Δ01 = {1e12/(c_0*100*d01):.1f} ps")


def panel_doble_pozo():
    qg.panel(plot_doble_pozo, {
        "V0_cm":   qg.deslizador(float(round(V0_NH3)), 1000.0, 3500.0, 10.0, "Barrera V₀ / cm⁻¹"),
        "isotopo": qg.selector(["NH₃", "ND₃"], "NH₃", "Molécula")}, "doble_pozo")


def calibrar_nh3():
    """Ajusta la barrera V0 para que el modelo reproduzca el desdoblamiento del NH3."""
    dH = desdoblamiento(V0_NH3, "NH₃")
    print(f"Barrera efectiva ajustada para reproducir el NH₃: V₀ = {V0_NH3:.0f} cm⁻¹ "
          f"({V0_NH3*CM1*NA/1000:.1f} kJ/mol), con x₀ = {X0_NH3:.3f} Å")
    qg.tabla(["", "μ / u", "Δ calculado / cm⁻¹", "Δ experimental / cm⁻¹", "papel"],
             [["NH₃", f"{mu_inversion('NH₃')/m_u:.3f}", f"{dH:.4f}", f"{REF_NH3}", "calibración"]])


def predecir_nd3():
    """Usa la barrera calibrada con NH3 para predecir el desdoblamiento del ND3 (sin dar el experimental)."""
    dH, dD = desdoblamiento(V0_NH3, "NH₃"), desdoblamiento(V0_NH3, "ND₃")
    print(f"Mismo potencial (V₀ = {V0_NH3:.0f} cm⁻¹, x₀ = {X0_NH3:.3f} Å); solo cambia la masa reducida:")
    qg.tabla(["", "μ / u", "Δ calculado / cm⁻¹", "papel"],
             [["NH₃", f"{mu_inversion('NH₃')/m_u:.3f}", f"{dH:.4f}", "calibración"],
              ["ND₃", f"{mu_inversion('ND₃')/m_u:.3f}", f"{dD:.4f}", "predicción"]])
    print(f"Cociente calculado Δ(NH₃)/Δ(ND₃) = {dH/dD:.1f}")


def tabla_nh3_nd3():
    dH, dD = desdoblamiento(V0_NH3, "NH₃"), desdoblamiento(V0_NH3, "ND₃")
    print(f"Barrera efectiva ajustada para reproducir NH₃: V₀ = {V0_NH3:.0f} cm⁻¹ "
          f"({V0_NH3*CM1*NA/1000:.1f} kJ/mol)")
    qg.tabla(["", "μ / u", "Δ calculado / cm⁻¹", "Δ experimental / cm⁻¹", "papel"],
             [["NH₃", f"{mu_inversion('NH₃')/m_u:.3f}", f"{dH:.4f}", f"{REF_NH3}", "calibración"],
              ["ND₃", f"{mu_inversion('ND₃')/m_u:.3f}", f"{dD:.4f}", f"{REF_ND3}", "predicción"]])
    print(f"Cociente Δ(NH₃)/Δ(ND₃): calculado {dH/dD:.1f} ; experimental {REF_NH3/REF_ND3:.1f}")


def plot_superposicion(t_frac=0.0):
    x, V, E, psi = _doble_pozo(V0_NH3, "NH₃", nlev=2)
    dx  = x[1]-x[0]
    tau = 1e12/(c_0*100*(E[1]-E[0]))
    ts  = np.linspace(0, 1, 121)
    PL  = []
    for t in ts:
        dens = np.abs((psi[:, 0]+np.exp(-2j*np.pi*t)*psi[:, 1])/np.sqrt(2))**2
        PL.append(np.sum(dens[x < 0])*dx)
    dens = np.abs((psi[:, 0]+np.exp(-2j*np.pi*t_frac)*psi[:, 1])/np.sqrt(2))**2
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0), constrained_layout=True)
    ax[0].plot(x, dens, color=C[2]); ax[0].fill_between(x, dens, color=C[2], alpha=0.2)
    ax[0].axvline(0, color="0.5", ls=":")
    ax[0].set(xlabel="x / Å", ylabel=r"$|\Psi(x,t)|^2$ / Å$^{-1}$", ylim=(0, 1.15*np.max(np.abs(psi[:, 0]+psi[:, 1])**2/2)),
              title=f"t = {t_frac:.2f} τ = {t_frac*tau:.1f} ps")
    ax[1].plot(ts, PL, color=C[0], label="izquierda"); ax[1].plot(ts, 1-np.array(PL), color=C[1], label="derecha")
    ax[1].axvline(t_frac, color="0.4", ls=":")
    ax[1].set(xlabel="t / τ", ylabel="probabilidad", title="¿En qué pozo está el N?")
    ax[1].legend()
    qg.mostrar(fig)


def panel_superposicion():
    qg.panel(plot_superposicion, {"t_frac": qg.deslizador(0.0, 0.0, 1.0, 0.05, "Tiempo t/τ")}, "superposicion")
