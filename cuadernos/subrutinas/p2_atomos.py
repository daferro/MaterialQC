# ============================================== #
#  Práctica 2 · Átomos: el átomo de helio y el   #
#  espectro del hidrógeno                         #
# ============================================== #
import numpy             as np
import matplotlib.pyplot as plt
from   scipy.signal      import find_peaks, savgol_filter

import qc_general as qg
from   qc_constants import HARTREE_EV, R_H, R_INF, h, c_0, EV

C = qg.COLORES

# ============================================= #
#         Datos de referencia (hartree)          #
# ============================================= #
# Energías no relativistas, núcleo fijo. "Exacta": cálculos de muy alta
# precisión (He: Sims y Hagstrom, 2002; resto: Turbiner, López Vieyra y
# Olivares-Pilón, 2019). Hartree-Fock: Clementi y Roetti (1974).
IONES   = {1: "H⁻", 2: "He", 3: "Li⁺", 4: "Be²⁺", 5: "B³⁺"}
E_EXACTA = {1: -0.527751016544, 2: -2.903724377034, 3: -7.279913412669,
            4: -13.655566238423, 5: -22.030971580243}
E_HF     = {1: -0.4879297, 2: -2.8616800, 3: -7.2364152, 4: -13.6112993, 5: -21.9862326}
I1_HE_EXP = 24.5874     # eV, NIST
I2_HE_EXP = 54.4178     # eV, NIST


# ============================================= #
#     1. Teoría de perturbaciones (1.er orden)   #
# ============================================= #
def perturbacion(Z=2):
    """E(0) = -Z^2 ; E(1) = 5Z/8  (hartree)."""
    return -Z**2, 5*Z/8


def autocomprobacion_perturbacion():
    E0, E1 = perturbacion(2)
    qg.autocomprobacion("Autocomprobación 2 · He por perturbaciones", [
        dict(clave="E0_He", texto="Energía de orden cero, $E^{(0)}$", valor=E0*HARTREE_EV, unidades="eV",
             rtol=0.005, pista="Dos electrones hidrogenoides con Z = 2: E = 2·(−Z²/2) hartree, y 1 hartree = 27.211 eV."),
        dict(clave="E01_He", texto="Energía hasta primer orden, $E^{(0)}+E^{(1)}$", valor=(E0+E1)*HARTREE_EV,
             unidades="eV", rtol=0.005, pista="E⁽¹⁾ = ⟨1/r₁₂⟩ = 5Z/8 hartree."),
    ])


# ============================================= #
#           2. Método variacional                #
# ============================================= #
def energia_terminos(zeta, Z=2):
    """T, V_ne, V_ee y E (hartree) para la función 1s(1)1s(2) con exponente zeta."""
    zeta = np.asarray(zeta, float)
    T   = zeta**2
    Vne = -2*Z*zeta
    Vee = 5*zeta/8
    return T, Vne, Vee, T+Vne+Vee


def zeta_optimo(Z=2):
    return Z - 5/16


def energia_variacional(Z=2):
    return -zeta_optimo(Z)**2


def autocomprobacion_variacional():
    qg.autocomprobacion("Autocomprobación 3 · He por el método variacional", [
        dict(clave="zeta_He", texto="Exponente óptimo $\\zeta$", valor=zeta_optimo(2), unidades="", atol=0.002,
             pista="Deriva E(ζ) = ζ² − 2Zζ + 5ζ/8 respecto a ζ e iguala a cero."),
        dict(clave="Evar_He", texto="Energía mínima $W$", valor=energia_variacional(2), unidades="hartree",
             rtol=0.002),
        dict(clave="Evar_He_eV", texto="Energía mínima $W$", valor=energia_variacional(2)*HARTREE_EV,
             unidades="eV", rtol=0.003),
    ])


def plot_energia_zeta(zeta=2.0, Z=2):
    zo = zeta_optimo(Z)
    zz = np.linspace(0.2, Z+1.5, 400)
    T, Vne, Vee, E = energia_terminos(zz, Z)
    Tz, Vnez, Veez, Ez = energia_terminos(zeta, Z)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    ax[0].plot(zz, E, color=C[0], label=r"$W(\zeta)$")
    ax[0].plot(zo, energia_variacional(Z), "o", color=C[1], ms=8, label=f"mínimo: ζ = {zo:.4f}")
    ax[0].plot(zeta, Ez, "x", color=C[3], ms=10, mew=2.5, label=f"ζ elegido = {zeta:.3f}")
    ax[0].axhline(E_EXACTA[Z], color="0.3", ls=":", label="energía exacta")
    ax[0].axhline(-Z**2+5*Z/8, color=C[2], ls="--", lw=1.3, label="perturbaciones (1.er orden)")
    ax[0].set(xlabel=r"exponente $\zeta$", ylabel=r"$W$ / $E_h$", title=f"{IONES[Z]} (Z = {Z})",
              ylim=(min(E.min(), E_EXACTA[Z])-0.15*Z, 0.3*Z))
    ax[0].legend(fontsize=8.5)
    for y, lab, col, ls in [(T, "cinética T", C[0], "-"), (Vne, "atracción $V_{ne}$", C[2], "--"),
                            (Vee, "repulsión $V_{ee}$", C[1], "-."), (E, "total W", C[3], "-")]:
        ax[1].plot(zz, y, color=col, ls=ls, label=lab)
    ax[1].axvline(zeta, color="0.4", ls=":")
    ax[1].axhline(0, color="0.3", lw=0.7)
    ax[1].set(xlabel=r"exponente $\zeta$", ylabel=r"energía / $E_h$", title="Contribuciones a la energía")
    ax[1].legend(fontsize=9)
    qg.mostrar(fig)
    V = Vnez+Veez
    print(f"ζ = {zeta:.4f}:  T = {Tz:+.5f}  V_ne = {Vnez:+.5f}  V_ee = {Veez:+.5f}  W = {Ez:+.5f} Eh")
    print(f"Teorema del virial: −V/T = {-V/Tz:.4f}  (vale 2 para la función exacta)")


def panel_helio():
    qg.panel(plot_energia_zeta, {
        "zeta": qg.deslizador(2.0, 0.3, 4.0, 0.0125, "Exponente ζ", formato=".4f"),
        "Z":    qg.deslizador(2, 1, 5, 1, "Carga nuclear Z", entero=True)}, "helio_variacional")


def plot_radial(Z=2):
    r = np.linspace(0, 4, 600)
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    filas = []
    for zeta, lab, col, ls in [(float(Z), f"ζ = Z = {Z} (sin apantallamiento)", C[2], "--"),
                               (zeta_optimo(Z), f"ζ óptimo = {zeta_optimo(Z):.4f}", C[0], "-"),
                               (1.0, "1s del átomo de H (ζ = 1)", "0.45", ":")]:
        D = 4*zeta**3*r**2*np.exp(-2*zeta*r)
        ax.plot(r, D, color=col, ls=ls, label=lab)
        filas.append([f"{zeta:.4f}", f"{1/zeta:.4f}", f"{1.5/zeta:.4f}"])
    ax.set(xlabel=r"$r$ / $a_0$", ylabel=r"$D(r)=4\pi r^2|\phi_{1s}|^2$ / $a_0^{-1}$",
           title="Distribución radial de un electrón")
    ax.legend()
    qg.mostrar(fig)
    qg.tabla(["ζ", "radio más probable / a₀", "radio medio ⟨r⟩ / a₀"], filas)


# ============================================= #
#        3. Comparación y energía de ionización  #
# ============================================= #
def tabla_helio():
    Z = 2
    E0, E1 = perturbacion(Z)
    Eexp = -(I1_HE_EXP+I2_HE_EXP)/HARTREE_EV
    filas = []
    for nombre, E in [("Electrones independientes (orden cero)", E0),
                      ("Perturbaciones, 1.er orden", E0+E1),
                      ("Variacional, ζ = Z = 2", float(energia_terminos(2.0, Z)[3])),
                      ("Variacional, ζ óptimo", energia_variacional(Z)),
                      ("Hartree–Fock (límite)", E_HF[Z]),
                      ("Exacta (no relativista, núcleo fijo)", E_EXACTA[Z])]:
        err = E-E_EXACTA[Z]
        filas.append([nombre, f"{E:.5f}", f"{E*HARTREE_EV:.2f}", f"{err*HARTREE_EV:+.2f}",
                      f"{100*err/abs(E_EXACTA[Z]):+.2f}"])
    qg.tabla(["Aproximación", "E / Eₕ", "E / eV", "error / eV", "error / %"], filas)
    print(f"Experimental: −(I₁ + I₂) = −{I1_HE_EXP+I2_HE_EXP:.3f} eV = {Eexp:.5f} Eh")
    print(f"Energía de correlación, E_exacta − E_HF = {E_EXACTA[Z]-E_HF[Z]:+.5f} Eh "
          f"= {(E_EXACTA[Z]-E_HF[Z])*HARTREE_EV:+.3f} eV")


def autocomprobacion_ionizacion():
    I_var = (-2.0 - energia_variacional(2))*HARTREE_EV
    qg.autocomprobacion("Autocomprobación 4 · Primera energía de ionización del He", [
        dict(clave="I1_var", texto="$I_1$ con la energía variacional óptima", valor=I_var, unidades="eV",
             rtol=0.005, pista="He → He⁺ + e⁻; E(He⁺) es la de un hidrogenoide con Z = 2."),
        dict(clave="I1_err", texto="Error relativo de ese $I_1$ frente al experimental (24.59 eV)",
             valor=100*(I_var-I1_HE_EXP)/I1_HE_EXP, unidades="%", atol=0.3,
             pista="error = 100·(calculado − experimental)/experimental; cuidado con el signo."),
    ])


def serie_isoelectronica():
    Zs = np.arange(1, 6)
    pt  = np.array([-Z**2+5*Z/8 for Z in Zs])
    var = np.array([energia_variacional(Z) for Z in Zs])
    hf  = np.array([E_HF[Z] for Z in Zs])
    ex  = np.array([E_EXACTA[Z] for Z in Zs])
    filas = [[IONES[Z], Z, f"{pt[i]:.4f}", f"{var[i]:.4f}", f"{hf[i]:.4f}", f"{ex[i]:.4f}", f"{ex[i]-hf[i]:+.4f}"]
             for i, Z in enumerate(Zs)]
    qg.tabla(["Especie", "Z", "Perturb. 1.er orden", "Variacional", "Hartree–Fock", "Exacta", "E correlación"],
             filas)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0), constrained_layout=True)
    ax[0].plot(Zs, (pt-ex)*HARTREE_EV, "s-", color=C[2], label="perturbaciones")
    ax[0].plot(Zs, (var-ex)*HARTREE_EV, "o-", color=C[0], label="variacional")
    ax[0].plot(Zs, (hf-ex)*HARTREE_EV, "^-", color=C[1], label="Hartree–Fock")
    ax[0].set(xlabel="Z", ylabel="error absoluto / eV", title="Error frente a la energía exacta", xticks=Zs)
    ax[0].legend()
    ax[1].plot(Zs, 100*(pt-ex)/np.abs(ex), "s-", color=C[2], label="perturbaciones")
    ax[1].plot(Zs, 100*(var-ex)/np.abs(ex), "o-", color=C[0], label="variacional")
    ax[1].plot(Zs, 100*(hf-ex)/np.abs(ex), "^-", color=C[1], label="Hartree–Fock")
    ax[1].set(xlabel="Z", ylabel="error relativo / %", title="Error relativo", xticks=Zs)
    ax[1].legend()
    qg.mostrar(fig)
    print("H⁻: el umbral de disociación H + e⁻ está en −0.5 Eh.")
    print(f"   variacional: {var[0]:.4f} Eh  ·  Hartree–Fock: {hf[0]:.4f} Eh  ·  exacta: {ex[0]:.4f} Eh")


# ============================================= #
#         4. El espectro del hidrógeno            #
# ============================================= #
# Longitudes de onda en AIRE de la serie de Balmer (NIST Handbook of Basic
# Atomic Spectroscopic Data), n = 3..9  ->  n = 2
BALMER_AIRE = {3: 656.279, 4: 486.135, 5: 434.047, 6: 410.174, 7: 397.007, 8: 388.905, 9: 383.538}
N_AIRE = 1.000277   # índice de refracción aproximado del aire en el visible


def espectro_sintetico(semilla=2026):
    """Simula el espectro de emisión de una lámpara de hidrógeno registrado con un
    espectrómetro docente (resolución ~0.6 nm, longitudes de onda en aire).
    Incluye ruido y una línea que NO pertenece al hidrógeno."""
    rng = np.random.default_rng(semilla)
    lam = np.arange(360.0, 700.0, 0.05)
    I   = 0.010 + 0.006*np.exp(-((lam-450)/120)**2)
    sig = 0.60/2.3548
    intens = {3: 1.00, 4: 0.42, 5: 0.21, 6: 0.12, 7: 0.075, 8: 0.045, 9: 0.03}
    for n, l0 in BALMER_AIRE.items():
        I += intens[n]*np.exp(-0.5*((lam-l0)/sig)**2)
    I += 0.09*np.exp(-0.5*((lam-589.3)/sig)**2)      # impureza de sodio
    I += rng.normal(0, 0.0035, lam.size)
    return lam, I/I.max()


def cargar_espectro(fichero):
    """Lee un espectro propio: dos columnas (longitud de onda / nm, intensidad)."""
    datos = np.loadtxt(fichero, delimiter=None if fichero.endswith(".txt") else ",", comments="#")
    return datos[:, 0], datos[:, 1]/np.max(datos[:, 1])


def localizar_picos(lam, I, prominencia=0.015):
    paso = lam[1]-lam[0]
    ventana = max(5, int(round(0.5/paso)) | 1)             # suavizado de ~0.5 nm
    Is  = savgol_filter(I, ventana, 2)
    idx, _ = find_peaks(Is, prominence=prominencia, width=0.25/paso, distance=int(1.0/paso))
    idx = idx[np.argsort(-lam[idx])]                      # de mayor a menor λ
    # centro refinado con una parábola por los tres puntos más altos
    centros = []
    for i in idx:
        y0, y1, y2 = Is[i-1], Is[i], Is[i+1]
        d = 0.5*(y0-y2)/(y0-2*y1+y2)
        centros.append(lam[i]+d*(lam[1]-lam[0]))
    return np.array(centros), Is[idx]


def plot_espectro(lam, I, prominencia=0.015, zoom=(360, 700)):
    centros, alturas = localizar_picos(lam, I, prominencia)
    fig, ax = plt.subplots(figsize=(12, 4.3), constrained_layout=True)
    ax.plot(lam, I, color="k", lw=1.0)
    for k, (c, a) in enumerate(zip(centros, alturas), start=1):
        if zoom[0] <= c <= zoom[1]:
            ax.annotate(f"{k}", (c, a), xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=10, color=C[1], fontweight="bold")
    ax.set(xlim=zoom, ylim=(0, 1.12*max(alturas[(centros >= zoom[0]) & (centros <= zoom[1])], default=1)),
           xlabel="longitud de onda (en aire) / nm", ylabel="intensidad relativa",
           title="Espectro de emisión de la lámpara (los números identifican los picos)")
    qg.mostrar(fig)
    qg.tabla(["Pico", "λ (aire) / nm", "intensidad relativa"],
             [[k, f"{c:.2f}", f"{a:.3f}"] for k, (c, a) in enumerate(zip(centros, alturas), start=1)])
    return centros


def panel_espectro(lam, I):
    qg.panel(lambda zmin, ancho: plot_espectro(lam, I, zoom=(zmin, min(zmin+ancho, 700))), {
        "zmin":  qg.deslizador(360.0, 360.0, 680.0, 5.0, "Desde λ / nm"),
        "ancho": qg.deslizador(340.0, 10.0, 340.0, 5.0, "Anchura de la ventana / nm")}, "espectro_H")


def autocomprobacion_balmer():
    lam32 = 1e9/(R_H*(1/4-1/9))
    qg.autocomprobacion("Autocomprobación 1 · Serie de Balmer (modelo de Rydberg, en vacío)", [
        dict(clave="lam32", texto="λ de la transición n = 3 → 2 con $R_{\\rm H}$ = 109 677.6 cm⁻¹",
             valor=lam32, unidades="nm", rtol=0.0008, pista="1/λ = R_H (1/2² − 1/3²); R_H en nm⁻¹ = 1.096776·10⁻²."),
        dict(clave="lim_balmer", texto="Límite de la serie de Balmer ($n\\to\\infty$)", valor=4e9/R_H,
             unidades="nm", rtol=0.0008),
        dict(clave="Eion_n2", texto="Energía para ionizar un átomo de H desde n = 2", valor=h*c_0*R_H/4/EV,
             unidades="eV", rtol=0.003),
    ])


def ajuste_balmer(lam_medidas, n_superior, nf=2, medio="aire"):
    lam_medidas = np.asarray(lam_medidas, float)
    n_superior  = np.asarray(n_superior, float)
    if lam_medidas.shape != n_superior.shape or len(lam_medidas) < 3:
        print("Necesitas al menos tres picos, y el mismo número de picos que de números cuánticos."); return
    lam_vac = lam_medidas*N_AIRE if medio == "aire" else lam_medidas
    x = 1/n_superior**2
    y = 1e7/lam_vac                                  # cm^-1
    A = np.column_stack([x, np.ones_like(x)])
    (pend, ordo), res, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y-(pend*x+ordo)
    s2 = np.sum(resid**2)/max(len(x)-2, 1)
    cov = s2*np.linalg.inv(A.T@A)
    R, uR = -pend, np.sqrt(cov[0, 0])
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    xx = np.linspace(0, max(x)*1.08, 50)
    ax[0].plot(xx, (pend*xx+ordo)/1000, color=C[0], label="ajuste lineal")
    ax[0].plot(x, y/1000, "o", color=C[1], ms=8, label="picos asignados")
    ax[0].plot(0, ordo/1000, "s", color="k", label="ordenada en el origen")
    for xi, yi, n in zip(x, y, n_superior):
        ax[0].annotate(f"n={int(n)}", (xi, yi/1000), xytext=(5, 4), textcoords="offset points", fontsize=9)
    ax[0].set(xlabel=r"$1/n^2$", ylabel=r"$1/\lambda$ / 10$^3$ cm$^{-1}$", title="Linealización de Rydberg")
    ax[0].legend()
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].plot(n_superior, resid, "o", color=C[3], ms=8)
    ax[1].set(xlabel="n (nivel superior)", ylabel=r"residuo / cm$^{-1}$", title="Residuos (dato − ajuste)",
              xticks=n_superior.astype(int))
    qg.mostrar(fig)
    print(f"Medio: {medio}" + (f" (λ_vacío = {N_AIRE}·λ_aire)" if medio == "aire" else ""))
    print(f"R (de la pendiente)      = {R:.0f} ± {uR:.0f} cm⁻¹   ·   R_H teórica = {R_H/100:.1f} cm⁻¹")
    print(f"R/4 (de la ordenada)     = {ordo:.0f} cm⁻¹  →  límite de la serie = {1e7/ordo:.2f} nm")
    print(f"Ionización desde n = 2   = {h*c_0*ordo*100/EV:.3f} eV")
    print(f"Ionización desde n = 1   = {h*c_0*R*100/EV:.3f} eV")
    print(f"Coherencia: ordenada/(R/4) − 1 = {100*(4*ordo/R-1):+.2f} %")
    print(f"Desviación típica de los residuos = {np.sqrt(s2):.1f} cm⁻¹")
    return R


def analizar_asignacion(centros, picos, n_superior, medio="aire"):
    """Ajuste de Rydberg con los picos elegidos por el estudiante (numerados desde 1)."""
    if picos is None or n_superior is None:
        print("✋ Completa antes PICOS_BALMER y N_SUPERIOR en la celda anterior (decisión tuya).")
        return
    picos, n_superior = list(picos), list(n_superior)
    if len(picos) != len(n_superior):
        print("PICOS_BALMER y N_SUPERIOR deben tener el mismo número de elementos."); return
    if any((not isinstance(k, (int, np.integer))) or k < 1 or k > len(centros) for k in picos):
        print(f"Los picos se numeran de 1 a {len(centros)}."); return
    if any(n <= 2 for n in n_superior):
        print("En la serie de Balmer el nivel superior debe tener n > 2."); return
    if medio not in ("aire", "vacío"):
        print("MEDIO debe ser 'aire' o 'vacío'."); return
    lam = np.array([centros[k-1] for k in picos])
    return ajuste_balmer(lam, n_superior, medio=medio)


def _preguntar(texto):
    """input() que devuelve None si no hay entrada interactiva."""
    try:
        return input(texto).strip()
    except Exception:
        return None


def asignar_y_ajustar(centros, picos=None, n_superior=None, medio=None):
    """Pide la asignación pico a pico (número del pico y n de su nivel superior)
    y hace el ajuste de Rydberg. Pulsar Intro sin escribir nada termina la asignación.
    El medio (aire o vacío) se elige después con dos botones.
    Si se dan picos y n_superior, no pregunta (útil para ejecuciones sin interacción)."""
    nc = len(centros)
    if picos is None or n_superior is None:
        if qg.ESTATICO:
            print("Ejecución sin interacción: vuelve a ejecutar esta celda en Colab para asignar los picos.")
            return
        print("Asigna los picos a la serie de Balmer, uno a uno:")
        print("  · escribe el número de un pico (columna «Pico» de la tabla) y pulsa Intro;")
        print("  · después, escribe el n de su nivel superior y pulsa Intro.")
        print("Cuando hayas terminado, pulsa Intro sin escribir nada.\n")
        picos, n_superior = [], []
        while True:
            r = _preguntar("Pico (Intro para terminar): ")
            if r is None:
                print("No se puede preguntar en este entorno."); return
            if r == "":
                if len(picos) >= 3:
                    break
                print(f"   Necesitas al menos tres picos para el ajuste (llevas {len(picos)}).")
                continue
            if not r.isdigit() or not 1 <= int(r) <= nc:
                print(f"   Escribe un número de pico del 1 al {nc}."); continue
            k = int(r)
            if k in picos:
                print(f"   El pico {k} ya está asignado (n = {n_superior[picos.index(k)]})."); continue
            while True:
                rn = _preguntar(f"   n del nivel superior del pico {k} ({centros[k-1]:.2f} nm): ")
                if rn is None:
                    print("No se puede preguntar en este entorno."); return
                if rn.isdigit() and int(rn) > 2 and int(rn) not in n_superior:
                    break
                if rn.isdigit() and int(rn) in n_superior:
                    print(f"   n = {rn} ya está asignado al pico {picos[n_superior.index(int(rn))]}.")
                else:
                    print("   En la serie de Balmer el nivel superior es un entero mayor que 2.")
            picos.append(k); n_superior.append(int(rn))
        orden = np.argsort(picos)
        print("\nTu asignación:")
        qg.tabla(["Pico", "λ / nm", "n superior"],
                 [[picos[i], f"{centros[picos[i]-1]:.2f}", n_superior[i]] for i in orden])
    if medio is not None:
        return analizar_asignacion(centros, picos, n_superior, medio)
    # el medio se elige con dos botones; el ajuste se rehace al cambiarlo
    print()
    boton = (qg.w.ToggleButtons(options=["aire", "vacío"], value="aire",
                                description="Medido en:", style={"description_width": "initial"})
             if qg.w is not None else "aire")
    qg.panel(lambda medio: analizar_asignacion(centros, picos, n_superior, medio),
             {"medio": boton}, "ajuste_rydberg")
