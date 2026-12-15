# ============================================== #
#  Utilidades comunes de los cuadernos de        #
#  Química Cuántica                              #
#  - estilo de las figuras                       #
#  - tablas                                      #
#  - autocomprobaciones (no muestran la solución)#
#  - paneles interactivos con botón de descarga  #
# ============================================== #
import os
import re
import numpy             as np
import matplotlib
import matplotlib.pyplot as plt
from   IPython.display   import display, Markdown, HTML

try:
    import ipywidgets as w
except ImportError:          # el cuaderno funciona también sin widgets
    w = None

try:
    from google.colab import files as _colab_files
except ImportError:
    _colab_files = None

# Si QC_ESTATICO=1 los paneles se ejecutan una vez con los valores por
# defecto (útil sin widgets o para comprobar el cuaderno de principio a fin).
ESTATICO = (w is None) or os.environ.get("QC_ESTATICO", "0") == "1"

COLORES = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
ULTIMA  = {"fig": None}


# ============================================= #
#             Estilo de las figuras             #
# ============================================= #
def estilo():
    plt.rcParams.update({
        "text.usetex": False, "mathtext.fontset": "dejavusans",
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 12,
        "axes.grid": True, "grid.alpha": 0.25,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "figure.dpi": 100,
        "legend.fontsize": 10, "legend.framealpha": 0.9,
    })


def mostrar(fig):
    """Guarda la figura como 'última figura' (para descargarla) y la muestra."""
    ULTIMA["fig"] = fig
    plt.show()
    plt.close(fig)


def descargar_figura(nombre="figura"):
    fig = ULTIMA["fig"]
    if fig is None:
        print("Todavía no hay ninguna figura: ejecuta antes una celda con un gráfico.")
        return
    fname = re.sub(r"[^A-Za-z0-9_.-]", "_", nombre)
    if not fname.endswith((".png", ".svg", ".pdf")): fname += ".png"
    fig.savefig(fname, bbox_inches="tight", dpi=200)
    if _colab_files is not None:
        _colab_files.download(fname)
    else:
        print(f"Figura guardada como '{fname}' en la carpeta del cuaderno.")


# ============================================= #
#                    Tablas                     #
# ============================================= #
def tabla(cabeceras, filas):
    md  = "| " + " | ".join(map(str, cabeceras)) + " |\n"
    md += "|" + "|".join([":---:"]*len(cabeceras)) + "|\n"
    md += "\n".join("| " + " | ".join(map(str, f)) + " |" for f in filas)
    display(Markdown(md))


# ============================================= #
#     Paneles interactivos (sliders + botón)    #
# ============================================= #
def deslizador(valor, minimo, maximo, paso, texto, entero=False, formato=None):
    """Crea un deslizador (o devuelve el valor si no hay widgets)."""
    if w is None: return valor
    args = dict(value=valor, min=minimo, max=maximo, step=paso, description=texto,
                continuous_update=False, style={"description_width": "170px"},
                layout=w.Layout(width="560px"))
    if entero: return w.IntSlider(**args)
    if formato: args["readout_format"] = formato
    return w.FloatSlider(**args)


def selector(opciones, valor, texto):
    if w is None: return valor
    return w.Dropdown(options=opciones, value=valor, description=texto,
                      style={"description_width": "170px"}, layout=w.Layout(width="560px"))


def panel(funcion, controles, nombre_figura="figura"):
    """Muestra los controles, un botón de descarga y la salida de 'funcion'."""
    if ESTATICO:
        valores = {k: (c.value if (w is not None and hasattr(c, "value")) else c)
                   for k, c in controles.items()}
        funcion(**valores)
        return
    try:
        from google.colab import output
        output.enable_custom_widget_manager()
    except Exception:
        pass
    boton = w.Button(description="Descargar la figura", icon="download",
                     button_style="primary", layout=w.Layout(width="220px"))
    boton.on_click(lambda _b: descargar_figura(nombre_figura))
    salida = w.interactive_output(funcion, controles)
    display(w.VBox(list(controles.values()) + [boton]), salida)


# ============================================= #
#   Autocomprobaciones de cálculos hechos a mano #
# ============================================= #
# El estudiante escribe SU valor; el cuaderno solo dice si coincide con el
# suyo propio (dentro de una tolerancia). El valor correcto nunca se muestra.
REGISTRO = {}


def _a_numero(texto):
    t = str(texto).strip().replace(" ", "")
    t = t.replace(",", ".")
    t = re.sub(r"[x×·\*]10\^?\(?([-+−]?\d+)\)?", r"e\1", t)
    t = t.replace("−", "-")
    return float(t)


def _evaluar(item, texto):
    try:
        valor = _a_numero(texto)
    except ValueError:
        return False, "Escribe un número, con punto decimal (por ejemplo 0.123, 1.23e-1 o 1.23x10^-1)."
    correcto = item["valor"]
    tol = max(item.get("atol", 0.0), item.get("rtol", 0.02)*abs(correcto))
    item["intentos"] += 1
    if abs(valor-correcto) <= tol:
        item["ok"] = True
        return True, "✅ Correcto: tu resultado coincide con el del cuaderno."
    msg = "❌ Todavía no. "
    if valor != 0 and abs(valor+correcto) <= tol:
        msg += "El módulo es correcto: revisa el signo."
    elif valor != 0 and correcto != 0 and valor*correcto > 0:
        pot = np.log10(valor/correcto)
        if abs(pot-round(pot)) < 0.03 and round(pot) != 0:
            msg += "Las cifras parecen correctas: revisa las unidades (potencias de diez)."
        else:
            msg += "Revisa el cálculo."
    else:
        msg += "Revisa el cálculo."
    if item.get("pista") and item["intentos"] >= 2:
        msg += f" Pista: {item['pista']}"
    return False, msg


def autocomprobacion(titulo, items):
    """items: lista de diccionarios con las claves
         'clave', 'texto', 'valor', 'unidades', 'rtol' o 'atol', 'pista' (opcional)."""
    for it in items:
        it.setdefault("unidades", ""); it["intentos"] = 0; it["ok"] = False
        REGISTRO[it["clave"]] = it
    if w is None or ESTATICO:
        print(f"🧮 {titulo}")
        print("Comprueba cada valor con:  comprobar('clave', tu_valor)")
        for it in items:
            u = f" [{it['unidades']}]" if it["unidades"] else ""
            print(f"   · clave '{it['clave']}': {it['texto']}{u}")
        return
    filas = [w.HTML(f"<b>🧮 {titulo}</b><br><i>Escribe tu resultado y pulsa «Comprobar». "
                    "El cuaderno no muestra la solución.</i>")]
    for it in items:
        u = f" [{it['unidades']}]" if it["unidades"] else ""
        etiqueta = w.HTMLMath(f"{it['texto']}{u}", layout=w.Layout(width="360px"))
        caja = w.Text(placeholder="tu valor", layout=w.Layout(width="140px"))
        boton = w.Button(description="Comprobar", layout=w.Layout(width="110px"))
        resultado = w.HTML("")
        def _accion(_b, it=it, caja=caja, resultado=resultado):
            ok, msg = _evaluar(it, caja.value)
            color = "#007a3d" if ok else "#b00020"
            resultado.value = f"<span style='color:{color}'>{msg}</span>"
        boton.on_click(_accion)
        filas.append(w.VBox([w.HBox([etiqueta, caja, boton]), resultado]))
    display(w.VBox(filas, layout=w.Layout(border="1px solid #bbb", padding="8px", width="760px")))


def comprobar(clave, valor_estudiante):
    """Alternativa sin widgets: comprobar('E1', 0.376)."""
    if clave not in REGISTRO:
        print("Clave desconocida. Ejecuta antes la celda de autocomprobación correspondiente.")
        return False
    ok, msg = _evaluar(REGISTRO[clave], valor_estudiante)
    print(msg)
    return ok


def resumen_autocomprobaciones():
    """Lista qué autocomprobaciones se han superado (útil para repasar antes del control)."""
    if not REGISTRO:
        print("No se ha ejecutado ninguna autocomprobación."); return
    filas = [[it["texto"], "✅" if it["ok"] else "—", it["intentos"]] for it in REGISTRO.values()]
    tabla(["Cálculo a mano", "Superada", "Intentos"], filas)
