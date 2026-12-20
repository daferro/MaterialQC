# Material de Química Cuántica

Material para las prácticas de ordenador de la asignatura de Química Cuántica (2.º curso del Grado en Química): tres cuadernos de Jupyter, los módulos de Python que usan y los documentos que acompañan a la materia (diagnóstico inicial, lecturas previas y modelos de pruebas). Los cuadernos combinan modelos físicos, cálculo numérico, representaciones gráficas y cuestiones de interpretación para relacionar los fundamentos de la mecánica cuántica con el comportamiento de átomos y moléculas.

Hay tres prácticas de 2 h, que siguen la secuencia del temario (sistemas sencillos, átomos y moléculas), y una cuarta sesión de repaso y control. No se necesita saber programar: Python es una herramienta, no un objetivo de aprendizaje. Conviene haber visto en clase los temas de cada práctica.

Estos materiales han sido preparados para la plaza *C02196* (concurso de acceso *65T/26*).

## Contenido

### Práctica 1 — Sistemas cuánticos sencillos: la caja, el oscilador y el efecto túnel

*Temas 3 y 4.* Funciones de onda y niveles de la partícula en una caja, y resolución numérica de la ecuación de Schrödinger por diferencias finitas, comprobada frente a la solución analítica. Como aplicación química se usa el modelo de electrón libre para los espectros de polienos, calibrando el modelo con una molécula y contrastando sus predicciones con las demás. La vibración del HCl se estudia como oscilador armónico, con la probabilidad en la región clásicamente prohibida, el principio de correspondencia y el efecto isotópico.

El efecto túnel se introduce con una barrera rectangular finita (dependencia con la masa, la anchura y la altura, y aplicación al microscopio de efecto túnel) y con un doble pozo para la inversión del amoniaco (NH₃ frente a ND₃). Como ampliación se incluye la evolución temporal de una superposición de estados.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/daferro/MaterialQC/blob/main/cuadernos/QC_Practica1.ipynb)

### Práctica 2 — Átomos: el espectro del hidrógeno y la energía del helio

*Temas 1, 6, 7 y 8.* La práctica empieza por el único átomo que se resuelve exactamente. Hay que identificar las líneas de la serie de Balmer en el espectro de emisión de una lámpara de hidrógeno, asignar los números cuánticos y obtener la constante de Rydberg y las energías de ionización mediante un ajuste lineal. Una asignación errónea o un pico ajeno al hidrógeno se detectan en el propio ajuste. El espectro incluido es **simulado**, y se puede sustituir por uno propio.

Después se trata el átomo de helio, que ya no tiene solución exacta, por perturbaciones de primer orden y por el método variacional, con el exponente orbital como parámetro: carga nuclear efectiva, apantallamiento, distribución radial y teorema del virial. Las aproximaciones se comparan con el límite Hartree–Fock y con la energía exacta para separar el error debido a la forma del orbital de la energía de correlación. Se calcula la energía de ionización y se estudia la serie isoelectrónica, incluido el ion hidruro.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/daferro/MaterialQC/blob/main/cuadernos/QC_Practica2.ipynb)

### Práctica 3 — La molécula H₂⁺ y el método variacional lineal

*Temas 7 y 9.* Orbitales σg y σu* y curva de energía potencial del H₂⁺ con la base mínima de orbitales 1s, a partir de las integrales de solapamiento, de Coulomb y de resonancia. Después se mejora la base de tres formas: con una función 1s adicional que se puede desplazar a lo largo del eje internuclear (mientras se observa el perfil de densidad electrónica sobre el eje y cómo la energía se acerca a la exacta), optimizando el exponente orbital y añadiendo funciones de polarización 2pσ. Todas las aproximaciones se comparan con la energía exacta a la misma geometría. Las integrales que no tienen expresión sencilla se calculan numéricamente y se contrastan con las analíticas.

El análisis aborda el significado de los coeficientes en una base no ortogonal, la dependencia lineal y el efecto de la polarización sobre la densidad electrónica. Los ejercicios se basan en Ferro-Costas *et al.*, *EDULEARN16 Proceedings*, 8943–8951 (2016).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/daferro/MaterialQC/blob/main/cuadernos/QC_Practica3.ipynb)

### Documentos

En la carpeta `documentos` están, en PDF, el diagnóstico inicial y la lectura previa para el alumnado, y los modelos de las pruebas, incluidos para el tribunal de la plaza:

- [`diagnostico_inicial.pdf`](documentos/diagnostico_inicial.pdf): prueba breve y sin nota que se hace en la primera clase del curso (unos 10 minutos). Seis preguntas de opción múltiple sobre las herramientas matemáticas que necesita la materia (gráficas, derivadas, integrales, números complejos, vectores propios y unidades), para saber qué conviene repasar antes de usarlas.
- [`practicas-lectura_previa.pdf`](documentos/practicas-lectura_previa.pdf): lectura que hay que hacer antes de cada sesión (unos 15–20 minutos), con las ecuaciones que se usan, las ideas nuevas de cada práctica, las unidades y constantes, y la estructura de la memoria.
- [`practicas-modelo_minipruebas.pdf`](documentos/practicas-modelo_minipruebas.pdf): modelo de las pruebas previas, incluido para el tribunal de la plaza. Son pruebas tipo test de seis preguntas sobre la lectura previa, al comienzo de cada práctica.
- [`practicas-modelo_control.pdf`](documentos/practicas-modelo_control.pdf): modelo del control de prácticas, incluido para el tribunal de la plaza. El control es individual, se hace en la última sesión, en papel y sin ordenador, y usa figuras y resultados de los cuadernos obtenidos con parámetros distintos de los de las prácticas.

## Estructura del repositorio

```
├── README.md
├── LICENSE
├── cuadernos/
│   ├── QC_Practica1-20261216.ipynb
│   ├── QC_Practica2-20261217.ipynb
│   ├── QC_Practica3-20261216.ipynb
│   └── subrutinas/
│       ├── qc_constants.py    constantes físicas (CODATA 2022)
│       ├── qc_general.py      estilo de las figuras, tablas, autocomprobaciones y paneles interactivos
│       ├── p1_sistemas.py     funciones de la práctica 1
│       ├── p2_atomos.py       funciones de la práctica 2
│       └── p3_h2plus.py       funciones de la práctica 3
└── documentos/
    ├── diagnostico_inicial.pdf
    ├── practicas-lectura_previa.pdf
    ├── practicas-modelo_minipruebas.pdf
    └── practicas-modelo_control.pdf
```

Los cálculos están en los módulos de la carpeta `cuadernos/subrutinas`, y su código está abierto. Los cuadernos contienen las explicaciones, las ecuaciones que se evalúan y las celdas que llaman a esas funciones; estas celdas están ocultas por defecto en Colab y se muestran con doble clic.

## Cómo utilizar los cuadernos

### Google Colab

1. Accede a la práctica mediante su botón **Open In Colab**. Colab pide iniciar sesión con una cuenta de Google para ejecutar las celdas.
2. Guarda una copia en tu Drive (*Archivo → Guardar una copia en Drive*) para conservar tus predicciones, reflexiones y respuestas.
3. Ejecuta primero la celda **Preparar el entorno**, que descarga las subrutinas de este repositorio, y después el resto de las celdas en orden.

### Ejecución local con Jupyter

Los cuadernos utilizan **Python**, **NumPy**, **SciPy**, **Matplotlib** e **IPython**. Los controles interactivos emplean **ipywidgets**. No es necesario instalar LaTeX.

Con Python disponible, preferiblemente en un entorno virtual:

```bash
python -m pip install jupyterlab numpy scipy matplotlib ipython ipywidgets
python -m jupyterlab
```

Clona o descarga el repositorio completo, de modo que la carpeta `subrutinas` quede junto a los cuadernos, dentro de `cuadernos`. Si la primera celda no puede descargar las subrutinas, usa esa copia local.

### Controles interactivos y autocomprobaciones

- Los paneles con deslizadores permiten explorar cada modelo y llevan un botón para **descargar la figura**.
- Las **autocomprobaciones** piden un valor calculado a mano y solo indican si coincide con el del cuaderno, sin mostrar nunca la solución. Avisan cuando el error parece de signo o de unidades y, a partir del segundo intento, dan una pista. Si los widgets no están disponibles, se puede comprobar un valor escribiendo `comprobar("clave", valor)` en una celda.
- Para ejecutar los cuadernos de principio a fin sin interacción (por ejemplo, para revisarlos), define la variable de entorno `QC_ESTATICO=1`. Los paneles se ejecutarán entonces una vez con sus valores por defecto.

## Enfoque docente

Las actividades siguen una secuencia de **predicción, cálculo, comprobación e interpretación**, señalada en los cuadernos con estos símbolos:

| Símbolo | Actividad |
|:---:|---|
| ✍️ | **Predice primero**: escribir una predicción razonada antes de ejecutar la celda |
| 🧮 | **Autocomprobación**: un cálculo a mano que el cuaderno verifica sin revelar el resultado |
| ❓ | **Cuestión**: pregunta numerada que se responde en la memoria de la práctica |
| 🪞 | **Autorreflexión**: contrastar la predicción con el resultado e identificar qué idea falló |
| 🔬 | **Ampliación**: contenido opcional |

No hay guion aparte. Cada sesión empieza con una prueba breve sobre la lectura previa. En los dos días siguientes, el alumnado entrega una **memoria** de 1 a 3 páginas con los resultados obtenidos (con sus parámetros y unidades), las respuestas a las cuestiones y una declaración del uso de inteligencia artificial. Las predicciones y las autorreflexiones se quedan en el cuaderno de cada estudiante y no se califican. La última sesión termina con un **control individual en papel**. Cada cuaderno acaba con un apartado que resume lo que hay que saber hacer para ese control.

Las referencias científicas, las constantes y la procedencia de los datos se documentan al final de cada cuaderno.

## Autoría

**David Ferro-Costas**

## Licencia

Este proyecto se distribuye bajo la **licencia MIT**. Consulta el archivo [LICENSE](LICENSE) para conocer sus términos.
