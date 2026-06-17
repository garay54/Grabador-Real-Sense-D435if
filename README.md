# RealSense D435i / D435if Capture Suite

## Portfolio summary / Resumen de portafolio

Grabador-Real-Sense-D435if provides capture and extraction tools for Intel RealSense depth-camera workflows. It supports RGB/depth capture, headless recording, and point-cloud extraction for later computer vision or infrastructure-inspection experiments.

Grabador-Real-Sense-D435if ofrece herramientas de captura y extraccion para flujos de trabajo con camaras de profundidad Intel RealSense. Soporta captura RGB/profundidad, grabacion sin interfaz y extraccion de nubes de puntos para experimentos posteriores de vision por computadora o inspeccion de infraestructura.

**Technologies / Tecnologias:** Python, Intel RealSense SDK, RGB-D capture, point clouds.

**Project status / Estado:** Practical utility repository for data acquisition.

**Next steps / Proximos pasos:** consolidate overlapping RealSense scripts, add platform notes, and document example capture sessions.

---

# RealSense D435i — Suite de Captura y Análisis 3D

Conjunto de herramientas Python para capturar, grabar y procesar los **4 canales** de la cámara **Intel RealSense D435i** (RGB, Profundidad, IR Izquierdo, IR Derecho), además de extraer nubes de puntos 3D y medir longitudes reales de grietas en el espacio.

---

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `grabador_realsense.py` | Interfaz gráfica (Tkinter) para capturar y grabar en tiempo real |
| `grabar_headless.py` | Grabador sin interfaz — corre y graba de inmediato, detiene con **Q** |
| `extraer_nube_puntos.py` | Extrae nubes de puntos 3D (`.ply`) desde sesiones grabadas |
| `requirements.txt` | Dependencias del proyecto |

---

## Canales soportados

La D435i expone 4 streams independientes, todos activables:

| Canal | Formato | Resoluciones disponibles |
|---|---|---|
| **RGB (Color)** | BGR 8-bit | 1280×720, 848×480, 640×480, 640×360, 424×240 |
| **Profundidad (Depth)** | Z16 (uint16, mm) | 1280×720, 848×480, 640×480, 640×360, 424×240 |
| **IR Izquierdo** | Y8 (grayscale) | Igual que Depth (sensor compartido) |
| **IR Derecho** | Y8 (grayscale) | Igual que Depth (sensor compartido) |

> Los canales IR y Depth comparten el mismo módulo de sensor, por lo que deben usar **la misma resolución**.

---

## Instalación

```bash
# 1. Crear entorno virtual (recomendado)
python -m venv venv
venv\Scripts\activate          # Windows

# 2. Instalar dependencias
pip install -r requirements.txt
```

> **Requisito del sistema:** Intel RealSense SDK 2.0  
> Descarga: https://github.com/IntelRealSense/librealsense/releases

---

## Uso

### 1. Grabador con interfaz gráfica

```bash
python grabador_realsense.py
```

Abre una ventana con **preview en tiempo real de los 4 canales** (grilla 2×2) y controles para:

- Activar/desactivar canales individuales (RGB, Depth, IR L, IR R)
- Configurar resolución independiente para Color y para Depth/IR
- Seleccionar FPS (6 / 15 / 30 / 60 / 90)
- Elegir carpeta de destino
- Iniciar y detener grabación con un solo botón
- Ver estadísticas en vivo (frames, tiempo, FPS real)

**Flujo de trabajo:**

1. Marca los canales que deseas grabar
2. Elige resolución y FPS
3. Selecciona la carpeta de destino
4. Haz clic en **▶ Conectar cámara**
5. Haz clic en **⏺ Iniciar grabación**
6. Haz clic en **⏹ Detener grabación** para guardar

---

### 2. Grabador sin interfaz (headless)

```bash
python grabar_headless.py
```

- Inicia la grabación **de inmediato** en los 4 canales simultáneamente
- Muestra una ventana de preview 2×2 con estadísticas en tiempo real
- Presiona **Q** en la ventana para detener y guardar

Parámetros configurables al inicio del archivo:

| Variable | Valor por defecto | Descripción |
|---|---|---|
| `COLOR_W/H` | `1280 × 720` | Resolución RGB |
| `DEPTH_W/H` | `848 × 480` | Resolución Depth / IR |
| `FPS` | `30` | Frames por segundo |
| `SAVE_DIR` | `grabaciones` | Carpeta raíz de salida |

---

### 3. Extracción de nubes de puntos 3D

```bash
# Extraer frames específicos
python extraer_nube_puntos.py --sesion grabaciones/sesion_20260422_100000 --frames 0 10 50

# Exportar 1 de cada 10 frames
python extraer_nube_puntos.py --sesion grabaciones/sesion_20260422_100000 --paso 10

# Exportar todos los frames
python extraer_nube_puntos.py --sesion grabaciones/sesion_20260422_100000 --todos

# Listar sesiones disponibles
python extraer_nube_puntos.py --listar

# Demo de medición de longitud de grieta en el frame 5
python extraer_nube_puntos.py --sesion grabaciones/sesion_20260422_100000 --medir --frame 5
```

**Funcionalidades:**

- Proyecta el mapa de profundidad (`depth_raw.npy`) a puntos XYZ en metros usando los parámetros intrínsecos de la D435i
- Colorea la nube usando los frames de `color.mp4` si están disponibles
- Guarda archivos `.ply` compatibles con MeshLab, CloudCompare, Open3D, etc.
- Incluye la función `medir_longitud_grieta()` para calcular la longitud 3D real de una grieta a partir de su máscara 2D (salida de un detector YOLO/segmentación)

---

## Estructura de archivos generados

Cada sesión crea una carpeta con timestamp:

```
grabaciones/
└── sesion_20260422_100000/
    ├── color.mp4            ← Video RGB
    ├── depth.mp4            ← Profundidad colorizada (mapa de calor Jet)
    ├── ir_izquierdo.mp4     ← Infrarrojo izquierdo
    ├── ir_derecho.mp4       ← Infrarrojo derecho
    ├── depth_raw.npy        ← Datos Z16 crudos en mm · shape: (N, H, W) uint16
    └── nubes_puntos/        ← Generado por extraer_nube_puntos.py
        ├── frame_00000.ply
        ├── frame_00010.ply
        └── ...
```

---

## Resoluciones compatibles con la D435i

| Modo | Resolución | FPS máx. |
|---|---|---|
| HD | 1280 × 720 | 30 |
| WVGA | 848 × 480 | 90 |
| VGA | 640 × 480 | 90 |
| nHD | 640 × 360 | 90 |
| QWVGA | 424 × 240 | 90 |

> Si aparece un error al conectar, prueba reducir los FPS o la resolución. No todas las combinaciones son válidas en hardware real.

---

## Dependencias

```
pyrealsense2 >= 2.50     # Intel RealSense SDK Python bindings
opencv-python >= 4.5     # Captura, procesamiento y grabación de video
Pillow >= 9.0            # Renderizado en la interfaz Tkinter
numpy >= 1.21            # Manejo de arrays y datos de profundidad

# Opcionales (para extraer_nube_puntos.py)
open3d >= 0.17           # Guardado PLY eficiente (binario, más rápido)
scikit-image >= 0.19     # Esqueletización de máscaras para medir grietas
```
