# Grabador Intel RealSense D435i

Interfaz gráfica para capturar y grabar streams de video desde la cámara **Intel RealSense D435i**.

---

## Características

| Funcionalidad | Detalle |
|---|---|
| **Canales** | RGB (color) y Profundidad (depth) activables de forma independiente |
| **Resoluciones** | 1280×720, 848×480, 640×480, 640×360, 424×240 |
| **FPS** | 6, 15, 30, 60, 90 |
| **Grabación** | Un solo botón para Iniciar / Detener |
| **Salida** | `color.mp4`, `depth.mp4`, `depth_raw.npy` por sesión |
| **Modo simulación** | Funciona sin cámara para pruebas de UI |

---

## Instalación

```bash
# 1. Crear entorno virtual (recomendado)
python -m venv venv
venv\Scripts\activate          # Windows

# 2. Instalar dependencias
pip install -r requirements.txt
```

> **Nota:** `pyrealsense2` requiere los **Intel RealSense SDK 2.0** instalados en el sistema.
> Descarga: https://github.com/IntelRealSense/librealsense/releases

---

## Uso

```bash
python grabador_realsense.py
```

### Flujo de trabajo

1. Selecciona los **canales activos** (RGB y/o Profundidad)
2. Elige la **resolución** para cada canal
3. Elige los **FPS**
4. Selecciona la **carpeta de destino**
5. Haz clic en **▶ Conectar cámara**
6. Haz clic en **⏺ Iniciar grabación** para empezar
7. Haz clic en **⏹ Detener grabación** para guardar

---

## Estructura de archivos generados

```
grabaciones/
└── sesion_20260219_110000/
    ├── color.mp4        ← Video RGB
    ├── depth.mp4        ← Video de profundidad (coloreado)
    └── depth_raw.npy    ← Datos crudos de profundidad (uint16, en mm)
```

---

## Modos de resolución compatibles con D435i

| Modo | Resolución | Notas |
|---|---|---|
| HD | 1280 × 720 | Máxima calidad |
| WVGA | 848 × 480 | Equilibrio calidad/velocidad |
| VGA | 640 × 480 | Estándar |
| nHD | 640 × 360 | Compacto |
| QWVGA | 424 × 240 | Máxima velocidad |

> No todos los FPS son compatibles con todas las resoluciones en hardware real. Si hay un error, prueba reducir los FPS.
