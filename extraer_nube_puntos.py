"""
Extractor de Nubes de Puntos desde grabaciones RealSense
=========================================================
Lee las sesiones grabadas con `grabador_realsense.py` y genera
nubes de puntos 3D en formato PLY, usando los datos crudos de
profundidad (depth_raw.npy) y los frames de color (color.mp4).

También incluye la función `medir_longitud_grieta()` que proyecta
una máscara 2D (salida de un detector de grietas) a coordenadas
3D para calcular la longitud real en metros.

Dependencias:
    pip install pyrealsense2 opencv-python numpy open3d

Uso rápido:
    python extraer_nube_puntos.py
        --sesion grabaciones/sesion_20260219_110000
        --frames 0 10 50        (fotogramas a exportar, por índice)
        --todos                 (exportar todos los frames)
        --paso 5                (exportar 1 de cada 5 frames)
"""

import argparse
import os
import sys
import numpy as np
import cv2

# ── open3d (opcional, para guardar .ply con metadatos y visualizar) ──────────
try:
    import open3d as o3d
    OPEN3D = True
except ImportError:
    OPEN3D = False
    print("[INFO] open3d no encontrado. Se usará guardado PLY manual.")

# ── pyrealsense2 (para obtener la intrínseca real de la cámara) ──────────────
try:
    import pyrealsense2 as rs
    REALSENSE = True
except ImportError:
    REALSENSE = False
    print("[INFO] pyrealsense2 no encontrado. Se usarán parámetros por defecto D435i.")


# ──────────────────────────────────────────────────────────────────────────────
# PARÁMETROS INTRÍNSECOS DE LA D435i
# (usados cuando no hay cámara conectada)
# Estos valores son los nominales para 1280×720 del sensor depth D435i.
# Si grabaste a otra resolución, escala fx/fy/cx/cy proporcionalmente.
# ──────────────────────────────────────────────────────────────────────────────
D435I_INTRINSICS = {
    (1280, 720):  dict(fx=636.5, fy=636.5, cx=636.1, cy=366.0),
    (848,  480):  dict(fx=422.0, fy=422.0, cx=421.3, cy=240.5),
    (640,  480):  dict(fx=383.0, fy=383.0, cx=320.0, cy=240.0),
    (640,  360):  dict(fx=318.3, fy=318.3, cx=318.1, cy=179.5),
    (424,  240):  dict(fx=211.0, fy=211.0, cx=210.7, cy=120.3),
}


# ──────────────────────────────────────────────────────────────────────────────
# Utilidades de proyección
# ──────────────────────────────────────────────────────────────────────────────

def obtener_intrinsica(width: int, height: int) -> dict:
    """
    Devuelve los parámetros intrínsecos (fx, fy, cx, cy) para la resolución dada.
    Primero intenta leerlos desde la cámara conectada; si no hay cámara,
    usa los valores nominales del diccionario D435I_INTRINSICS.
    """
    key = (width, height)
    if key in D435I_INTRINSICS:
        return D435I_INTRINSICS[key]

    # Escala proporcional desde 1280×720
    base = D435I_INTRINSICS[(1280, 720)]
    sx = width  / 1280
    sy = height / 720
    return dict(
        fx=base["fx"] * sx,
        fy=base["fy"] * sy,
        cx=base["cx"] * sx,
        cy=base["cy"] * sy,
    )


def depth_a_nube(depth_mm: np.ndarray,
                 intr: dict,
                 color_bgr: np.ndarray | None = None,
                 max_dist_m: float = 5.0,
                 min_dist_m: float = 0.1) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Convierte un mapa de profundidad (uint16, en mm) a una nube de puntos 3D.

    Retorna:
        points  : (N, 3)  coordenadas XYZ en metros
        colors  : (N, 3)  colores RGB normalizados [0..1] o None
    """
    h, w = depth_mm.shape
    fx, fy = intr["fx"], intr["fy"]
    cx, cy = intr["cx"], intr["cy"]

    # Grilla de coordenadas de píxel
    u = np.arange(w, dtype=np.float32)
    v = np.arange(h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)   # (h, w)

    # Distancia en metros
    Z = depth_mm.astype(np.float32) / 1000.0

    # Filtrar píxeles inválidos y fuera de rango
    mask = (Z > min_dist_m) & (Z < max_dist_m)

    Z  = Z[mask]
    uu = uu[mask]
    vv = vv[mask]

    # Proyección inversa a 3D
    X = (uu - cx) * Z / fx
    Y = (vv - cy) * Z / fy

    points = np.stack([X, Y, Z], axis=1)   # (N, 3)

    colors = None
    if color_bgr is not None:
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        # Redimensionar a la resolución de profundidad si difieren
        if color_rgb.shape[:2] != depth_mm.shape:
            color_rgb = cv2.resize(color_rgb, (w, h))
        colors_flat = color_rgb.reshape(-1, 3)  # (h*w, 3)
        # Crear máscara plana para indexar
        mask_flat = mask.reshape(-1)
        colors = colors_flat[mask_flat].astype(np.float32) / 255.0

    return points, colors


def guardar_ply(ruta: str, points: np.ndarray, colors: np.ndarray | None = None):
    """
    Guarda una nube de puntos en formato PLY ASCII.
    Funciona sin open3d.
    """
    n = len(points)
    tiene_color = colors is not None

    with open(ruta, "w") as f:
        # Encabezado PLY
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        if tiene_color:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        f.write("end_header\n")

        # Datos
        for i in range(n):
            x, y, z = points[i]
            if tiene_color:
                r, g, b = (colors[i] * 255).astype(np.uint8)
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")
            else:
                f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


def guardar_ply_o3d(ruta: str, points: np.ndarray, colors: np.ndarray | None = None):
    """Guarda usando open3d (mucho más rápido, binario comprimido)."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(ruta, pcd)


# ──────────────────────────────────────────────────────────────────────────────
# Medición de longitud de grieta
# ──────────────────────────────────────────────────────────────────────────────

def medir_longitud_grieta(mascara_2d: np.ndarray,
                           depth_mm: np.ndarray,
                           intr: dict,
                           metodo: str = "esqueleto") -> dict:
    """
    Calcula la longitud 3D real de una grieta a partir de su máscara 2D.

    Parámetros:
        mascara_2d : imagen binaria (uint8), misma resolución que depth_mm.
                     Píxeles blancos = grieta.
        depth_mm   : mapa de profundidad uint16 en milímetros.
        intr       : dict con fx, fy, cx, cy.
        metodo     : 'esqueleto' (línea medial) o 'bbox' (bounding‑box diagonal).

    Retorna dict con:
        longitud_m        : longitud estimada en metros
        num_puntos        : puntos 3D de la grieta usados
        puntos_3d         : array (N,3) con los puntos de la grieta en 3D
        punto_inicio      : (x,y,z) extremo inicial
        punto_fin         : (x,y,z) extremo final
    """
    # ── 1. Esqueletizar la máscara para tener la línea medial ───────────────
    if metodo == "esqueleto":
        try:
            from skimage.morphology import skeletonize
            skel = skeletonize(mascara_2d > 0).astype(np.uint8) * 255
        except ImportError:
            # Fallback: erosión iterativa
            kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            skel = np.zeros_like(mascara_2d)
            img  = mascara_2d.copy()
            while True:
                eroded = cv2.erode(img, kernel)
                temp   = cv2.dilate(eroded, kernel)
                temp   = cv2.subtract(img, temp)
                skel   = cv2.bitwise_or(skel, temp)
                img    = eroded
                if cv2.countNonZero(img) == 0:
                    break
        pixy, pixx = np.where(skel > 0)
    else:
        pixy, pixx = np.where(mascara_2d > 0)

    if len(pixx) == 0:
        return {"longitud_m": 0.0, "num_puntos": 0,
                "puntos_3d": np.array([]), "punto_inicio": None, "punto_fin": None}

    fx, fy = intr["fx"], intr["fy"]
    cx, cy = intr["cx"], intr["cy"]

    # ── 2. Proyectar píxeles de grieta a 3D ─────────────────────────────────
    Z = depth_mm[pixy, pixx].astype(np.float32) / 1000.0
    validos = (Z > 0.05) & (Z < 10.0)
    pixx, pixy, Z = pixx[validos], pixy[validos], Z[validos]

    X = (pixx - cx) * Z / fx
    Y = (pixy - cy) * Z / fy
    puntos = np.stack([X, Y, Z], axis=1)  # (N, 3)

    if len(puntos) < 2:
        return {"longitud_m": 0.0, "num_puntos": len(puntos),
                "puntos_3d": puntos, "punto_inicio": None, "punto_fin": None}

    # ── 3. Calcular longitud según método ───────────────────────────────────
    if metodo == "esqueleto":
        # Suma acumulada de distancias entre puntos consecutivos del esqueleto
        # (orden aproximado por coordenada X, bueno para grietas lineales)
        orden = np.argsort(pixx)
        pts_ord = puntos[orden]
        diffs   = np.diff(pts_ord, axis=0)
        dists   = np.linalg.norm(diffs, axis=1)
        longitud = float(np.sum(dists))
        inicio   = pts_ord[0]
        fin      = pts_ord[-1]
    else:
        # Distancia entre los dos puntos extremos (bounding box 3D)
        inicio  = puntos[0]
        fin     = puntos[-1]
        longitud = float(np.linalg.norm(fin - inicio))

    return {
        "longitud_m":   longitud,
        "num_puntos":   len(puntos),
        "puntos_3d":    puntos,
        "punto_inicio": tuple(inicio),
        "punto_fin":    tuple(fin),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Procesamiento de sesión
# ──────────────────────────────────────────────────────────────────────────────

def listar_sesiones(carpeta_grabs: str) -> list[str]:
    """Devuelve rutas de sesiones grabadas disponibles."""
    if not os.path.isdir(carpeta_grabs):
        return []
    return sorted([
        os.path.join(carpeta_grabs, d)
        for d in os.listdir(carpeta_grabs)
        if d.startswith("sesion_") and
           os.path.isdir(os.path.join(carpeta_grabs, d))
    ])


def cargar_sesion(ruta_sesion: str) -> dict:
    """
    Carga los datos de una sesión grabada.

    Retorna dict con:
        depth_frames  : np.ndarray (N, H, W) uint16  —  None si no hay
        color_cap     : cv2.VideoCapture             —  None si no hay
        n_frames      : número de frames disponibles
        resolucion    : (W, H) del depth
    """
    resultado = {
        "depth_frames": None,
        "color_cap":    None,
        "n_frames":     0,
        "resolucion":   (640, 480),
    }

    # Cargar datos crudos de profundidad
    npy_path = os.path.join(ruta_sesion, "depth_raw.npy")
    if os.path.isfile(npy_path):
        arr = np.load(npy_path)   # (N, H, W)
        resultado["depth_frames"] = arr
        N, H, W = arr.shape
        resultado["n_frames"]  = N
        resultado["resolucion"] = (W, H)
        print(f"[✓] depth_raw.npy cargado: {N} frames a {W}×{H}")

    # Cargar video de color
    color_path = os.path.join(ruta_sesion, "color.mp4")
    if os.path.isfile(color_path):
        cap = cv2.VideoCapture(color_path)
        resultado["color_cap"] = cap
        if resultado["n_frames"] == 0:
            resultado["n_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[✓] color.mp4 cargado: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames")

    return resultado


def extraer_frames(ruta_sesion: str,
                   indices: list[int] | None = None,
                   paso: int = 1,
                   todos: bool = False,
                   max_dist_m: float = 4.0,
                   formato: str = "ply"):
    """
    Extrae nubes de puntos de una sesión grabada y las guarda en
    <ruta_sesion>/nubes_puntos/

    Parámetros:
        ruta_sesion : carpeta de la sesión (contiene depth_raw.npy y/o color.mp4)
        indices     : lista de índices de frame a exportar (None = usar paso/todos)
        paso        : exportar 1 de cada `paso` frames
        todos       : si True, exportar todos los frames
        max_dist_m  : distancia máxima a incluir (metros)
        formato     : 'ply' (único soportado por ahora)
    """
    datos = cargar_sesion(ruta_sesion)
    n     = datos["n_frames"]

    if n == 0:
        print("[ERROR] No se encontraron frames en la sesión.")
        return

    W, H = datos["resolucion"]
    intr  = obtener_intrinsica(W, H)
    print(f"[i] Intrínsecos usados: fx={intr['fx']:.1f}, fy={intr['fy']:.1f}, "
          f"cx={intr['cx']:.1f}, cy={intr['cy']:.1f}")

    # Definir qué frames exportar
    if todos:
        frames_a_exportar = list(range(0, n, paso))
    elif indices:
        frames_a_exportar = [i for i in indices if 0 <= i < n]
    else:
        frames_a_exportar = list(range(0, n, paso))

    # Carpeta de salida
    salida = os.path.join(ruta_sesion, "nubes_puntos")
    os.makedirs(salida, exist_ok=True)

    print(f"[i] Exportando {len(frames_a_exportar)} frames → {salida}")

    for idx in frames_a_exportar:
        # Cargar depth
        depth_mm = None
        if datos["depth_frames"] is not None:
            depth_mm = datos["depth_frames"][idx]

        # Cargar color
        color_bgr = None
        if datos["color_cap"] is not None:
            datos["color_cap"].set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = datos["color_cap"].read()
            if ret:
                color_bgr = frame

        if depth_mm is None:
            print(f"[!] Frame {idx}: sin datos de profundidad, omitiendo.")
            continue

        # Generar nube de puntos
        points, colors = depth_a_nube(depth_mm, intr, color_bgr,
                                       max_dist_m=max_dist_m)

        # Guardar
        nombre = f"frame_{idx:05d}.ply"
        ruta_ply = os.path.join(salida, nombre)

        if OPEN3D:
            guardar_ply_o3d(ruta_ply, points, colors)
        else:
            guardar_ply(ruta_ply, points, colors)

        print(f"  [✓] Frame {idx:5d} → {nombre}  ({len(points):,} puntos)")

    if datos["color_cap"]:
        datos["color_cap"].release()

    print(f"\n[✓] Listo. Archivos PLY en: {salida}")
    return salida


# ──────────────────────────────────────────────────────────────────────────────
# Demo: medición de grieta desde un frame
# ──────────────────────────────────────────────────────────────────────────────

def demo_medicion_grieta(ruta_sesion: str, frame_idx: int = 0):
    """
    Ejemplo de cómo medir la longitud de una grieta en un frame.

    En un flujo real, la máscara vendría de tu detector (YOLO / segmentación).
    Aquí se genera una máscara sintética para demostración.
    """
    datos = cargar_sesion(ruta_sesion)
    if datos["depth_frames"] is None:
        print("[ERROR] Se necesita depth_raw.npy para medir grietas.")
        return

    depth_mm = datos["depth_frames"][frame_idx]
    H, W     = depth_mm.shape
    intr     = obtener_intrinsica(W, H)

    # ── Máscara sintética: línea diagonal que simula una grieta ─────────────
    mascara = np.zeros((H, W), dtype=np.uint8)
    pt1 = (W // 4, H // 3)
    pt2 = (3 * W // 4, 2 * H // 3)
    cv2.line(mascara, pt1, pt2, 255, thickness=3)
    # En tu código real:
    # mascara = mi_detector.segmentar_grieta(frame_color)

    resultado = medir_longitud_grieta(mascara, depth_mm, intr, metodo="esqueleto")

    print("\n── RESULTADO DE MEDICIÓN DE GRIETA ──────────────────")
    print(f"  Longitud estimada : {resultado['longitud_m']:.4f} m  "
          f"({resultado['longitud_m'] * 100:.2f} cm)")
    print(f"  Puntos 3D usados  : {resultado['num_puntos']}")
    if resultado["punto_inicio"]:
        x0, y0, z0 = resultado["punto_inicio"]
        x1, y1, z1 = resultado["punto_fin"]
        print(f"  Inicio (m)        : ({x0:.3f}, {y0:.3f}, {z0:.3f})")
        print(f"  Fin    (m)        : ({x1:.3f}, {y1:.3f}, {z1:.3f})")
    print("─────────────────────────────────────────────────────\n")

    return resultado


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extrae nubes de puntos 3D desde sesiones grabadas con grabador_realsense.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Extraer frames 0, 10 y 50 de la sesión más reciente
  python extraer_nube_puntos.py --sesion grabaciones/sesion_20260219_110000 --frames 0 10 50

  # Exportar 1 de cada 10 frames de todos los frames
  python extraer_nube_puntos.py --sesion grabaciones/sesion_20260219_110000 --paso 10

  # Exportar todos los frames
  python extraer_nube_puntos.py --sesion grabaciones/sesion_20260219_110000 --todos

  # Listar sesiones disponibles
  python extraer_nube_puntos.py --listar

  # Demo de medición de grieta en frame 5
  python extraer_nube_puntos.py --sesion grabaciones/sesion_20260219_110000 --medir --frame 5
        """
    )

    parser.add_argument("--sesion",  type=str, help="Ruta a la carpeta de sesión")
    parser.add_argument("--grabs",   type=str, default="grabaciones",
                        help="Carpeta raíz de grabaciones (default: grabaciones)")
    parser.add_argument("--frames",  type=int, nargs="+",
                        help="Índices de frames a exportar")
    parser.add_argument("--paso",    type=int, default=1,
                        help="Exportar 1 de cada N frames (default: 1)")
    parser.add_argument("--todos",   action="store_true",
                        help="Exportar todos los frames")
    parser.add_argument("--max_dist",type=float, default=4.0,
                        help="Distancia máxima en metros a incluir (default: 4.0)")
    parser.add_argument("--listar",  action="store_true",
                        help="Listar sesiones disponibles y salir")
    parser.add_argument("--medir",   action="store_true",
                        help="Ejecutar demo de medición de grieta")
    parser.add_argument("--frame",   type=int, default=0,
                        help="Frame a usar en la demo de medición (default: 0)")

    args = parser.parse_args()

    # ── Listar sesiones ──────────────────────────────────────────────────────
    if args.listar:
        sesiones = listar_sesiones(args.grabs)
        if not sesiones:
            print(f"No se encontraron sesiones en '{args.grabs}'")
        else:
            print(f"\nSesiones disponibles en '{args.grabs}':")
            for i, s in enumerate(sesiones):
                nombre = os.path.basename(s)
                # Ver qué archivos contiene
                archivos = os.listdir(s)
                contenido = ", ".join(archivos)
                print(f"  [{i}] {nombre}  →  {contenido}")
        return

    # ── Verificar sesión ─────────────────────────────────────────────────────
    if not args.sesion:
        sesiones = listar_sesiones(args.grabs)
        if sesiones:
            args.sesion = sesiones[-1]  # usar la más reciente
            print(f"[i] Usando sesión más reciente: {args.sesion}")
        else:
            print("[ERROR] Especifica --sesion o ejecuta con --listar para ver las disponibles.")
            sys.exit(1)

    if not os.path.isdir(args.sesion):
        print(f"[ERROR] No existe la carpeta: {args.sesion}")
        sys.exit(1)

    # ── Demo medición ────────────────────────────────────────────────────────
    if args.medir:
        demo_medicion_grieta(args.sesion, frame_idx=args.frame)
        return

    # ── Extracción de nubes de puntos ────────────────────────────────────────
    extraer_frames(
        ruta_sesion = args.sesion,
        indices     = args.frames,
        paso        = args.paso,
        todos       = args.todos,
        max_dist_m  = args.max_dist,
    )


if __name__ == "__main__":
    main()
