"""
grabar_headless.py
==================
Graba los 4 canales de la Intel RealSense D435i sin interfaz Tkinter.
Comienza a grabar inmediatamente al ejecutarse.

Presiona  Q  en la ventana de preview para detener la grabación.

Archivos generados en  grabaciones/sesion_YYYYMMDD_HHMMSS/ :
    color.mp4          — RGB
    depth.mp4          — Profundidad colorizada (Jet)
    ir_izquierdo.mp4   — Infrarrojo izquierdo
    ir_derecho.mp4     — Infrarrojo derecho
    depth_raw.npy      — Datos Z16 crudos (milímetros)

Dependencias:
    pip install pyrealsense2 opencv-python numpy
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import os
import sys
import datetime
import time


# ─────────────────────────────────────────────────────────
# CONFIGURACIÓN  (edita aquí si necesitas otro modo)
# ─────────────────────────────────────────────────────────
COLOR_W      = 1280
COLOR_H      = 720
DEPTH_W      = 848     # Depth e IR comparten sensor → misma resolución
DEPTH_H      = 480
FPS          = 30
SAVE_DIR     = "grabaciones"
PREVIEW_W    = 640     # Ancho de cada celda en el preview 2×2
PREVIEW_H    = 360
MAX_RAW_FRAMES = 9000  # ~5 min @ 30 fps
# ─────────────────────────────────────────────────────────


def build_preview(color, depth_vis, ir_left, ir_right,
                  elapsed, frame_count, fps_real):
    """Construye la grilla 2×2 de preview con un banner de estado."""

    def cell(img, label):
        """Redimensiona y agrega etiqueta a una celda."""
        c = cv2.resize(img, (PREVIEW_W, PREVIEW_H))
        cv2.rectangle(c, (0, 0), (len(label) * 10 + 8, 26), (0, 0, 0), -1)
        cv2.putText(c, label, (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 255), 1, cv2.LINE_AA)
        return c

    ir_l_bgr = cv2.cvtColor(ir_left,  cv2.COLOR_GRAY2BGR)
    ir_r_bgr = cv2.cvtColor(ir_right, cv2.COLOR_GRAY2BGR)

    row_top = np.hstack([cell(color,    "RGB"),
                         cell(depth_vis, "Profundidad (Jet)")])
    row_bot = np.hstack([cell(ir_l_bgr, "IR Izquierdo"),
                         cell(ir_r_bgr, "IR Derecho")])
    grid    = np.vstack([row_top, row_bot])

    # Banner inferior con estadísticas
    m  = int(elapsed) // 60
    s  = int(elapsed) % 60
    banner = np.zeros((34, grid.shape[1], 3), dtype=np.uint8)
    cv2.putText(banner,
                f"  REC  {m:02d}:{s:02d}  |  {frame_count} frames  |  {fps_real:.1f} fps",
                (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 64, 255), 1, cv2.LINE_AA)
    cv2.circle(banner, (8, 17), 6, (0, 0, 255), -1)   # ● rojo REC
    cv2.putText(banner, "Presiona  Q  para detener",
                (grid.shape[1] - 280, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)

    return np.vstack([grid, banner])


def main():
    # ── Pipeline ────────────────────────────────────────
    pipeline = rs.pipeline()
    config   = rs.config()

    config.enable_stream(rs.stream.color,
                         COLOR_W, COLOR_H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth,
                         DEPTH_W, DEPTH_H, rs.format.z16,  FPS)
    config.enable_stream(rs.stream.infrared, 1,
                         DEPTH_W, DEPTH_H, rs.format.y8,   FPS)
    config.enable_stream(rs.stream.infrared, 2,
                         DEPTH_W, DEPTH_H, rs.format.y8,   FPS)

    print("[INFO] Iniciando cámara RealSense D435i...")
    try:
        profile = pipeline.start(config)
    except Exception as e:
        print(f"[ERROR] No se pudo conectar a la cámara: {e}")
        sys.exit(1)

    # Exposición automática para el sensor de color
    color_sensor = profile.get_device().first_color_sensor()
    color_sensor.set_option(rs.option.enable_auto_exposure, 1)

    # Colorizer para visualizar depth
    colorizer = rs.colorizer()
    colorizer.set_option(rs.option.color_scheme, 0)   # Jet

    # ── Carpeta de sesión ────────────────────────────────
    session_name = datetime.datetime.now().strftime("sesion_%Y%m%d_%H%M%S")
    session_path = os.path.join(SAVE_DIR, session_name)
    os.makedirs(session_path, exist_ok=True)

    # ── VideoWriters ─────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    color_writer    = cv2.VideoWriter(
        os.path.join(session_path, "color.mp4"),
        fourcc, FPS, (COLOR_W, COLOR_H))

    depth_writer    = cv2.VideoWriter(
        os.path.join(session_path, "depth.mp4"),
        fourcc, FPS, (DEPTH_W, DEPTH_H))

    ir_left_writer  = cv2.VideoWriter(
        os.path.join(session_path, "ir_izquierdo.mp4"),
        fourcc, FPS, (DEPTH_W, DEPTH_H))

    ir_right_writer = cv2.VideoWriter(
        os.path.join(session_path, "ir_derecho.mp4"),
        fourcc, FPS, (DEPTH_W, DEPTH_H))

    depth_raw_frames = []

    # ── Mensaje inicial ──────────────────────────────────
    print(f"[✓] Grabando en: {os.path.abspath(session_path)}")
    print(f"    Color    : {COLOR_W}×{COLOR_H} @ {FPS}fps  →  color.mp4")
    print(f"    Depth    : {DEPTH_W}×{DEPTH_H} @ {FPS}fps  →  depth.mp4 + depth_raw.npy")
    print(f"    IR Izq   : {DEPTH_W}×{DEPTH_H} @ {FPS}fps  →  ir_izquierdo.mp4")
    print(f"    IR Der   : {DEPTH_W}×{DEPTH_H} @ {FPS}fps  →  ir_derecho.mp4")
    print("\n    Presiona  Q  en la ventana de preview para detener.\n")

    frame_count = 0
    start_time  = time.time()

    try:
        while True:
            # ── Capturar frames ──────────────────────────
            frames = pipeline.wait_for_frames(timeout_ms=5000)

            color_frame    = frames.get_color_frame()
            depth_frame    = frames.get_depth_frame()
            ir_left_frame  = frames.get_infrared_frame(1)
            ir_right_frame = frames.get_infrared_frame(2)

            if not color_frame or not depth_frame \
                    or not ir_left_frame or not ir_right_frame:
                continue

            color_img  = np.asanyarray(color_frame.get_data())
            depth_raw  = np.asanyarray(depth_frame.get_data())
            depth_vis  = np.asanyarray(
                colorizer.colorize(depth_frame).get_data())
            ir_left    = np.asanyarray(ir_left_frame.get_data())
            ir_right   = np.asanyarray(ir_right_frame.get_data())

            # ── Grabar ───────────────────────────────────
            color_writer.write(color_img)
            depth_writer.write(depth_vis)
            ir_left_writer.write(cv2.cvtColor(ir_left,  cv2.COLOR_GRAY2BGR))
            ir_right_writer.write(cv2.cvtColor(ir_right, cv2.COLOR_GRAY2BGR))

            if len(depth_raw_frames) < MAX_RAW_FRAMES:
                depth_raw_frames.append(depth_raw.copy())

            frame_count += 1
            elapsed  = time.time() - start_time
            fps_real = frame_count / elapsed if elapsed > 0 else 0.0

            # Imprimir estadísticas en consola cada 30 frames
            if frame_count % 30 == 0:
                m = int(elapsed) // 60
                s = int(elapsed) % 60
                print(f"\r  ⏺  {m:02d}:{s:02d}  |  {frame_count} frames  |  "
                      f"{fps_real:.1f} fps", end="", flush=True)

            # ── Preview 2×2 ──────────────────────────────
            preview = build_preview(color_img, depth_vis,
                                    ir_left, ir_right,
                                    elapsed, frame_count, fps_real)

            cv2.imshow("RealSense D435i — 4 Canales  (Q = detener)", preview)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrumpido por el usuario (Ctrl+C).")

    finally:
        # ── Liberar recursos ─────────────────────────────
        print("\n\n[INFO] Deteniendo cámara y cerrando archivos...")
        pipeline.stop()
        color_writer.release()
        depth_writer.release()
        ir_left_writer.release()
        ir_right_writer.release()
        cv2.destroyAllWindows()

        # Guardar datos crudos de profundidad
        if depth_raw_frames:
            npy_path = os.path.join(session_path, "depth_raw.npy")
            print(f"[INFO] Guardando depth_raw.npy "
                  f"({len(depth_raw_frames)} frames)...")
            np.save(npy_path, np.stack(depth_raw_frames))

        elapsed_total = time.time() - start_time
        m = int(elapsed_total) // 60
        s = int(elapsed_total) % 60

        print(f"\n[✓] Grabación finalizada")
        print(f"    Frames totales : {frame_count}")
        print(f"    Duración       : {m:02d}:{s:02d}")
        print(f"    FPS promedio   : {frame_count / elapsed_total:.1f}")
        print(f"    Carpeta        : {os.path.abspath(session_path)}")


if __name__ == "__main__":
    main()
