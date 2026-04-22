"""
Grabador Intel RealSense D435i
==============================
Interfaz gráfica para capturar y grabar los 4 streams disponibles:
  · Color (RGB)
  · Profundidad (Depth Z16)
  · Infrarrojo Izquierdo (IR L — y8)
  · Infrarrojo Derecho   (IR R — y8)

Dependencias:
    pip install pyrealsense2 opencv-python Pillow numpy
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import time
import os
import datetime
import numpy as np
import cv2
from PIL import Image, ImageTk

try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False
    print("[ADVERTENCIA] pyrealsense2 no encontrado. Ejecutando en modo simulación.")


# ──────────────────────────────────────────────────────────
# Paleta de colores
# ──────────────────────────────────────────────────────────
COLORS = {
    "bg_dark":      "#0d1117",
    "bg_panel":     "#161b22",
    "bg_card":      "#21262d",
    "accent":       "#238636",
    "accent_hover": "#2ea043",
    "stop":         "#da3633",
    "stop_hover":   "#f85149",
    "text":         "#e6edf3",
    "text_muted":   "#7d8590",
    "border":       "#30363d",
    "highlight":    "#1f6feb",
    "depth_grad":   "#0ea5e9",
    "recording":    "#f97316",
    "ir_color":     "#a855f7",   # Morado para IR
}

RESOLUTIONS = {
    "1280 × 720  (HD)":    (1280, 720),
    "848 × 480   (WVGA)":  (848,  480),
    "640 × 480   (VGA)":   (640,  480),
    "640 × 360   (nHD)":   (640,  360),
    "424 × 240   (QWVGA)": (424,  240),
}

FRAMERATES = [6, 15, 30, 60, 90]


# ──────────────────────────────────────────────────────────
# Motor de cámara (hilo dedicado)
# ──────────────────────────────────────────────────────────
class CameraEngine:
    """Gestiona los 4 canales de la RealSense D435i en un hilo separado."""

    def __init__(self, color_res, depth_res, fps,
                 use_color, use_depth, use_ir_left, use_ir_right):
        self.color_res    = color_res
        self.depth_res    = depth_res   # IR comparte resolución con depth
        self.fps          = fps
        self.use_color    = use_color
        self.use_depth    = use_depth
        self.use_ir_left  = use_ir_left
        self.use_ir_right = use_ir_right

        self.pipeline = None
        self.align    = None
        self.running  = False
        self.recording = False

        # Frames más recientes (thread-safe)
        self._lock             = threading.Lock()
        self.latest_color      = None
        self.latest_depth_raw  = None
        self.latest_depth_vis  = None  # colorizado Jet
        self.latest_ir_left    = None  # uint8 grayscale
        self.latest_ir_right   = None  # uint8 grayscale

        # VideoWriters
        self.color_writer    = None
        self.depth_writer    = None
        self.ir_left_writer  = None
        self.ir_right_writer = None
        self.save_dir        = ""
        self.session_name    = ""

        # Estadísticas
        self.frame_count  = 0
        self.record_start = None

    # ── Inicio ──────────────────────────────────────────
    def start(self):
        if REALSENSE_AVAILABLE:
            self._start_real()
        else:
            self._start_simulated()

    def _start_real(self):
        self.pipeline = rs.pipeline()
        config = rs.config()

        if self.use_color:
            config.enable_stream(
                rs.stream.color,
                self.color_res[0], self.color_res[1],
                rs.format.bgr8, self.fps
            )
        if self.use_depth:
            config.enable_stream(
                rs.stream.depth,
                self.depth_res[0], self.depth_res[1],
                rs.format.z16, self.fps
            )
        # IR izquierdo (índice 1)
        if self.use_ir_left:
            config.enable_stream(
                rs.stream.infrared, 1,
                self.depth_res[0], self.depth_res[1],
                rs.format.y8, self.fps
            )
        # IR derecho (índice 2)
        if self.use_ir_right:
            config.enable_stream(
                rs.stream.infrared, 2,
                self.depth_res[0], self.depth_res[1],
                rs.format.y8, self.fps
            )

        profile = self.pipeline.start(config)

        # Auto-exposición para el sensor de color
        if self.use_color:
            sensor = profile.get_device().first_color_sensor()
            sensor.set_option(rs.option.enable_auto_exposure, 1)

        # Alinear profundidad al plano de color
        if self.use_color and self.use_depth:
            self.align = rs.align(rs.stream.color)

        self.running = True
        self._loop_real()

    def _loop_real(self):
        colorizer = rs.colorizer()
        colorizer.set_option(rs.option.color_scheme, 0)  # Jet

        while self.running:
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=5000)

                if self.align and self.use_color and self.use_depth:
                    frames = self.align.process(frames)

                color_image  = None
                depth_raw    = None
                depth_vis    = None
                ir_left_img  = None
                ir_right_img = None

                if self.use_color:
                    cf = frames.get_color_frame()
                    if cf:
                        color_image = np.asanyarray(cf.get_data())

                if self.use_depth:
                    df = frames.get_depth_frame()
                    if df:
                        depth_raw = np.asanyarray(df.get_data())
                        depth_vis = np.asanyarray(colorizer.colorize(df).get_data())

                if self.use_ir_left:
                    irf = frames.get_infrared_frame(1)
                    if irf:
                        ir_left_img = np.asanyarray(irf.get_data())

                if self.use_ir_right:
                    irf = frames.get_infrared_frame(2)
                    if irf:
                        ir_right_img = np.asanyarray(irf.get_data())

                with self._lock:
                    self.latest_color     = color_image
                    self.latest_depth_raw = depth_raw
                    self.latest_depth_vis = depth_vis
                    self.latest_ir_left   = ir_left_img
                    self.latest_ir_right  = ir_right_img

                if self.recording:
                    self._write_frames(color_image, depth_raw, depth_vis,
                                       ir_left_img, ir_right_img)
                    self.frame_count += 1

            except Exception as e:
                print(f"[ERROR cámara] {e}")
                break

    # ── Modo simulación ──────────────────────────────────
    def _start_simulated(self):
        self.running = True
        threading.Thread(target=self._loop_simulated, daemon=True).start()

    def _loop_simulated(self):
        t = 0
        while self.running:
            h_c, w_c = self.color_res[1], self.color_res[0]
            h_d, w_d = self.depth_res[1], self.depth_res[0]

            # ── Color simulado ─────────────────────────
            color_img = np.zeros((h_c, w_c, 3), dtype=np.uint8)
            cv2.putText(color_img, "MODO SIMULACIÓN", (w_c // 6, h_c // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
            cv2.putText(color_img, "Sin cámara detectada",
                        (w_c // 5, h_c // 2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)
            cx = int(w_c // 2 + 200 * np.sin(t * 0.05))
            cy = int(h_c // 2 + 100 * np.cos(t * 0.07))
            cv2.circle(color_img, (cx, cy), 30, (0, 120, 255), -1)

            # ── Profundidad simulada ───────────────────
            depth_raw = np.zeros((h_d, w_d), dtype=np.uint16)
            for i in range(h_d):
                depth_raw[i, :] = int(
                    1000 + 500 * np.sin(i / h_d * np.pi + t * 0.03)
                )
            depth_norm = cv2.normalize(depth_raw, None, 0, 255,
                                       cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            depth_vis = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)

            # ── IR izquierdo simulado (patrón de puntos) ─
            ir_left = np.zeros((h_d, w_d), dtype=np.uint8)
            for iy in range(0, h_d, 8):
                for ix in range(0, w_d, 8):
                    val = int(128 + 80 * np.sin((ix + iy + t) * 0.1))
                    ir_left[iy:iy+2, ix:ix+2] = np.clip(val, 0, 255)
            cv2.putText(ir_left, "IR Izq (SIM)", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,), 1)

            # ── IR derecho simulado (ligero desplazamiento) ─
            ir_right = np.roll(ir_left, shift=12, axis=1)   # baseline estéreo simulado
            cv2.putText(ir_right, "IR Der (SIM)", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,), 1)

            with self._lock:
                self.latest_color     = color_img   if self.use_color    else None
                self.latest_depth_raw = depth_raw   if self.use_depth    else None
                self.latest_depth_vis = depth_vis   if self.use_depth    else None
                self.latest_ir_left   = ir_left     if self.use_ir_left  else None
                self.latest_ir_right  = ir_right    if self.use_ir_right else None

            if self.recording:
                self._write_frames(
                    self.latest_color, self.latest_depth_raw,
                    self.latest_depth_vis,
                    self.latest_ir_left, self.latest_ir_right,
                )
                self.frame_count += 1

            t += 1
            time.sleep(1.0 / self.fps)

    # ── Grabación ───────────────────────────────────────
    def start_recording(self, save_dir):
        self.save_dir     = save_dir
        self.session_name = datetime.datetime.now().strftime("sesion_%Y%m%d_%H%M%S")
        session_path      = os.path.join(save_dir, self.session_name)
        os.makedirs(session_path, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        if self.use_color:
            self.color_writer = cv2.VideoWriter(
                os.path.join(session_path, "color.mp4"),
                fourcc, self.fps,
                (self.color_res[0], self.color_res[1])
            )
        if self.use_depth:
            self.depth_writer = cv2.VideoWriter(
                os.path.join(session_path, "depth.mp4"),
                fourcc, self.fps,
                (self.depth_res[0], self.depth_res[1])
            )
            self._depth_raw_frames = []

        if self.use_ir_left:
            self.ir_left_writer = cv2.VideoWriter(
                os.path.join(session_path, "ir_izquierdo.mp4"),
                fourcc, self.fps,
                (self.depth_res[0], self.depth_res[1])
            )
        if self.use_ir_right:
            self.ir_right_writer = cv2.VideoWriter(
                os.path.join(session_path, "ir_derecho.mp4"),
                fourcc, self.fps,
                (self.depth_res[0], self.depth_res[1])
            )

        self.frame_count  = 0
        self.record_start = time.time()
        self.recording    = True
        return session_path

    def stop_recording(self):
        self.recording = False

        if self.color_writer:
            self.color_writer.release()
            self.color_writer = None

        if self.depth_writer:
            self.depth_writer.release()
            self.depth_writer = None
            if hasattr(self, "_depth_raw_frames") and self._depth_raw_frames:
                np.save(
                    os.path.join(self.save_dir, self.session_name, "depth_raw.npy"),
                    np.stack(self._depth_raw_frames)
                )
                self._depth_raw_frames = []

        if self.ir_left_writer:
            self.ir_left_writer.release()
            self.ir_left_writer = None

        if self.ir_right_writer:
            self.ir_right_writer.release()
            self.ir_right_writer = None

    def _write_frames(self, color_img, depth_raw, depth_vis,
                      ir_left, ir_right):
        if self.color_writer and color_img is not None:
            self.color_writer.write(
                cv2.resize(color_img, (self.color_res[0], self.color_res[1]))
            )
        if self.depth_writer and depth_vis is not None:
            self.depth_writer.write(
                cv2.resize(depth_vis, (self.depth_res[0], self.depth_res[1]))
            )
        if self.use_depth and depth_raw is not None \
                and hasattr(self, "_depth_raw_frames") \
                and len(self._depth_raw_frames) < 9000:   # ~5 min @ 30fps
            self._depth_raw_frames.append(depth_raw.copy())

        # IR: grayscale → BGR antes de escribir
        if self.ir_left_writer and ir_left is not None:
            frame = cv2.resize(ir_left, (self.depth_res[0], self.depth_res[1]))
            self.ir_left_writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))

        if self.ir_right_writer and ir_right is not None:
            frame = cv2.resize(ir_right, (self.depth_res[0], self.depth_res[1]))
            self.ir_right_writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))

    # ── Obtener frames para preview ────────────────────
    def get_frames(self):
        with self._lock:
            c  = self.latest_color.copy()     if self.latest_color     is not None else None
            dv = self.latest_depth_vis.copy() if self.latest_depth_vis is not None else None
            il = self.latest_ir_left.copy()   if self.latest_ir_left   is not None else None
            ir = self.latest_ir_right.copy()  if self.latest_ir_right  is not None else None
        return c, dv, il, ir

    # ── Detener ─────────────────────────────────────────
    def stop(self):
        self.running = False
        if self.recording:
            self.stop_recording()
        if self.pipeline:
            try:
                self.pipeline.stop()
            except Exception:
                pass


# ──────────────────────────────────────────────────────────
# Ventana principal
# ──────────────────────────────────────────────────────────
class RealSenseApp:
    def __init__(self, root):
        self.root         = root
        self.engine       = None
        self._preview_job = None
        self._timer_job   = None
        self._cam_thread  = None

        self._configure_root()
        self._build_ui()

    # ── Configuración de ventana ─────────────────────────
    def _configure_root(self):
        self.root.title("RealSense D435i — Grabador 4 Canales")
        self.root.configure(bg=COLORS["bg_dark"])
        self.root.resizable(True, True)
        self.root.minsize(1100, 700)

        self.root.update_idletasks()
        w, h = 1440, 860
        x = (self.root.winfo_screenwidth()  - w) // 2
        y = (self.root.winfo_screenheight() - h) // 2
        self.root.geometry(f"{w}x{h}+{x}+{y}")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox",
                         fieldbackground=COLORS["bg_card"],
                         background=COLORS["bg_card"],
                         foreground=COLORS["text"],
                         selectbackground=COLORS["highlight"],
                         borderwidth=0)
        style.configure("TCheckbutton",
                         background=COLORS["bg_panel"],
                         foreground=COLORS["text"],
                         font=("Segoe UI", 10))
        style.map("TCheckbutton",
                  background=[("active", COLORS["bg_panel"])],
                  foreground=[("active", COLORS["text"])])

    # ── Construcción de la UI ────────────────────────────
    def _build_ui(self):
        # Encabezado
        header = tk.Frame(self.root, bg=COLORS["bg_panel"],
                          highlightthickness=1,
                          highlightbackground=COLORS["border"])
        header.pack(fill="x", side="top")

        tk.Label(header,
                 text="⬡  Intel RealSense D435i  —  4 Canales",
                 bg=COLORS["bg_panel"], fg=COLORS["highlight"],
                 font=("Segoe UI", 13, "bold"),
                 padx=18, pady=10).pack(side="left")

        self.lbl_status = tk.Label(header,
                                   text="● Desconectado",
                                   bg=COLORS["bg_panel"],
                                   fg=COLORS["text_muted"],
                                   font=("Segoe UI", 10),
                                   padx=16)
        self.lbl_status.pack(side="right")

        body = tk.Frame(self.root, bg=COLORS["bg_dark"])
        body.pack(fill="both", expand=True, padx=10, pady=8)

        self._build_control_panel(body)
        self._build_preview_panel(body)

    # ── Panel de controles ───────────────────────────────
    def _build_control_panel(self, parent):
        panel = tk.Frame(parent, bg=COLORS["bg_panel"],
                          highlightthickness=1,
                          highlightbackground=COLORS["border"],
                          width=315)
        panel.pack(side="left", fill="y", padx=(0, 8))
        panel.pack_propagate(False)

        pad = {"padx": 16, "pady": 4}

        # ── Canales activos ────────────────────────────
        self._section_label(panel, "CANALES ACTIVOS")

        self.var_color    = tk.BooleanVar(value=True)
        self.var_depth    = tk.BooleanVar(value=True)
        self.var_ir_left  = tk.BooleanVar(value=True)
        self.var_ir_right = tk.BooleanVar(value=True)

        ttk.Checkbutton(panel, text="🎨  RGB (Color)",
                        variable=self.var_color).pack(anchor="w", **pad)
        ttk.Checkbutton(panel, text="📡  Profundidad (Depth Z16)",
                        variable=self.var_depth).pack(anchor="w", **pad)
        ttk.Checkbutton(panel, text="👁  Infrarrojo Izquierdo (IR L)",
                        variable=self.var_ir_left).pack(anchor="w", **pad)
        ttk.Checkbutton(panel, text="👁  Infrarrojo Derecho  (IR R)",
                        variable=self.var_ir_right).pack(anchor="w", **pad)

        self._separator(panel)

        # ── Resolución ────────────────────────────────
        self._section_label(panel, "RESOLUCIÓN")

        tk.Label(panel, text="Color / RGB:",
                 bg=COLORS["bg_panel"], fg=COLORS["text_muted"],
                 font=("Segoe UI", 9)).pack(anchor="w", padx=16, pady=(4, 0))
        self.combo_res_color = ttk.Combobox(
            panel, values=list(RESOLUTIONS.keys()),
            state="readonly", width=28)
        self.combo_res_color.set("1280 × 720  (HD)")
        self.combo_res_color.pack(padx=16, pady=(2, 4))

        tk.Label(panel, text="Depth / IR (sensor compartido):",
                 bg=COLORS["bg_panel"], fg=COLORS["text_muted"],
                 font=("Segoe UI", 9)).pack(anchor="w", padx=16, pady=(4, 0))
        self.combo_res_depth = ttk.Combobox(
            panel, values=list(RESOLUTIONS.keys()),
            state="readonly", width=28)
        self.combo_res_depth.set("848 × 480   (WVGA)")
        self.combo_res_depth.pack(padx=16, pady=(2, 4))

        self._separator(panel)

        # ── FPS ───────────────────────────────────────
        self._section_label(panel, "FRAMES POR SEGUNDO")
        self.combo_fps = ttk.Combobox(
            panel, values=[str(f) for f in FRAMERATES],
            state="readonly", width=28)
        self.combo_fps.set("30")
        self.combo_fps.pack(padx=16, pady=(2, 4))

        self._separator(panel)

        # ── Carpeta de destino ────────────────────────
        self._section_label(panel, "CARPETA DE DESTINO")

        self.var_save_dir = tk.StringVar(
            value=os.path.join(os.getcwd(), "grabaciones"))
        dir_frame = tk.Frame(panel, bg=COLORS["bg_panel"])
        dir_frame.pack(fill="x", padx=16, pady=(2, 4))

        tk.Label(dir_frame,
                  textvariable=self.var_save_dir,
                  bg=COLORS["bg_card"], fg=COLORS["text_muted"],
                  font=("Segoe UI", 8),
                  anchor="w", wraplength=200, justify="left",
                  padx=6, pady=4).pack(side="left", fill="x", expand=True)

        tk.Button(dir_frame, text="📂",
                   bg=COLORS["bg_card"], fg=COLORS["text"],
                   activebackground=COLORS["border"],
                   activeforeground=COLORS["text"],
                   bd=0, font=("Segoe UI", 12),
                   cursor="hand2", padx=6,
                   command=self._browse_dir).pack(side="right")

        self._separator(panel)

        # ── Botones principales ───────────────────────
        self.btn_connect = self._make_button(
            panel, "▶  Conectar cámara",
            COLORS["highlight"], command=self._connect)
        self.btn_connect.pack(fill="x", padx=16, pady=(6, 3))

        self.btn_record = self._make_button(
            panel, "⏺  Iniciar grabación",
            COLORS["accent"], command=self._toggle_recording,
            state="disabled")
        self.btn_record.pack(fill="x", padx=16, pady=3)

        self.btn_disconnect = self._make_button(
            panel, "⏹  Desconectar",
            COLORS["stop"], command=self._disconnect,
            state="disabled")
        self.btn_disconnect.pack(fill="x", padx=16, pady=(3, 10))

        self._separator(panel)

        # ── Estadísticas ──────────────────────────────
        self._section_label(panel, "ESTADÍSTICAS DE GRABACIÓN")

        stats_frame = tk.Frame(panel, bg=COLORS["bg_card"],
                                highlightthickness=1,
                                highlightbackground=COLORS["border"])
        stats_frame.pack(fill="x", padx=16, pady=4)

        def stat_row(label, init_val):
            r = tk.Frame(stats_frame, bg=COLORS["bg_card"])
            r.pack(fill="x", padx=8, pady=3)
            tk.Label(r, text=label, bg=COLORS["bg_card"],
                     fg=COLORS["text_muted"], font=("Segoe UI", 9),
                     width=13, anchor="w").pack(side="left")
            v = tk.StringVar(value=init_val)
            tk.Label(r, textvariable=v, bg=COLORS["bg_card"],
                     fg=COLORS["text"], font=("Segoe UI", 9, "bold"),
                     anchor="e").pack(side="right")
            return v

        self.var_frames   = stat_row("Fotogramas:", "—")
        self.var_elapsed  = stat_row("Tiempo:", "—")
        self.var_fps_real = stat_row("FPS real:", "—")

        self._separator(panel)

        # ── Nota informativa ─────────────────────────
        tk.Label(panel,
                 text="ℹ  Los canales IR y Depth\n   comparten la misma resolución.",
                 bg=COLORS["bg_panel"], fg=COLORS["text_muted"],
                 font=("Segoe UI", 8), justify="left").pack(
                 anchor="w", padx=16, pady=6)

    # ── Panel de preview (grilla 2 × 2) ─────────────────
    def _build_preview_panel(self, parent):
        outer = tk.Frame(parent, bg=COLORS["bg_dark"])
        outer.pack(side="right", fill="both", expand=True)

        # Fila superior: RGB | Depth
        row_top = tk.Frame(outer, bg=COLORS["bg_dark"])
        row_top.pack(fill="both", expand=True, pady=(0, 4))

        # Fila inferior: IR L | IR R
        row_bot = tk.Frame(outer, bg=COLORS["bg_dark"])
        row_bot.pack(fill="both", expand=True)

        (self.canvas_color,
         self.lbl_color_info) = self._make_preview_card(
            row_top, "🎨  Canal RGB", COLORS["highlight"])

        (self.canvas_depth,
         self.lbl_depth_info) = self._make_preview_card(
            row_top, "📡  Canal Profundidad  (Jet)", COLORS["depth_grad"])

        (self.canvas_ir_left,
         self.lbl_ir_left_info) = self._make_preview_card(
            row_bot, "👁  IR Izquierdo", COLORS["ir_color"])

        (self.canvas_ir_right,
         self.lbl_ir_right_info) = self._make_preview_card(
            row_bot, "👁  IR Derecho", COLORS["ir_color"])

        # Referencias para evitar GC de Tkinter
        self._img_color_ref    = None
        self._img_depth_ref    = None
        self._img_ir_left_ref  = None
        self._img_ir_right_ref = None

        # Barra de estado de grabación
        rec_bar = tk.Frame(outer, bg=COLORS["bg_dark"], height=28)
        rec_bar.pack(fill="x", pady=(4, 0))
        self.lbl_rec = tk.Label(rec_bar, text="",
                                 bg=COLORS["bg_dark"], fg=COLORS["recording"],
                                 font=("Segoe UI", 10, "bold"))
        self.lbl_rec.pack(side="left")
        self.lbl_session = tk.Label(rec_bar, text="",
                                     bg=COLORS["bg_dark"], fg=COLORS["text_muted"],
                                     font=("Segoe UI", 9))
        self.lbl_session.pack(side="right")

    def _make_preview_card(self, parent, title, accent):
        """Crea una tarjeta con título y canvas de preview. Retorna (canvas, lbl_info)."""
        card = tk.Frame(parent, bg=COLORS["bg_card"],
                         highlightthickness=1,
                         highlightbackground=COLORS["border"])
        card.pack(side="left", fill="both", expand=True, padx=(0, 4))

        hdr = tk.Frame(card, bg=COLORS["bg_panel"])
        hdr.pack(fill="x")
        tk.Label(hdr, text=title,
                 bg=COLORS["bg_panel"], fg=accent,
                 font=("Segoe UI", 9, "bold"),
                 padx=8, pady=4).pack(side="left")
        lbl_info = tk.Label(hdr, text="",
                             bg=COLORS["bg_panel"], fg=COLORS["text_muted"],
                             font=("Segoe UI", 8), padx=8)
        lbl_info.pack(side="right")

        canvas = tk.Canvas(card, bg="#000000", highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        return canvas, lbl_info

    # ── Helpers de UI ────────────────────────────────────
    def _section_label(self, parent, text):
        tk.Label(parent, text=text,
                 bg=COLORS["bg_panel"], fg=COLORS["highlight"],
                 font=("Segoe UI", 8, "bold"),
                 padx=16, pady=4).pack(anchor="w", pady=(6, 0))

    def _separator(self, parent):
        tk.Frame(parent, bg=COLORS["border"], height=1).pack(
            fill="x", padx=12, pady=3)

    def _make_button(self, parent, text, color, command, state="normal"):
        btn = tk.Button(parent, text=text,
                         bg=color, fg=COLORS["text"],
                         activebackground=color,
                         activeforeground=COLORS["text"],
                         font=("Segoe UI", 10, "bold"),
                         relief="flat", bd=0,
                         padx=10, pady=8,
                         cursor="hand2",
                         state=state,
                         command=command)
        btn.bind("<Enter>", lambda e: btn.config(bg=self._lighten(color)))
        btn.bind("<Leave>", lambda e: btn.config(bg=color))
        return btn

    @staticmethod
    def _lighten(hex_color, factor=1.18):
        h = hex_color.lstrip("#")
        r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
        return "#{:02x}{:02x}{:02x}".format(
            min(255, int(r * factor)),
            min(255, int(g * factor)),
            min(255, int(b * factor)),
        )

    # ── Acciones de la UI ────────────────────────────────
    def _browse_dir(self):
        d = filedialog.askdirectory(title="Seleccionar carpeta de grabación")
        if d:
            self.var_save_dir.set(d)

    def _connect(self):
        if not any([self.var_color.get(), self.var_depth.get(),
                    self.var_ir_left.get(), self.var_ir_right.get()]):
            messagebox.showwarning("Sin canales",
                                    "Activa al menos un canal antes de conectar.")
            return

        color_res = RESOLUTIONS[self.combo_res_color.get()]
        depth_res = RESOLUTIONS[self.combo_res_depth.get()]
        fps       = int(self.combo_fps.get())

        self.engine = CameraEngine(
            color_res    = color_res,
            depth_res    = depth_res,
            fps          = fps,
            use_color    = self.var_color.get(),
            use_depth    = self.var_depth.get(),
            use_ir_left  = self.var_ir_left.get(),
            use_ir_right = self.var_ir_right.get(),
        )

        self.btn_connect.config(state="disabled")

        def _run():
            try:
                self.engine.start()
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror(
                    "Error de cámara", str(e)))
                self.root.after(0, self._disconnect)

        self._cam_thread = threading.Thread(target=_run, daemon=True)
        self._cam_thread.start()
        self.root.after(800, self._on_connected)

    def _on_connected(self):
        mode = " (SIMULACIÓN)" if not REALSENSE_AVAILABLE else ""
        self.lbl_status.config(text=f"● Conectado{mode}", fg=COLORS["accent"])
        self.btn_record.config(state="normal")
        self.btn_disconnect.config(state="normal")

        fps = self.combo_fps.get()
        rc  = self.combo_res_color.get()
        rd  = self.combo_res_depth.get()

        self.lbl_color_info.config(
            text=f"{rc}  @{fps}fps" if self.var_color.get() else "Desactivado")
        self.lbl_depth_info.config(
            text=f"{rd}  @{fps}fps" if self.var_depth.get() else "Desactivado")
        self.lbl_ir_left_info.config(
            text=f"{rd}  @{fps}fps" if self.var_ir_left.get() else "Desactivado")
        self.lbl_ir_right_info.config(
            text=f"{rd}  @{fps}fps" if self.var_ir_right.get() else "Desactivado")

        self._start_preview()

    def _disconnect(self):
        self._stop_preview()
        if self.engine:
            engine = self.engine
            self.engine = None
            threading.Thread(target=engine.stop, daemon=True).start()

        self.lbl_status.config(text="● Desconectado", fg=COLORS["text_muted"])
        self.btn_connect.config(state="normal")
        self.btn_record.config(state="disabled",
                                text="⏺  Iniciar grabación",
                                bg=COLORS["accent"])
        self.btn_disconnect.config(state="disabled")
        self.lbl_rec.config(text="")
        self.lbl_session.config(text="")
        for cv in [self.canvas_color, self.canvas_depth,
                   self.canvas_ir_left, self.canvas_ir_right]:
            cv.delete("all")

    def _toggle_recording(self):
        if not self.engine:
            return

        if not self.engine.recording:
            save_dir = self.var_save_dir.get()
            os.makedirs(save_dir, exist_ok=True)
            session_path = self.engine.start_recording(save_dir)

            self.btn_record.config(text="⏹  Detener grabación",
                                    bg=COLORS["stop"])
            self.lbl_session.config(text=f"Guardando en: {session_path}")
            self._update_timer()
        else:
            self.engine.stop_recording()
            if self._timer_job:
                self.root.after_cancel(self._timer_job)
                self._timer_job = None
            self.btn_record.config(text="⏺  Iniciar grabación",
                                    bg=COLORS["accent"])
            self.lbl_rec.config(text="")
            self.lbl_session.config(
                text=f"Grabación guardada en: "
                     f"{self.var_save_dir.get()}/{self.engine.session_name}")
            self.var_frames.set(str(self.engine.frame_count))

    # ── Preview ──────────────────────────────────────────
    def _start_preview(self):
        self._update_preview()

    def _stop_preview(self):
        if self._preview_job:
            self.root.after_cancel(self._preview_job)
            self._preview_job = None

    def _update_preview(self):
        if not self.engine or not self.engine.running:
            return

        color_img, depth_vis, ir_left, ir_right = self.engine.get_frames()

        # ── RGB ────────────────────────────────────────
        if color_img is not None and self.var_color.get():
            self._render_on_canvas(self.canvas_color, color_img, "color")
        elif not self.var_color.get():
            self._draw_disabled(self.canvas_color, "RGB Desactivado")

        # ── Profundidad ────────────────────────────────
        if depth_vis is not None and self.var_depth.get():
            self._render_on_canvas(self.canvas_depth, depth_vis, "depth")
        elif not self.var_depth.get():
            self._draw_disabled(self.canvas_depth, "Profundidad Desactivada")

        # ── IR Izquierdo ───────────────────────────────
        if ir_left is not None and self.var_ir_left.get():
            self._render_on_canvas(
                self.canvas_ir_left,
                cv2.cvtColor(ir_left, cv2.COLOR_GRAY2BGR),
                "ir_left")
        elif not self.var_ir_left.get():
            self._draw_disabled(self.canvas_ir_left, "IR Izquierdo Desactivado")

        # ── IR Derecho ─────────────────────────────────
        if ir_right is not None and self.var_ir_right.get():
            self._render_on_canvas(
                self.canvas_ir_right,
                cv2.cvtColor(ir_right, cv2.COLOR_GRAY2BGR),
                "ir_right")
        elif not self.var_ir_right.get():
            self._draw_disabled(self.canvas_ir_right, "IR Derecho Desactivado")

        self._preview_job = self.root.after(33, self._update_preview)  # ~30 fps

    def _render_on_canvas(self, canvas, bgr_img, tag):
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw < 10 or ch < 10:
            return

        rgb   = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil   = Image.fromarray(rgb).resize((cw, ch), Image.NEAREST)
        photo = ImageTk.PhotoImage(pil)

        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=photo)

        # Indicador REC en esquina superior izquierda
        if self.engine and self.engine.recording:
            canvas.create_oval(6, 6, 16, 16, fill="#f97316", outline="")
            canvas.create_text(22, 11, text="REC", fill="#f97316",
                                font=("Segoe UI", 8, "bold"), anchor="w")

        # Guardar referencia para que Tkinter no haga GC
        refs = {"color": "_img_color_ref", "depth": "_img_depth_ref",
                "ir_left": "_img_ir_left_ref", "ir_right": "_img_ir_right_ref"}
        setattr(self, refs.get(tag, "_img_color_ref"), photo)

    def _draw_disabled(self, canvas, msg):
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        canvas.delete("all")
        canvas.create_rectangle(0, 0, cw, ch, fill="#1a1a1a", outline="")
        canvas.create_text(cw // 2, ch // 2, text=msg,
                            fill=COLORS["text_muted"],
                            font=("Segoe UI", 10))

    # ── Temporizador de grabación ─────────────────────────
    def _update_timer(self):
        if not self.engine or not self.engine.recording:
            return

        elapsed = time.time() - self.engine.record_start
        h = int(elapsed) // 3600
        m = (int(elapsed) % 3600) // 60
        s = int(elapsed) % 60

        self.lbl_rec.config(text=f"⏺  GRABANDO  {h:02d}:{m:02d}:{s:02d}")
        self.var_elapsed.set(f"{h:02d}:{m:02d}:{s:02d}")
        self.var_frames.set(str(self.engine.frame_count))
        fps_real = self.engine.frame_count / elapsed if elapsed > 0 else 0
        self.var_fps_real.set(f"{fps_real:.1f}")

        self._timer_job = self.root.after(250, self._update_timer)

    # ── Cierre ───────────────────────────────────────────
    def _on_close(self):
        if self.engine and self.engine.recording:
            if not messagebox.askyesno("Grabación activa",
                                        "¿Detener la grabación y cerrar?"):
                return
        self._disconnect()
        self.root.after(400, self.root.destroy)


# ──────────────────────────────────────────────────────────
# Punto de entrada
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app  = RealSenseApp(root)
    root.mainloop()
