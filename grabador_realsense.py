"""
Grabador Intel RealSense D435i
==============================
Interfaz gráfica para capturar y grabar streams de color (RGB) y profundidad
desde una cámara Intel RealSense D435i.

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
# Paleta de colores y estilos
# ──────────────────────────────────────────────────────────
COLORS = {
    "bg_dark":     "#0d1117",
    "bg_panel":    "#161b22",
    "bg_card":     "#21262d",
    "accent":      "#238636",
    "accent_hover":"#2ea043",
    "stop":        "#da3633",
    "stop_hover":  "#f85149",
    "text":        "#e6edf3",
    "text_muted":  "#7d8590",
    "border":      "#30363d",
    "highlight":   "#1f6feb",
    "depth_grad":  "#0ea5e9",
    "recording":   "#f97316",
}

RESOLUTIONS = {
    "1280 × 720  (HD)":   (1280, 720),
    "848 × 480   (WVGA)": (848,  480),
    "640 × 480   (VGA)":  (640,  480),
    "640 × 360   (nHD)":  (640,  360),
    "424 × 240   (QWVGA)":(424,  240),
}

FRAMERATES = [6, 15, 30, 60, 90]


# ──────────────────────────────────────────────────────────
# Motor de cámara (hilo dedicado)
# ──────────────────────────────────────────────────────────
class CameraEngine:
    """Gestiona la cámara RealSense en un hilo separado."""

    def __init__(self, color_res, depth_res, fps, use_color, use_depth):
        self.color_res  = color_res
        self.depth_res  = depth_res
        self.fps        = fps
        self.use_color  = use_color
        self.use_depth  = use_depth

        self.pipeline   = None
        self.align      = None
        self.running    = False
        self.recording  = False

        # Frames más recientes (hilo-seguro mediante lock)
        self._lock            = threading.Lock()
        self.latest_color     = None
        self.latest_depth_raw = None
        self.latest_depth_vis = None  # Imagen colorizada para mostrar

        # Escritores de video
        self.color_writer = None
        self.depth_writer = None
        self.save_dir     = ""
        self.session_name = ""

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
                rs.format.z16,  self.fps
            )

        profile = self.pipeline.start(config)

        # Ajuste de exposición automática
        if self.use_color:
            sensor = profile.get_device().first_color_sensor()
            sensor.set_option(rs.option.enable_auto_exposure, 1)

        # Alineación de profundidad a color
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

                color_image = None
                depth_raw   = None
                depth_vis   = None

                if self.use_color:
                    color_frame = frames.get_color_frame()
                    if color_frame:
                        color_image = np.asanyarray(color_frame.get_data())

                if self.use_depth:
                    depth_frame = frames.get_depth_frame()
                    if depth_frame:
                        depth_raw = np.asanyarray(depth_frame.get_data())
                        depth_vis = np.asanyarray(
                            colorizer.colorize(depth_frame).get_data()
                        )

                with self._lock:
                    self.latest_color     = color_image
                    self.latest_depth_raw = depth_raw
                    self.latest_depth_vis = depth_vis

                if self.recording:
                    self._write_frames(color_image, depth_raw, depth_vis)
                    self.frame_count += 1

            except Exception as e:
                print(f"[ERROR cámara] {e}")
                break

    # ── Modo simulación (sin cámara) ────────────────────
    def _start_simulated(self):
        self.running = True
        thread = threading.Thread(target=self._loop_simulated, daemon=True)
        thread.start()

    def _loop_simulated(self):
        t = 0
        while self.running:
            h_c, w_c = self.color_res[1], self.color_res[0]
            h_d, w_d = self.depth_res[1], self.depth_res[0]

            # Frame de color simulado
            color_img = np.zeros((h_c, w_c, 3), dtype=np.uint8)
            cv2.putText(color_img, "MODO SIMULACIÓN", (w_c // 6, h_c // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
            cv2.putText(color_img, "Sin cámara detectada", (w_c // 5, h_c // 2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)
            # Animación simple
            cx = int(w_c // 2 + 200 * np.sin(t * 0.05))
            cy = int(h_c // 2 + 100 * np.cos(t * 0.07))
            cv2.circle(color_img, (cx, cy), 30, (0, 120, 255), -1)

            # Frame de profundidad simulado
            depth_raw = np.zeros((h_d, w_d), dtype=np.uint16)
            for i in range(h_d):
                depth_raw[i, :] = int(1000 + 500 * np.sin(i / h_d * np.pi + t * 0.03))
            depth_norm = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            depth_vis  = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)

            with self._lock:
                self.latest_color     = color_img if self.use_color else None
                self.latest_depth_raw = depth_raw if self.use_depth else None
                self.latest_depth_vis = depth_vis if self.use_depth else None

            if self.recording:
                self._write_frames(
                    self.latest_color,
                    self.latest_depth_raw,
                    self.latest_depth_vis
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
            path = os.path.join(session_path, "color.mp4")
            self.color_writer = cv2.VideoWriter(
                path, fourcc, self.fps,
                (self.color_res[0], self.color_res[1])
            )

        if self.use_depth:
            path = os.path.join(session_path, "depth.mp4")
            self.depth_writer = cv2.VideoWriter(
                path, fourcc, self.fps,
                (self.depth_res[0], self.depth_res[1])
            )
            # También guardar datos crudos en npy
            self._depth_raw_frames = []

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
            # Guardar datos crudos de profundidad
            if hasattr(self, "_depth_raw_frames") and self._depth_raw_frames:
                npy_path = os.path.join(
                    self.save_dir, self.session_name, "depth_raw.npy"
                )
                np.save(npy_path, np.stack(self._depth_raw_frames))
                self._depth_raw_frames = []

    def _write_frames(self, color_img, depth_raw, depth_vis):
        if self.color_writer and color_img is not None:
            frame = cv2.resize(color_img, (self.color_res[0], self.color_res[1]))
            self.color_writer.write(frame)

        if self.depth_writer and depth_vis is not None:
            frame = cv2.resize(depth_vis, (self.depth_res[0], self.depth_res[1]))
            self.depth_writer.write(frame)

        if self.use_depth and depth_raw is not None and hasattr(self, "_depth_raw_frames"):
            if len(self._depth_raw_frames) < 9000:  # límite ~5 min a 30fps
                self._depth_raw_frames.append(depth_raw.copy())

    # ── Obtener frames para preview ──────────────────────
    def get_frames(self):
        with self._lock:
            c = self.latest_color.copy()     if self.latest_color     is not None else None
            dv = self.latest_depth_vis.copy() if self.latest_depth_vis is not None else None
        return c, dv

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
        self.root   = root
        self.engine = None
        self._preview_job = None
        self._timer_job   = None
        self._cam_thread  = None

        self._configure_root()
        self._build_ui()

    # ── Configuración de ventana ─────────────────────────
    def _configure_root(self):
        self.root.title("RealSense D435i — Grabador")
        self.root.configure(bg=COLORS["bg_dark"])
        self.root.resizable(True, True)
        self.root.minsize(1000, 650)

        # Centrar en pantalla
        self.root.update_idletasks()
        w, h = 1200, 780
        x = (self.root.winfo_screenwidth()  - w) // 2
        y = (self.root.winfo_screenheight() - h) // 2
        self.root.geometry(f"{w}x{h}+{x}+{y}")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Estilos ttk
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
        # ─ Encabezado ─────────────────────────────────
        header = tk.Frame(self.root, bg=COLORS["bg_panel"],
                          highlightthickness=1,
                          highlightbackground=COLORS["border"])
        header.pack(fill="x", side="top")

        tk.Label(header,
                 text="⬡  Intel RealSense D435i",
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

        # ─ Cuerpo principal ───────────────────────────
        body = tk.Frame(self.root, bg=COLORS["bg_dark"])
        body.pack(fill="both", expand=True, padx=10, pady=8)

        # Panel izquierdo (controles)
        self._build_control_panel(body)

        # Panel derecho (previews)
        self._build_preview_panel(body)

    # ── Panel de controles ───────────────────────────────
    def _build_control_panel(self, parent):
        panel = tk.Frame(parent, bg=COLORS["bg_panel"],
                          highlightthickness=1,
                          highlightbackground=COLORS["border"],
                          width=300)
        panel.pack(side="left", fill="y", padx=(0, 8))
        panel.pack_propagate(False)

        pad = {"padx": 16, "pady": 6}

        # ── Título sección ─────────────────────────────
        self._section_label(panel, "CANALES ACTIVOS")

        # Checkboxes de canales
        self.var_color = tk.BooleanVar(value=True)
        self.var_depth = tk.BooleanVar(value=True)

        cb_color = ttk.Checkbutton(panel, text="🎨  RGB (Color)",
                                    variable=self.var_color)
        cb_color.pack(anchor="w", **pad)

        cb_depth = ttk.Checkbutton(panel, text="📡  Profundidad (Depth)",
                                    variable=self.var_depth)
        cb_depth.pack(anchor="w", **pad)

        self._separator(panel)

        # ── Resolución ────────────────────────────────
        self._section_label(panel, "RESOLUCIÓN")

        tk.Label(panel, text="Color / RGB:",
                 bg=COLORS["bg_panel"], fg=COLORS["text_muted"],
                 font=("Segoe UI", 9)).pack(anchor="w", padx=16, pady=(4, 0))

        self.combo_res_color = ttk.Combobox(
            panel,
            values=list(RESOLUTIONS.keys()),
            state="readonly", width=28
        )
        self.combo_res_color.set("1280 × 720  (HD)")
        self.combo_res_color.pack(padx=16, pady=(2, 6))

        tk.Label(panel, text="Profundidad:",
                 bg=COLORS["bg_panel"], fg=COLORS["text_muted"],
                 font=("Segoe UI", 9)).pack(anchor="w", padx=16, pady=(4, 0))

        self.combo_res_depth = ttk.Combobox(
            panel,
            values=list(RESOLUTIONS.keys()),
            state="readonly", width=28
        )
        self.combo_res_depth.set("1280 × 720  (HD)")
        self.combo_res_depth.pack(padx=16, pady=(2, 6))

        self._separator(panel)

        # ── FPS ───────────────────────────────────────
        self._section_label(panel, "FRAMES POR SEGUNDO")

        self.combo_fps = ttk.Combobox(
            panel,
            values=[str(f) for f in FRAMERATES],
            state="readonly", width=28
        )
        self.combo_fps.set("30")
        self.combo_fps.pack(padx=16, pady=(2, 6))

        self._separator(panel)

        # ── Carpeta de destino ────────────────────────
        self._section_label(panel, "CARPETA DE DESTINO")

        self.var_save_dir = tk.StringVar(value=os.path.join(os.getcwd(), "grabaciones"))
        dir_frame = tk.Frame(panel, bg=COLORS["bg_panel"])
        dir_frame.pack(fill="x", padx=16, pady=(2, 6))

        self.lbl_dir = tk.Label(dir_frame,
                                 textvariable=self.var_save_dir,
                                 bg=COLORS["bg_card"],
                                 fg=COLORS["text_muted"],
                                 font=("Segoe UI", 8),
                                 anchor="w", wraplength=200,
                                 justify="left",
                                 padx=6, pady=4)
        self.lbl_dir.pack(side="left", fill="x", expand=True)

        btn_browse = tk.Button(dir_frame, text="📂",
                                bg=COLORS["bg_card"],
                                fg=COLORS["text"],
                                activebackground=COLORS["border"],
                                activeforeground=COLORS["text"],
                                bd=0, font=("Segoe UI", 12),
                                cursor="hand2", padx=6,
                                command=self._browse_dir)
        btn_browse.pack(side="right")

        self._separator(panel)

        # ── Botón conectar ────────────────────────────
        self.btn_connect = self._make_button(
            panel, "▶  Conectar cámara",
            COLORS["highlight"], command=self._connect
        )
        self.btn_connect.pack(fill="x", padx=16, pady=(8, 4))

        # ── Botón grabar / detener ────────────────────
        self.btn_record = self._make_button(
            panel, "⏺  Iniciar grabación",
            COLORS["accent"], command=self._toggle_recording,
            state="disabled"
        )
        self.btn_record.pack(fill="x", padx=16, pady=4)

        # ── Botón desconectar ─────────────────────────
        self.btn_disconnect = self._make_button(
            panel, "⏹  Desconectar",
            COLORS["stop"], command=self._disconnect,
            state="disabled"
        )
        self.btn_disconnect.pack(fill="x", padx=16, pady=(4, 12))

        self._separator(panel)

        # ── Estadísticas de grabación ─────────────────
        self._section_label(panel, "ESTADÍSTICAS")

        stats_frame = tk.Frame(panel, bg=COLORS["bg_card"],
                                highlightthickness=1,
                                highlightbackground=COLORS["border"])
        stats_frame.pack(fill="x", padx=16, pady=6)

        def stat_row(label, init_val):
            r = tk.Frame(stats_frame, bg=COLORS["bg_card"])
            r.pack(fill="x", padx=8, pady=3)
            tk.Label(r, text=label, bg=COLORS["bg_card"],
                     fg=COLORS["text_muted"], font=("Segoe UI", 9),
                     width=12, anchor="w").pack(side="left")
            v = tk.StringVar(value=init_val)
            tk.Label(r, textvariable=v, bg=COLORS["bg_card"],
                     fg=COLORS["text"], font=("Segoe UI", 9, "bold"),
                     anchor="e").pack(side="right")
            return v

        self.var_frames   = stat_row("Fotogramas:", "—")
        self.var_elapsed  = stat_row("Tiempo:", "—")
        self.var_fps_real = stat_row("FPS real:", "—")

    # ── Panel de preview ─────────────────────────────────
    def _build_preview_panel(self, parent):
        panel = tk.Frame(parent, bg=COLORS["bg_dark"])
        panel.pack(side="right", fill="both", expand=True)

        # ── Preview color ──────────────────────────────
        color_card = tk.Frame(panel, bg=COLORS["bg_card"],
                               highlightthickness=1,
                               highlightbackground=COLORS["border"])
        color_card.pack(fill="both", expand=True, pady=(0, 6))

        hdr_c = tk.Frame(color_card, bg=COLORS["bg_panel"])
        hdr_c.pack(fill="x")
        tk.Label(hdr_c, text="🎨  Canal RGB",
                 bg=COLORS["bg_panel"], fg=COLORS["text"],
                 font=("Segoe UI", 10, "bold"),
                 padx=10, pady=5).pack(side="left")
        self.lbl_color_info = tk.Label(hdr_c, text="",
                                        bg=COLORS["bg_panel"],
                                        fg=COLORS["text_muted"],
                                        font=("Segoe UI", 9), padx=10)
        self.lbl_color_info.pack(side="right")

        self.canvas_color = tk.Canvas(color_card, bg="#000000",
                                       highlightthickness=0)
        self.canvas_color.pack(fill="both", expand=True)
        self._img_color_ref = None

        # ── Preview profundidad ────────────────────────
        depth_card = tk.Frame(panel, bg=COLORS["bg_card"],
                               highlightthickness=1,
                               highlightbackground=COLORS["border"])
        depth_card.pack(fill="both", expand=True)

        hdr_d = tk.Frame(depth_card, bg=COLORS["bg_panel"])
        hdr_d.pack(fill="x")
        tk.Label(hdr_d, text="📡  Canal Profundidad",
                 bg=COLORS["bg_panel"], fg=COLORS["text"],
                 font=("Segoe UI", 10, "bold"),
                 padx=10, pady=5).pack(side="left")
        self.lbl_depth_info = tk.Label(hdr_d, text="",
                                        bg=COLORS["bg_panel"],
                                        fg=COLORS["text_muted"],
                                        font=("Segoe UI", 9), padx=10)
        self.lbl_depth_info.pack(side="right")

        self.canvas_depth = tk.Canvas(depth_card, bg="#000000",
                                       highlightthickness=0)
        self.canvas_depth.pack(fill="both", expand=True)
        self._img_depth_ref = None

        # ── Barra de grabación ─────────────────────────
        self.rec_bar = tk.Frame(panel, bg=COLORS["bg_dark"], height=32)
        self.rec_bar.pack(fill="x", pady=(6, 0))
        self.lbl_rec = tk.Label(self.rec_bar, text="",
                                 bg=COLORS["bg_dark"],
                                 fg=COLORS["recording"],
                                 font=("Segoe UI", 10, "bold"))
        self.lbl_rec.pack(side="left")
        self.lbl_session = tk.Label(self.rec_bar, text="",
                                     bg=COLORS["bg_dark"],
                                     fg=COLORS["text_muted"],
                                     font=("Segoe UI", 9))
        self.lbl_session.pack(side="right")

    # ── Helpers de UI ────────────────────────────────────
    def _section_label(self, parent, text):
        tk.Label(parent, text=text,
                 bg=COLORS["bg_panel"], fg=COLORS["highlight"],
                 font=("Segoe UI", 8, "bold"),
                 padx=16, pady=6).pack(anchor="w", pady=(8, 0))

    def _separator(self, parent):
        tk.Frame(parent, bg=COLORS["border"], height=1).pack(
            fill="x", padx=12, pady=4)

    def _make_button(self, parent, text, color, command, state="normal"):
        bg = color
        btn = tk.Button(parent, text=text,
                         bg=bg, fg=COLORS["text"],
                         activebackground=color,
                         activeforeground=COLORS["text"],
                         font=("Segoe UI", 10, "bold"),
                         relief="flat", bd=0,
                         padx=10, pady=9,
                         cursor="hand2",
                         state=state,
                         command=command)
        btn.bind("<Enter>", lambda e: btn.config(bg=self._lighten(color)))
        btn.bind("<Leave>", lambda e: btn.config(bg=color))
        return btn

    @staticmethod
    def _lighten(hex_color, factor=1.15):
        """Aclara un color hexadecimal."""
        h = hex_color.lstrip("#")
        r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
        r = min(255, int(r * factor))
        g = min(255, int(g * factor))
        b = min(255, int(b * factor))
        return f"#{r:02x}{g:02x}{b:02x}"

    # ── Acciones ─────────────────────────────────────────
    def _browse_dir(self):
        d = filedialog.askdirectory(title="Seleccionar carpeta de grabación")
        if d:
            self.var_save_dir.set(d)

    def _connect(self):
        if not self.var_color.get() and not self.var_depth.get():
            messagebox.showwarning("Sin canales",
                                    "Activa al menos un canal (RGB o Profundidad).")
            return

        color_res = RESOLUTIONS[self.combo_res_color.get()]
        depth_res = RESOLUTIONS[self.combo_res_depth.get()]
        fps       = int(self.combo_fps.get())

        self.engine = CameraEngine(
            color_res  = color_res,
            depth_res  = depth_res,
            fps        = fps,
            use_color  = self.var_color.get(),
            use_depth  = self.var_depth.get(),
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

        # Dar tiempo al pipeline para iniciar
        self.root.after(800, self._on_connected)

    def _on_connected(self):
        mode = " (SIMULACIÓN)" if not REALSENSE_AVAILABLE else ""
        self.lbl_status.config(
            text=f"● Conectado{mode}",
            fg=COLORS["accent"]
        )
        self.btn_record.config(state="normal")
        self.btn_disconnect.config(state="normal")

        channels = []
        if self.var_color.get():
            r = self.combo_res_color.get().split("(")[0].strip()
            channels.append(f"RGB {r}")
        if self.var_depth.get():
            r = self.combo_res_depth.get().split("(")[0].strip()
            channels.append(f"Depth {r}")

        fps = self.combo_fps.get()
        self.lbl_color_info.config(
            text=f"{self.combo_res_color.get()}  @{fps}fps" if self.var_color.get() else "Desactivado"
        )
        self.lbl_depth_info.config(
            text=f"{self.combo_res_depth.get()}  @{fps}fps" if self.var_depth.get() else "Desactivado"
        )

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

        self.canvas_color.delete("all")
        self.canvas_depth.delete("all")

    def _toggle_recording(self):
        if not self.engine:
            return

        if not self.engine.recording:
            save_dir = self.var_save_dir.get()
            os.makedirs(save_dir, exist_ok=True)
            session_path = self.engine.start_recording(save_dir)

            self.btn_record.config(
                text="⏹  Detener grabación",
                bg=COLORS["stop"]
            )
            self.lbl_session.config(
                text=f"Guardando en: {session_path}"
            )
            self._update_timer()
        else:
            self.engine.stop_recording()
            if self._timer_job:
                self.root.after_cancel(self._timer_job)
                self._timer_job = None

            self.btn_record.config(
                text="⏺  Iniciar grabación",
                bg=COLORS["accent"]
            )
            self.lbl_rec.config(text="")
            self.lbl_session.config(
                text=f"Grabación guardada en: {self.var_save_dir.get()}/{self.engine.session_name}"
            )
            self.var_frames.set(str(self.engine.frame_count))

    # ── Preview de frames ────────────────────────────────
    def _start_preview(self):
        self._update_preview()

    def _stop_preview(self):
        if self._preview_job:
            self.root.after_cancel(self._preview_job)
            self._preview_job = None

    def _update_preview(self):
        if not self.engine or not self.engine.running:
            return

        color_img, depth_vis = self.engine.get_frames()

        # Mostrar color
        if color_img is not None and self.var_color.get():
            self._render_on_canvas(self.canvas_color, color_img, "color")
        elif not self.var_color.get():
            self._draw_disabled(self.canvas_color, "RGB Desactivado")

        # Mostrar profundidad
        if depth_vis is not None and self.var_depth.get():
            self._render_on_canvas(self.canvas_depth, depth_vis, "depth")
        elif not self.var_depth.get():
            self._draw_disabled(self.canvas_depth, "Profundidad Desactivada")

        self._preview_job = self.root.after(33, self._update_preview)  # ~30 fps

    def _render_on_canvas(self, canvas, bgr_img, tag):
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw < 10 or ch < 10:
            return

        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil = pil.resize((cw, ch), Image.NEAREST)
        photo = ImageTk.PhotoImage(pil)

        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=photo)

        # Indicador de grabación
        if self.engine and self.engine.recording:
            canvas.create_oval(8, 8, 22, 22, fill="#f97316", outline="")
            canvas.create_text(28, 15, text="REC", fill="#f97316",
                                font=("Segoe UI", 9, "bold"), anchor="w")

        # Mantener referencia
        if tag == "color":
            self._img_color_ref = photo
        else:
            self._img_depth_ref = photo

    def _draw_disabled(self, canvas, msg):
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        canvas.delete("all")
        canvas.create_rectangle(0, 0, cw, ch, fill="#1a1a1a", outline="")
        canvas.create_text(cw // 2, ch // 2, text=msg,
                            fill=COLORS["text_muted"],
                            font=("Segoe UI", 11))

    # ── Temporizador de grabación ─────────────────────────
    def _update_timer(self):
        if not self.engine or not self.engine.recording:
            return

        elapsed = time.time() - self.engine.record_start
        h = int(elapsed) // 3600
        m = (int(elapsed) % 3600) // 60
        s = int(elapsed) % 60

        self.lbl_rec.config(
            text=f"⏺  GRABANDO  {h:02d}:{m:02d}:{s:02d}"
        )
        self.var_elapsed.set(f"{h:02d}:{m:02d}:{s:02d}")
        self.var_frames.set(str(self.engine.frame_count))

        fps_real = self.engine.frame_count / elapsed if elapsed > 0 else 0
        self.var_fps_real.set(f"{fps_real:.1f}")

        self._timer_job = self.root.after(250, self._update_timer)

    # ── Cierre ───────────────────────────────────────────
    def _on_close(self):
        if self.engine and self.engine.recording:
            if not messagebox.askyesno(
                "Grabación activa",
                "¿Detener la grabación y cerrar?"
            ):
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
