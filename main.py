"""
M3AK Sign — station de travail : Whisper + glossaire + MediaPipe (OpenCV).
Interface CustomTkinter (look produit). Lancement : python main.py
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path

import customtkinter as ctk
import numpy as np
from PIL import Image

from audio_input import (
    AudioSource,
    record_chunk_soundcard,
    record_chunk_sounddevice,
    reset_soundcard_thread_state,
    resolve_audio_source,
)
from camera_hands import CameraHandsWorker
from sign_pipeline import (
    item_gloss_caps,
    load_glossaire,
    primary_gloss_caps,
    primary_sign_item,
    sequence_symbols_row,
    text_to_sign_sequence,
)
from sign_visual import (
    has_custom_sign_image,
    idle_sign_panel,
    load_custom_sign_letterbox,
    resolve_sign_visual_pil,
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

_whisper_model = None
_model_ready = threading.Event()
_glossaire: dict = {}

COL_BG = "#0f0f14"
COL_CARD = "#16161f"
COL_BORDER = "#2a2a38"
COL_MUTED = "#8b8b9e"
COL_TEXT = "#ececf4"
COL_ACCENT = "#6366f1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("m3ak")


def _load_whisper(model_name: str) -> None:
    global _whisper_model
    import whisper

    log.info("Chargement Whisper (%s)…", model_name)
    _whisper_model = whisper.load_model(model_name)
    _model_ready.set()
    log.info("Whisper prêt.")


def _poll_ui_queue(app: ctk.CTk, ui_queue: queue.Queue) -> None:
    """Consomme les mises à jour depuis le thread audio (file → thread principal Tk)."""
    last: tuple | None = None
    try:
        while True:
            last = ui_queue.get_nowait()
    except queue.Empty:
        pass
    if last is not None:
        try:
            if len(last) == 7:
                app.update_from_audio(*last)
            else:
                app.update_from_audio(*last, [])
        except Exception:
            log.exception("Erreur mise à jour de l’interface (affichage)")
    try:
        if app.winfo_exists():
            app.after(30, lambda: _poll_ui_queue(app, ui_queue))
    except Exception:
        pass


def _audio_loop(
    app: ctk.CTk,
    ui_queue: queue.Queue,
    lang: str | None,
    audio_src: AudioSource,
    chunk_sec: float,
    silence_rms: float,
) -> None:
    _model_ready.wait()
    model = _whisper_model
    samplerate = 16000
    last_text = ""

    log.info("Source audio : %s", audio_src.description)
    app.after(
        0,
        lambda: app.status.configure(
            text=f"Écoute : {audio_src.description[:70]}{'…' if len(audio_src.description) > 70 else ''}"
        ),
    )

    while True:
        try:
            if audio_src.backend == "soundcard":
                audio = record_chunk_soundcard(chunk_sec, samplerate)
            else:
                assert audio_src.device_id is not None
                audio = record_chunk_sounddevice(
                    audio_src.device_id, chunk_sec, samplerate
                )

            if float(np.abs(audio).mean()) < silence_rms:
                print(".", end="", flush=True)
                continue

            log.info("Transcription segment…")
            kwargs: dict = {
                "fp16": False,
                "no_speech_threshold": 0.65,
            }
            if lang and lang.lower() != "auto":
                kwargs["language"] = lang

            result = model.transcribe(audio, **kwargs)
            texte = (result.get("text") or "").strip()
            texte = " ".join(texte.split())
            if len(texte) < 2:
                continue
            if not any(c.isalpha() for c in texte):
                continue
            if texte == last_text:
                continue
            last_text = texte

            seq = text_to_sign_sequence(texte, _glossaire)
            gloss_main = primary_gloss_caps(seq)
            if gloss_main in ("···", "—") and texte.strip():
                t = texte.strip().upper()
                gloss_main = t if len(t) <= 64 else t[:61] + "…"
            symbols = sequence_symbols_row(seq)
            chips = []
            for item in seq[-14:]:
                chips.append(
                    {
                        "gloss": item_gloss_caps(item),
                        "ok": bool(item.get("trouve")),
                    }
                )

            psi = primary_sign_item(seq)
            if psi:
                mot_gloss, emoji_signe = psi["mot"], psi["emoji"]
            else:
                mot_gloss, emoji_signe = "", "👐"

            log.info("Texte : %s", texte[:120])
            payload = (texte, gloss_main, symbols, chips, mot_gloss, emoji_signe, seq)
            try:
                ui_queue.put_nowait(payload)
            except queue.Full:
                try:
                    ui_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    ui_queue.put_nowait(payload)
                except queue.Full:
                    pass
        except Exception as e:
            log.exception("Erreur audio : %s", e)
            if audio_src.backend == "soundcard":
                reset_soundcard_thread_state()
            time.sleep(0.5)


def _poll_camera(
    app: ctk.CTk,
    frame_q: queue.Queue,
    label: ctk.CTkLabel,
    holder: dict,
    size: tuple[int, int],
) -> None:
    frame = None
    try:
        while True:
            frame = frame_q.get_nowait()
    except queue.Empty:
        pass
    if frame is not None:
        pil = Image.fromarray(frame)
        holder["ctk"] = ctk.CTkImage(
            light_image=pil, dark_image=pil, size=size
        )
        label.configure(image=holder["ctk"])

    app.after(33, lambda: _poll_camera(app, frame_q, label, holder, size))


class M3akSignApp(ctk.CTk):
    def __init__(
        self,
        *,
        overlay_mode: bool,
        show_webcam: bool,
        camera_index: int,
        cam_size: tuple[int, int],
    ):
        super().__init__()
        self.title("M3AK Sign — Studio")
        self.configure(fg_color=COL_BG)
        self._overlay = overlay_mode
        self._show_webcam = show_webcam
        self._camera_index = camera_index
        self._cam_size = cam_size

        if overlay_mode:
            self.overrideredirect(True)
            self.attributes("-topmost", True)
            self.attributes("-alpha", 0.96)

        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        ww, wh = (440, 720) if show_webcam else (440, 640)
        self.geometry(f"{ww}x{wh}+{sw - ww - 20}+{sh - wh - 72}")
        self.minsize(400, 560 if not show_webcam else 620)

        self._photo_holder: dict = {}
        self._sign_img_holder: dict = {}
        self._build_ui()

        self.after(
            320,
            lambda: self._run_avatar_motion("", "EN ATTENTE · …", "👐", []),
        )

        if overlay_mode:
            self._bind_drag(self.header_bar)

    def _bind_drag(self, widget: ctk.CTkFrame) -> None:
        def start(e):
            self._dx, self._dy = e.x_root - self.winfo_x(), e.y_root - self.winfo_y()

        def move(e):
            self.geometry(
                f"+{e.x_root - self._dx}+{e.y_root - self._dy}"
            )

        widget.bind("<Button-1>", start)
        widget.bind("<B1-Motion>", move)

    def _build_ui(self) -> None:
        pad = {"padx": 14, "pady": (10, 6)}

        self.header_bar = ctk.CTkFrame(self, fg_color=COL_CARD, corner_radius=12)
        self.header_bar.pack(fill="x", **pad)

        title_box = ctk.CTkFrame(self.header_bar, fg_color="transparent")
        title_box.pack(side="left", fill="x", expand=True, padx=12, pady=10)

        ctk.CTkLabel(
            title_box,
            text="M3AK Sign",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color=COL_TEXT,
        ).pack(anchor="w")
        sub = (
            "Whisper + glossaire · Webcam mains (optionnel)"
            if self._show_webcam
            else "Whisper + glossaire · Traduit depuis l’AUDIO (vidéo / micro)"
        )
        ctk.CTkLabel(
            title_box,
            text=sub,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color=COL_MUTED,
        ).pack(anchor="w")

        ctk.CTkButton(
            self.header_bar,
            text="Fermer",
            width=72,
            height=32,
            corner_radius=8,
            fg_color=COL_BORDER,
            hover_color="#3d3d52",
            command=self.destroy,
        ).pack(side="right", padx=12, pady=10)

        self.status = ctk.CTkLabel(
            self,
            text="Initialisation…",
            font=ctk.CTkFont(size=12),
            text_color=COL_MUTED,
        )
        self.status.pack(padx=16, pady=(0, 4), anchor="w")

        if self._show_webcam:
            vid_card = ctk.CTkFrame(
                self,
                fg_color=COL_CARD,
                corner_radius=14,
                border_width=1,
                border_color=COL_BORDER,
            )
            vid_card.pack(fill="x", padx=14, pady=6)

            ctk.CTkLabel(
                vid_card,
                text="Webcam — suivi des mains (MediaPipe · optionnel)",
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=COL_MUTED,
            ).pack(anchor="w", padx=12, pady=(10, 4))

            self.cam_label = ctk.CTkLabel(
                vid_card,
                text="",
                width=self._cam_size[0],
                height=self._cam_size[1],
                fg_color="#0a0a10",
                corner_radius=10,
            )
            self.cam_label.pack(padx=12, pady=(0, 12))
        else:
            self.cam_label = None

        gloss_card = ctk.CTkFrame(
            self, fg_color=COL_CARD, corner_radius=14, border_width=1, border_color=COL_BORDER
        )
        gloss_card.pack(fill="x", padx=14, pady=6)

        self._sign_visual_size = (360, 280)
        ctk.CTkLabel(
            gloss_card,
            text="Panneau visuel — langue des signes (image ou symboles)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COL_MUTED,
        ).pack(anchor="w", padx=12, pady=(12, 4))

        pil_idle = idle_sign_panel(self._sign_visual_size)
        self._sign_img_holder["ctk"] = ctk.CTkImage(
            light_image=pil_idle,
            dark_image=pil_idle,
            size=self._sign_visual_size,
        )
        self.sign_panel = ctk.CTkLabel(
            gloss_card,
            text="",
            image=self._sign_img_holder["ctk"],
            width=self._sign_visual_size[0],
            height=self._sign_visual_size[1],
            fg_color="#0a0a10",
            corner_radius=12,
        )
        self.sign_panel.pack(padx=12, pady=(0, 8))

        from avatar_2d import offsets_for_pose

        _nl, _nr = offsets_for_pose("neutral")
        self._avatar_lo = (float(_nl[0]), float(_nl[1]))
        self._avatar_ro = (float(_nr[0]), float(_nr[1]))
        self._avatar_anim_gen = 0

        ctk.CTkLabel(
            gloss_card,
            text="Gloss en direct (texte)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COL_MUTED,
        ).pack(anchor="w", padx=12, pady=(4, 4))

        self.label_primary = ctk.CTkLabel(
            gloss_card,
            text="—",
            font=ctk.CTkFont(family="Segoe UI", size=26, weight="bold"),
            text_color=COL_ACCENT,
            wraplength=380,
            justify="center",
        )
        self.label_primary.pack(padx=12, pady=(0, 4))

        self.label_symbols = ctk.CTkLabel(
            gloss_card,
            text="",
            font=ctk.CTkFont(size=13),
            text_color=COL_MUTED,
            wraplength=380,
            justify="center",
        )
        self.label_symbols.pack(padx=12, pady=(0, 12))

        cap_card = ctk.CTkFrame(
            self, fg_color=COL_CARD, corner_radius=14, border_width=1, border_color=COL_BORDER
        )
        cap_card.pack(fill="both", expand=True, padx=14, pady=6)

        ctk.CTkLabel(
            cap_card,
            text="Transcription (Whisper)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COL_MUTED,
        ).pack(anchor="w", padx=12, pady=(12, 4))

        self.caption = ctk.CTkTextbox(
            cap_card,
            height=120,
            font=ctk.CTkFont(family="Consolas", size=12),
            fg_color="#0a0a10",
            text_color=COL_TEXT,
            border_width=0,
            corner_radius=10,
        )
        self.caption.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.caption.insert("1.0", "En attente de signal audio…")
        self.caption.configure(state="disabled")

        ctk.CTkLabel(
            cap_card,
            text="Séquence de concepts",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COL_MUTED,
        ).pack(anchor="w", padx=12, pady=(4, 4))

        self.chips_row = ctk.CTkFrame(cap_card, fg_color="transparent")
        self.chips_row.pack(fill="x", padx=8, pady=(0, 12))

    def _apply_sign_pil(self, pil: Image.Image) -> None:
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        self._sign_img_holder["ctk"] = ctk.CTkImage(
            light_image=pil,
            dark_image=pil,
            size=self._sign_visual_size,
        )
        self.sign_panel.configure(image=self._sign_img_holder["ctk"])

    def _start_pose_cycle(
        self,
        gen: int,
        poses: list[str],
        words: list[str],
        gloss_caps: str,
        emoji_signe: str,
    ) -> None:
        from avatar_2d import offsets_for_pose, render_avatar_frame, sway_offsets

        state = {"frame": 0, "pose_i": 0, "hold": 0}

        def tick() -> None:
            if self._avatar_anim_gen != gen or not self.winfo_exists():
                return
            state["frame"] += 1
            state["hold"] += 1
            if state["hold"] >= 14:
                state["hold"] = 0
                state["pose_i"] = (state["pose_i"] + 1) % len(poses)
            pi = state["pose_i"]
            pose = poses[pi]
            blo, bro = offsets_for_pose(pose)
            lo, ro = sway_offsets(blo, bro, state["frame"])
            wl = words[pi % len(words)] if words else "…"
            extra = (f" · segment « {wl} »")[:48]
            pil = render_avatar_frame(
                self._sign_visual_size,
                lo,
                ro,
                gloss_caps,
                emoji_signe or "👐",
                pose,
                extra,
                frame_idx=state["frame"],
            )
            self._apply_sign_pil(pil)
            blo_f, bro_f = lo, ro
            self._avatar_lo = (float(blo_f[0]), float(blo_f[1]))
            self._avatar_ro = (float(bro_f[0]), float(bro_f[1]))
            self.after(32, tick)

        tick()

    def _run_avatar_motion(
        self,
        mot_gloss: str,
        gloss_caps: str,
        emoji_signe: str,
        seq: list[dict],
    ) -> None:
        from avatar_2d import (
            offsets_for_pose,
            poses_for_sequence,
            render_avatar_frame,
            smoothstep,
            use_simple_avatar,
            word_highlights,
        )

        if not use_simple_avatar():
            pil = resolve_sign_visual_pil(
                mot_gloss,
                emoji_signe,
                gloss_caps,
                self._sign_visual_size,
            )
            self._apply_sign_pil(pil)
            return

        self._avatar_anim_gen += 1
        gen = self._avatar_anim_gen
        poses = poses_for_sequence(seq)
        words = word_highlights(seq) if seq else [gloss_caps[:18].upper() or "…"]
        pose0 = poses[0]
        end_lo, end_ro = offsets_for_pose(pose0)
        start_lo = (self._avatar_lo[0], self._avatar_lo[1])
        start_ro = (self._avatar_ro[0], self._avatar_ro[1])
        steps = 18
        ms = 32

        def tick_transition(k: int) -> None:
            if self._avatar_anim_gen != gen or not self.winfo_exists():
                return
            u = smoothstep(k / max(1, steps - 1))
            lo = (
                start_lo[0] * (1 - u) + end_lo[0] * u,
                start_lo[1] * (1 - u) + end_lo[1] * u,
            )
            ro = (
                start_ro[0] * (1 - u) + end_ro[0] * u,
                start_ro[1] * (1 - u) + end_ro[1] * u,
            )
            pil = render_avatar_frame(
                self._sign_visual_size,
                lo,
                ro,
                gloss_caps,
                emoji_signe or "👐",
                pose0,
                "",
                frame_idx=k + gen * 100,
            )
            self._apply_sign_pil(pil)
            if k < steps - 1:
                nk = k + 1
                self.after(ms, lambda nk=nk: tick_transition(nk))
            else:
                self._avatar_lo = (float(end_lo[0]), float(end_lo[1]))
                self._avatar_ro = (float(end_ro[0]), float(end_ro[1]))
                self._start_pose_cycle(gen, poses, words, gloss_caps, emoji_signe)

        tick_transition(0)

    def set_caption(self, text: str) -> None:
        self.caption.configure(state="normal")
        self.caption.delete("1.0", "end")
        self.caption.insert("1.0", text)
        self.caption.configure(state="disabled")

    def rebuild_chips(self, chips: list[dict]) -> None:
        for w in self.chips_row.winfo_children():
            w.destroy()
        for c in chips:
            fg = "#252538" if c["ok"] else "#1f1f2e"
            border = COL_ACCENT if c["ok"] else COL_BORDER
            chip = ctk.CTkFrame(
                self.chips_row,
                fg_color=fg,
                corner_radius=8,
                border_width=1,
                border_color=border,
            )
            chip.pack(side="left", padx=4, pady=4)
            ctk.CTkLabel(
                chip,
                text=c["gloss"],
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=COL_TEXT if c["ok"] else COL_MUTED,
            ).pack(padx=10, pady=6)

    def update_from_audio(
        self,
        texte: str,
        gloss_main: str,
        symbols: str,
        chips: list[dict],
        mot_gloss: str,
        emoji_signe: str,
        seq: list[dict] | None = None,
    ) -> None:
        seq = seq or []
        self.status.configure(text="Écoute active · segment traité")
        self.label_primary.configure(text=gloss_main)
        self.label_symbols.configure(text=symbols or " ")
        self.set_caption(texte if len(texte) <= 2000 else texte[:1997] + "…")
        self.rebuild_chips(chips)

        if has_custom_sign_image(mot_gloss):
            self._avatar_anim_gen += 1
            pil_c = load_custom_sign_letterbox(mot_gloss, self._sign_visual_size)
            if pil_c is not None:
                self._apply_sign_pil(pil_c)
                return

        self._run_avatar_motion(mot_gloss, gloss_main, emoji_signe, seq)

    def poll_model_ready(self) -> None:
        if _model_ready.is_set():
            self.status.configure(
                text="Modèle Whisper chargé — capture audio en cours…"
            )
        else:
            self.after(400, self.poll_model_ready)

    def start_camera(self, frame_q: queue.Queue) -> None:
        _poll_camera(self, frame_q, self.cam_label, self._photo_holder, self._cam_size)


def run() -> None:
    parser = argparse.ArgumentParser(
        description="M3AK Sign — Studio (Whisper + MediaPipe + OpenCV)"
    )
    parser.add_argument("--model", default="base", help="Modèle Whisper")
    parser.add_argument("--lang", default="fr", help='Langue ou "auto"')
    parser.add_argument("--chunk", type=float, default=3.0)
    parser.add_argument("--silence", type=float, default=0.005)
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Afficher la webcam et le suivi des mains (optionnel ; pas la source de la traduction vidéo).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Index OpenCV de la webcam (avec --webcam).",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="Désactive la webcam même si --webcam (compatibilité).",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Fenêtre sans bordure, toujours au-dessus (mode incrustation)",
    )
    parser.add_argument(
        "--classic-visual",
        action="store_true",
        help="Style de dessin MediaPipe par défaut au lieu du rendu OpenCV custom",
    )
    args = parser.parse_args()

    global _glossaire
    gloss_path = Path(__file__).resolve().parent / "glossaire.json"
    _glossaire = load_glossaire(gloss_path)

    audio_src = resolve_audio_source()

    show_webcam = bool(args.webcam) and not args.no_camera

    cam_w, cam_h = 360, 202
    app = M3akSignApp(
        overlay_mode=args.overlay,
        show_webcam=show_webcam,
        camera_index=args.camera_index,
        cam_size=(cam_w, cam_h),
    )

    ui_queue: queue.Queue = queue.Queue(maxsize=12)

    threading.Thread(target=_load_whisper, args=(args.model,), daemon=True).start()
    app.poll_model_ready()

    lang = None if args.lang.lower() == "auto" else args.lang
    threading.Thread(
        target=_audio_loop,
        args=(app, ui_queue, lang, audio_src, args.chunk, args.silence),
        daemon=True,
    ).start()

    app.after(50, lambda: _poll_ui_queue(app, ui_queue))

    if show_webcam and app.cam_label is not None:
        frame_q: queue.Queue = queue.Queue(maxsize=2)

        def on_cam_err(msg: str) -> None:
            lbl = app.cam_label
            if lbl is not None:
                app.after(0, lambda m=msg, L=lbl: L.configure(text=m[:100]))

        worker = CameraHandsWorker(
            frame_q,
            width=cam_w,
            height=cam_h,
            camera_index=args.camera_index,
            on_error=on_cam_err,
            pro_visual=not args.classic_visual,
            model_complexity=1,
        )
        worker.start()
        app.start_camera(frame_q)

    log.info("Interface prête.")
    app.mainloop()


if __name__ == "__main__":
    run()
