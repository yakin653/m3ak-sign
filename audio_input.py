"""
Choix de la source audio : Stereo Mix (sounddevice) ou loopback du haut-parleur (soundcard / Windows).
Sans ça, seul le micro est entendu — les vidéos YouTube ne sont pas « traduites ».
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import dataclass
from typing import Literal

import numpy as np
import sounddevice as sd

log = logging.getLogger("m3ak.audio")

_tls = threading.local()

CO_E_ALREADYINITIALIZED = 0x80010119


def win_audio_thread_com_init() -> None:
    """
    SoundCard sur Windows passe par COM / Media Foundation.
    Chaque thread qui appelle soundcard doit appeler CoInitializeEx une fois
    (sinon RuntimeError 0x800401F0 = CO_E_NOTINITIALIZED).
    """
    if sys.platform != "win32":
        return
    if getattr(_tls, "m3ak_com_ready", False):
        return

    import ctypes

    COINIT_MULTITHREADED = 0
    hr = ctypes.windll.ole32.CoInitializeEx(None, COINIT_MULTITHREADED)
    u = hr + (1 << 32) if hr < 0 else hr
    if hr in (0, 1) or u == CO_E_ALREADYINITIALIZED:
        _tls.m3ak_com_ready = True
        return
    # Autre code : essai CoInitialize classique (STA)
    hr2 = ctypes.windll.ole32.CoInitialize(None)
    u2 = hr2 + (1 << 32) if hr2 < 0 else hr2
    if hr2 in (0, 1) or u2 == CO_E_ALREADYINITIALIZED:
        _tls.m3ak_com_ready = True
        return
    log.warning("COM init audio thread : CoInitializeEx=%#x CoInitialize=%#x", u, u2)
    _tls.m3ak_com_ready = True


@dataclass
class AudioSource:
    backend: Literal["sounddevice", "soundcard"]
    device_id: int | None
    description: str


def _find_loopback_sounddevice() -> int | None:
    devices = sd.query_devices()
    keys = (
        "stereo mix",
        "mixage stéréo",
        "mixage stereo",
        "what u hear",
        "loopback",
        "wave out mix",
        "monitor",
        "voicemeeter",
        "vb-audio",
        "cable output",
    )
    for i, device in enumerate(devices):
        if device["max_input_channels"] <= 0:
            continue
        nom = device["name"].lower()
        if any(k in nom for k in keys):
            return i
    return None


def _soundcard_available() -> bool:
    if os.environ.get("M3AK_DISABLE_SOUNDCARD") == "1":
        return False
    try:
        import soundcard  # noqa: F401

        return True
    except ImportError:
        return False


def _probe_soundcard_speaker_name() -> str | None:
    """Appelé depuis le thread principal (COM souvent déjà OK)."""
    try:
        import soundcard as sc

        return sc.default_speaker().name
    except Exception:
        return None


def resolve_audio_source() -> AudioSource:
    """
    Priorité :
    1) M3AK_AUDIO_DEVICE=n → sounddevice
    2) Périphérique loopback détecté (Stereo Mix, etc.)
    3) Windows : soundcard sur le haut-parleur par défaut (son des vidéos)
    4) Micro par défaut
    """
    env_dev = os.environ.get("M3AK_AUDIO_DEVICE")
    if env_dev is not None:
        try:
            idx = int(env_dev)
            name = sd.query_devices(idx)["name"]
            return AudioSource(
                "sounddevice",
                idx,
                f"sounddevice #{idx} ({name}) — M3AK_AUDIO_DEVICE",
            )
        except Exception:
            log.warning("M3AK_AUDIO_DEVICE invalide, on reprend la détection auto.")

    loop = _find_loopback_sounddevice()
    if loop is not None:
        name = sd.query_devices(loop)["name"]
        log.info("Entrée loopback (sounddevice) : %s", name)
        return AudioSource("sounddevice", loop, f"Stereo Mix / loopback — {name}")

    if sys.platform == "win32" and _soundcard_available():
        sp_name = _probe_soundcard_speaker_name()
        if sp_name:
            log.info(
                "Stereo Mix introuvable — capture du SON DU PC via SoundCard "
                "(haut-parleur : %s). Lance une vidéo : le texte doit suivre.",
                sp_name,
            )
            return AudioSource(
                "soundcard",
                None,
                f"Son du PC (SoundCard) — « {sp_name} »",
            )
        log.warning("SoundCard installé mais énumération haut-parleur impossible.")

    mic = sd.default.device[0]
    name = sd.query_devices(mic)["name"]
    log.warning(
        "Aucun loopback : utilisation du MICRO (« %s »). "
        "Les vidéos du PC ne seront pas entendues — seulement ta voix.",
        name,
    )
    return AudioSource("sounddevice", mic, f"Micro seulement — {name}")


def record_chunk_sounddevice(device_id: int, chunk_sec: float, samplerate: int) -> np.ndarray:
    frames = int(chunk_sec * samplerate)
    audio = sd.rec(
        frames,
        samplerate=samplerate,
        channels=1,
        device=device_id,
        dtype="float32",
    )
    sd.wait()
    return audio.flatten()


def record_chunk_soundcard(chunk_sec: float, samplerate: int) -> np.ndarray:
    """À appeler uniquement depuis le thread d’audio (COM initialisé ici)."""
    win_audio_thread_com_init()

    import soundcard as sc

    n = int(chunk_sec * samplerate)

    if getattr(_tls, "m3ak_sc_rec", None) is None:
        # Sur Windows (soundcard ≥ récent), seul _Microphone a .recorder().
        # Le loopback est un « micro » lié au haut-parleur, pas le Speaker lui-même.
        sp = sc.default_speaker()
        try:
            mic = sc.get_microphone(id=str(sp.name), include_loopback=True)
        except Exception:
            mic = None
            for m in sc.all_microphones(include_loopback=True):
                if getattr(m, "isloopback", False) and (
                    sp.name in m.name or m.name in sp.name
                ):
                    mic = m
                    break
            if mic is None:
                for m in sc.all_microphones(include_loopback=True):
                    if getattr(m, "isloopback", False):
                        mic = m
                        break
            if mic is None:
                raise RuntimeError(
                    "SoundCard : aucun périphérique loopback trouvé pour ce PC."
                )
        ctx = mic.recorder(samplerate=samplerate)
        _tls.m3ak_sc_ctx = ctx
        _tls.m3ak_sc_rec = ctx.__enter__()

    data = _tls.m3ak_sc_rec.record(numframes=n)
    if data.ndim == 2 and data.shape[1] > 1:
        audio = np.mean(data, axis=1)
    else:
        audio = np.asarray(data).flatten()
    return audio.astype(np.float32, copy=False)


def reset_soundcard_thread_state() -> None:
    """En cas d’erreur COM / SoundCard, relâche le recorder pour retenter au prochain chunk."""
    ctx = getattr(_tls, "m3ak_sc_ctx", None)
    if ctx is not None:
        try:
            ctx.__exit__(None, None, None)
        except Exception:
            pass
    _tls.m3ak_sc_ctx = None
    _tls.m3ak_sc_rec = None
