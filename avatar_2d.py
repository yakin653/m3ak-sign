"""
Avatar 2D expressif : rendu haute résolution, buste, bras articulés (2 segments),
expressions légères, respiration. Approximation pédagogique — pas une LSF certifiée.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sign_pipeline import gloss_asset_stem

COL_BG_TOP = (18, 20, 36)
COL_BG_BOT = (8, 9, 18)
COL_SKIN = (232, 198, 178)
COL_SKIN_SHADOW = (180, 145, 128)
COL_LINE = (210, 214, 235)
COL_ACCENT = (129, 140, 248)
COL_ACCENT_SOFT = (90, 95, 160)
COL_MUTED = (130, 132, 155)
COL_SHIRT = (45, 48, 78)
COL_SHIRT_HL = (65, 70, 110)

_SS = 2

POSE_HAND_OFFSETS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "neutral": ((-48, 52), (48, 52)),
    "merci": ((22, 42), (-22, 42)),
    "salut": ((-55, 28), (38, -48)),
    "oui": ((-42, 50), (52, 8)),
    "non": ((-42, 52), (48, 72)),
    "attention": ((-38, 35), (38, -32)),
    "open": ((-52, 18), (52, 18)),
    "pense": ((-55, -15), (48, 38)),
    "grand": ((-50, -25), (50, -25)),
}


def _stem_to_pose(stem: str) -> str:
    s = stem.lower().replace("_", " ")
    if not s or s == "signe" or s == "en attente":
        return "neutral"
    if any(k in s for k in ("merci", "plait", "please", "desole", "excuse")):
        return "merci"
    if any(
        k in s
        for k in (
            "bonjour",
            "salut",
            "coucou",
            "revoir",
            "bientot",
            "bonsoir",
            "nuit",
            "journee",
        )
    ):
        return "salut"
    if s == "oui" or s.startswith("oui "):
        return "oui"
    if s == "non" or s.startswith("non "):
        return "non"
    if any(
        k in s
        for k in (
            "danger",
            "urgence",
            "attention",
            "aide",
            "stop",
            "feu",
            "police",
            "pompier",
        )
    ):
        return "attention"
    if any(k in s for k in ("comment", "question", "pourquoi", "combien")):
        return "pense"
    if any(k in s for k in ("famille", "enfant", "bebe", "amour", "coeur")):
        return "open"
    if any(k in s for k in ("ocean", "mer", "eau", "pluie", "ciel", "soleil", "monde")):
        return "grand"
    return "neutral"


def pose_name_for_mot(mot_gloss: str) -> str:
    stem = gloss_asset_stem(mot_gloss) if mot_gloss.strip() else "en_attente"
    return _stem_to_pose(stem)


_EXP_CYCLE = (
    "neutral",
    "open",
    "pense",
    "open",
    "attention",
    "merci",
    "open",
    "salut",
)


def poses_for_sequence(seq: list[dict]) -> list[str]:
    if not seq:
        return ["neutral"]
    raw = [pose_name_for_mot(item["mot"]) for item in seq]
    if all(p == "neutral" for p in raw):
        n = max(8, min(len(raw) * 2, 16))
        return [_EXP_CYCLE[i % len(_EXP_CYCLE)] for i in range(n)]
    out: list[str] = []
    for p in raw:
        if not out or out[-1] != p:
            out.append(p)
    return out if out else ["neutral"]


def word_highlights(seq: list[dict]) -> list[str]:
    if not seq:
        return ["…"]
    return [item["mot"].upper()[:18] for item in seq]


def offsets_for_pose(pose: str) -> tuple[tuple[float, float], tuple[float, float]]:
    return POSE_HAND_OFFSETS.get(pose, POSE_HAND_OFFSETS["neutral"])


def offsets_for_mot(mot_gloss: str) -> tuple[tuple[float, float], tuple[float, float]]:
    return offsets_for_pose(pose_name_for_mot(mot_gloss))


def lerp2d(
    a: tuple[float, float], b: tuple[float, float], t: float
) -> tuple[float, float]:
    t = max(0.0, min(1.0, t))
    return (a[0] * (1 - t) + b[0] * t, a[1] * (1 - t) + b[1] * t)


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if sys.platform == "win32":
        paths = (
            [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arial.ttf"]
            if bold
            else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
        )
    else:
        paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for p in paths:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _resample():
    try:
        return Image.Resampling.LANCZOS
    except AttributeError:
        return Image.LANCZOS


def _ik_elbow(
    sx: float,
    sy: float,
    hx: float,
    hy: float,
    L1: float,
    L2: float,
    flip: float,
) -> tuple[float, float]:
    dx, dy = hx - sx, hy - sy
    d = math.hypot(dx, dy)
    if d < 1e-4:
        d = 1e-4
    max_reach = L1 + L2 - 2.0
    if d > max_reach:
        hx = sx + dx / d * max_reach
        hy = sy + dy / d * max_reach
        dx, dy = hx - sx, hy - sy
        d = max_reach
    min_d = abs(L1 - L2) + 1.0
    if d < min_d:
        d = min_d
        hx = sx + dx / math.hypot(dx, dy) * d
        hy = sy + dy / math.hypot(dx, dy) * d
        dx, dy = hx - sx, hy - sy
    cos_phi = (L1 * L1 + d * d - L2 * L2) / (2.0 * L1 * d)
    cos_phi = max(-1.0, min(1.0, cos_phi))
    phi = math.acos(cos_phi)
    base = math.atan2(dy, dx)
    th = base + flip * phi
    return sx + L1 * math.cos(th), sy + L1 * math.sin(th)


def _pose_expression(pose: str) -> str:
    return {
        "neutral": "calm",
        "merci": "warm",
        "salut": "happy",
        "oui": "alert",
        "non": "firm",
        "attention": "focus",
        "open": "joy",
        "pense": "think",
        "grand": "awe",
    }.get(pose, "calm")


def _draw_gradient_bg(dr: ImageDraw.ImageDraw, w: int, h: int) -> None:
    for y in range(h):
        t = y / max(1, h - 1)
        r = int(COL_BG_TOP[0] * (1 - t) + COL_BG_BOT[0] * t)
        g = int(COL_BG_TOP[1] * (1 - t) + COL_BG_BOT[1] * t)
        b = int(COL_BG_TOP[2] * (1 - t) + COL_BG_BOT[2] * t)
        dr.line([(0, y), (w, y)], fill=(r, g, b))


def render_avatar_frame(
    size: tuple[int, int],
    lo: tuple[float, float],
    ro: tuple[float, float],
    gloss_caps: str,
    emoji_char: str,
    pose_name: str,
    subtitle_extra: str = "",
    frame_idx: int = 0,
) -> Image.Image:
    w, h = size
    s = _SS
    w2, h2 = w * s, h * s
    im = Image.new("RGB", (w2, h2), COL_BG_BOT)
    dr = ImageDraw.Draw(im)

    _draw_gradient_bg(dr, w2, h2)

    pad = 10 * s
    dr.rounded_rectangle(
        [pad, pad, w2 - pad - 1, h2 - pad - 1],
        radius=18 * s,
        outline=COL_ACCENT,
        width=2 * s,
    )
    inset = pad + 4 * s
    dr.rounded_rectangle(
        [inset, inset, w2 - inset - 1, h2 - inset - 1],
        radius=14 * s,
        outline=COL_ACCENT_SOFT,
        width=1 * s,
    )

    t = frame_idx * 0.07
    breath = 1.0 + 0.012 * math.sin(t)
    sway_x = 4.0 * s * math.sin(t * 0.65)
    sway_y = 2.0 * s * math.sin(t * 0.9 + 0.5)
    lean = 3.0 * s * math.sin(t * 0.35)

    cx = w2 // 2 + int(sway_x + lean * 0.3)
    base_neck_y = h2 // 2 - 28 * s + int(sway_y)

    hip_y = base_neck_y + int(72 * s * breath)
    head_r = int(28 * s)
    neck_h = int(14 * s)

    shadow_cy = hip_y + int(52 * s)
    dr.ellipse(
        [
            cx - int(55 * s * breath),
            shadow_cy - int(8 * s),
            cx + int(55 * s * breath),
            shadow_cy + int(14 * s),
        ],
        fill=(25, 28, 45),
    )

    leg_spread = int(26 * s)
    foot_y = hip_y + int(48 * s)
    dr.line(
        [(cx, hip_y), (cx - leg_spread, foot_y)],
        fill=COL_LINE,
        width=int(5 * s),
    )
    dr.line(
        [(cx, hip_y), (cx + leg_spread, foot_y)],
        fill=COL_LINE,
        width=int(5 * s),
    )

    torso_w = int(38 * s * breath)
    torso_top = base_neck_y + int(6 * s)
    torso_h = hip_y - torso_top
    dr.rounded_rectangle(
        [
            cx - torso_w,
            torso_top,
            cx + torso_w,
            hip_y,
        ],
        radius=int(14 * s),
        fill=COL_SHIRT,
        outline=COL_SHIRT_HL,
        width=int(2 * s),
    )
    hl_y = torso_top + int(8 * s)
    dr.line(
        [(cx - torso_w + 6 * s, hl_y), (cx + torso_w - 6 * s, hl_y)],
        fill=COL_SHIRT_HL,
        width=int(2 * s),
    )

    neck_x0 = cx - int(8 * s)
    neck_x1 = cx + int(8 * s)
    dr.rectangle(
        [neck_x0, base_neck_y, neck_x1, base_neck_y + neck_h],
        fill=COL_SKIN_SHADOW,
        outline=COL_LINE,
        width=int(1 * s),
    )

    hx0 = cx - head_r
    hy0 = base_neck_y - head_r - int(8 * s)
    hx1 = cx + head_r
    hy1 = base_neck_y + int(6 * s)
    dr.ellipse([hx0, hy0, hx1, hy1], fill=COL_SKIN, outline=COL_LINE, width=int(3 * s))
    dr.arc(
        [hx0 + 6 * s, hy0 + 6 * s, hx1 - 6 * s, hy1 - 6 * s],
        start=220,
        end=320,
        fill=COL_SKIN_SHADOW,
        width=int(8 * s),
    )

    expr = _pose_expression(pose_name)
    eye_y = hy0 + int(22 * s)
    blink = 0.0
    bi = frame_idx % 140
    if 6 <= bi <= 9:
        blink = 1.0

    def draw_eye(ex: int, look: float) -> None:
        if blink > 0.5:
            dr.line(
                [(ex - int(8 * s), eye_y), (ex + int(8 * s), eye_y)],
                fill=(45, 48, 65),
                width=int(2 * s),
            )
            return
        dr.ellipse(
            [ex - int(9 * s), eye_y - int(5 * s), ex + int(9 * s), eye_y + int(7 * s)],
            fill=(248, 248, 252),
            outline=(60, 62, 85),
            width=int(1 * s),
        )
        lx = int(look * 3 * s)
        dr.ellipse(
            [
                ex - int(4 * s) + lx,
                eye_y - int(1 * s),
                ex + int(4 * s) + lx,
                eye_y + int(5 * s),
            ],
            fill=(35, 38, 55),
        )

    look = math.sin(t * 0.8) * 0.8
    draw_eye(cx - int(14 * s), look)
    draw_eye(cx + int(14 * s), look)

    mouth_y = hy0 + int(38 * s)
    if expr in ("happy", "joy", "warm"):
        dr.arc(
            [cx - int(12 * s), mouth_y - int(10 * s), cx + int(12 * s), mouth_y + int(6 * s)],
            start=200,
            end=340,
            fill=(95, 70, 85),
            width=int(3 * s),
        )
    elif expr in ("firm", "focus"):
        dr.line(
            [(cx - int(10 * s), mouth_y), (cx + int(10 * s), mouth_y)],
            fill=(75, 70, 90),
            width=int(3 * s),
        )
    elif expr == "think":
        dr.arc(
            [cx - int(10 * s), mouth_y - int(4 * s), cx + int(10 * s), mouth_y + int(14 * s)],
            start=20,
            end=160,
            fill=(80, 75, 95),
            width=int(2 * s),
        )
    else:
        dr.arc(
            [cx - int(10 * s), mouth_y - int(8 * s), cx + int(10 * s), mouth_y + int(4 * s)],
            start=210,
            end=330,
            fill=(70, 68, 88),
            width=int(2 * s),
        )

    sh_w = int(40 * s)
    l_sh = (float(cx - sh_w), float(base_neck_y + int(12 * s)))
    r_sh = (float(cx + sh_w), float(base_neck_y + int(12 * s)))

    def hand_pt(shoulder: tuple[float, float], off: tuple[float, float]) -> tuple[float, float]:
        return (shoulder[0] + off[0] * s, shoulder[1] + off[1] * s)

    lh = hand_pt(l_sh, lo)
    rh = hand_pt(r_sh, ro)

    L1, L2 = 42.0 * s, 44.0 * s
    le = _ik_elbow(l_sh[0], l_sh[1], lh[0], lh[1], L1, L2, 1.0)
    re = _ik_elbow(r_sh[0], r_sh[1], rh[0], rh[1], L1, L2, -1.0)

    arm_w = int(6 * s)
    for (p0, p1, p2) in (
        (l_sh, le, lh),
        (r_sh, re, rh),
    ):
        dr.line(
            [(int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1]))],
            fill=COL_ACCENT,
            width=arm_w,
        )
        dr.line(
            [(int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1]))],
            fill=COL_ACCENT,
            width=int(5 * s),
        )
        dr.ellipse(
            [
                int(p1[0]) - int(7 * s),
                int(p1[1]) - int(7 * s),
                int(p1[0]) + int(7 * s),
                int(p1[1]) + int(7 * s),
            ],
            fill=COL_SHIRT,
            outline=COL_ACCENT_SOFT,
            width=int(1 * s),
        )

    hr = int(9 * s)
    for (hx, hy) in ((int(lh[0]), int(lh[1])), (int(rh[0]), int(rh[1]))):
        dr.ellipse(
            [hx - hr, hy - hr, hx + hr, hy + hr],
            fill=COL_SKIN,
            outline=COL_LINE,
            width=int(2 * s),
        )

    ft = _font(17 * s, bold=True)
    label = (gloss_caps or "—").replace(" · ", " ")[:44]
    tb = dr.textbbox((0, 0), label, font=ft)
    dr.text(
        ((w2 - (tb[2] - tb[0])) // 2, h2 - int(78 * s)),
        label,
        font=ft,
        fill=COL_ACCENT,
    )

    fs = _font(11 * s)
    sub = (
        f"M3AK · avatar expressif 2D · aide visuelle (non-LSF){subtitle_extra}"
    )
    sb = dr.textbbox((0, 0), sub, font=fs)
    dr.text(
        ((w2 - (sb[2] - sb[0])) // 2, h2 - int(46 * s)),
        sub[:120],
        font=fs,
        fill=COL_MUTED,
    )

    if emoji_char and emoji_char.strip():
        try:
            fe = _font(34 * s)
            dr.text((w2 - int(58 * s), int(16 * s)), emoji_char, font=fe, fill=COL_LINE)
        except Exception:
            pass

    out = im.resize((w, h), _resample())
    return out


def render_avatar_panel(
    mot_gloss: str,
    gloss_caps: str,
    emoji_char: str,
    size: tuple[int, int] = (360, 280),
) -> Image.Image:
    pose = pose_name_for_mot(mot_gloss)
    lo, ro = offsets_for_pose(pose)
    return render_avatar_frame(size, lo, ro, gloss_caps, emoji_char, pose)


def sway_offsets(
    base_lo: tuple[float, float],
    base_ro: tuple[float, float],
    frame: int,
) -> tuple[tuple[float, float], tuple[float, float]]:
    d = 7.0 * math.sin(frame * 0.52)
    lo = (base_lo[0] + d, base_lo[1] + d * 0.28)
    ro = (base_ro[0] - d * 0.72, base_ro[1] + d * 0.22)
    return lo, ro


def use_simple_avatar() -> bool:
    return os.environ.get("M3AK_NO_2D_AVATAR", "").lower() not in ("1", "true", "yes")
