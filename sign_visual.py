"""
Panneau visuel « langue des signes » :
- si assets/signes/<mot>.png (ou .jpg) existe → affichage de l’image ;
- sinon carte générée (emoji + gloss), comme aide visuelle jusqu’à ce que tu ajoutes de vraies photos LSF.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sign_pipeline import gloss_asset_stem

from avatar_2d import render_avatar_panel, use_simple_avatar

SIGNES_DIR = Path(__file__).resolve().parent / "assets" / "signes"
COL_BG = (18, 18, 28)
COL_BORDER = (99, 102, 241)
COL_TEXT = (236, 236, 244)
COL_MUTED = (140, 140, 160)
ACCENT = (129, 140, 248)


def _font_ui(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if sys.platform == "win32":
        candidates = (
            [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arial.ttf"]
            if bold
            else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
        )
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _font_emoji(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if sys.platform == "win32":
        for p in (
            r"C:\Windows\Fonts\seguiemj.ttf",
            r"C:\Windows\Fonts\seguisym.ttf",
        ):
            if Path(p).exists():
                try:
                    return ImageFont.truetype(p, size)
                except OSError:
                    continue
    return _font_ui(size)


def _find_image_file(stem: str) -> Path | None:
    SIGNES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = SIGNES_DIR / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def has_custom_sign_image(mot_gloss: str) -> bool:
    stem = gloss_asset_stem(mot_gloss) if (mot_gloss or "").strip() else "en_attente"
    return _find_image_file(stem) is not None


def load_custom_sign_letterbox(
    mot_gloss: str, size: tuple[int, int]
) -> Image.Image | None:
    stem = gloss_asset_stem(mot_gloss) if (mot_gloss or "").strip() else ""
    path = _find_image_file(stem)
    if path is None:
        return None
    try:
        return _letterbox(Image.open(path), size[0], size[1])
    except Exception:
        return None


def _letterbox(img: Image.Image, tw: int, th: int) -> Image.Image:
    img = img.convert("RGBA")
    sw, sh = img.size
    margin = 0.9
    scale = min(tw / sw, th / sh) * margin
    nw, nh = max(1, int(sw * scale)), max(1, int(sh * scale))
    img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (tw, th), COL_BG)
    ox, oy = (tw - nw) // 2, (th - nh) // 2
    out.paste(img, (ox, oy), img)
    return out


def render_fallback_card(
    gloss_caps: str,
    emoji_char: str,
    size: tuple[int, int] = (360, 280),
) -> Image.Image:
    w, h = size
    im = Image.new("RGB", (w, h), COL_BG)
    dr = ImageDraw.Draw(im)
    dr.rounded_rectangle([4, 4, w - 5, h - 5], radius=16, outline=COL_BORDER, width=3)

    fe = _font_emoji(min(100, w // 4))
    try:
        bb = dr.textbbox((0, 0), emoji_char, font=fe)
    except Exception:
        bb = (0, 0, 40, 40)
    ew, eh = bb[2] - bb[0], bb[3] - bb[1]
    y_emoji = 28
    x_emoji = max(8, (w - ew) // 2)
    try:
        dr.text(
            (x_emoji, y_emoji),
            emoji_char,
            font=fe,
            fill=COL_TEXT,
            embedded_color=True,
        )
    except Exception:
        dr.text((x_emoji, y_emoji), emoji_char, font=fe, fill=COL_TEXT)

    ft = _font_ui(20, bold=True)
    words = gloss_caps.replace(" · ", " ").strip() or "—"
    lines: list[str] = []
    cur = ""
    for part in words.split():
        test = (cur + " " + part).strip()
        bbox = dr.textbbox((0, 0), test, font=ft)
        if bbox[2] - bbox[0] <= w - 24:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = part
    if cur:
        lines.append(cur)
    lines = lines[:3]
    y = y_emoji + eh + 16
    for line in lines:
        bbox = dr.textbbox((0, 0), line, font=ft)
        lw = bbox[2] - bbox[0]
        dr.text(((w - lw) // 2, y), line, font=ft, fill=ACCENT)
        y += 28

    fh = _font_ui(11)
    hint = "Photo LSF : dossier assets/signes/<mot>.png"
    hb = dr.textbbox((0, 0), hint, font=fh)
    dr.text(((w - (hb[2] - hb[0])) // 2, h - 28), hint, font=fh, fill=COL_MUTED)
    return im


def resolve_sign_visual_pil(
    mot_gloss: str,
    emoji_char: str,
    gloss_caps: str,
    size: tuple[int, int] = (360, 280),
) -> Image.Image:
    stem = gloss_asset_stem(mot_gloss) if mot_gloss.strip() else "en_attente"
    path = _find_image_file(stem)
    if path is not None:
        try:
            src = Image.open(path)
            return _letterbox(src, size[0], size[1])
        except Exception:
            pass
    if use_simple_avatar():
        try:
            return render_avatar_panel(mot_gloss, gloss_caps, emoji_char or "👐", size)
        except Exception:
            pass
    return render_fallback_card(gloss_caps, emoji_char or "👐", size)


def idle_sign_panel(size: tuple[int, int] = (360, 280)) -> Image.Image:
    if use_simple_avatar():
        try:
            return render_avatar_panel("", "EN ATTENTE", "👐", size)
        except Exception:
            pass
    return render_fallback_card("EN ATTENTE", "👐", size)
