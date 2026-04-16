"""Texte parlé → séquence de signes (gloss + emoji) pour l'overlay M3AK."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path


def _strip_accents(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _normalize_key(s: str) -> str:
    s = s.lower().strip()
    s = _strip_accents(s)
    s = re.sub(r"\s+", " ", s)
    return s


def gloss_asset_stem(mot: str) -> str:
    """Nom de fichier sûr pour assets/signes/<stem>.png."""
    k = _normalize_key(mot)
    stem = re.sub(r"[^a-z0-9]+", "_", k).strip("_")
    return stem or "signe"


def tokenize_fr(text: str) -> list[str]:
    t = text.lower()
    return re.findall(
        r"[a-zàâäéèêëïîôùûÿçœæ0-9]+(?:'[a-zàâäéèêëïîôùûç]+)?",
        t,
        flags=re.IGNORECASE,
    )


def load_glossaire(path: str | Path | None = None) -> dict[str, str]:
    base = Path(__file__).resolve().parent
    p = Path(path) if path else base / "glossaire.json"
    with open(p, encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, str] = {}
    for k, v in raw.items():
        out[_normalize_key(k)] = v
    return out


def text_to_sign_sequence(text: str, glossaire: dict[str, str]) -> list[dict]:
    """
    Retourne une liste de { 'mot': str, 'emoji': str, 'trouve': bool }.
    Essaie d'abord les groupes de 3, 2 puis 1 mots (expressions puis mots).
    """
    if not text or not text.strip():
        return []

    words = tokenize_fr(text)
    if not words:
        return [{"mot": text.strip()[:32], "emoji": "👐", "trouve": False}]

    sequence: list[dict] = []
    i = 0
    n = len(words)

    while i < n:
        matched = False
        for span in (4, 3, 2, 1):
            if i + span <= n:
                chunk = " ".join(words[i : i + span])
                key = _normalize_key(chunk)
                if key in glossaire:
                    sequence.append(
                        {"mot": chunk, "emoji": glossaire[key], "trouve": True}
                    )
                    i += span
                    matched = True
                    break
        if not matched:
            w = words[i]
            key = _normalize_key(w)
            if key in glossaire:
                sequence.append({"mot": w, "emoji": glossaire[key], "trouve": True})
            else:
                sequence.append({"mot": w, "emoji": "✏️", "trouve": False})
            i += 1

    return sequence


def sequence_to_display_strings(
    sequence: list[dict], max_tokens: int = 12
) -> tuple[str, str]:
    """(ligne emojis, ligne mots courts) pour l'UI."""
    seq = sequence[-max_tokens:]
    emojis = " ".join(item["emoji"] for item in seq)
    labels = " · ".join(
        item["mot"][:12] + ("…" if len(item["mot"]) > 12 else "") for item in seq
    )
    return emojis, labels


def primary_sign_emoji(sequence: list[dict]) -> str:
    """Dernier signe connu, sinon premier emoji de la séquence, sinon 👐."""
    for item in reversed(sequence):
        if item.get("trouve"):
            return item["emoji"]
    if sequence:
        return sequence[-1]["emoji"]
    return "👐"


def primary_sign_item(sequence: list[dict]) -> dict | None:
    """Dernier segment du glossaire reconnu ; sinon dernier segment (ex. inconnu)."""
    for item in reversed(sequence):
        if item.get("trouve"):
            return item
    if sequence:
        return sequence[-1]
    return None


def item_gloss_caps(item: dict) -> str:
    """Libellé type sous-titrage / JT : MAJUSCULES, mots du glossaire."""
    if item.get("trouve"):
        return item["mot"].upper().replace(" ", " · ")
    return "···"


def primary_gloss_caps(sequence: list[dict]) -> str:
    """Dernier concept reconnu en majuscules, sinon indicateur neutre."""
    for item in reversed(sequence):
        if item.get("trouve"):
            return item_gloss_caps(item)
    if sequence:
        return "···"
    return "—"


def sequence_symbols_row(sequence: list[dict], max_tokens: int = 14) -> str:
    """Ligne discrète de symboles associés (référence visuelle)."""
    seq = sequence[-max_tokens:]
    return " ".join(item["emoji"] for item in seq) if seq else ""
