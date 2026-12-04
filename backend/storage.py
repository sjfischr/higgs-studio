"""
Higgs Studio — Local JSON + file storage for cloned voices, audio history, and batch jobs.
"""

import json
import os
import re
import shutil
import subprocess
import threading
import uuid
import zipfile
from datetime import datetime
from typing import Any, Optional

import soundfile as sf

from backend.engine import get_ffmpeg_path, synthesize_to_wav, wav_to_mp3_bytes

_STORAGE_LOCK = threading.Lock()
_BATCH_THREADS: dict[str, threading.Thread] = {}
_BATCH_CANCEL: set[str] = set()

AVATAR_COLORS = [
    "#B84A27", "#1F6E6C", "#2B5B84", "#8A5A19",
    "#3B6E4C", "#A63A50", "#4A5568", "#7C4D2B",
]


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _safe_slug(name: str, fallback: str = "linha") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip()).strip("_")
    return cleaned[:40] or fallback


def _read_json(path: str, default: Any) -> Any:
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def normalize_to_wav(src_path: str, dst_wav_path: str) -> float:
    """Convert any uploaded audio file to clean mono/stereo PCM16 WAV and return duration."""
    os.makedirs(os.path.dirname(dst_wav_path), exist_ok=True)
    ffmpeg = get_ffmpeg_path()
    ext = os.path.splitext(src_path)[1].lower()
    if ext == ".wav":
        try:
            info = sf.info(src_path)
            shutil.copyfile(src_path, dst_wav_path)
            return round(float(info.duration), 2)
        except Exception:
            pass

    if ffmpeg:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", src_path,
            "-ac", "1",
            "-ar", "24000",
            "-sample_fmt", "s16",
            dst_wav_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and os.path.exists(dst_wav_path):
            info = sf.info(dst_wav_path)
            return round(float(info.duration), 2)

    data, sr = sf.read(src_path, dtype="float32", always_2d=True)
    sf.write(dst_wav_path, data, sr, subtype="PCM_16")
    return round(float(len(data)) / float(sr), 2)


class StudioStorage:
    def __init__(self, base_dir: str, output_dir: str):
        self.base_dir = base_dir
        self.voices_dir = os.path.join(base_dir, "voices")
        self.voices_index = os.path.join(self.voices_dir, "voices.json")

        self.output_dir = output_dir
        self.history_dir = os.path.join(output_dir, "history")
        self.history_index = os.path.join(self.history_dir, "history.json")
        self.batches_dir = os.path.join(output_dir, "batches")

        os.makedirs(self.voices_dir, exist_ok=True)
        os.makedirs(self.history_dir, exist_ok=True)
        os.makedirs(self.batches_dir, exist_ok=True)

    # ── Voices ────────────────────────────────────────────────────────────────

    def list_voices(self) -> list[dict]:
        with _STORAGE_LOCK:
            voices = _read_json(self.voices_index, [])
        return voices

    def get_voice(self, voice_id: str) -> Optional[dict]:
        for v in self.list_voices():
            if v["id"] == voice_id:
                return v
        return None

    def get_voice_wav_path(self, voice_id: str) -> Optional[str]:
        p = os.path.join(self.voices_dir, voice_id, "reference.wav")
        return p if os.path.isfile(p) else None

    def create_voice(
        self,
        name: str,
        language: str,
        reference_src_path: str,
        transcript: str = "",
        description: str = "",
        tags: Optional[list[str]] = None,
    ) -> dict:
        voice_id = uuid.uuid4().hex[:10]
        vdir = os.path.join(self.voices_dir, voice_id)
        wav_path = os.path.join(vdir, "reference.wav")
        duration = normalize_to_wav(reference_src_path, wav_path)

        clean_tags = [t.strip().upper() for t in (tags or []) if t.strip()]
        with _STORAGE_LOCK:
            voices = _read_json(self.voices_index, [])
            color = AVATAR_COLORS[len(voices) % len(AVATAR_COLORS)]
            voice = {
                "id": voice_id,
                "name": name.strip() or "Voz sem nome",
                "type": "Clonada",
                "language": language or "pt-BR",
                "transcript": (transcript or "").strip(),
                "description": (description or "").strip(),
                "tags": clean_tags,
                "color": color,
                "duration": duration,
                "favorite": False,
                "archived": False,
                "created_at": _now_iso(),
                "last_used_at": None,
            }
            voices.insert(0, voice)
            _write_json(self.voices_index, voices)
        return voice

    def update_voice(self, voice_id: str, patch: dict) -> Optional[dict]:
        with _STORAGE_LOCK:
            voices = _read_json(self.voices_index, [])
            updated = None
            for v in voices:
                if v["id"] == voice_id:
                    for k in ("name", "language", "transcript", "description", "favorite", "archived"):
                        if k in patch and patch[k] is not None:
                            v[k] = patch[k]
                    if "tags" in patch and patch["tags"] is not None:
                        v["tags"] = [t.strip().upper() for t in patch["tags"] if t.strip()]
                    updated = v
                    break
            if updated is not None:
                _write_json(self.voices_index, voices)
            return updated

    def touch_voice_used(self, voice_id: Optional[str]) -> None:
        if not voice_id:
            return
        with _STORAGE_LOCK:
            voices = _read_json(self.voices_index, [])
            changed = False
            for v in voices:
                if v["id"] == voice_id:
                    v["last_used_at"] = _now_iso()
                    changed = True
                    break
            if changed:
                _write_json(self.voices_index, voices)

    def delete_voice(self, voice_id: str) -> bool:
        with _STORAGE_LOCK:
            voices = _read_json(self.voices_index, [])
            new_voices = [v for v in voices if v["id"] != voice_id]
            if len(new_voices) == len(voices):
                return False
            _write_json(self.voices_index, new_voices)
        vdir = os.path.join(self.voices_dir, voice_id)
        if os.path.isdir(vdir):
            shutil.rmtree(vdir, ignore_errors=True)
        return True

    # ── History ───────────────────────────────────────────────────────────────

    def list_history(self) -> list[dict]:
        with _STORAGE_LOCK:
            return _read_json(self.history_index, [])

    def get_history_item(self, item_id: str) -> Optional[dict]:
        for item in self.list_history():
            if item["id"] == item_id:
                return item
        return None

    def get_history_wav_path(self, item_id: str) -> Optional[str]:
        p = os.path.join(self.history_dir, f"{item_id}.wav")
        return p if os.path.isfile(p) else None

    def add_history_item(self, entry: dict) -> dict:
        with _STORAGE_LOCK:
            items = _read_json(self.history_index, [])
            items.insert(0, entry)
            _write_json(self.history_index, items)
        return entry

    def delete_history_item(self, item_id: str) -> bool:
        with _STORAGE_LOCK:
            items = _read_json(self.history_index, [])
            new_items = [x for x in items if x["id"] != item_id]
            if len(new_items) == len(items):
                return False
            _write_json(self.history_index, new_items)
        wav = os.path.join(self.history_dir, f"{item_id}.wav")
        if os.path.exists(wav):
            os.remove(wav)
        return True

    # ── Batches ───────────────────────────────────────────────────────────────

    def _batch_meta_path(self, batch_id: str) -> str:
        return os.path.join(self.batches_dir, batch_id, "batch.json")

    def list_batches(self) -> list[dict]:
        batches = []
        if not os.path.isdir(self.batches_dir):
            return batches
        for name in os.listdir(self.batches_dir):
            meta_path = os.path.join(self.batches_dir, name, "batch.json")
            data = _read_json(meta_path, None)
            if data:
                batches.append(data)
        batches.sort(key=lambda b: b.get("created_at", ""), reverse=True)
        return batches

    def get_batch(self, batch_id: str) -> Optional[dict]:
        with _STORAGE_LOCK:
            return _read_json(self._batch_meta_path(batch_id), None)

    def _save_batch(self, batch: dict) -> None:
        with _STORAGE_LOCK:
            _write_json(self._batch_meta_path(batch["id"]), batch)

    def parse_script_lines(self, raw_text: str, default_voice_id: Optional[str] = None) -> list[dict]:
        """
        Parse lines with optional [Character] or Character: prefixes.
        Automatically matches character name to saved voices if found.
        """
        voices = self.list_voices()
        voice_by_name = {v["name"].strip().lower(): v["id"] for v in voices}

        items = []
        idx = 1
        for raw in (raw_text or "").splitlines():
            line = raw.strip()
            if not line:
                continue

            character = ""
            text = line
            m_bracket = re.match(r"^\[([^\]]+)\]\s*(.+)$", line)
            m_colon = re.match(r"^([A-Za-zÀ-ÿ0-9 _-]{1,28}):\s+(.+)$", line)
            if m_bracket:
                character = m_bracket.group(1).strip()
                text = m_bracket.group(2).strip()
            elif m_colon:
                character = m_colon.group(1).strip()
                text = m_colon.group(2).strip()

            assigned_voice = default_voice_id
            if character and character.lower() in voice_by_name:
                assigned_voice = voice_by_name[character.lower()]

            items.append({
                "id": uuid.uuid4().hex[:8],
                "index": idx,
                "character": character or f"Fala {idx}",
                "voice_id": assigned_voice,
                "text": text,
                "emotion": "",
                "style": "",
                "prosody": "",
                "status": "pending",
                "filename": f"{idx:03d}_{_safe_slug(character or 'fala')}.wav",
                "duration": None,
                "error": None,
            })
            idx += 1
        return items

    def create_batch(
        self,
        name: str,
        language: str,
        items: list[dict],
        temperature: float = 0.4,
        top_p: float = 0.85,
        top_k: int = 35,
    ) -> dict:
        batch_id = uuid.uuid4().hex[:10]
        bdir = os.path.join(self.batches_dir, batch_id)
        os.makedirs(os.path.join(bdir, "files"), exist_ok=True)

        normalized_items = []
        for idx, it in enumerate(items, start=1):
            char = (it.get("character") or f"Fala {idx}").strip()
            normalized_items.append({
                "id": it.get("id") or uuid.uuid4().hex[:8],
                "index": idx,
                "character": char,
                "voice_id": it.get("voice_id") or None,
                "text": (it.get("text") or "").strip(),
                "emotion": (it.get("emotion") or "").strip(),
                "style": (it.get("style") or "").strip(),
                "prosody": (it.get("prosody") or "").strip(),
                "status": "pending",
                "filename": f"{idx:03d}_{_safe_slug(char)}.wav",
                "duration": None,
                "error": None,
            })

        batch = {
            "id": batch_id,
            "name": (name or "").strip() or f"Lote {datetime.now().strftime('%d/%m %H:%M')}",
            "language": language or "pt-BR",
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "status": "draft",
            "created_at": _now_iso(),
            "items": normalized_items,
        }
        self._save_batch(batch)
        return batch

    def update_batch_items(self, batch_id: str, items_patch: list[dict]) -> Optional[dict]:
        batch = self.get_batch(batch_id)
        if not batch:
            return None
        by_id = {it["id"]: it for it in batch["items"]}
        for patch in items_patch:
            it = by_id.get(patch.get("id"))
            if not it:
                continue
            for field in ("character", "voice_id", "text", "emotion", "style", "prosody"):
                if field in patch:
                    it[field] = patch[field]
            it["filename"] = f"{it['index']:03d}_{_safe_slug(it['character'])}.wav"
        self._save_batch(batch)
        return batch

    def delete_batch(self, batch_id: str) -> bool:
        _BATCH_CANCEL.add(batch_id)
        bdir = os.path.join(self.batches_dir, batch_id)
        if not os.path.isdir(bdir):
            return False
        shutil.rmtree(bdir, ignore_errors=True)
        return True

    def get_batch_item_wav_path(self, batch_id: str, item_id: str) -> Optional[str]:
        batch = self.get_batch(batch_id)
        if not batch:
            return None
        for it in batch["items"]:
            if it["id"] == item_id:
                p = os.path.join(self.batches_dir, batch_id, "files", it["filename"])
                return p if os.path.isfile(p) else None
        return None

    def _synthesize_batch_item(self, batch: dict, item: dict, higgs_path: str) -> None:
        voice = self.get_voice(item["voice_id"]) if item.get("voice_id") else None
        ref_wav = self.get_voice_wav_path(voice["id"]) if voice else None
        ref_txt = voice.get("transcript", "") if voice else ""
        out_wav = os.path.join(self.batches_dir, batch["id"], "files", item["filename"])

        dur = synthesize_to_wav(
            higgs_path=higgs_path,
            text=item["text"],
            output_wav_path=out_wav,
            reference_audio=ref_wav,
            reference_text=ref_txt,
            emotion=item.get("emotion") or None,
            style=item.get("style") or None,
            prosody=item.get("prosody") or None,
            temperature=batch.get("temperature", 0.4),
            top_p=batch.get("top_p", 0.85),
            top_k=batch.get("top_k", 35),
        )
        item["status"] = "done"
        item["duration"] = dur
        item["error"] = None
        if voice:
            self.touch_voice_used(voice["id"])

    def start_batch_runner(self, batch_id: str, higgs_path: str, only_item_id: Optional[str] = None) -> bool:
        existing = _BATCH_THREADS.get(batch_id)
        if existing and existing.is_alive():
            return False
        _BATCH_CANCEL.discard(batch_id)

        def _worker():
            batch = self.get_batch(batch_id)
            if not batch:
                return
            batch["status"] = "running"
            self._save_batch(batch)

            for it in batch["items"]:
                if batch_id in _BATCH_CANCEL:
                    break
                if only_item_id and it["id"] != only_item_id:
                    continue
                if not only_item_id and it["status"] == "done":
                    continue

                it["status"] = "generating"
                it["error"] = None
                self._save_batch(batch)
                try:
                    self._synthesize_batch_item(batch, it, higgs_path)
                except Exception as exc:
                    it["status"] = "error"
                    it["error"] = str(exc)
                self._save_batch(batch)

            done_count = sum(1 for x in batch["items"] if x["status"] == "done")
            total = len(batch["items"])
            if batch_id in _BATCH_CANCEL:
                batch["status"] = "paused"
            elif done_count == total and total > 0:
                batch["status"] = "completed"
            elif any(x["status"] == "error" for x in batch["items"]):
                batch["status"] = "partial"
            else:
                batch["status"] = "draft"
            self._save_batch(batch)

        t = threading.Thread(target=_worker, daemon=True)
        _BATCH_THREADS[batch_id] = t
        t.start()
        return True

    def cancel_batch(self, batch_id: str) -> None:
        _BATCH_CANCEL.add(batch_id)

    def build_batch_zip(self, batch_id: str, fmt: str = "wav") -> str:
        """Create a ZIP archive of all completed lines in WAV or MP3 format."""
        batch = self.get_batch(batch_id)
        if not batch:
            raise FileNotFoundError("Lote não encontrado.")

        fmt = "mp3" if fmt.lower() == "mp3" else "wav"
        zip_path = os.path.join(self.batches_dir, batch_id, f"{_safe_slug(batch['name'], 'lote')}_{fmt}.zip")
        voices_map = {v["id"]: v["name"] for v in self.list_voices()}

        manifest_lines = [
            f"Lote: {batch['name']}",
            f"Idioma: {batch['language']}",
            f"Formato: {fmt.upper()}",
            f"Gerado em: {_now_iso()}",
            "",
            "Faixas:",
        ]

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for it in batch["items"]:
                if it["status"] != "done":
                    continue
                wav_path = os.path.join(self.batches_dir, batch_id, "files", it["filename"])
                if not os.path.isfile(wav_path):
                    continue

                vname = voices_map.get(it.get("voice_id"), "Voz padrão")
                if fmt == "mp3":
                    arcname = os.path.splitext(it["filename"])[0] + ".mp3"
                    zf.writestr(arcname, wav_to_mp3_bytes(wav_path))
                else:
                    arcname = it["filename"]
                    zf.write(wav_path, arcname=arcname)

                manifest_lines.append(
                    f"- {arcname} | Personagem: {it['character']} | Voz: {vname} | Duração: {it.get('duration', 0)}s | Texto: {it['text']}"
                )

            zf.writestr("roteiro_manifesto.txt", "\n".join(manifest_lines).encode("utf-8"))

        return zip_path

