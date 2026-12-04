"""
Higgs Studio — FastAPI routes for voices, synthesis, batches, history, and model setup.
"""

import csv
import io
import os
import tempfile
import threading
import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from backend.engine import (
    EMOTION_TAGS,
    LANGUAGES,
    PAUSE_TOKENS,
    PRESETS,
    PROSODY_LEAD_TAGS,
    SFX_TOKENS,
    STYLE_TAGS,
    get_ffmpeg_path,
    synthesize_to_wav,
    transcribe_audio,
    wav_to_mp3_bytes,
)
from backend.storage import StudioStorage
from model_downloader import (
    cancel_download,
    download_all_models_generator,
    get_download_state,
    get_model_info_text,
)
from system_check import (
    check_cuda_status,
    get_system_status_text,
    is_ready_to_generate,
)


def create_api_router(config_cls) -> APIRouter:
    router = APIRouter(prefix="/api")
    storage = StudioStorage(config_cls.BASE_DIR, config_cls.OUTPUT_DIR)

    _dl_lock = threading.Lock()
    _dl_logs: list[str] = []
    _dl_running = False

    # ── Status & Config ───────────────────────────────────────────────────────

    @router.get("/status")
    def get_status():
        cuda = check_cuda_status()
        ready, banner = is_ready_to_generate(config_cls.MODEL_DIR)
        return {
            "ready": ready,
            "banner": banner,
            "cuda": {
                "available": cuda.available,
                "device_name": cuda.device_name,
                "vram_gb": cuda.vram_total_gb,
                "summary": cuda.summary,
            },
            "ffmpeg_available": bool(get_ffmpeg_path()),
            "system_markdown": get_system_status_text(config_cls.MODEL_DIR),
            "model_info_markdown": get_model_info_text(),
            "counts": {
                "voices": len(storage.list_voices()),
                "history": len(storage.list_history()),
                "batches": len(storage.list_batches()),
            },
        }

    @router.get("/options")
    def get_options():
        return {
            "languages": LANGUAGES,
            "presets": PRESETS,
            "emotions": EMOTION_TAGS,
            "styles": STYLE_TAGS,
            "prosody": PROSODY_LEAD_TAGS,
            "sfx": SFX_TOKENS,
            "pauses": PAUSE_TOKENS,
        }

    # ── Model Download ────────────────────────────────────────────────────────

    @router.get("/models/download/status")
    def model_download_status():
        st = get_download_state()
        return {
            "running": _dl_running,
            "is_downloading": st.is_downloading,
            "current_model": st.current_model,
            "progress_text": st.progress_text,
            "error": st.error,
            "logs": _dl_logs[-40:],
        }

    @router.post("/models/download")
    def start_model_download():
        nonlocal _dl_running
        with _dl_lock:
            if _dl_running:
                return {"started": False, "message": "Download já está em andamento."}
            _dl_running = True
            _dl_logs.clear()

        def _run():
            nonlocal _dl_running
            try:
                for msg in download_all_models_generator(config_cls.MODEL_DIR):
                    _dl_logs.append(msg)
            finally:
                _dl_running = False

        threading.Thread(target=_run, daemon=True).start()
        return {"started": True}

    @router.post("/models/cancel")
    def stop_model_download():
        cancel_download()
        return {"cancelled": True}

    # ── Transcription (Moonshine ASR) ─────────────────────────────────────────

    @router.post("/transcribe")
    async def transcribe_endpoint(audio: UploadFile = File(...)):
        suffix = os.path.splitext(audio.filename or "clip.wav")[1] or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
            tmp.write(await audio.read())
        try:
            text = transcribe_audio(tmp_path, config_cls.moonshine_path())
            return {"text": text}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Falha ao transcrever: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    # ── Voices ────────────────────────────────────────────────────────────────

    @router.get("/voices")
    def list_voices():
        return {"voices": storage.list_voices()}

    @router.post("/voices")
    async def create_voice(
        name: str = Form(...),
        language: str = Form("pt-BR"),
        transcript: str = Form(""),
        description: str = Form(""),
        tags: str = Form(""),
        audio: UploadFile = File(...),
    ):
        suffix = os.path.splitext(audio.filename or "ref.wav")[1] or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
            tmp.write(await audio.read())
        try:
            tag_list = [t.strip() for t in tags.split(",") if t.strip()]
            voice = storage.create_voice(
                name=name,
                language=language,
                reference_src_path=tmp_path,
                transcript=transcript,
                description=description,
                tags=tag_list,
            )
            return {"voice": voice}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Não foi possível criar a voz: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    class VoicePatch(BaseModel):
        name: Optional[str] = None
        language: Optional[str] = None
        transcript: Optional[str] = None
        description: Optional[str] = None
        tags: Optional[list[str]] = None
        favorite: Optional[bool] = None
        archived: Optional[bool] = None

    @router.patch("/voices/{voice_id}")
    def patch_voice(voice_id: str, body: VoicePatch):
        updated = storage.update_voice(voice_id, body.model_dump(exclude_unset=True))
        if not updated:
            raise HTTPException(status_code=404, detail="Voz não encontrada.")
        return {"voice": updated}

    @router.delete("/voices/{voice_id}")
    def remove_voice(voice_id: str):
        if not storage.delete_voice(voice_id):
            raise HTTPException(status_code=404, detail="Voz não encontrada.")
        return {"deleted": True}

    @router.get("/voices/{voice_id}/audio")
    def get_voice_audio(voice_id: str):
        wav = storage.get_voice_wav_path(voice_id)
        if not wav:
            raise HTTPException(status_code=404, detail="Áudio de referência não encontrado.")
        return FileResponse(wav, media_type="audio/wav")

    # ── Single Generation + History ───────────────────────────────────────────

    @router.post("/generate")
    async def generate_audio(
        text: str = Form(...),
        language: str = Form("pt-BR"),
        voice_id: str = Form(""),
        reference_text: str = Form(""),
        emotion: str = Form(""),
        style: str = Form(""),
        prosody: str = Form(""),
        temperature: float = Form(0.4),
        top_p: float = Form(0.85),
        top_k: int = Form(35),
        max_new_tokens: int = Form(2048),
        seed: int = Form(-1),
        speed: float = Form(1.0),
        pitch_semitones: float = Form(0.0),
        normalize: bool = Form(True),
        filter_preset: str = Form("none"),
        reverb: float = Form(0.0),
        reference_audio: Optional[UploadFile] = File(None),
    ):
        ref_wav_path = None
        ref_transcript = reference_text.strip()
        voice_name = "Voz padrão (sem clonagem)"
        tmp_ref_path = None

        if voice_id:
            voice = storage.get_voice(voice_id)
            if not voice:
                raise HTTPException(status_code=404, detail="Voz selecionada não encontrada.")
            ref_wav_path = storage.get_voice_wav_path(voice_id)
            if not ref_transcript:
                ref_transcript = voice.get("transcript", "")
            voice_name = voice["name"]
        elif reference_audio is not None and reference_audio.filename:
            suffix = os.path.splitext(reference_audio.filename)[1] or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp_ref_path = tmp.name
                tmp.write(await reference_audio.read())
            ref_wav_path = tmp_ref_path
            voice_name = "Clonagem rápida"

        item_id = uuid.uuid4().hex[:10]
        out_wav = os.path.join(storage.history_dir, f"{item_id}.wav")

        try:
            duration = synthesize_to_wav(
                higgs_path=config_cls.higgs_path(),
                text=text,
                output_wav_path=out_wav,
                reference_audio=ref_wav_path,
                reference_text=ref_transcript,
                emotion=emotion or None,
                style=style or None,
                prosody=prosody or None,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                seed=seed,
                speed=speed,
                pitch_semitones=pitch_semitones,
                normalize=normalize,
                filter_preset=filter_preset,
                reverb=reverb,
            )
            if voice_id:
                storage.touch_voice_used(voice_id)

            entry = storage.add_history_item({
                "id": item_id,
                "text": text.strip(),
                "language": language,
                "voice_id": voice_id or None,
                "voice_name": voice_name,
                "emotion": emotion,
                "style": style,
                "prosody": prosody,
                "effects": {
                    "speed": speed,
                    "pitch_semitones": pitch_semitones,
                    "normalize": normalize,
                    "filter_preset": filter_preset,
                    "reverb": reverb,
                },
                "duration": duration,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            })
            return {"item": entry}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        finally:
            if tmp_ref_path and os.path.exists(tmp_ref_path):
                os.remove(tmp_ref_path)

    @router.get("/history")
    def get_history():
        return {"items": storage.list_history()}

    @router.delete("/history/{item_id}")
    def delete_history(item_id: str):
        if not storage.delete_history_item(item_id):
            raise HTTPException(status_code=404, detail="Áudio não encontrado.")
        return {"deleted": True}

    @router.get("/history/{item_id}/audio")
    def download_history_audio(item_id: str, format: str = "wav", download: bool = False):
        wav = storage.get_history_wav_path(item_id)
        if not wav:
            raise HTTPException(status_code=404, detail="Arquivo de áudio não encontrado.")
        fmt = format.lower()
        disposition = "attachment" if download else "inline"
        if fmt == "mp3":
            try:
                mp3_bytes = wav_to_mp3_bytes(wav)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc))
            return Response(
                content=mp3_bytes,
                media_type="audio/mpeg",
                headers={"Content-Disposition": f'{disposition}; filename="higgs_{item_id}.mp3"'},
            )
        return FileResponse(
            wav,
            media_type="audio/wav",
            headers={"Content-Disposition": f'{disposition}; filename="higgs_{item_id}.wav"'},
        )

    # ── Batches ───────────────────────────────────────────────────────────────

    class ParseScriptBody(BaseModel):
        raw_text: str
        default_voice_id: Optional[str] = None

    @router.post("/batches/parse")
    def parse_batch_text(body: ParseScriptBody):
        items = storage.parse_script_lines(body.raw_text, body.default_voice_id)
        return {"items": items}

    @router.post("/batches/parse-file")
    async def parse_batch_file(
        file: UploadFile = File(...),
        default_voice_id: str = Form(""),
    ):
        raw_bytes = await file.read()
        fname = (file.filename or "").lower()
        text_content = raw_bytes.decode("utf-8-sig", errors="replace")

        if fname.endswith(".csv"):
            reader = csv.DictReader(io.StringIO(text_content))
            voices = storage.list_voices()
            voice_by_name = {v["name"].strip().lower(): v["id"] for v in voices}
            items = []
            for idx, row in enumerate(reader, start=1):
                lower_row = {str(k).strip().lower(): (v or "").strip() for k, v in row.items() if k}
                line_text = (
                    lower_row.get("texto")
                    or lower_row.get("text")
                    or lower_row.get("fala")
                    or lower_row.get("line")
                    or ""
                )
                if not line_text:
                    # Fallback to first non-empty column
                    vals = [v for v in lower_row.values() if v]
                    line_text = vals[-1] if vals else ""
                if not line_text:
                    continue
                char = (
                    lower_row.get("personagem")
                    or lower_row.get("character")
                    or lower_row.get("voz")
                    or lower_row.get("voice")
                    or f"Fala {idx}"
                )
                v_id = voice_by_name.get(char.lower(), default_voice_id or None)
                items.append({
                    "id": uuid.uuid4().hex[:8],
                    "index": len(items) + 1,
                    "character": char,
                    "voice_id": v_id,
                    "text": line_text,
                    "emotion": lower_row.get("emocao") or lower_row.get("emotion") or "",
                    "style": lower_row.get("estilo") or lower_row.get("style") or "",
                    "prosody": lower_row.get("prosodia") or lower_row.get("prosody") or "",
                    "status": "pending",
                })
            return {"items": items}

        items = storage.parse_script_lines(text_content, default_voice_id or None)
        return {"items": items}

    class CreateBatchBody(BaseModel):
        name: str
        language: str = "pt-BR"
        items: list[dict]
        temperature: float = 0.4
        top_p: float = 0.85
        top_k: int = 35

    @router.get("/batches")
    def list_batches():
        return {"batches": storage.list_batches()}

    @router.post("/batches")
    def create_batch(body: CreateBatchBody):
        if not body.items:
            raise HTTPException(status_code=400, detail="O lote precisa de pelo menos 1 fala.")
        batch = storage.create_batch(
            name=body.name,
            language=body.language,
            items=body.items,
            temperature=body.temperature,
            top_p=body.top_p,
            top_k=body.top_k,
        )
        return {"batch": batch}

    @router.get("/batches/{batch_id}")
    def get_batch(batch_id: str):
        batch = storage.get_batch(batch_id)
        if not batch:
            raise HTTPException(status_code=404, detail="Lote não encontrado.")
        return {"batch": batch}

    class UpdateBatchItemsBody(BaseModel):
        items: list[dict]

    @router.patch("/batches/{batch_id}")
    def update_batch(batch_id: str, body: UpdateBatchItemsBody):
        batch = storage.update_batch_items(batch_id, body.items)
        if not batch:
            raise HTTPException(status_code=404, detail="Lote não encontrado.")
        return {"batch": batch}

    @router.delete("/batches/{batch_id}")
    def remove_batch(batch_id: str):
        if not storage.delete_batch(batch_id):
            raise HTTPException(status_code=404, detail="Lote não encontrado.")
        return {"deleted": True}

    @router.post("/batches/{batch_id}/run")
    def run_batch(batch_id: str, item_id: Optional[str] = None):
        batch = storage.get_batch(batch_id)
        if not batch:
            raise HTTPException(status_code=404, detail="Lote não encontrado.")
        started = storage.start_batch_runner(batch_id, config_cls.higgs_path(), only_item_id=item_id)
        return {"started": started}

    @router.post("/batches/{batch_id}/cancel")
    def cancel_batch(batch_id: str):
        storage.cancel_batch(batch_id)
        return {"cancelled": True}

    @router.get("/batches/{batch_id}/items/{item_id}/audio")
    def get_batch_item_audio(batch_id: str, item_id: str, format: str = "wav", download: bool = False):
        wav = storage.get_batch_item_wav_path(batch_id, item_id)
        if not wav:
            raise HTTPException(status_code=404, detail="Áudio da fala não encontrado.")
        fmt = format.lower()
        disposition = "attachment" if download else "inline"
        base_name = os.path.splitext(os.path.basename(wav))[0]
        if fmt == "mp3":
            mp3_bytes = wav_to_mp3_bytes(wav)
            return Response(
                content=mp3_bytes,
                media_type="audio/mpeg",
                headers={"Content-Disposition": f'{disposition}; filename="{base_name}.mp3"'},
            )
        return FileResponse(
            wav,
            media_type="audio/wav",
            headers={"Content-Disposition": f'{disposition}; filename="{base_name}.wav"'},
        )

    @router.get("/batches/{batch_id}/download")
    def download_batch_zip(batch_id: str, format: str = "wav"):
        try:
            zip_path = storage.build_batch_zip(batch_id, fmt=format)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=os.path.basename(zip_path),
        )

    return router
