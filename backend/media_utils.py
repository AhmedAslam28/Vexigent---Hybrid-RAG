"""
media_utils.py — Audio, image and video processing utilities.

Exports
-------
image_captioning_service  Singleton ImageCaptioningService
process_image()           Describe an image via the gateway's VISION_MODEL.
process_audio()           Transcribe audio → List[Document] with [MM:SS] timestamps.
process_video()           Extract audio track + sampled frame descriptions.
stitch_frame_narrative()  Synthesize per-frame vision captions into a scene narrative.
"""

import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document

from llm_gateway import LLMError, complete, describe_image

logger = logging.getLogger(__name__)

# Heavy media libraries (whisper, librosa, cv2, pydub) are imported lazily so the
# API boots fast and text-only deployments never load them.


# ─────────────────────────────────────────────────────────────────────────────
# VISION CAPTIONING SERVICE
# ─────────────────────────────────────────────────────────────────────────────

VISION_PROMPT = """You are an expert image analyst. Analyze this image and return a structured description.

1. IMAGE TYPE: Classify into one of these categories:
   - Nature/Landscape | Street/Urban | Food/Drink | People/Portrait | Event/Crowd
   - Mobile Screenshot | Desktop Screenshot | App UI | Error Screen | Chat/Messaging
   - Job Posting | Business Flyer | Advertisement | Infographic | Educational Poster
   - Document/Form | Receipt/Invoice | ID/Card | Handwritten Note
   - Product/Object | Vehicle | Architecture/Building | Art/Illustration | Meme/Graphic

2. FULL TEXT EXTRACTION: Extract every single word visible in the image exactly as written.

3. SCENE DESCRIPTION: Write a detailed paragraph describing what is shown.

4. CONTEXT & PURPOSE: What is the intent of this image?

5. SEARCHABLE KEYWORDS: List 20+ keywords."""


class ImageCaptioningService:
    """Image → searchable text via the gateway's VISION_MODEL (one key, any provider)."""

    def _fallback_description(self, image_path: str, error: Exception = None) -> str:
        try:
            from PIL import Image as PILImage
            with PILImage.open(image_path) as img:
                w, h = img.size
                return (
                    f"Image file: {Path(image_path).name}, "
                    f"Size: {w}x{h}, Mode: {img.mode}, Format: {img.format or 'Unknown'}"
                )
        except Exception as e2:
            return f"Image file: {Path(image_path).name} (processing error: {error or e2})"

    def generate_comprehensive_description(self, image_path: str, prompt_prefix: str = "") -> str:
        """
        Describe the image with VISION_MODEL. `prompt_prefix` is prepended per call
        (e.g. video-frame context) — the shared VISION_PROMPT is never mutated.
        Falls back to basic PIL metadata if the vision call fails.
        """
        try:
            result = describe_image(image_path, prompt_prefix + VISION_PROMPT)
            logger.info(f"✅ Vision succeeded for {Path(image_path).name}")
            return result
        except (LLMError, OSError) as e:
            logger.error(f"❌ Vision failed for {Path(image_path).name}: {e}")
            return self._fallback_description(image_path, e)


image_captioning_service = ImageCaptioningService()


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def process_image(file_path: str) -> str:
    """Describe an image via the gateway's VISION_MODEL."""
    logger.info(f"🖼️ Processing image: {Path(file_path).name}")
    return image_captioning_service.generate_comprehensive_description(file_path)


# ─────────────────────────────────────────────────────────────────────────────
# WHISPER MODEL — loaded once, reused for every audio file
# ─────────────────────────────────────────────────────────────────────────────

_whisper_model = None
_whisper_lock  = threading.Lock()   # one transcription at a time per process


def get_whisper_model():
    global _whisper_model
    with _whisper_lock:
        if _whisper_model is None:
            import whisper
            logger.info("Loading Whisper model...")
            _whisper_model = whisper.load_model(os.getenv("WHISPER_MODEL", "base"))
            logger.info("✅ Whisper model loaded")
        return _whisper_model


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def process_audio(file_path: str, display_name: Optional[str] = None) -> List[Document]:
    """
    Transcribe audio → List[Document] with [MM:SS] timestamps.

    Returns a header document (full transcript + acoustics) followed by
    one Document per merged Whisper segment so timestamp queries work.
    """
    name = display_name or Path(file_path).name
    try:
        try:
            _model = get_whisper_model()
        except Exception as e:
            return [Document(
                page_content=f"Audio file: {name} (Whisper model unavailable: {str(e)})",
                metadata={"source": name, "filename": name,
                          "type": "audio_error", "content_type": "audio", "origin": "audio_upload"},
            )]

        try:
            from pydub import AudioSegment
            audio_seg    = AudioSegment.from_file(file_path)
            duration_sec = len(audio_seg) / 1000.0
        except Exception:
            duration_sec = 0.0

        logger.info(f"🎵 Transcribing: {name} ({duration_sec:.1f}s)")

        with _whisper_lock:
            result = _model.transcribe(
                file_path, language="en", fp16=False, verbose=False, word_timestamps=True,
            )

        full_transcript = result.get("text", "").strip()
        segments        = result.get("segments", [])

        if not segments:
            logger.warning(f"⚠️ No speech detected in {name}")
            return [Document(
                page_content=(
                    f"Audio file: {name}\n"
                    f"Duration: {duration_sec:.1f} seconds\n"
                    f"Transcript: (no speech detected)"
                ),
                metadata={"source": name, "filename": name,
                          "type": "audio_header", "content_type": "audio",
                          "origin": "audio_upload", "duration_sec": duration_sec},
            )]

        logger.info(f"✅ Whisper returned {len(segments)} segments for {name}")

        def fmt_ts(sec: float) -> str:
            m, s = divmod(int(sec), 60)
            return f"{m:02d}:{s:02d}"

        # Pause detection
        pauses = []
        for i in range(1, len(segments)):
            seg_start = float(segments[i]["start"])
            seg_end   = float(segments[i - 1]["end"])
            gap = seg_start - seg_end
            if gap > 0.5:
                pauses.append({
                    "at_seconds":       round(seg_end, 2),
                    "at_timestamp":     fmt_ts(seg_end),
                    "duration_seconds": round(gap, 2),
                    "after_segment":    i - 1,
                    "after_text":       segments[i - 1]["text"].strip(),
                    "before_text":      segments[i]["text"].strip(),
                })

        # Acoustic features
        acoustic_info = ""
        try:
            import librosa
            import numpy as np
            y, sr_rate = librosa.load(file_path, sr=None)
            tempo, _   = librosa.beat.beat_track(y=y, sr=sr_rate)
            tempo_val  = float(np.asarray(tempo).flat[0])
            energy     = float(np.mean(librosa.feature.rms(y=y)))
            speech_rate = len(segments) / duration_sec if duration_sec > 0 else 0
            acoustic_info = (
                f"\nAcoustic Features:"
                f"\n- Estimated tempo: {tempo_val:.1f} BPM"
                f"\n- Average energy level: {energy:.4f}"
                f"\n- Speech segment rate: {speech_rate:.2f} segments/sec"
            )
        except Exception as ae:
            logger.warning(f"⚠️ Acoustic analysis failed: {ae}")
            acoustic_info = "\nAcoustic Features: (unavailable)"

        pause_lines = []
        for i, p in enumerate(pauses):
            pause_lines.append(
                f"  Pause {i+1}: {p['duration_seconds']}s at {p['at_timestamp']} ({p['at_seconds']}s)"
                f"\n    Before pause: \"{p['after_text']}\""
                f"\n    After pause:  \"{p['before_text']}\""
            )
        pause_summary = (
            f"\nPauses Detected ({len(pauses)} total):\n" + "\n".join(pause_lines)
            if pauses else "\nPauses Detected: none above 500ms threshold"
        )

        first_seg = segments[0]
        last_seg  = segments[-1]
        header_text = (
            f"Audio file: {name}\n"
            f"Duration: {duration_sec:.1f} seconds\n"
            f"Total segments: {len(segments)}\n"
            f"First sentence [{fmt_ts(first_seg['start'])}]: {first_seg['text'].strip()}\n"
            f"Last sentence [{fmt_ts(last_seg['start'])}]: {last_seg['text'].strip()}\n"
            f"Full Transcript:\n{full_transcript}"
            f"{pause_summary}"
            f"{acoustic_info}"
        )

        docs: List[Document] = [Document(
            page_content=header_text,
            metadata={
                "source":        name,
                "filename":      name,
                "type":          "audio_header",
                "content_type":  "audio",
                "origin":        "audio_upload",
                "duration_sec":  duration_sec,
                "segment_count": len(segments),
                "pause_count":   len(pauses),
            },
        )]

        # Merge short segments into ~10-word groups
        merged_groups: List[list] = []
        buf: list = []
        for seg in segments:
            buf.append(seg)
            word_count = sum(len(s["text"].split()) for s in buf)
            if word_count >= 10:
                merged_groups.append(buf)
                buf = []
        if buf:
            merged_groups.append(buf)

        for grp_idx, grp in enumerate(merged_groups):
            start_sec  = float(grp[0]["start"])
            end_sec    = float(grp[-1]["end"])
            text       = " ".join(s["text"].strip() for s in grp)
            chunk_text = f"[{fmt_ts(start_sec)}] {text}"

            pause_flags = [
                p for p in pauses
                if p["at_seconds"] >= start_sec - 0.5 and p["at_seconds"] <= end_sec + 0.5
            ]
            if pause_flags:
                p = pause_flags[0]
                chunk_text += f"\n  [Pause: {p['duration_seconds']}s at {p['at_timestamp']}]"

            docs.append(Document(
                page_content=chunk_text,
                metadata={
                    "source":        name,
                    "filename":      name,
                    "type":          "audio_segment",
                    "content_type":  "audio",
                    "origin":        "audio_upload",
                    "start_sec":     round(start_sec, 2),
                    "end_sec":       round(end_sec, 2),
                    "start_ts":      fmt_ts(start_sec),
                    "end_ts":        fmt_ts(end_sec),
                    "segment_index": grp_idx,
                    "has_pause":     len(pause_flags) > 0,
                },
            ))

        logger.info(
            f"✅ Audio → {len(docs)} documents (1 header + {len(docs)-1} timestamped segments) "
            f"from {name}"
        )
        return docs

    except Exception as e:
        logger.error(f"❌ Error processing audio {file_path}: {str(e)}")
        return [Document(
            page_content=f"Audio file: {name} (processing error: {str(e)})",
            metadata={"source": name, "filename": name,
                      "type": "audio_error", "content_type": "audio", "origin": "audio_upload"},
        )]


# ─────────────────────────────────────────────────────────────────────────────
# VIDEO PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def stitch_frame_narrative(
    frame_docs: List[Document],
    duration_sec: float,
    display_name: str,
) -> Document:
    """Synthesize per-frame vision descriptions into a coherent scene narrative."""
    parts = []
    for doc in frame_docs:
        t = doc.metadata.get("frame_time_sec", 0)
        parts.append(f"[Frame at {int(t)}s]\n{doc.page_content}")
    combined = "\n\n---\n\n".join(parts)
    prompt = (
        f"You are analyzing sampled frames from a {int(duration_sec)}-second video. "
        f"The frames were captured every 30 seconds. Below are vision-model descriptions of each frame.\n\n"
        f"Your task: Write a single, coherent SCENE NARRATIVE that describes the video as a whole.\n"
        f"Focus on:\n"
        f"1. OVERALL TOPIC: What is this video about?\n"
        f"2. SCENE PROGRESSION: How does the content/setting/activity change over time?\n"
        f"3. KEY MOMENTS: Notable actions, text visible on screen, people, objects, or events at specific timestamps.\n"
        f"4. CONTEXT & PURPOSE: What is the purpose of this video?\n"
        f"5. SEARCHABLE KEYWORDS: List 15+ keywords.\n\n"
        f"Frame-by-frame descriptions:\n{combined}\n\n"
        f"Respond with a structured scene narrative (synthesize, do not list frame summaries)."
    )
    try:
        narrative = complete(prompt, max_tokens=900)
        logger.info(f"✅ Temporal scene narrative stitched from {len(frame_docs)} frames")
    except LLMError as e:
        logger.warning(f"⚠️ Frame narrative stitching failed: {e} — falling back to concatenation")
        narrative = "\n\n".join(
            f"[{int(d.metadata.get('frame_time_sec', 0))}s] {d.page_content}" for d in frame_docs
        )

    return Document(
        page_content=(
            f"[Video Scene Narrative | Duration: {int(duration_sec)}s | Frames: {len(frame_docs)}]\n\n"
            f"{narrative}"
        ),
        metadata={
            "source":       display_name,
            "type":         "video_scene",
            "content_type": "video",
            "duration_sec": duration_sec,
            "frame_count":  len(frame_docs),
            "filename":     display_name,
            "origin":       "video_frame_narrative",
        },
    )


VIDEO_FRAME_PREFIX = (
    "This image is a frame extracted from a video at {timestamp}s "
    "(total video duration: {duration}s). "
    "Focus on describing what is HAPPENING in this scene — actions, people, "
    "visible text, objects — as part of a continuous video, not just a static photo.\n\n"
)


def process_video(file_path: str, display_name: Optional[str] = None) -> dict:
    """
    Process video file.
    Returns {"transcript_doc", "transcript_segments", "frame_docs"}.
    Extracted frames are written to a private temp dir that is always removed.
    """
    name   = display_name or Path(file_path).name
    result = {"transcript_doc": None, "frame_docs": [], "transcript_segments": []}

    # 1. Audio transcript
    try:
        audio_docs = process_audio(file_path, display_name=name)
        video_audio_docs = []
        for doc in audio_docs:
            doc.metadata["content_type"] = "video"
            doc.metadata["origin"]       = "video_audio_track"
            doc.metadata["type"]         = doc.metadata.get("type", "").replace("audio_", "video_")
            video_audio_docs.append(doc)
        result["transcript_segments"] = video_audio_docs
        result["transcript_doc"] = video_audio_docs[0] if video_audio_docs else None
        logger.info(f"✅ Audio track extracted from video: {name} ({len(video_audio_docs)} timestamped docs)")
    except Exception as e:
        logger.error(f"❌ Audio extraction failed for video {name}: {e}")

    # 2. Visual frame extraction + per-frame vision description
    raw_frame_docs = []
    duration_sec   = 0.0
    frame_dir      = tempfile.mkdtemp(prefix="vex_frames_")
    try:
        import cv2
        cap          = cv2.VideoCapture(file_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS) or 1
        duration_sec = total_frames / fps

        sample_interval_sec = 30
        sample_times = [
            i * sample_interval_sec
            for i in range(int(duration_sec / sample_interval_sec) + 1)
        ][:10]

        for t in sample_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ret, frame = cap.read()
            if not ret:
                continue
            frame_path = os.path.join(frame_dir, f"frame_{int(t)}s.jpg")
            cv2.imwrite(frame_path, frame)

            prefix = VIDEO_FRAME_PREFIX.format(timestamp=int(t), duration=int(duration_sec))
            description = image_captioning_service.generate_comprehensive_description(
                frame_path, prompt_prefix=prefix
            )
            m, s     = divmod(int(t), 60)
            ts_label = f"{m:02d}:{s:02d}"
            raw_frame_docs.append(Document(
                page_content=f"[Video Frame at {ts_label} ({int(t)}s)] {description}",
                metadata={
                    "source":          name,
                    "type":            "video_frame",
                    "content_type":    "video",
                    "frame_time_sec":  float(t),
                    "frame_timestamp": ts_label,
                    "filename":        name,
                    "origin":          "video_frame",
                },
            ))
            logger.info(f"✅ Frame at {ts_label} described")
        cap.release()
    except Exception as e:
        logger.error(f"❌ Frame extraction failed for video {name}: {e}")
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)

    # 3. Stitch frames into one temporal narrative
    if raw_frame_docs:
        result["frame_docs"] = [stitch_frame_narrative(raw_frame_docs, duration_sec, name)]
    return result
