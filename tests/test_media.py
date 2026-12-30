"""Video pipeline: frames are captioned per call and the temp frame dir is removed."""

import glob
import os
import tempfile

import pytest
from langchain_core.documents import Document

import media_utils

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


@pytest.fixture
def short_video(tmp_path):
    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 2, (64, 48))
    for i in range(70):                       # 35 s at 2 fps → frames at 0 s and 30 s
        out.write(np.full((48, 64, 3), i * 3 % 255, dtype=np.uint8))
    out.release()
    return path


def test_process_video_captions_frames_and_cleans_up(short_video, monkeypatch):
    prompts = []
    monkeypatch.setattr(media_utils, "describe_image", lambda p, prompt, **k: prompts.append(prompt) or "a grey frame")
    monkeypatch.setattr(media_utils, "complete", lambda *a, **k: "A short grey test clip.")
    monkeypatch.setattr(media_utils, "process_audio", lambda path, display_name=None: [
        Document(page_content="[00:00] hello", metadata={"type": "audio_segment", "content_type": "audio"})])
    before = set(glob.glob(os.path.join(tempfile.gettempdir(), "vex_frames_*")))

    res = media_utils.process_video(short_video, display_name="clip.avi")

    assert len(prompts) == 2 and "at 0s" in prompts[0] and "at 30s" in prompts[1]
    assert all(p.endswith(media_utils.VISION_PROMPT) for p in prompts)
    assert res["transcript_segments"][0].metadata["type"] == "video_segment"
    narrative = res["frame_docs"][0]
    assert narrative.metadata["type"] == "video_scene" and "grey test clip" in narrative.page_content
    assert narrative.metadata["filename"] == "clip.avi"
    after = set(glob.glob(os.path.join(tempfile.gettempdir(), "vex_frames_*")))
    assert after == before                     # extracted frames removed
