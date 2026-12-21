"""在原生 macOS 验证校内镜像缓存的离线安装、热更新和 Metal/CPU 推理。"""
import json
import requests
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch
import zipfile


def test_update(root, tmp):
    sys.path.insert(0, str(root / "client/macos"))
    import mac_update
    bundled = int((root / "mac_version").read_text())
    base = tmp / "older"
    for rel in ("client/app/l2t-edge.pem", "client/macos/update.pem"):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, base / rel)
    (base / "mac_version").write_text(str(bundled - 1))
    home = tmp / "updates"
    raw = Path("latest.json").read_bytes()
    blob = Path("mac-update.zip").read_bytes()

    def start():
        if hasattr(mac_update, "_lock"):
            mac_update._lock.close()
        return mac_update.select(base, home, "https://example.invalid", sys.stdout)

    with patch.object(mac_update, "_read", side_effect=[raw, blob + b"x", raw, blob, raw, raw, raw]):
        assert start() == base
        selected = start()
        assert selected == home / str(json.loads(raw)["version"])
        assert start() == base
        (home / "state.json").write_text("{}")
        assert start() == selected
        mac_update.confirm(selected)
        assert start() == selected
    print("更新验签、拒绝损坏包、失败回滚、成功保留通过", flush=True)
    return selected


def test_vision():
    import torch
    import numpy as np
    sys.path.insert(0, str(Path("steps/01_wholeboard_capture").resolve()))
    from detect_board import load_detector
    print("torch", torch.__version__, "MPS", torch.backends.mps.is_available(), flush=True)
    d = load_detector()
    frame = np.full((360, 640, 3), 210, dtype=np.uint8)
    frame[30:335, 20:615] = (43, 64, 39)
    frame[125:128, 150:260] = 240
    assert len(d.detect_batch([frame])) == 1
    masks = d.detect_person_masks_batch([frame, frame])
    assert len(masks) == 2 and all(m.shape == frame.shape[:2] for m in masks)
    actual = d.model.predictor.device.type
    expected = "mps" if platform.machine() == "arm64" and torch.backends.mps.is_available() else "cpu"
    print("整板检测实测设备", actual, flush=True)
    assert actual == expected


def test_install(root, tmp):
    sys.path.insert(0, str(root / "client"))
    from macos import desktop, online
    support = desktop.configure(root)
    version, spec = online._manifest()
    cache = support / "组件" / version / "下载"
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("common", platform.machine()):
        with zipfile.ZipFile(name + ".zip") as z:
            z.extractall(cache)
    import hashlib
    for file in Path("wheels").iterdir():
        sha = hashlib.sha256(file.read_bytes()).hexdigest()
        shutil.copyfile(file,cache/(sha+".part"))
    for group in online.GROUPS["generate"]:
        for asset in spec[group].values():
            assert asset["url"].startswith("/jixue-assets/v1/")
    with patch.object(requests.Session, "get",
                      side_effect=AssertionError("不应访问公网")):
        env = online.ensure("generate", print, None)
        assert env["JIXUE_SENSE_DIR"]
        engine = Path(env["JIXUE_ENGINE"])
        for src in online._overrides():
            assert (engine / src.relative_to(root.resolve() / "steps/mac_overlay")).read_bytes() == src.read_bytes()
        modules = [engine / "steps" / name for name in ("figure_schema.py", "config_center.py")]
        for module in modules:
            assert module.read_bytes() == (root / "steps" / module.name).read_bytes()
            module.unlink()
        with patch.object(online, "_install", side_effect=AssertionError("不应重装已有组件")):
            assert online.ensure("generate", print, None) == env
    subprocess.run([sys.executable, "-B", "-c", """
from pathlib import Path
import hashlib, json, sys, tempfile
sys.path.insert(0, "steps/06_dsh_writer")
import numeric_evidence, remote_dsh_client
import cv2, numpy as np
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    media = work / "lecture.avi"
    writer = cv2.VideoWriter(str(media), cv2.VideoWriter_fourcc(*"MJPG"), 5, (320, 240))
    assert writer.isOpened()
    for i in range(55):
        writer.write(np.full((240, 320, 3), i * 4, dtype=np.uint8))
    writer.release()
    import os, subprocess, wave, time
    sys.path[:0] = ["steps/01_wholeboard_capture", "steps/02_asr"]
    import scanner, asr_api
    def scan(prefetch):
        os.environ["JIXUE_MAC_PREFETCH"] = prefetch
        rows = scanner._ffmpeg_decode_segment(media, 0, 11, 1, 160, 120,
                                             lambda fr: hashlib.sha256(fr).digest(), batch_size=4)
        assert rows and len(rows) == 11
        return rows
    assert scan("0") == scan("1")
    wav = work / "test.wav"
    with wave.open(str(wav), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "PCM"))
        audio.writeframes((np.sin(np.arange(16000 * 90) * 0.1)*15000).astype("<i2").tobytes())
    start = time.monotonic()
    samples = len(asr_api.decode_audio_16k(wav))
    reference = subprocess.check_output([asr_api._find_ffmpeg(), "-loglevel", "error", "-i", str(wav),
                                         "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", "-f", "mp3", "-"])
    middle = time.monotonic()
    duration, mp3 = asr_api._mac_filetrans_audio(wav)
    print("Audio seconds old/new", middle - start, time.monotonic() - middle)
    assert duration == samples / 16000 == 90 and mp3 == reference
    print("Exact frames, timestamps and Filetrans audio passed")
    image = work / "pictures/diagram.png"
    image.parent.mkdir()
    assert cv2.imwrite(str(image), np.full((120, 160, 3), 200, dtype=np.uint8))
    key = hashlib.sha256(numeric_evidence.VISION_PROMPT.encode() + image.read_bytes()).hexdigest()
    cache = work / "chapter_vision"
    cache.mkdir()
    (cache / (key + ".txt")).write_text("reaction diagram")
    blocks = [{"kind": "speech", "t": 0, "text": "Chemical equilibrium"},
              {"kind": "figure", "image": "pictures/diagram.png", "t": 0}]
    (work / "fuse.json").write_text(json.dumps({"sections": [{"blocks": blocks}]}))
    numeric_evidence.prepare(work, media)
    assert json.loads((work / "chapter_request.json").read_text())["visuals"]["pictures/diagram.png"] == "reaction diagram"
    assert remote_dsh_client.pack_lecture_inputs(work)
    import figure_schema, config_center
    for module in (figure_schema, config_center):
        assert Path(module.__file__).resolve().parent == Path.cwd() / "steps"
print("DSH preparation and cache repair passed")
"""], cwd=engine, env={**os.environ, **env}, check=True)
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--vision"],
                   env={**os.environ, **env}, cwd=env["JIXUE_ENGINE"], check=True)


if __name__ == "__main__":
    if sys.argv[1] == "--vision":
        test_vision()
    else:
        resources = Path(sys.argv[1]).resolve()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            os.environ.update(HOME=directory, CFFIXED_USER_HOME=directory)
            active = test_update(resources, path)
            assert (active / "online.json").read_bytes() == (resources / "online.json").read_bytes()
            test_install(active, path)
