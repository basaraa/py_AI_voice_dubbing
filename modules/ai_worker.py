"""Short-lived AI jobs with JSON pipes. No model or audio arrays enter the GUI."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "@dubbing-job "
_worker_status = {}


def memory_status():
    return next(iter(_worker_status.copy().values()), "AI: Idle")


def start_worker():
    return subprocess.Popen(
        [sys.executable, "-u", "-m", "modules.ai_worker"], cwd=ROOT, shell=False,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        env=dict(os.environ, DUBBING_AI_WORKER="1", PYTHONIOENCODING="utf-8"),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def stop_worker(process):
    if process is None:
        return
    try:
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    finally:
        process.stdout.close()
        _worker_status.pop(process.pid, None)


def request(process, job, log_cb, cancelled=None, **payload):
    _worker_status[process.pid] = "AI: Active"
    message = json.dumps([job, payload], ensure_ascii=False, default=os.fspath)
    process.stdin.write(message + "\n")
    process.stdin.flush()
    last = ""
    for line in process.stdout:
        if cancelled and cancelled():
            if process.poll() is None:
                process.terminate()
            return None
        if not line.startswith(PREFIX):
            if line.strip():
                last = line.strip()[-500:]
            continue
        kind, data = json.loads(line[len(PREFIX):])
        if kind == "memory":
            _worker_status[process.pid] = data
        elif kind == "log":
            log_cb(data)
        elif kind == "result":
            return data
        elif kind == "error":
            raise RuntimeError(data)
    raise RuntimeError(f"AI worker exited unexpectedly ({process.wait()}). {last}")


def run_job(job, log_cb, **payload):
    process = start_worker()
    try:
        return request(process, job, log_cb, **payload)
    finally:
        stop_worker(process)


def analyze(audio_path, segments, preview_dir, log_cb, **options):
    lines, speakers = run_job("analyze", log_cb, audio_path=audio_path,
                              segments=segments, preview_dir=preview_dir, options=options)
    # Restore the shared references used by manual subtitle edits.
    for info in speakers.values():
        info["segments"] = []
    for line in lines:
        speakers[line["speaker"]]["segments"].append(line)
    return lines, speakers


def dispatch(job, args, state, log, progress=None):
    if job == "analyze":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from modules.diarization import diarize_segments_direct, generate_speaker_previews
        lines, speakers = diarize_segments_direct(args["audio_path"], args["segments"],
                                                  log_cb=log, **args["options"])
        log("[Preview] Preparing clean voice samples...")
        generate_speaker_previews(args["audio_path"], speakers, args["preview_dir"])
        for info in speakers.values():
            info.pop("segments", None)
        return lines, speakers
    if job == "mix":
        from modules.mixer import mix_project_audio
        return mix_project_audio(log_cb=log, **args)
    if job == "enhance":
        from modules.audio_utils import enhance_speech_deepfilternet
        return enhance_speech_deepfilternet(log_cb=log, **args)
    if job == "separate":
        from modules.audio_utils import separate_sources_chunked
        return separate_sources_chunked(log_cb=log, **args)
    if job == "profile":
        from modules.diarization import create_speaker_profile_from_segments
        return create_speaker_profile_from_segments(log_cb=log, **args)
    if job == "transcribe":
        from modules.ai_runtime import DEVICE
        from faster_whisper import WhisperModel
        model = WhisperModel("medium", device=DEVICE,
                             compute_type="float16" if DEVICE == "cuda" else "int8")
        raw, _ = model.transcribe(args["audio"], vad_filter=True)
        lines = []
        for s in raw:
            if progress:
                progress()
            if s.text.strip():
                lines.append(dict(id=len(lines)+1, start=round(s.start, 3), end=round(s.end, 3),
                                  text=s.text.strip(), speaker="Speaker_01", assigned_voice=""))
        return lines
    if job == "preview":
        from modules.tts.supertonic_engine import load_supertonic_model
        model = load_supertonic_model(log_cb=log)
        style = model.get_voice_style(voice_name=args["voice"])
        wav, _ = model.synthesize(text=args["text"], voice_style=style, lang=args["lang"],
                                  total_steps=8, speed=1.0)
        model.save_audio(wav, args["output"])
        return True
    if job == "speech":
        from modules.tts import DynamicDubbingEngine
        lang = args.pop("lang")
        if "engine" not in state:
            state["engine"] = DynamicDubbingEngine(target_lang=lang)
        engine = state["engine"]
        engine.target_lang = lang
        return engine.generate_speech(log_cb=log, **args)
    raise ValueError("Unknown AI job")


def serve():
    output = sys.stdout
    sys.stdout = sys.stderr
    from modules import config

    def send(kind, value):
        # Native libraries may print progress without terminating their last line.
        print("\n" + PREFIX + json.dumps([kind, value], ensure_ascii=False, default=os.fspath),
              file=output, flush=True)

    def report(text):
        torch = sys.modules.get("torch")
        if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_initialized():
            from modules.audio_utils import get_vram_status
            send("memory", get_vram_status())
        send("log", str(text))

    state = {}
    for message in sys.stdin:
        try:
            job, args = json.loads(message)
            result = dispatch(job, args, state, report, lambda: send("progress", None))
            send("result", result)
            del result, args
        except Exception as exc:
            send("error", f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    serve()
