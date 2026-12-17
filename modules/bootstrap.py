"""
Automatic TTS dependency bootstrapper.
Checks and installs required packages into the active Python environment.
"""

from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
import subprocess
import sys


def ensure_tts_dependencies():
    """Checks required TTS packages and installs any missing versions."""
    from packaging.version import Version

    def installed_version(package):
        try:
            return Version(distribution(package).version)
        except PackageNotFoundError:
            return Version("0")

    def install(packages, *options):
        if not packages:
            return
        print(f"[TTS Setup] Installing {', '.join(packages)}...", flush=True)
        try:
            subprocess.check_call(
                [
                    sys.executable, "-m", "pip", "--disable-pip-version-check",
                    "install", "--retries", "1", "--timeout", "12",
                    *options, *packages,
                ],
                shell=False,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"[TTS Setup] Installation failed. Restart with an internet connection to retry. {exc}")

    required_packages = {
        "silero-vad": "5.1",
        "faster-whisper": "1.0.0",
        "onnxruntime": "1.18.0",
        "accelerate": "0.29",
        "bitsandbytes": "0.48",
        "s3tokenizer": "0.3.0",
        "conformer": "0.3.2",
        "spacy-pkuseg": "0",
        "pykakasi": "2.3.0",
        "pyloudnorm": "0",
        "omegaconf": "0",
        "diffusers": "0.29.0",
        "librosa": "0.11.0",
    }
    missing = [
        f"{package}>={minimum}"
        for package, minimum in required_packages.items()
        if not (package == "onnxruntime" and installed_version("onnxruntime-gpu") >= Version(minimum))
        and (installed_version(package) == Version("0") or installed_version(package) < Version(minimum))
    ]
    if installed_version("transformers") < Version("5.5.4"):
        missing.append("transformers==5.5.4")
    install(missing)

    # Chatterbox pins Torch and Transformers. Install its wheel separately to retain CUDA.
    if installed_version("chatterbox-tts") < Version("0.1.7"):
        install(["chatterbox-tts==0.1.7"], "--no-deps")

    # Perth's PyPI wheel imports pkg_resources, which recent setuptools releases removed.
    try:
        perth = distribution("resemble-perth")
        needs_perth = find_spec("pkg_resources") is None and not perth.read_text("direct_url.json")
    except PackageNotFoundError:
        needs_perth = True
    if needs_perth:
        perth_source = "https://github.com/resemble-ai/Perth/archive/447e5ddd228797b6b6af5e16a9698cb10fc73e7b.zip"
        install([f"resemble-perth @ {perth_source}"], "--no-deps", "--force-reinstall")
