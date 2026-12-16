"""Runs on the Colab machine: check the GPU, install, download the model, run the experiments.

Started by colab/run.sh or colab/ml_research_colab.ipynb, not by hand. Standard library only, because it
runs on Colab's own Python before anything is installed. Settings come from the environment:

    LAB_MODEL      Hugging Face model id
    MIN_VRAM_GB    give up before downloading anything if the GPU is smaller (exit code 3)
    RUN_ARGS       arguments for experiments/run_all.py, e.g. "--quick"

Results are re-packed into /content/ml_results.tgz after every experiment, so a run that dies half way
still leaves something to download. /content/ml_exit appears, holding the exit code, when it is all over.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("ML_OUT", "/content"))
ARCHIVE, EXIT_FILE = OUT / "ml_results.tgz", OUT / "ml_exit"
MODEL = os.environ.get("LAB_MODEL", "Qwen/Qwen2.5-32B-Instruct")
LOG = REPO / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}_colab.log"


def say(text: str) -> None:
    print(text, flush=True)
    with LOG.open("a") as f:
        f.write(text + "\n")


def pack() -> None:
    """Rewrite the archive atomically: the laptop may download it at any moment."""
    tmp = ARCHIVE.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        for p in sorted((REPO / "runs").iterdir()):
            if p.name != ".gitkeep":
                tar.add(p, arcname=p.name)
    tmp.replace(ARCHIVE)


def stream(cmd: list, env: dict) -> int:
    """Run a command, forwarding its output line by line (notebook kernels don't show a child's stdout)."""
    proc = subprocess.Popen([str(c) for c in cmd], cwd=REPO, env=env, text=True, errors="replace",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        for line in proc.stdout:
            say(line.rstrip("\n"))
            if line.startswith("=== "):  # run_all.py prints this between experiments
                pack()
        return proc.wait()
    finally:
        if proc.poll() is None:  # interrupted: don't leave it holding the GPU
            proc.kill()


def must(what: str, cmd: list, env: dict) -> None:
    say(f"--- {what}")
    if code := stream(cmd, env):
        sys.exit(f"{what} failed (exit {code})")


def check_gpu() -> None:
    need = float(os.environ.get("MIN_VRAM_GB", "75"))
    q = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]
    try:
        name, mib, driver = subprocess.run(q, capture_output=True, text=True, check=True).stdout.splitlines()[0].split(", ")
    except (OSError, subprocess.CalledProcessError, IndexError):
        say("no GPU on this runtime")
        sys.exit(3)
    say(f"GPU: {name}, {float(mib) / 1024:.0f} GiB, driver {driver}")
    if float(mib) / 1024 < need:
        say(f"too small: {MODEL} needs at least {need:g} GiB (MIN_VRAM_GB)")
        sys.exit(3)


def install(env: dict) -> Path:
    """The locked environment if its CUDA build works with this driver, else Colab's own PyTorch."""
    if not shutil.which("uv"):
        must("installing uv", [sys.executable, "-m", "pip", "install", "-q", "uv"], env)
    say("--- installing the locked environment")
    py = REPO / ".venv" / "bin" / "python"
    probe = "import torch; print('torch', torch.__version__); torch.zeros(1, device='cuda')"
    plain = {k: v for k, v in env.items() if not k.startswith("UV_")}  # Colab presets some for its own Python
    if stream(["uv", "sync", "--frozen", "--quiet"], plain) == 0 and stream([py, "-c", probe], env) == 0:
        return py
    say("the locked PyTorch can't use this GPU; falling back to the one Colab ships")
    lock = {p["name"]: p.get("version") for p in tomllib.loads((REPO / "uv.lock").read_text())["package"]}
    pins = [f"{n}=={lock[n]}" for n in ("transformers", "accelerate")]
    must("installing transformers", ["uv", "pip", "install", "--quiet", "--python", sys.executable, *pins, "matplotlib"], env)
    must("checking PyTorch", [sys.executable, "-c", probe], env)
    return Path(sys.executable)


def download(py: Path, env: dict) -> None:
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{MODEL}?blobs=true", timeout=60) as r:
        files = json.load(r)["siblings"]
    total = sum(f.get("size") or 0 for f in files if f["rfilename"].endswith(".safetensors")) / 1e9
    hub = Path(env["HF_HOME"])
    hub.mkdir(parents=True, exist_ok=True)

    def used() -> float:
        return sum(p.lstat().st_size for p in hub.rglob("*") if p.is_file() and not p.is_symlink()) / 1e9

    have, free = used(), shutil.disk_usage(hub).free / 1e9
    say(f"{MODEL}: {total:.0f} GB to have on disk, {have:.0f} GB there already, {free:.0f} GB free")
    if total - have > free - 5:
        sys.exit("not enough disk for the weights")

    done = threading.Event()

    def progress():
        while not done.wait(30):
            try:
                say(f"  {used():.0f} / {total:.0f} GB")
            except OSError:  # a temp file vanished while being counted
                pass

    threading.Thread(target=progress, daemon=True).start()
    code = ("import sys; from huggingface_hub import snapshot_download; "
            "snapshot_download(sys.argv[1], allow_patterns=['*.safetensors', '*.json', '*.txt', '*.jinja'])")
    try:
        must("downloading the model", [py, "-c", code, MODEL], env)
    finally:
        done.set()


def main() -> None:
    check_gpu()
    env = os.environ | {"LAB_MODEL": MODEL, "PYTHONPATH": str(REPO), "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg",
                        "HF_HOME": os.environ.get("HF_HOME", str(OUT / "hf")), "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    py = install(env)
    download(py, env)
    sys.exit(stream([py, "experiments/run_all.py", *shlex.split(os.environ.get("RUN_ARGS", ""))], env))


if __name__ == "__main__":
    LOG.parent.mkdir(exist_ok=True)
    EXIT_FILE.unlink(missing_ok=True)
    status = 1
    try:
        pack()  # so there is always something to fetch
        main()
    except SystemExit as e:
        status = e.code if isinstance(e.code, int) else 1
        if isinstance(e.code, str):
            say(f"error: {e.code}")
        sys.exit(status)
    finally:
        pack()
        EXIT_FILE.write_text(str(status))
