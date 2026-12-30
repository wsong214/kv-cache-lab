"""Run the paired KV Cache Lab follow-up on a single Modal T4."""

from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parent
SOURCE_FILES = ("benchmark.py", "followup.py", "kv_cache.py", "report.py", "workload.py")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env({"HF_HOME": "/cache/huggingface", "PYTHONUNBUFFERED": "1"})
)
for filename in SOURCE_FILES:
    image = image.add_local_file(ROOT / filename, f"/root/lab/{filename}")

app = modal.App("kv-cache-lab")
volume = modal.Volume.from_name("kv-cache-lab-results", create_if_missing=True, version=2)


@app.function(image=image, gpu="T4", timeout=86400, volumes={"/data": volume})
def run_lab(run_id: str, phase: str, cases: int, repeats: int, smoke: bool):
    import hashlib
    import json
    import subprocess
    import threading
    import zipfile
    from io import BytesIO
    from pathlib import Path

    output = Path("/data") / run_id
    output.mkdir(parents=True, exist_ok=True)
    files = [Path("/root/lab") / name for name in SOURCE_FILES]
    hashes = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
    manifest = output / "source_hashes.json"
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        raise ValueError("Source files have changed. Choose a new run ID.")
    manifest.write_text(json.dumps(hashes, indent=2) + "\n")
    volume.commit()

    stop = threading.Event()

    def checkpoint():
        while not stop.wait(60):
            try:
                volume.commit()
            except Exception as error:
                print(f"Checkpoint failed: {error}", flush=True)

    worker = threading.Thread(target=checkpoint, daemon=True)
    worker.start()
    smoke_settings = (352, 32, 9)
    default_settings = (8160, 128, 33)
    prompt, chunk, generated = smoke_settings if smoke else default_settings
    if phase == "extended":
        lengths = (352, 480, 608) if smoke else (4064, 8160, 16352)
        commands = [
            ("replication", output / "replication", prompt, cases, False),
            ("diagnostics", output / "diagnostics", prompt, 1 if smoke else 24, False),
            *[("timing", output / f"timing-{length}", length, cases, True)
              for length in lengths],
        ]
    else:
        phases = ("quality", "timing") if phase == "all" else (phase,)
        commands = [(name, output, prompt, cases, False) for name in phases]
    try:
        for command, target, length, trial_cases, peaks in commands:
            args = [
                "python", "-u", "/root/lab/followup.py", command,
                "--device", "cuda", "--out", str(target),
                "--cases", str(trial_cases), "--repeats", str(repeats),
                "--prompt-tokens", str(length), "--chunk", str(chunk),
                "--generated-tokens", str(generated),
            ]
            if peaks:
                args.append("--cuda-peaks")
            subprocess.run(args, cwd="/root/lab", check=True)
            volume.commit()
    finally:
        stop.set()
        worker.join()
        volume.commit()

    archive = BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(output.rglob("*")):
            if file.is_file():
                bundle.write(file, file.relative_to(output))
    return archive.getvalue()


@app.local_entrypoint()
def main(
    run_id: str = "followup",
    phase: str = "all",
    cases: int = 24,
    repeats: int = 6,
    smoke: bool = False,
):
    import re

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
        raise ValueError("Run ID must contain only letters, digits, hyphens, or underscores.")
    if phase not in ("all", "quality", "timing", "extended"):
        raise ValueError("Phase must be all, quality, timing, or extended.")
    if not 1 <= cases <= 64 or repeats < 1:
        raise ValueError("Cases must be 1–64 and repeats must be positive.")
    if phase == "extended" and cases > 24:
        raise ValueError("The extended study has 24 phrase/filler pairs.")
    if smoke:
        cases, repeats = 1, 2
    destination = ROOT / "runs" / f"modal-{run_id}.zip"
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Move it before downloading again.")
    result = run_lab.remote(run_id, phase, cases, repeats, smoke)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(result)
    print(f"Results saved to {destination}")
