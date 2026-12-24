#!/usr/bin/env python3
"""Install the nodes, the model files and the workflow for MOSS-Image in an existing ComfyUI.

    python install.py                              the 17 NFE + Guide LoRA workflow (four files, 15.6 GB)
    python install.py --workflow moss_accel_two_pass
    python install.py --all                        the files of every workflow
    python install.py --dry-run                    show what is missing and stop

Any Python 3.9 or newer can run it, best the one that runs ComfyUI. Files come from the addresses in models.json and
are checked against the SHA-256 listed there. Existing files are never overwritten.
"""

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = "https://github.com/lepetitprince716-prog/comfyui-moss-accel"
PACK = "comfyui-moss-accel"
STARTER = "moss_base_guide_17nfe"
OLDEST_COMFYUI = (0, 46, 0)
AGENT = {"User-Agent": "comfyui-moss-accel-install"}
CHUNK = 1 << 20


class Stop(Exception):
    """A problem the user has to solve. The message says how."""


def gigabytes(size):
    return f"{size / 1e9:.2f} GB"


def is_comfyui(folder):
    return (folder / "custom_nodes").is_dir() and (folder / "models").is_dir()


def find_comfyui(given):
    if given:
        folder = Path(given.strip().strip("\"'")).expanduser().resolve()
        for option in (folder, folder / "ComfyUI"):
            if is_comfyui(option):
                return option
        raise Stop(f"{folder} is not a ComfyUI folder: it has no custom_nodes and models folders.")
    here = Path(__file__).resolve().parent
    for start in (here, Path.cwd()):
        for folder in (start, *start.parents):
            for option in (folder, folder / "ComfyUI"):
                if is_comfyui(option):
                    return option
    return None


def comfyui_version(comfy):
    try:
        text = (comfy / "comfyui_version.py").read_text(encoding="utf-8")
    except OSError:
        return None
    found = re.search(r"__version__\s*=\s*[\"'](\d+)\.(\d+)\.(\d+)", text)
    return tuple(map(int, found.groups())) if found else None


def certificates():
    # Windows adds root certificates only when a Windows program needs them, so Python can miss some there.
    # The Python of ComfyUI has certifi, which brings the full list.
    context = ssl.create_default_context()
    try:
        import certifi
        context.load_verify_locations(certifi.where())
    except ImportError:
        pass
    return context


def open_url(url, start=0):
    if url.startswith("https://huggingface.co/"):
        url = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/") + url[len("https://huggingface.co"):]
    headers = dict(AGENT, Range=f"bytes={start}-") if start else AGENT
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60, context=certificates())


def nodes_state(pack):
    if (pack / "models.json").is_file():
        return "ready"
    if not pack.exists():
        return "missing"
    if (pack / ".git").exists() and shutil.which("git"):
        return "old"
    raise Stop(f"{pack} is an older copy. Move it out of custom_nodes and run this again.")


def install_nodes(comfy, pack, state):
    if state == "old":
        if subprocess.run(["git", "-C", str(pack), "pull", "--ff-only"]).returncode or not (pack / "models.json").is_file():
            raise Stop(f"git pull did not work in {pack}. Update that folder by hand and run this again.")
    if state == "missing":
        with tempfile.TemporaryDirectory(dir=comfy) as scratch:
            archive = Path(scratch) / "nodes.zip"
            with open_url(f"{REPO}/archive/refs/heads/main.zip") as source, open(archive, "wb") as target:
                shutil.copyfileobj(source, target)
            with zipfile.ZipFile(archive) as content:
                content.extractall(Path(scratch) / "nodes")
            next((Path(scratch) / "nodes").iterdir()).rename(pack)


def read_manifest(pack):
    for folder in (pack, Path(__file__).resolve().parent):
        if (folder / "models.json").is_file():
            return json.loads((folder / "models.json").read_text(encoding="utf-8"))
    with open_url(REPO.replace("github.com", "raw.githubusercontent.com") + "/main/models.json") as source:
        return json.load(source)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while block := source.read(CHUNK * 8):
            digest.update(block)
    return digest.hexdigest()


def show_progress(name, done, total, last):
    now = time.monotonic()
    if done < total and now - last < (0.5 if sys.stdout.isatty() else 15):
        return last
    line = f"  {name}  {done * 100 // total}%  {gigabytes(done)} of {gigabytes(total)}"
    print("\r" + line if sys.stdout.isatty() else line, end="" if sys.stdout.isatty() and done < total else "\n", flush=True)
    return now


def download(file, target):
    part = target.with_name(target.name + ".part")
    failures, last = 0, 0.0
    while True:
        done = part.stat().st_size if part.exists() else 0
        if done >= file["bytes"]:
            break
        try:
            with open_url(file["url"], done) as source:
                if done and source.status != 206:
                    done = 0
                with open(part, "ab" if done else "wb") as output:
                    while block := source.read(CHUNK):
                        output.write(block)
                        done += len(block)
                        failures = 0
                        last = show_progress(file["name"], done, file["bytes"], last)
            if done < file["bytes"]:
                raise OSError("the connection closed early")
        except (OSError, http.client.HTTPException) as error:
            failures += 1
            if failures == 6:
                raise Stop(f"{file['name']}: {error}. Run this again to continue, or download it yourself:\n  {file['url']}")
            print(f"\n  {error}. Trying again.", flush=True)
            time.sleep(2 ** failures)
    if sha256(part) != file["sha256"]:
        damaged = target.with_name(target.name + ".damaged")
        part.replace(damaged)
        raise Stop(f"{file['name']}: the download does not match its SHA-256. It was kept as {damaged.name}. Run this again.")
    part.rename(target)


def install_workflow(comfy, pack, name):
    source = pack / "workflows" / f"{name}.json"
    if not source.is_file():
        return
    target = comfy / "user" / "default" / "workflows" / source.name
    if target.exists():
        same = target.read_bytes() == source.read_bytes()
        print(f"Workflow: {source.name} " + ("already in ComfyUI" if same else f"left as it is, because yours differs. The new one is {source}"))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print(f"Workflow: {source.name} added to the Workflows list in ComfyUI")


def run(args):
    comfy = find_comfyui(args.comfy)
    if comfy is None:
        if not sys.stdin.isatty():
            raise Stop("ComfyUI was not found. Add --comfy and the path of the ComfyUI folder.")
        comfy = find_comfyui(input("Drag your ComfyUI folder here and press Enter: ") or ".")
    print(f"ComfyUI: {comfy}")
    version = comfyui_version(comfy)
    if version and version < OLDEST_COMFYUI:
        raise Stop(f"ComfyUI {'.'.join(map(str, version))} is too old. Update it to {'.'.join(map(str, OLDEST_COMFYUI))} or newer first.")

    pack = comfy / "custom_nodes" / PACK
    state = nodes_state(pack)
    print("Nodes: " + {"ready": "already there", "old": "will be updated with git pull", "missing": f"will be added to {pack}"}[state])
    manifest = read_manifest(pack)
    names = list(manifest["workflows"]) if args.all else args.workflow or [STARTER]
    unknown = [n for n in names if n not in manifest["workflows"]]
    if unknown:
        raise Stop(f"Unknown workflow: {', '.join(unknown)}. Choose from:\n  " + "\n  ".join(manifest["workflows"]))
    wanted = {f for n in names for f in manifest["workflows"][n]}
    models = Path(args.models).expanduser().resolve() if args.models else comfy / "models"

    missing, wrong = [], []
    for file in (f for f in manifest["files"] if f["name"] in wanted):
        target = models / file["folder"] / file["name"]
        if not target.exists():
            missing.append((file, target))
            note = "to download"
        elif target.stat().st_size == file["bytes"] and sha256(target) == file["sha256"]:
            note = "already there"
        else:
            wrong.append(target)
            note = "DIFFERENT from the official file"
        print(f"  {gigabytes(file['bytes']):>8}  {file['folder']}/{file['name']}  {note}")
    if wrong:
        raise Stop("These files are damaged or changed. Move them away and run this again:\n  " + "\n  ".join(map(str, wrong)))

    parts = [t.with_name(t.name + ".part") for _, t in missing]
    left = sum(f["bytes"] for f, _ in missing) - sum(p.stat().st_size for p in parts if p.exists())
    free = shutil.disk_usage(models).free
    print(f"To download: {gigabytes(left)}. Free disk space: {gigabytes(free)}.")
    if left and free < left + 10**9:
        raise Stop("There is not enough free disk space.")
    if args.dry_run:
        return
    if left and not args.yes:
        if not sys.stdin.isatty():
            raise Stop("Add --yes to start the download.")
        if input("Continue? [Y/n] ").strip().lower() not in ("", "y", "yes"):
            raise Stop("Nothing was changed.")

    install_nodes(comfy, pack, state)
    for file, target in missing:
        target.parent.mkdir(parents=True, exist_ok=True)
        download(file, target)
    for name in names:
        install_workflow(comfy, pack, name)
    print(f"\nDone. Restart ComfyUI, open {names[0]} from the Workflows list and press Run.")
    if names[0] == STARTER:
        print("The first picture is a painter sketching above a bay.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Install MOSS-Image nodes, models and workflows in ComfyUI.")
    parser.add_argument("--comfy", help="the ComfyUI folder; found by itself when this file is inside or next to it")
    parser.add_argument("--models", help="another models folder, if ComfyUI reads one through extra_model_paths.yaml")
    parser.add_argument("--workflow", action="append", metavar="NAME", help="prepare this workflow; can be repeated")
    parser.add_argument("--all", action="store_true", help="prepare every workflow")
    parser.add_argument("--dry-run", action="store_true", help="show what is missing and change nothing")
    parser.add_argument("--yes", action="store_true", help="do not ask before the download")
    try:
        run(parser.parse_args(argv))
    except Stop as problem:
        print(f"\n{problem}", file=sys.stderr)
        return 1
    except OSError as problem:
        print(f"\n{problem} {getattr(problem, 'url', None) or ''}\nCheck the internet connection and the folder, then run this again with the Python that runs ComfyUI.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run this again to continue.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
