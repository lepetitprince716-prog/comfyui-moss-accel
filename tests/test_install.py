"""Run install.py against a small local server and a made-up ComfyUI folder."""

import contextlib
import hashlib
import http.server
import importlib.util
import io
import json
import pathlib
import re
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("moss_accel_install", _ROOT / "install.py")
install = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(install)

BODY = bytes(range(256)) * 4096


class Server(http.server.BaseHTTPRequestHandler):
    ranges, cut, resume = [], None, True

    def do_GET(self):
        start = re.match(r"bytes=(\d+)-", self.headers.get("Range", ""))
        Server.ranges.append(int(start[1]) if start else 0)
        begin = int(start[1]) if start and Server.resume else 0
        self.send_response(206 if begin else 200)
        self.send_header("Content-Length", str(len(BODY) - begin))
        self.end_headers()
        self.wfile.write(BODY[begin:Server.cut])
        Server.cut = None

    def log_message(self, *args):
        pass


class InstallTest(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("localhost", 0), Server)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        Server.ranges, Server.cut, Server.resume = [], None, True
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.comfy = pathlib.Path(folder.name).resolve() / "with space (1)" / "ComfyUI"
        (self.comfy / "models").mkdir(parents=True)
        self.pack = self.comfy / "custom_nodes" / install.PACK
        shutil.copytree(_ROOT / "workflows", self.pack / "workflows")
        self.write_manifest(hashlib.sha256(BODY).hexdigest())
        self.target = self.comfy / "models" / "vae" / "small.safetensors"
        quiet = patch.object(install.time, "sleep")
        quiet.start()
        self.addCleanup(quiet.stop)

    def write_manifest(self, digest):
        url = f"http://localhost:{self.server.server_address[1]}/small.safetensors"
        file = dict(name="small.safetensors", folder="vae", bytes=len(BODY), sha256=digest, url=url)
        (self.pack / "models.json").write_text(json.dumps(
            {"files": [file], "workflows": {install.STARTER: [file["name"]]}, "unreleased": {}}))

    def run_it(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = install.main(["--comfy", str(self.comfy), *args])
        return code, out.getvalue() + err.getvalue()

    def test_downloads_the_file_and_adds_the_workflow_once(self):
        code, text = self.run_it("--yes")
        self.assertEqual(code, 0, text)
        self.assertEqual(self.target.read_bytes(), BODY)
        added = self.comfy / "user" / "default" / "workflows" / f"{install.STARTER}.json"
        self.assertEqual(added.read_bytes(), (_ROOT / "workflows" / added.name).read_bytes())
        added.write_text("mine")
        self.assertEqual(self.run_it("--yes")[0], 0)
        self.assertEqual(added.read_text(), "mine")
        self.assertEqual(Server.ranges, [0])

    def test_dry_run_changes_nothing(self):
        before = sorted(self.comfy.rglob("*"))
        code, text = self.run_it("--dry-run")
        self.assertEqual((code, sorted(self.comfy.rglob("*"))), (0, before))
        self.assertIn("to download", text)

    def test_asks_before_the_download(self):
        with patch.object(install.sys, "stdin", io.StringIO()):
            code, text = self.run_it()
        self.assertEqual((code, self.target.exists()), (1, False))
        self.assertIn("--yes", text)

    def test_continues_after_a_broken_connection(self):
        Server.cut = 300000
        self.assertEqual(self.run_it("--yes")[0], 0)
        self.assertEqual(Server.ranges, [0, 300000])
        self.assertEqual(self.target.read_bytes(), BODY)

    def test_starts_over_when_the_server_cannot_continue(self):
        Server.cut, Server.resume = 300000, False
        self.assertEqual(self.run_it("--yes")[0], 0)
        self.assertEqual(self.target.read_bytes(), BODY)

    def test_a_wrong_download_is_never_put_in_place(self):
        self.write_manifest("0" * 64)
        code, text = self.run_it("--yes")
        self.assertEqual((code, self.target.exists()), (1, False))
        self.assertIn("SHA-256", text)

    def test_a_different_existing_file_is_left_alone(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b"mine")
        code, text = self.run_it("--yes")
        self.assertEqual((code, self.target.read_bytes(), Server.ranges), (1, b"mine", []))
        self.assertIn(str(self.target), text)

    def test_stops_on_a_full_disk_an_old_comfyui_and_an_old_copy_of_the_nodes(self):
        with patch.object(install.shutil, "disk_usage", return_value=shutil._ntuple_diskusage(1, 1, 0)):
            self.assertIn("not enough", self.run_it("--yes")[1])
        version = self.comfy / "comfyui_version.py"
        version.write_text('__version__ = "0.45.9"\n')
        self.assertIn("too old", self.run_it("--yes")[1])
        version.write_text('__version__ = "0.46.0"\n')
        (self.pack / "models.json").unlink()
        self.assertIn("older copy", self.run_it("--yes")[1])
        self.assertEqual(Server.ranges, [])

    def test_finds_comfyui_from_the_node_folder_and_from_beside_it(self):
        for folder in (self.pack, self.comfy, self.comfy.parent):
            with patch.object(install, "__file__", str(folder / "install.py")):
                self.assertEqual(install.find_comfyui(None), self.comfy)

    def test_mirror_replaces_only_hugging_face(self):
        with patch.dict(install.os.environ, HF_ENDPOINT="https://mirror.example/"), \
             patch.object(install.urllib.request, "urlopen") as opened:
            install.open_url("https://huggingface.co/a/b")
            install.open_url("https://civitai.com/a")
        self.assertEqual([c.args[0].full_url for c in opened.call_args_list], ["https://mirror.example/a/b", "https://civitai.com/a"])


if __name__ == "__main__":
    unittest.main()
