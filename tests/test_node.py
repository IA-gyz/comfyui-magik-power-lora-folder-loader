"""Tests for the Magik Power Lora Folder Loader node.

These run without a ComfyUI install: comfy_api.latest, folder_paths, nodes,
server and aiohttp are stubbed via sys.modules (same conventions as
comfyui-magik-metadata-extract/tests/test_node.py), and the pack directory
(its name contains hyphens, so it cannot be imported by name) is loaded as a
synthetic package.

Covers the contracts that regressed before:
- The validation contract: validate_inputs() must be callable (and pass) even
  when the prompt is missing the required "lora_folder" input -- ComfyUI's
  validation harness calls it positionally from the prompt's inputs, so a
  required positional parameter raises TypeError and fails the whole prompt.
- The schema contract: "lora_folder" is a required (non-optional) input, so
  whatever the frontend sends must keep it (the JS prompt-expansion patch
  must only strip lora_rows / lora_<digits>, never lora_folder).
- Folder scanning: subfolder listing (non-empty folders only, symlink-cycle
  safe), and the root/recursive matching semantics of scan_loras_in_folder().
- execute() skip rules and application order, and the thread-safe SHA-256
  hash cache.
- Sidecar read/write/clear semantics (owned keys only, atomic replace).

Run with:
    python3 tests/test_node.py            (from the pack directory)
or:
    python3 -m unittest discover comfyui-magik-power-lora-folder-loader/tests
"""

import contextlib
import hashlib
import importlib.util
import io as _io_mod
import os
import shutil
import sys
import tempfile
import threading
import types
import unittest

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_NAME = "magik_power_lora_folder_loader_pkg"
MOD_NAME = PKG_NAME + ".magik_power_lora_folder_loader"

_STUB_MODULES = ("comfy_api", "comfy_api.latest", "comfy_api.latest.io",
                 "folder_paths", "nodes", "server", "aiohttp", "aiohttp.web")


# ---------------------------------------------------------------------------
# ComfyUI stubs
# ---------------------------------------------------------------------------

def make_io_stub():
    """Minimal stand-in for comfy_api.latest (+ its io submodule), recording
    constructor args so tests can assert the declared schema."""
    latest = types.ModuleType("comfy_api.latest")
    io_stub = types.ModuleType("comfy_api.latest.io")

    class _Field:
        def __init__(self, id, **kwargs):
            self.id = id
            self.kwargs = kwargs

    class ComfyNode:
        pass

    class Schema:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class NodeOutput:
        def __init__(self, *outputs, **kwargs):
            self.outputs = outputs
            self.kwargs = kwargs

    class ComfyExtension:
        pass

    class _TypeNamespace:
        Input = _Field
        Output = _Field

    io_stub.ComfyNode = ComfyNode
    io_stub.Schema = Schema
    io_stub.NodeOutput = NodeOutput
    io_stub.Combo = _TypeNamespace()
    io_stub.Boolean = _TypeNamespace()
    io_stub.Model = _TypeNamespace()
    io_stub.Clip = _TypeNamespace()

    latest.io = io_stub
    latest.ComfyExtension = ComfyExtension
    return latest


class _LoraLoaderStub:
    """Stands in for nodes.LoraLoader, recording each load_lora() call."""

    def __init__(self):
        self.calls = []

    def load_lora(self, model, clip, lora_name, strength_model, strength_clip):
        self.calls.append((lora_name, strength_model, strength_clip))
        return model, clip


class _FakeRoutes:
    def get(self, *a, **k):
        def deco(f):
            return f
        return deco

    def post(self, *a, **k):
        def deco(f):
            return f
        return deco


class _FakePromptServer:
    routes = _FakeRoutes()


def install_stubs(loras_dir):
    """Install stub modules for a scratch loras directory."""
    latest = make_io_stub()
    comfy_api = types.ModuleType("comfy_api")
    comfy_api.latest = latest
    sys.modules["comfy_api"] = comfy_api
    sys.modules["comfy_api.latest"] = latest
    sys.modules["comfy_api.latest.io"] = latest.io

    fp = types.ModuleType("folder_paths")
    fp.supported_pt_extensions = {".safetensors", ".pt", ".ckpt", ".sft",
                                  ".pth", ".bin", ".pkl", ".pt2"}

    def get_folder_paths(folder_name):
        return [loras_dir]

    def get_filename_list(folder_name):
        results = []
        for root, dirs, files in os.walk(loras_dir):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in files:
                rel = os.path.relpath(os.path.join(root, name), loras_dir)
                results.append(rel.replace(os.sep, "/"))
        return sorted(results)

    def get_full_path(folder_name, filename):
        candidate = os.path.join(loras_dir, filename.replace("/", os.sep))
        return candidate if os.path.isfile(candidate) else None

    fp.get_folder_paths = get_folder_paths
    fp.get_filename_list = get_filename_list
    fp.get_full_path = get_full_path
    sys.modules["folder_paths"] = fp

    nodes_stub = types.ModuleType("nodes")
    nodes_stub.LoraLoader = _LoraLoaderStub
    sys.modules["nodes"] = nodes_stub

    server_stub = types.ModuleType("server")
    server_stub.PromptServer = _FakePromptServer
    sys.modules["server"] = server_stub

    aiohttp_stub = types.ModuleType("aiohttp")
    aiohttp_web = types.ModuleType("aiohttp.web")

    def json_response(body, status=200):
        return {"body": body, "status": status}

    aiohttp_web.json_response = json_response
    aiohttp_stub.web = aiohttp_web
    sys.modules["aiohttp"] = aiohttp_stub
    sys.modules["aiohttp.web"] = aiohttp_web


def unload_package_modules():
    for name in list(sys.modules):
        if name == PKG_NAME or name.startswith(PKG_NAME + "."):
            del sys.modules[name]


def load_package():
    """Load the hyphen-named pack directory as a synthetic package."""
    unload_package_modules()
    init_path = os.path.join(PACK_DIR, "__init__.py")
    spec = importlib.util.spec_from_file_location(
        PKG_NAME, init_path, submodule_search_locations=[PACK_DIR]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = pkg
    spec.loader.exec_module(pkg)
    return pkg


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_lora_tree(root):
    """Create a small loras tree:
        root/alpha.safetensors
        root/sub/beta.safetensors
        root/sub/deep/gamma.safetensors
        root/.hidden/delta.safetensors   (dot-dir: skipped by the scan)
        root/notes.txt                   (non-lora: skipped by the scan)
    """
    for rel in ("alpha.safetensors", "sub/beta.safetensors",
                "sub/deep/gamma.safetensors", ".hidden/delta.safetensors",
                "notes.txt"):
        path = os.path.join(root, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"\x00" * 16)


# ---------------------------------------------------------------------------
# Base case
# ---------------------------------------------------------------------------

class LoaderTestCase(unittest.TestCase):
    def setUp(self):
        self.loras_dir = tempfile.mkdtemp(prefix="magik_plfl_loras_")
        make_lora_tree(self.loras_dir)
        install_stubs(self.loras_dir)
        self.pkg = load_package()
        self.mod = sys.modules[MOD_NAME]
        self.node = self.pkg.MagikPowerLoraFolderLoader

    def tearDown(self):
        unload_package_modules()
        for name in _STUB_MODULES:
            sys.modules.pop(name, None)
        shutil.rmtree(self.loras_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Validation contract (regression: TypeError on missing lora_folder)
# ---------------------------------------------------------------------------

class ValidationContractTests(LoaderTestCase):
    def test_validate_inputs_accepts_full_call(self):
        self.assertTrue(self.node.validate_inputs(
            lora_folder=".", include_subfolders=False, model=None, clip=None))

    def test_validate_inputs_no_args(self):
        # ComfyUI calls validate_inputs with only the inputs present in the
        # prompt. A missing required positional used to raise TypeError here.
        self.assertTrue(self.node.validate_inputs())

    def test_validate_inputs_missing_lora_folder(self):
        # Exactly the shape the frontend produced while the JS strip bug was
        # live: no lora_folder key at all.
        self.assertTrue(self.node.validate_inputs(include_subfolders=False))

    def test_validate_inputs_tolerates_extra_row_kwargs(self):
        # accept_all_inputs means lora_1..N (and anything else) can arrive.
        self.assertTrue(self.node.validate_inputs(
            lora_folder=".",
            lora_1={"on": True, "lora": "alpha.safetensors", "strength": 1.0},
            lora_rows={"rows": [], "_version": 1},
        ))

    def test_schema_lora_folder_is_required(self):
        # The prompt must keep lora_folder: it is a required (non-optional)
        # schema input, and the backend rejects prompts missing it.
        schema = self.node.define_schema()
        folder_inputs = [i for i in schema.kwargs["inputs"] if i.id == "lora_folder"]
        self.assertEqual(len(folder_inputs), 1)
        self.assertFalse(folder_inputs[0].kwargs.get("optional", False))

    def test_execute_tolerates_missing_lora_folder_kwarg(self):
        # execute() must not require lora_folder to be present.
        out = self.node.execute(model=None, clip=None)
        self.assertIsNone(out.outputs[0])


# ---------------------------------------------------------------------------
# Scan logic
# ---------------------------------------------------------------------------

class ScanTests(LoaderTestCase):
    def test_scan_lora_subfolders(self):
        folders = self.mod.scan_lora_subfolders()
        self.assertEqual(folders, [".", "sub", "sub/deep"])

    def test_scan_skips_dot_dirs_and_non_loras(self):
        # .hidden/ must not appear as a folder option, notes.txt as a lora.
        folders = self.mod.scan_lora_subfolders()
        self.assertNotIn(".hidden", folders)
        all_loras = self.mod.scan_loras_in_folder(".", recursive=True)
        self.assertNotIn(".hidden/delta.safetensors", all_loras)
        self.assertNotIn("notes.txt", all_loras)

    def test_scan_omits_empty_subfolders(self):
        # Folders with no loras (directly or below) must not appear in the combo.
        os.makedirs(os.path.join(self.loras_dir, "empty_dir"), exist_ok=True)
        os.makedirs(os.path.join(self.loras_dir, "empty_dir", "nested"), exist_ok=True)
        folders = self.mod.scan_lora_subfolders()
        self.assertNotIn("empty_dir", folders)
        self.assertNotIn("empty_dir/nested", folders)
        # The populated folders are still offered.
        self.assertIn("sub", folders)
        self.assertIn("sub/deep", folders)

    def test_scan_root_non_recursive(self):
        self.assertEqual(self.mod.scan_loras_in_folder("."), ["alpha.safetensors"])

    def test_scan_root_recursive(self):
        self.assertEqual(
            self.mod.scan_loras_in_folder(".", recursive=True),
            ["alpha.safetensors", "sub/beta.safetensors", "sub/deep/gamma.safetensors"],
        )

    def test_scan_named_folder_non_recursive(self):
        self.assertEqual(self.mod.scan_loras_in_folder("sub"), ["sub/beta.safetensors"])

    def test_scan_named_folder_recursive(self):
        self.assertEqual(
            self.mod.scan_loras_in_folder("sub", recursive=True),
            ["sub/beta.safetensors", "sub/deep/gamma.safetensors"],
        )

    def test_scan_folder_normalization(self):
        # Leading "./", trailing slashes and backslashes all normalize.
        self.assertEqual(self.mod.scan_loras_in_folder("./sub/"), ["sub/beta.safetensors"])
        self.assertEqual(self.mod.scan_loras_in_folder("sub\\"), ["sub/beta.safetensors"])
        self.assertEqual(self.mod.scan_loras_in_folder(None), ["alpha.safetensors"])
        self.assertEqual(self.mod.scan_loras_in_folder(""), ["alpha.safetensors"])

    def test_scan_natural_sort_order(self):
        # Natural sort is case-insensitive and digit-aware: "lora_2" < "lora_10".
        for name in ("lora_10.safetensors", "lora_2.safetensors"):
            with open(os.path.join(self.loras_dir, name), "wb") as f:
                f.write(b"\x00")
        self.assertEqual(
            self.mod.scan_loras_in_folder("."),
            ["alpha.safetensors", "lora_2.safetensors", "lora_10.safetensors"],
        )

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_scan_terminates_with_symlink_cycle(self):
        # sub/link -> sub forms a cycle. scan_lora_subfolders() no longer walks
        # the filesystem at all (it derives folders from folder_paths' own lora
        # listing), so a cycle cannot hang it; symlink traversal safety is
        # folder_paths' responsibility.
        link = os.path.join(self.loras_dir, "sub", "link")
        try:
            os.symlink(os.path.join(self.loras_dir, "sub"), link)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation not permitted")
        folders = self.mod.scan_lora_subfolders()
        self.assertEqual(folders, [".", "sub", "sub/deep"])


# ---------------------------------------------------------------------------
# execute() behavior
# ---------------------------------------------------------------------------

class ExecuteTests(LoaderTestCase):
    def test_disabled_and_zero_strength_rows_are_skipped(self):
        out = self.node.execute(
            model="M", clip="C",
            lora_1={"on": False, "lora": "alpha.safetensors", "strength": 1.0},
            lora_2={"on": True, "lora": "alpha.safetensors", "strength": 0},
            lora_3={"on": True, "lora": "alpha.safetensors", "strength": 0.5},
        )
        self.assertEqual(out.outputs, ("M", "C"))
        loader = sys.modules["nodes"].LoraLoader()
        # The shared instance is module-level; check via the recorded calls.
        calls = self.mod._LORA_LOADER.calls
        self.assertEqual(calls, [("alpha.safetensors", 0.5, 0.5)])

    def test_rows_applied_in_input_order(self):
        self.mod._LORA_LOADER.calls.clear()
        self.node.execute(
            model="M", clip="C",
            lora_1={"on": True, "lora": "alpha.safetensors", "strength": 1.0},
            lora_2={"on": True, "lora": "sub/beta.safetensors", "strength": 0.8},
        )
        self.assertEqual(
            [c[0] for c in self.mod._LORA_LOADER.calls],
            ["alpha.safetensors", "sub/beta.safetensors"],
        )

    def test_unresolvable_lora_is_skipped_with_warning(self):
        self.mod._LORA_LOADER.calls.clear()
        out = self.node.execute(
            model="M", clip="C",
            lora_1={"on": True, "lora": "nope.safetensors", "strength": 1.0},
        )
        self.assertEqual(out.outputs, ("M", "C"))
        self.assertEqual(self.mod._LORA_LOADER.calls, [])

    def test_strength_two_overrides_clip_strength(self):
        self.mod._LORA_LOADER.calls.clear()
        self.node.execute(
            model="M", clip="C",
            lora_1={"on": True, "lora": "alpha.safetensors",
                    "strength": 1.0, "strengthTwo": 0.25},
        )
        self.assertEqual(self.mod._LORA_LOADER.calls,
                         [("alpha.safetensors", 1.0, 0.25)])

    def test_no_clip_supplied_forces_clip_strength_zero(self):
        self.mod._LORA_LOADER.calls.clear()
        self.node.execute(
            model="M", clip=None,
            lora_1={"on": True, "lora": "alpha.safetensors", "strength": 1.0},
        )
        self.assertEqual(self.mod._LORA_LOADER.calls,
                         [("alpha.safetensors", 1.0, 0)])

    def test_warns_once_when_model_not_connected(self):
        self.mod._WARNED_NO_MODEL = False
        self.mod._LORA_LOADER.calls.clear()
        kwargs = dict(model=None, clip="C",
                      lora_1={"on": True, "lora": "alpha.safetensors", "strength": 1.0})
        buf = _io_mod.StringIO()
        with contextlib.redirect_stdout(buf):
            out = self.node.execute(**kwargs)
            self.node.execute(**kwargs)  # second run must not warn again
        self.assertEqual(out.outputs, (None, "C"))
        self.assertEqual(self.mod._LORA_LOADER.calls, [])
        output = buf.getvalue()
        self.assertEqual(output.count("'model' input isn't connected"), 1)
        self.mod._WARNED_NO_MODEL = False

    def test_no_warning_when_model_connected(self):
        self.mod._WARNED_NO_MODEL = False
        self.mod._LORA_LOADER.calls.clear()
        buf = _io_mod.StringIO()
        with contextlib.redirect_stdout(buf):
            self.node.execute(model="M", clip="C",
                              lora_1={"on": True, "lora": "alpha.safetensors", "strength": 1.0})
        self.assertNotIn("isn't connected", buf.getvalue())
        self.mod._WARNED_NO_MODEL = False

    def test_non_row_kwargs_ignored(self):
        self.mod._LORA_LOADER.calls.clear()
        out = self.node.execute(
            model="M", clip="C", lora_folder=".", include_subfolders=True,
            lora_rows={"rows": [], "_version": 1},
            something_else=42,
        )
        self.assertEqual(out.outputs, ("M", "C"))
        self.assertEqual(self.mod._LORA_LOADER.calls, [])


# ---------------------------------------------------------------------------
# Hash cache (regression: unsynchronized OrderedDict access)
# ---------------------------------------------------------------------------

class HashCacheTests(LoaderTestCase):
    def test_sha256_matches_hashlib(self):
        path = os.path.join(self.loras_dir, "alpha.safetensors")
        with open(path, "rb") as f:
            expected = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(self.mod.sha256_of_file(path), expected)

    def test_sha256_cache_hit_and_bounded(self):
        path = os.path.join(self.loras_dir, "alpha.safetensors")
        first = self.mod.sha256_of_file(path)
        second = self.mod.sha256_of_file(path)  # cache hit
        self.assertEqual(first, second)
        self.mod._hash_cache.clear()

        # Fill past the cap; the cache must stay bounded and still correct.
        for i in range(self.mod._HASH_CACHE_MAX + 10):
            p = os.path.join(self.loras_dir, f"fill_{i}.safetensors")
            with open(p, "wb") as f:
                f.write(bytes([i % 256]) * 32)
            self.mod.sha256_of_file(p)
        self.assertLessEqual(len(self.mod._hash_cache), self.mod._HASH_CACHE_MAX)
        self.assertEqual(self.mod.sha256_of_file(path), first)

    def test_concurrent_hashing_is_safe(self):
        paths = []
        for i in range(20):
            p = os.path.join(self.loras_dir, f"conc_{i}.safetensors")
            with open(p, "wb") as f:
                f.write(bytes([i]) * 4096)
            paths.append(p)
        errors = []

        def worker():
            try:
                for p in paths:
                    self.mod.sha256_of_file(p)
            except Exception as e:  # pragma: no cover - failure path
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


# ---------------------------------------------------------------------------
# Sidecar semantics
# ---------------------------------------------------------------------------

class SidecarTests(LoaderTestCase):
    def _lora_path(self):
        return os.path.join(self.loras_dir, "alpha.safetensors")

    def test_read_missing_sidecar(self):
        data, err = self.mod.read_sidecar(self._lora_path())
        self.assertEqual(data, {})
        self.assertIsNone(err)

    def test_write_is_atomic_and_readable(self):
        self.mod.write_sidecar(self._lora_path(), {"trainedWords": [{"word": "abc"}]})
        data, err = self.mod.read_sidecar(self._lora_path())
        self.assertIsNone(err)
        self.assertEqual(data, {"trainedWords": [{"word": "abc"}]})
        # No leftover temp files next to the lora.
        leftovers = [n for n in os.listdir(self.loras_dir) if n.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_read_non_object_sidecar_reports_error(self):
        with open(self.mod.sidecar_path_for(self._lora_path()), "w") as f:
            f.write("[1, 2, 3]")
        data, err = self.mod.read_sidecar(self._lora_path())
        self.assertEqual(data, {})
        self.assertIn("not a JSON object", err)

    def test_clear_removes_owned_keys_only(self):
        self.mod.write_sidecar(self._lora_path(), {
            "trainedWords": [{"word": "abc"}],
            "civitai": {"modelId": 1, "versionId": 2},
            "sha256": "deadbeef",
            "custom": "keep me",
        })
        status, body = self.mod.clear_civitai_info("alpha.safetensors")
        self.assertEqual(status, 200)
        self.assertEqual(body["trainedWords"], [])
        data, err = self.mod.read_sidecar(self._lora_path())
        self.assertIsNone(err)
        self.assertEqual(data, {"custom": "keep me"})

    def test_clear_deletes_empty_sidecar(self):
        self.mod.write_sidecar(self._lora_path(), {"sha256": "x"})
        status, _ = self.mod.clear_civitai_info("alpha.safetensors")
        self.assertEqual(status, 200)
        self.assertFalse(os.path.exists(self.mod.sidecar_path_for(self._lora_path())))

    def test_resolve_lora_path_rejects_unknown(self):
        self.assertIsNone(self.mod.resolve_lora_path("../../etc/passwd"))
        self.assertIsNone(self.mod.resolve_lora_path(""))
        self.assertIsNone(self.mod.resolve_lora_path(None))
        self.assertIsNotNone(self.mod.resolve_lora_path("alpha.safetensors"))


if __name__ == "__main__":
    unittest.main(verbosity=2)