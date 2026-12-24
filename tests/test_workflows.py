"""Check bundled workflows, including MOSS widget schemas, without ComfyUI or model weights."""

import asyncio
from enum import Enum
from functools import partial
import importlib.util
import json
import math
import pathlib
import re
import sys
import types
import unittest
from unittest.mock import patch

_ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKFLOW_DIR = _ROOT / "workflows"
API_FILES = sorted(WORKFLOW_DIR.glob("*.api.json"))
MODEL_FILES = json.loads((_ROOT / "models.json").read_text(encoding="utf-8"))["files"]

# The node IDs this package registers (node.py, MOSSImageAccelerateExtension). Importing node.py needs
# comfy_api and folder_paths, so the list is kept here; the two new workflow tests below fail if a MOSS*
# class_type is anything else.
MOSS_NODE_IDS = frozenset(
    {
        "MOSSImageAccelerate",
        "MOSSRestartedAB2Sampler",
        "MOSSPinnedTCFGScheduler",
        "MOSSTailDenseScheduler",
        "MOSSRowW8A16CLIPLoader",
        "MOSSSlimCLIPLoader",
        "MOSSQuantLoRADelivery",
    }
)

# Inputs whose value names a file the user has to have on their own machine. They hold a bare file name, never
# a path: a path in a published workflow leaks the machine it was made on and does not resolve on any other.
FILENAME_INPUTS = ("unet_name", "clip_name", "vae_name", "lora_name", "filename_prefix")
# Free text, the only place a slash may appear: prompts are prose, not paths.
PROMPT_INPUTS = ("text",)

ABSOLUTE_PATHS = (
    (re.compile(r"(?<![\w.~-])/(?:Users|home|root|mnt|media|Volumes|var|tmp|opt|srv|private|etc|usr)(?:/|\b)"),
     "POSIX absolute path"),
    (re.compile(r"(?<![\w.])~/"), "home-relative path"),
    (re.compile(r"(?<![\w])[A-Za-z]:[\\/]"), "Windows absolute path"),
    (re.compile(r"\\\\[A-Za-z0-9._-]+\\"), "UNC path"),
    (re.compile(r"\bfile:/{2,3}"), "file URI"),
)

# Matched without regard to case: a key copied into a workflow is not made harmless by being
# upper-cased.
PRIVATE_MARKERS = (
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.IGNORECASE), "private key"),
    (re.compile(r"\b(?:hf|ghp|gho|ghs|ghu|github_pat|xox[abprs]|AKIA|ASIA)[-_][A-Za-z0-9]{12,}", re.IGNORECASE),
     "access token"),
    (re.compile(r"\bsk-[A-Za-z0-9]{16,}", re.IGNORECASE), "API key"),
    (re.compile(r"(?<![\w.])(?:localhost|127\.0\.0\.1|0\.0\.0\.0|192\.168\.\d{1,3}\.\d{1,3}|"
                r"10\.\d{1,3}\.\d{1,3}\.\d{1,3})(?![\w])"), "local host"),
    (re.compile(r"\.local\b"), "local host"),
)


def _load_plan():
    """plan.py, as a module of a throwaway package, so the presets come from the code instead of a copy."""
    pkg_name = "moss_accel_workflows_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_ROOT)]
        sys.modules[pkg_name] = pkg
    full = f"{pkg_name}.plan"
    if full not in sys.modules:
        spec = importlib.util.spec_from_file_location(full, _ROOT / "plan.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
    return sys.modules[full]


plan = _load_plan()


def _no_duplicate_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate key {key!r}")
        seen[key] = value
    return seen


def load_workflow(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys)


def strings_of(value, where=()):
    """Every string in the document, with the path of keys and indices that reaches it."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from strings_of(inner, where + (key,))
    elif isinstance(value, list):
        for index, inner in enumerate(value):
            yield from strings_of(inner, where + (index,))
    elif isinstance(value, str):
        yield where, value


def nodes_of(workflow, class_type):
    return {node_id: node for node_id, node in workflow.items() if node["class_type"] == class_type}


def single_node(workflow, class_type, where=""):
    """The one node of this class, because a workflow that names one twice is ambiguous to assert about."""
    found = nodes_of(workflow, class_type)
    if len(found) != 1:
        raise AssertionError(f"{where}: expected exactly one {class_type}, found {sorted(found)}")
    return next(iter(found.items()))


def is_link(value):
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int)


def source_of(workflow, class_type, input_name, where=""):
    """The class_type that feeds this input, so a test can name the node it expects without its id."""
    _, node = single_node(workflow, class_type, where)
    link = node["inputs"].get(input_name)
    if not is_link(link):
        raise AssertionError(f"{where}: {class_type}.{input_name} is not a link, got {link!r}")
    return workflow[link[0]]["class_type"]


def _record_schema_input(kind, name, **options):
    return name, (kind, options)


def _moss_input_types():
    """Run node.py's schema declarations with just the constructors needed to record their inputs."""
    io = types.SimpleNamespace(ComfyNode=object, Schema=types.SimpleNamespace)
    for kind in ("Model", "Clip", "Sampler", "Sigmas", "Combo", "Int", "Float", "String", "Boolean"):
        setattr(io, kind, types.SimpleNamespace(
            Input=partial(_record_schema_input, kind.upper()), Output=lambda: None,
        ))
    package = plan.__package__
    with patch.dict(sys.modules, {
        "comfy_api.latest": types.SimpleNamespace(io=io, ComfyExtension=object),
        "folder_paths": types.SimpleNamespace(get_filename_list=lambda kind: [f["name"] for f in MODEL_FILES if f["folder"] == kind]),
        f"{package}.runtime": types.ModuleType(f"{package}.runtime"),
        f"{package}.slim_te": types.ModuleType(f"{package}.slim_te"),
    }):
        node = importlib.import_module(f"{package}.node")
        classes = asyncio.run(node.MOSSImageAccelerateExtension().get_node_list())
        schemas = [cls.define_schema() for cls in classes]
        return {schema.node_id: dict(schema.inputs) for schema in schemas}


def _canvas_widgets(test, node, schema, where):
    """Pair the saved values with socket names, accounting for ComfyUI's extra seed control."""
    values = node.get("widgets_values", [])
    test.assertIsInstance(values, list, where)
    values_by_name = {}
    index = 0
    for slot in node.get("inputs", []):
        if "widget" not in slot:
            continue
        name = slot["widget"]["name"]
        label = f"{where}.{name}"
        test.assertEqual(name, slot["name"], label)
        test.assertIn(name, schema, label)
        kind, *options = schema[name]
        if kind == "IMAGECOMPARE":
            # The compare view displays sampler output and has no saved value.
            continue
        test.assertLess(index, len(values), f"{label} has no saved value")
        values_by_name[name] = values[index]
        yield name, values[index]
        index += 1
        if options and options[0].get("control_after_generate"):
            test.assertLess(index, len(values), f"{label} has no seed control")
            test.assertIn(values[index], ("fixed", "increment", "decrement", "randomize"), label)
            values_by_name["control_after_generate"] = values[index]
            index += 1
    test.assertEqual(index, len(values), f"{where}: unexpected unmapped widget values")
    if "widgets_values_named" in node:
        named = node["widgets_values_named"]
        test.assertDictEqual(named, values_by_name, f"{where}: named and positional widget values differ")
        for name, value in values_by_name.items():
            test.assertIs(type(named[name]), type(value), f"{where}.{name}: widget value types differ")


def _check_widget_value(test, name, value, spec, where):
    kind = spec[0]
    options = spec[1] if len(spec) > 1 else {}
    if kind in ("INT", "FLOAT"):
        test.assertTrue(type(value) is int or (kind == "FLOAT" and type(value) is float and math.isfinite(value)),
                        f"{where}: expected a finite {kind}, got {value!r}")
        if "min" in options:
            test.assertGreaterEqual(value, options["min"], f"{where}: {value} < min {options['min']}")
        if "max" in options:
            test.assertLessEqual(value, options["max"], f"{where}: {value} > max {options['max']}")
    elif kind == "STRING":
        test.assertIsInstance(value, str, where)
    elif kind == "BOOLEAN":
        test.assertIsInstance(value, bool, where)
    elif kind == "COMBO" or isinstance(kind, (list, tuple)):
        choices = options["options"] if kind == "COMBO" else kind
        if name in FILENAME_INPUTS:
            # These dropdowns are populated from the user's model folders. Only check the portable filename.
            test.assertIsInstance(value, str, where)
            test.assertTrue(value and value == value.strip() and "/" not in value and "\\" not in value, where)
        else:
            if isinstance(choices, type) and issubclass(choices, Enum):
                choices = [choice.value for choice in choices]
            test.assertIn(value, choices, where)
    else:
        test.fail(f"{where}: {kind} is not a supported literal widget type")


def check_workflow_widgets(test, input_types, *, moss_only=False):
    paths = sorted(WORKFLOW_DIR.rglob("*.json"))
    test.assertTrue(paths, f"no workflow JSON under {WORKFLOW_DIR}")
    schemas = {}
    for path in paths:
        workflow = load_workflow(path)
        is_api = path.name.endswith(".api.json")
        nodes = workflow.items() if is_api else ((node["id"], node) for node in workflow["nodes"])
        for node_id, node in nodes:
            class_type = node["class_type" if is_api else "type"]
            if moss_only and not class_type.startswith("MOSS"):
                continue
            where = f"{path.name}: {class_type}({node_id})"
            with test.subTest(workflow=path.name, node=node_id, class_type=class_type):
                if not is_api and class_type == "MarkdownNote":
                    # Canvas-only text, without a backend schema.
                    values = node["widgets_values"]
                    test.assertEqual(len(values), 1, where)
                    test.assertIsInstance(values[0], str, where)
                    if "widgets_values_named" in node:
                        test.assertDictEqual(node["widgets_values_named"], {"text": values[0]}, where)
                    continue
                if class_type not in schemas:
                    schemas[class_type] = input_types(class_type)
                schema = schemas[class_type]
                if is_api:
                    widgets = ((name, value) for name, value in node["inputs"].items() if not is_link(value))
                else:
                    widgets = _canvas_widgets(test, node, schema, where)
                for name, value in widgets:
                    label = f"{where}.{name}"
                    test.assertIn(name, schema, label)
                    _check_widget_value(test, name, value, schema[name], label)


class WorkflowSchemaTest(unittest.TestCase):
    def test_every_workflow_uses_valid_moss_widget_values(self):
        schemas = _moss_input_types()
        check_workflow_widgets(self, schemas.__getitem__, moss_only=True)


class ApiWorkflowFilesTest(unittest.TestCase):
    """Every workflows/*.api.json, including the ones added later."""

    @classmethod
    def setUpClass(cls):
        cls.files = API_FILES
        cls.workflows = {path.name: load_workflow(path) for path in cls.files}

    def test_the_directory_holds_workflows(self):
        # An empty glob would make every test below pass without reading anything.
        self.assertTrue(self.files, f"no *.api.json under {WORKFLOW_DIR}")
        for path in self.files:
            self.assertGreater(path.stat().st_size, 0, f"{path.name} is empty")

    def test_every_workflow_is_a_non_empty_graph(self):
        for name, workflow in self.workflows.items():
            self.assertIsInstance(workflow, dict, name)
            self.assertTrue(workflow, f"{name} holds no nodes")
            for node_id, node in workflow.items():
                self.assertIsInstance(node_id, str, name)
                self.assertIsInstance(node, dict, f"{name}: node {node_id}")

    def test_every_node_declares_a_class_type_and_inputs(self):
        for name, workflow in self.workflows.items():
            for node_id, node in workflow.items():
                self.assertIsInstance(node.get("class_type"), str, f"{name}: node {node_id}")
                self.assertTrue(node["class_type"], f"{name}: node {node_id} has an empty class_type")
                self.assertIsInstance(node.get("inputs"), dict, f"{name}: node {node_id}")
                if "_meta" in node:
                    self.assertIsInstance(node["_meta"].get("title"), str, f"{name}: node {node_id} _meta.title")

    def test_every_link_points_at_an_existing_node(self):
        for name, workflow in self.workflows.items():
            for node_id, node in workflow.items():
                for input_name, value in node["inputs"].items():
                    if not is_link(value):
                        continue
                    self.assertIn(value[0], workflow,
                                  f"{name}: {node['class_type']}({node_id}).{input_name} links to missing node {value[0]}")
                    self.assertGreaterEqual(value[1], 0,
                                            f"{name}: {node['class_type']}({node_id}).{input_name} has a negative output slot")

    def test_every_node_reaches_a_sink(self):
        # A node that no SaveImage or PreviewImage reaches is dead weight in a file someone downloads to run.
        for name, workflow in self.workflows.items():
            sinks = [node_id for node_id, node in workflow.items()
                     if node["class_type"] in ("SaveImage", "PreviewImage")]
            self.assertTrue(sinks, f"{name} has no SaveImage or PreviewImage")
            reached, stack = set(), list(sinks)
            while stack:
                node_id = stack.pop()
                if node_id in reached:
                    continue
                reached.add(node_id)
                stack.extend(value[0] for value in workflow[node_id]["inputs"].values() if is_link(value))
            self.assertEqual(sorted(set(workflow) - reached), [], f"{name} holds nodes no output uses")

    def test_no_absolute_paths(self):
        for name, workflow in self.workflows.items():
            for where, text in strings_of(workflow):
                for pattern, label in ABSOLUTE_PATHS:
                    self.assertIsNone(pattern.search(text), f"{name}: {label} at {'.'.join(map(str, where))}: {text!r}")

    def test_no_private_markers(self):
        for name, workflow in self.workflows.items():
            for where, text in strings_of(workflow):
                for pattern, label in PRIVATE_MARKERS:
                    self.assertIsNone(pattern.search(text), f"{name}: {label} at {'.'.join(map(str, where))}: {text!r}")

    def test_no_path_separator_outside_prompt_text(self):
        for name, workflow in self.workflows.items():
            for node_id, node in workflow.items():
                for input_name, value in node["inputs"].items():
                    if not isinstance(value, str) or input_name in PROMPT_INPUTS:
                        continue
                    self.assertNotIn("/", value, f"{name}: {node['class_type']}({node_id}).{input_name} holds a path")
                    self.assertNotIn("\\", value, f"{name}: {node['class_type']}({node_id}).{input_name} holds a path")
                for where, text in strings_of(node.get("_meta", {})):
                    self.assertNotIn("/", text, f"{name}: {node['class_type']}({node_id}) _meta {where} holds a path")
                    self.assertNotIn("\\", text, f"{name}: {node['class_type']}({node_id}) _meta {where} holds a path")

    def test_loader_filenames_are_bare_file_names(self):
        for name, workflow in self.workflows.items():
            for node_id, node in workflow.items():
                for input_name in FILENAME_INPUTS:
                    value = node["inputs"].get(input_name)
                    if value is None:
                        continue
                    self.assertIsInstance(value, str, f"{name}: {node['class_type']}({node_id}).{input_name}")
                    self.assertEqual(value, value.strip(), f"{name}: {input_name} has surrounding space: {value!r}")
                    self.assertEqual(pathlib.PurePath(value).name, value,
                                     f"{name}: {input_name} is a path, not a file name: {value!r}")

    def test_moss_presets_come_from_plan(self):
        for name, workflow in self.workflows.items():
            for node_id, node in nodes_of(workflow, "MOSSImageAccelerate").items():
                preset = node["inputs"].get("preset")
                self.assertIsInstance(preset, str, f"{name}: {node_id} has no preset")
                self.assertIn(preset, plan.PRESET_NAMES,
                              f"{name}: {node_id} preset {preset!r} is not one of {list(plan.PRESET_NAMES)}")
                # These two take their settings from the node's inputs; every other preset is in the table.
                typed = {"custom": ("warmup", "pattern", "skip_mode", "cache_space"),
                         "exact": ("pattern", "skip_mode", "cache_space")}
                if preset not in typed:
                    self.assertIn(preset, plan.PRESETS, f"{name}: {node_id} preset {preset!r} has no settings")
                for input_name in typed.get(preset, ()):
                    self.assertIn(input_name, node["inputs"], f"{name}: {node_id} {preset} preset lacks {input_name}")

    def test_only_known_moss_nodes(self):
        for name, workflow in self.workflows.items():
            for node_id, node in workflow.items():
                class_type = node["class_type"]
                if not class_type.startswith("MOSS"):
                    continue
                self.assertIn(class_type, MOSS_NODE_IDS, f"{name}: node {node_id} names unknown MOSS node {class_type!r}")


class Tcfg20WorkflowTest(unittest.TestCase):
    """workflows/moss_base_tcfg20.api.json: the 20-step truncated-CFG Base recipe."""

    @classmethod
    def setUpClass(cls):
        cls.name = "moss_base_tcfg20.api.json"
        cls.workflow = load_workflow(WORKFLOW_DIR / cls.name)

    def test_it_ships(self):
        self.assertTrue((WORKFLOW_DIR / self.name).is_file())

    def test_stack_is_the_documented_one(self):
        self.assertEqual(
            {node["class_type"] for node in self.workflow.values()},
            {
                "UNETLoader",
                "ModelSamplingAuraFlow",
                "SkipLayerGuidanceDiTSimple",
                "CLIPLoader",
                "VAELoader",
                "CLIPTextEncode",
                "EmptyFlux2LatentImage",
                "MOSSImageAccelerate",
                "KSampler",
                "VAEDecode",
                "SaveImage",
            },
            self.name,
        )

    def test_model_files(self):
        _, unet = single_node(self.workflow, "UNETLoader", self.name)
        _, clip = single_node(self.workflow, "CLIPLoader", self.name)
        _, vae = single_node(self.workflow, "VAELoader", self.name)
        self.assertEqual(unet["inputs"]["unet_name"], "moss_image_base_int8_convrot.safetensors")
        self.assertEqual(clip["inputs"]["clip_name"], "qwen3.5_9b_int8_convrot.safetensors")
        self.assertEqual(vae["inputs"]["vae_name"], "flux2-vae_small.safetensors")

    def test_flow_shift_and_slg_block_22(self):
        _, aura = single_node(self.workflow, "ModelSamplingAuraFlow", self.name)
        self.assertEqual(aura["inputs"]["shift"], 5.0)
        self.assertEqual(aura["inputs"]["sampling"], "flow")
        _, slg = single_node(self.workflow, "SkipLayerGuidanceDiTSimple", self.name)
        self.assertEqual(slg["inputs"]["double_layers"], "")
        self.assertEqual(slg["inputs"]["single_layers"], "22")
        self.assertEqual(slg["inputs"]["start_percent"], 0.0)
        self.assertEqual(slg["inputs"]["end_percent"], 1.0)

    def test_model_path_runs_through_slg_then_accelerate(self):
        self.assertEqual(source_of(self.workflow, "ModelSamplingAuraFlow", "model", self.name), "UNETLoader")
        self.assertEqual(source_of(self.workflow, "SkipLayerGuidanceDiTSimple", "model", self.name),
                         "ModelSamplingAuraFlow")
        self.assertEqual(source_of(self.workflow, "MOSSImageAccelerate", "model", self.name),
                         "SkipLayerGuidanceDiTSimple")
        self.assertEqual(source_of(self.workflow, "KSampler", "model", self.name), "MOSSImageAccelerate")
        self.assertEqual(source_of(self.workflow, "VAEDecode", "samples", self.name), "KSampler")
        self.assertEqual(source_of(self.workflow, "SaveImage", "images", self.name), "VAEDecode")

    def test_accelerate_uses_the_tcfg_20_preset(self):
        _, accelerate = single_node(self.workflow, "MOSSImageAccelerate", self.name)
        self.assertEqual(accelerate["inputs"]["preset"], "tcfg_20")
        self.assertEqual(accelerate["inputs"]["warmup"], plan.PRESETS["tcfg_20"].warmup)

    def test_sampling_parameters(self):
        _, sampler = single_node(self.workflow, "KSampler", self.name)
        self.assertEqual(sampler["inputs"]["steps"], 20)
        self.assertEqual(sampler["inputs"]["cfg"], 3.0)
        self.assertEqual(sampler["inputs"]["sampler_name"], "euler")
        self.assertEqual(sampler["inputs"]["scheduler"], "simple")
        self.assertEqual(sampler["inputs"]["denoise"], 1.0)
        self.assertIsInstance(sampler["inputs"]["seed"], int)

    def test_tcfg_20_holds_at_the_shipped_step_count(self):
        # Below min_steps the preset falls back to `fast`; the point of this file is that it does not.
        settings = plan.PRESETS["tcfg_20"]
        _, sampler = single_node(self.workflow, "KSampler", self.name)
        steps = sampler["inputs"]["steps"]
        self.assertGreaterEqual(steps, settings.min_steps, f"{self.name} would fall back to fast at {steps} steps")
        scheduled = plan.plan_steps(steps, settings)
        self.assertEqual(len(scheduled), steps)
        self.assertEqual(sum(action is plan.Action.FULL for action in scheduled), 13)
        self.assertEqual(sum(action is plan.Action.UNGUIDED for action in scheduled), 7)
        self.assertEqual(plan.forward_count(scheduled), 33)


class Ab2WorkflowTest(unittest.TestCase):
    """workflows/moss_base_ab2_24nfe.api.json: tcfg_15 + pinned TCFG sigmas + restarted AB2 in SamplerCustomAdvanced."""

    @classmethod
    def setUpClass(cls):
        cls.name = "moss_base_ab2_24nfe.api.json"
        cls.workflow = load_workflow(WORKFLOW_DIR / cls.name)

    def test_it_ships(self):
        self.assertTrue((WORKFLOW_DIR / self.name).is_file())

    def test_stack_is_the_documented_one(self):
        self.assertEqual(
            {node["class_type"] for node in self.workflow.values()},
            {
                "UNETLoader",
                "ModelSamplingAuraFlow",
                "SkipLayerGuidanceDiTSimple",
                "CLIPLoader",
                "VAELoader",
                "CLIPTextEncode",
                "EmptyFlux2LatentImage",
                "MOSSImageAccelerate",
                "CFGGuider",
                "RandomNoise",
                "MOSSPinnedTCFGScheduler",
                "MOSSRestartedAB2Sampler",
                "SamplerCustomAdvanced",
                "VAEDecode",
                "SaveImage",
            },
            self.name,
        )

    def test_model_files(self):
        _, unet = single_node(self.workflow, "UNETLoader", self.name)
        _, clip = single_node(self.workflow, "CLIPLoader", self.name)
        _, vae = single_node(self.workflow, "VAELoader", self.name)
        self.assertEqual(unet["inputs"]["unet_name"], "moss_image_base_int8_convrot.safetensors")
        self.assertEqual(clip["inputs"]["clip_name"], "qwen3.5_9b_int8_convrot.safetensors")
        self.assertEqual(vae["inputs"]["vae_name"], "flux2-vae_small.safetensors")

    def test_flow_shift_and_slg_block_22(self):
        _, aura = single_node(self.workflow, "ModelSamplingAuraFlow", self.name)
        self.assertEqual(aura["inputs"]["shift"], 5.0)
        _, slg = single_node(self.workflow, "SkipLayerGuidanceDiTSimple", self.name)
        self.assertEqual(slg["inputs"]["double_layers"], "")
        self.assertEqual(slg["inputs"]["single_layers"], "22")
        self.assertEqual(slg["inputs"]["start_percent"], 0.0)
        self.assertEqual(slg["inputs"]["end_percent"], 1.0)

    def test_accelerate_sits_below_the_guider(self):
        # tcfg_15 plans on the model calls of the model it patches: the guider has to ask the accelerated model.
        self.assertEqual(source_of(self.workflow, "SkipLayerGuidanceDiTSimple", "model", self.name),
                         "ModelSamplingAuraFlow")
        self.assertEqual(source_of(self.workflow, "MOSSImageAccelerate", "model", self.name),
                         "SkipLayerGuidanceDiTSimple")
        self.assertEqual(source_of(self.workflow, "CFGGuider", "model", self.name), "MOSSImageAccelerate")
        _, accelerate = single_node(self.workflow, "MOSSImageAccelerate", self.name)
        self.assertEqual(accelerate["inputs"]["preset"], "tcfg_15")

    def test_cfg_guider_carries_cfg_3_0(self):
        _, guider = single_node(self.workflow, "CFGGuider", self.name)
        self.assertEqual(guider["inputs"]["cfg"], 3.0)
        self.assertEqual(source_of(self.workflow, "CFGGuider", "positive", self.name), "CLIPTextEncode")
        self.assertEqual(source_of(self.workflow, "CFGGuider", "negative", self.name), "CLIPTextEncode")

    def test_sampler_custom_advanced_is_wired_from_the_moss_nodes(self):
        for input_name, class_type in (
            ("noise", "RandomNoise"),
            ("guider", "CFGGuider"),
            ("sampler", "MOSSRestartedAB2Sampler"),
            ("sigmas", "MOSSPinnedTCFGScheduler"),
            ("latent_image", "EmptyFlux2LatentImage"),
        ):
            self.assertEqual(source_of(self.workflow, "SamplerCustomAdvanced", input_name, self.name), class_type)
        self.assertEqual(source_of(self.workflow, "VAEDecode", "samples", self.name), "SamplerCustomAdvanced")
        self.assertEqual(source_of(self.workflow, "SaveImage", "images", self.name), "VAEDecode")

    def test_pinned_scheduler_parameters(self):
        _, scheduler = single_node(self.workflow, "MOSSPinnedTCFGScheduler", self.name)
        self.assertEqual(scheduler["inputs"]["steps"], 15)
        self.assertEqual(scheduler["inputs"]["guided_steps"], 9)
        self.assertAlmostEqual(scheduler["inputs"]["cutoff_sigma"], 0.701, places=6)
        self.assertEqual(scheduler["inputs"]["shift"], 5.0)

    def test_pinned_schedule_pins_the_cutoff_on_the_guided_step(self):
        _, scheduler = single_node(self.workflow, "MOSSPinnedTCFGScheduler", self.name)
        inputs = scheduler["inputs"]
        sigmas = plan.pinned_tcfg_sigmas(steps=inputs["steps"], guided_steps=inputs["guided_steps"],
                                         cutoff_sigma=inputs["cutoff_sigma"], shift=inputs["shift"])
        self.assertEqual(len(sigmas), inputs["steps"] + 1)
        self.assertAlmostEqual(sigmas[inputs["guided_steps"]], inputs["cutoff_sigma"], places=9)
        # The sampler restarts where sigma stops being above the cutoff, so that count is the guided one.
        self.assertEqual(sum(1 for value in sigmas[:-1] if value > inputs["cutoff_sigma"]), inputs["guided_steps"])
        self.assertEqual(sigmas[0], 1.0)
        self.assertEqual(sigmas[-1], 0.0)
        self.assertEqual(list(sigmas), sorted(sigmas, reverse=True))

    def test_restarted_ab2_parameters(self):
        _, sampler = single_node(self.workflow, "MOSSRestartedAB2Sampler", self.name)
        self.assertAlmostEqual(sampler["inputs"]["cfg_cutoff_sigma"], 0.701, places=6)
        self.assertAlmostEqual(sampler["inputs"]["ratio_cap"], 0.50, places=6)
        # The sampler reinstates history to Euler at the cutoff; a bound is only applied between 0 and 1.
        self.assertGreaterEqual(sampler["inputs"]["ratio_cap"], 0.0)
        self.assertLessEqual(sampler["inputs"]["ratio_cap"], 1.0)

    def test_the_two_moss_nodes_share_one_cutoff(self):
        _, sampler = single_node(self.workflow, "MOSSRestartedAB2Sampler", self.name)
        _, scheduler = single_node(self.workflow, "MOSSPinnedTCFGScheduler", self.name)
        self.assertAlmostEqual(sampler["inputs"]["cfg_cutoff_sigma"], scheduler["inputs"]["cutoff_sigma"], places=9)

    def test_tcfg_15_holds_at_the_shipped_step_count(self):
        settings = plan.PRESETS["tcfg_15"]
        _, sampler = single_node(self.workflow, "MOSSPinnedTCFGScheduler", self.name)
        steps = sampler["inputs"]["steps"]
        self.assertGreaterEqual(steps, settings.min_steps, f"{self.name} would fall back to fast at {steps} steps")
        scheduled = plan.plan_steps(steps, settings)
        self.assertEqual(len(scheduled), steps)
        self.assertEqual(sum(action is plan.Action.FULL for action in scheduled), 9)
        self.assertEqual(sum(action is plan.Action.UNGUIDED for action in scheduled), 6)
        self.assertEqual(plan.forward_count(scheduled), 24)


class Ab220NfeWorkflowTest(unittest.TestCase):
    """The 20-NFE (~5.0x eager, ~11.4x compiled) front-anchored CFG-reuse Base workflow."""

    name = "moss_base_ab2_20nfe.api.json"

    @classmethod
    def setUpClass(cls):
        cls.workflow = json.loads((WORKFLOW_DIR / cls.name).read_text(encoding="utf-8"))

    def test_accelerate_uses_tcfg_15_reuse20_in_v_space(self):
        self.assertEqual(source_of(self.workflow, "MOSSImageAccelerate", "model", self.name),
                         "SkipLayerGuidanceDiTSimple")
        self.assertEqual(source_of(self.workflow, "CFGGuider", "model", self.name), "MOSSImageAccelerate")
        _, accelerate = single_node(self.workflow, "MOSSImageAccelerate", self.name)
        self.assertEqual(accelerate["inputs"]["preset"], "tcfg_15_reuse20")
        self.assertNotIn("warmup", accelerate["inputs"])

    def test_explicit_warmup_inputs_respect_schema_range_and_custom_013_rejected(self):
        lo, hi = plan.WARMUP_RANGE
        for wf_path in sorted(WORKFLOW_DIR.glob("*.api.json")):
            wf = json.loads(wf_path.read_text(encoding="utf-8"))
            for node in wf.values():
                if node.get("class_type") == "MOSSImageAccelerate" and "warmup" in node.get("inputs", {}):
                    w = node["inputs"]["warmup"]
                    self.assertGreaterEqual(w, lo, f"{wf_path.name} warmup {w} < {lo}")
                    self.assertLessEqual(w, hi, f"{wf_path.name} warmup {w} > {hi}")
        with self.assertRaises(ValueError):
            plan.Settings.parse(0.13, "CF", "hold", "v")

    def test_tcfg_15_reuse20_plans_exact_20_forwards(self):
        settings = plan.PRESETS["tcfg_15_reuse20"]
        _, scheduler = single_node(self.workflow, "MOSSPinnedTCFGScheduler", self.name)
        _, sampler = single_node(self.workflow, "MOSSRestartedAB2Sampler", self.name)
        steps = scheduler["inputs"]["steps"]
        self.assertEqual(steps, 15)
        self.assertAlmostEqual(sampler["inputs"]["cfg_cutoff_sigma"], scheduler["inputs"]["cutoff_sigma"], places=9)
        self.assertAlmostEqual(sampler["inputs"]["ratio_cap"], 0.50, places=6)
        scheduled = plan.plan_steps(steps, settings)
        self.assertEqual("".join(a.value for a in scheduled), "FFCFCFCCFNNNNNN")
        self.assertEqual(plan.forward_count(scheduled), 20)


class Ab217NfeWorkflowTest(unittest.TestCase):
    """The 17-NFE (~5.9x) Base workflow: 7 guided and 3 unguided steps on a typed grid, with staged AB2 bounds."""

    stem = "moss_base_ab2_17nfe"

    @classmethod
    def setUpClass(cls):
        cls.workflow = load_workflow(WORKFLOW_DIR / f"{cls.stem}.api.json")
        cls.canvas = load_workflow(WORKFLOW_DIR / f"{cls.stem}.json")

    def inputs(self, class_type):
        return single_node(self.workflow, class_type, self.stem)[1]["inputs"]

    def test_plan_is_7_guided_and_3_unguided_steps(self):
        self.assertEqual(source_of(self.workflow, "MOSSImageAccelerate", "model", self.stem), "SkipLayerGuidanceDiTSimple")
        self.assertEqual(source_of(self.workflow, "CFGGuider", "model", self.stem), "MOSSImageAccelerate")
        self.assertEqual(source_of(self.workflow, "SamplerCustomAdvanced", "sigmas", self.stem), "ManualSigmas")
        accelerate = self.inputs("MOSSImageAccelerate")
        self.assertEqual(accelerate["preset"], "exact")
        settings = plan.Settings.parse_exact(accelerate["pattern"], accelerate["skip_mode"], accelerate["cache_space"])
        sigmas = [float(value) for value in self.inputs("ManualSigmas")["sigmas"].split(",")]
        scheduled = plan.plan_steps(len(sigmas) - 1, settings)
        self.assertEqual("".join(a.value for a in scheduled), "FFFFFFFNNN")
        self.assertEqual(plan.forward_count(scheduled), 17)

    def test_sampler_restarts_where_the_plan_drops_guidance(self):
        sigmas = [float(value) for value in self.inputs("ManualSigmas")["sigmas"].split(",")]
        self.assertEqual((sigmas[0], sigmas[-1]), (1.0, 0.0))
        self.assertTrue(all(a > b for a, b in zip(sigmas, sigmas[1:])), sigmas)
        sampler = self.inputs("MOSSRestartedAB2Sampler")
        guided = self.inputs("MOSSImageAccelerate")["pattern"].count("F")
        self.assertEqual(sum(value > sampler["cfg_cutoff_sigma"] for value in sigmas[:-1]), guided)
        self.assertEqual((sampler["ratio_cap"], sampler["late_ratio_cap"], sampler["tail_ratio_cap"]), (0.25, 1.0, 0.5))

    def test_canvas_carries_the_same_recipe(self):
        nodes = {node["type"]: node for node in self.canvas["nodes"]}
        for class_type in ("MOSSImageAccelerate", "ManualSigmas", "MOSSRestartedAB2Sampler", "CFGGuider",
                           "SkipLayerGuidanceDiTSimple", "ModelSamplingAuraFlow"):
            named = nodes[class_type]["widgets_values_named"]
            self.assertEqual(list(named.values()), nodes[class_type]["widgets_values"], class_type)
            for field, value in self.inputs(class_type).items():
                if not is_link(value):
                    self.assertEqual(named[field], value, f"{class_type}.{field}")


class Guide17NfeWorkflowTest(unittest.TestCase):
    """The Base workflow with the Guide LoRA: 13 steps at CFG 1, four of them raised to a mild CFG, 17 forwards."""

    stem = "moss_base_guide_17nfe"

    @classmethod
    def setUpClass(cls):
        cls.workflow = load_workflow(WORKFLOW_DIR / f"{cls.stem}.api.json")
        cls.canvas = load_workflow(WORKFLOW_DIR / f"{cls.stem}.json")

    def inputs(self, class_type):
        return single_node(self.workflow, class_type, self.stem)[1]["inputs"]

    def test_guidance_is_the_adapter_and_a_cfg_override(self):
        for source, node, field in (("UNETLoader", "LoraLoaderModelOnly", "model"),
                                    ("LoraLoaderModelOnly", "ModelSamplingAuraFlow", "model"),
                                    ("ModelSamplingAuraFlow", "SkipLayerGuidanceDiTSimple", "model"),
                                    ("SkipLayerGuidanceDiTSimple", "CFGOverride", "model"),
                                    ("CFGOverride", "CFGGuider", "model"),
                                    ("CFGGuider", "SamplerCustomAdvanced", "guider"),
                                    ("ManualSigmas", "SamplerCustomAdvanced", "sigmas"),
                                    ("MOSSRestartedAB2Sampler", "SamplerCustomAdvanced", "sampler")):
            self.assertEqual(source_of(self.workflow, node, field, self.stem), source, f"{node}.{field}")
        adapter = self.inputs("LoraLoaderModelOnly")
        self.assertEqual((adapter["lora_name"], adapter["strength_model"]), ("moss_base_guide_r32.safetensors", 1.0))
        self.assertEqual(self.inputs("UNETLoader")["unet_name"],
                         "moss_image_base_int8_convrot.safetensors")
        self.assertEqual(self.inputs("ModelSamplingAuraFlow")["shift"], 5.0)
        self.assertEqual(self.inputs("CFGGuider")["cfg"], 1.0)
        self.assertEqual(self.inputs("CFGOverride")["cfg"], 1.45)
        slg = self.inputs("SkipLayerGuidanceDiTSimple")
        self.assertEqual((slg["double_layers"], slg["single_layers"], slg["start_percent"], slg["end_percent"]),
                         ("", "22", 0.0, 1.0))
        self.assertEqual(nodes_of(self.workflow, "MOSSImageAccelerate"), {})

    def test_the_override_window_guides_four_steps_for_17_forwards(self):
        shift = self.inputs("ModelSamplingAuraFlow")["shift"]

        def sigma_at(percent):
            t = 1.0 - percent
            return shift * t / (1.0 + (shift - 1.0) * t)

        override = self.inputs("CFGOverride")
        high, low = sigma_at(override["start_percent"]), sigma_at(override["end_percent"])
        starts = [float(value) for value in self.inputs("ManualSigmas")["sigmas"].split(",")][:-1]
        guided = [sigma for sigma in starts if low <= sigma <= high]
        self.assertEqual(guided, [0.98, 0.968, 0.95, 0.925])
        self.assertEqual(len(starts) + len(guided), 17)

    def test_13_steps_without_a_restart(self):
        sigmas = [float(value) for value in self.inputs("ManualSigmas")["sigmas"].split(",")]
        self.assertEqual(len(sigmas), 14)
        self.assertEqual((sigmas[0], sigmas[-1]), (1.0, 0.0))
        self.assertTrue(all(a > b for a, b in zip(sigmas, sigmas[1:])), sigmas)
        sampler = self.inputs("MOSSRestartedAB2Sampler")
        self.assertEqual((sampler["cfg_cutoff_sigma"], sampler["ratio_cap"], sampler["late_ratio_cap"]), (0.0, 1.0, 1.0))

    def test_two_style_adapters_follow_the_guidance_adapter_and_ship_bypassed(self):
        nodes = {node["id"]: node for node in self.canvas["nodes"]}
        links = {link[0]: link for link in self.canvas["links"]}
        node = next(node for node in nodes.values() if node["type"] == "ModelSamplingAuraFlow")
        chain = []
        while node["type"] != "UNETLoader":
            node = nodes[links[node["inputs"][0]["link"]][1]]
            chain.append((node["type"], node["mode"]))
        self.assertEqual(chain, [("LoraLoaderModelOnly", 4), ("LoraLoaderModelOnly", 4),
                                 ("LoraLoaderModelOnly", 0), ("UNETLoader", 0)])

    def test_canvas_queues_the_api_graph(self):
        nodes = {node["id"]: node for node in self.canvas["nodes"]}
        links = {link[0]: link for link in self.canvas["links"]}

        def source(link_id):
            node_id, slot = links[link_id][1:3]
            if nodes[node_id]["mode"] == 4:
                return source(nodes[node_id]["inputs"][0]["link"])
            return [str(node_id), slot]

        queued = {}
        for node_id, node in nodes.items():
            if node["type"] == "MarkdownNote" or node["mode"] == 4:
                continue
            named = node.get("widgets_values_named", {})
            queued[str(node_id)] = (node["type"], {
                slot["name"]: named[slot["name"]] if "widget" in slot else source(slot["link"]) for slot in node["inputs"]})
        self.assertEqual(queued, {key: (node["class_type"], node["inputs"]) for key, node in self.workflow.items()})


class Ab219NfeWorkflowTest(unittest.TestCase):
    """The 19-NFE (~5.3x eager) front-anchored CFG-reuse Base workflow."""

    name = "moss_base_ab2_19nfe.api.json"

    @classmethod
    def setUpClass(cls):
        cls.workflow = json.loads((WORKFLOW_DIR / cls.name).read_text(encoding="utf-8"))

    def test_accelerate_uses_tcfg_15_reuse19_in_v_space(self):
        self.assertEqual(source_of(self.workflow, "MOSSImageAccelerate", "model", self.name),
                         "SkipLayerGuidanceDiTSimple")
        self.assertEqual(source_of(self.workflow, "CFGGuider", "model", self.name), "MOSSImageAccelerate")
        _, accelerate = single_node(self.workflow, "MOSSImageAccelerate", self.name)
        self.assertEqual(accelerate["inputs"]["preset"], "tcfg_15_reuse19")
        self.assertNotIn("warmup", accelerate["inputs"])

    def test_tcfg_15_reuse19_plans_exact_19_forwards(self):
        settings = plan.PRESETS["tcfg_15_reuse19"]
        _, scheduler = single_node(self.workflow, "MOSSPinnedTCFGScheduler", self.name)
        _, sampler = single_node(self.workflow, "MOSSRestartedAB2Sampler", self.name)
        steps = scheduler["inputs"]["steps"]
        self.assertEqual(steps, 15)
        self.assertAlmostEqual(sampler["inputs"]["cfg_cutoff_sigma"], scheduler["inputs"]["cutoff_sigma"], places=9)
        self.assertAlmostEqual(sampler["inputs"]["ratio_cap"], 0.50, places=6)
        scheduled = plan.plan_steps(steps, settings)
        self.assertEqual("".join(a.value for a in scheduled), "FFCFCCFCCNNNNNN")
        self.assertEqual(plan.forward_count(scheduled), 19)


class CanvasWorkflowFilesTest(unittest.TestCase):
    """Verify all bundled ComfyUI Canvas UI (*.json, excluding *.api.json) workflows."""

    NEW_CANVAS_FILES = (
        "moss_base_tcfg20.json",
        "moss_base_ab2_24nfe.json",
        "moss_base_ab2_20nfe.json",
        "moss_base_ab2_17nfe.json",
        "moss_base_guide_17nfe.json",
        "moss_base_quant_lora_ab2_24nfe.json",
    )

    @classmethod
    def setUpClass(cls):
        cls.files = sorted(p for p in WORKFLOW_DIR.glob("*.json") if not p.name.endswith(".api.json"))
        cls.workflows = {p.name: load_workflow(p) for p in cls.files}

    def test_v2_canvas_workflows_ship(self):
        for name in self.NEW_CANVAS_FILES:
            self.assertIn(name, self.workflows, f"missing canvas workflow {name}")

    def test_canvas_graph_links_and_privacy_are_clean(self):
        for name, wf in self.workflows.items():
            self.assertIsInstance(wf.get("nodes"), list, name)
            self.assertIsInstance(wf.get("links"), list, name)
            by_id = {n["id"]: n for n in wf["nodes"]}
            self.assertEqual(len(by_id), len(wf["nodes"]), f"{name}: duplicate node ids")
            for node in wf["nodes"]:
                ntype = node["type"]
                if ntype.startswith("MOSS"):
                    self.assertIn(ntype, MOSS_NODE_IDS, f"{name}: unknown MOSS node {ntype!r}")
                named = node.get("widgets_values_named", {})
                for field in FILENAME_INPUTS:
                    if field in named:
                        val = named[field]
                        self.assertEqual(pathlib.PurePath(val).name, val, f"{name}: {field}={val!r}")
            for link in wf["links"]:
                lid, src_id, src_slot, dst_id, dst_slot, _ = link
                self.assertIn(src_id, by_id, f"{name}: link {lid} missing src {src_id}")
                self.assertIn(dst_id, by_id, f"{name}: link {lid} missing dst {dst_id}")
                self.assertIn(lid, by_id[src_id]["outputs"][src_slot]["links"], f"{name}: link {lid} not on src")
                self.assertEqual(by_id[dst_id]["inputs"][dst_slot]["link"], lid, f"{name}: link {lid} not on dst")
            for where, text in strings_of(wf):
                for pattern, label in ABSOLUTE_PATHS + PRIVATE_MARKERS:
                    self.assertIsNone(pattern.search(text), f"{name}: {label} at {where}: {text!r}")

    def test_v2_canvas_presets_and_nodes_match_spec(self):
        expected = {
            "moss_base_tcfg20.json": ("tcfg_20", {"CLIPLoader", "MOSSImageAccelerate", "KSampler"}),
            "moss_base_ab2_24nfe.json": (
                "tcfg_15",
                {"CLIPLoader", "MOSSImageAccelerate", "MOSSPinnedTCFGScheduler", "MOSSRestartedAB2Sampler", "SamplerCustomAdvanced"},
            ),
            "moss_base_ab2_20nfe.json": (
                "tcfg_15_reuse20",
                {"CLIPLoader", "MOSSImageAccelerate", "MOSSPinnedTCFGScheduler", "MOSSRestartedAB2Sampler", "SamplerCustomAdvanced"},
            ),
            "moss_base_ab2_17nfe.json": (
                "exact",
                {"CLIPLoader", "MOSSImageAccelerate", "ManualSigmas", "MOSSRestartedAB2Sampler", "SamplerCustomAdvanced"},
            ),
            "moss_base_quant_lora_ab2_24nfe.json": (
                "tcfg_15",
                {
                    "CLIPLoader",
                    "MOSSQuantLoRADelivery",
                    "MOSSImageAccelerate",
                    "MOSSPinnedTCFGScheduler",
                    "MOSSRestartedAB2Sampler",
                    "SamplerCustomAdvanced",
                },
            ),
        }
        lo, hi = plan.WARMUP_RANGE
        for name, (preset, required_types) in expected.items():
            wf = self.workflows[name]
            types_present = {n["type"] for n in wf["nodes"]}
            self.assertTrue(required_types <= types_present, f"{name}: missing {required_types - types_present}")
            accel = next(n for n in wf["nodes"] if n["type"] == "MOSSImageAccelerate")
            named = accel["widgets_values_named"]
            self.assertEqual(named["preset"], preset, name)
            self.assertGreaterEqual(named["warmup"], lo, name)
            self.assertLessEqual(named["warmup"], hi, name)
            if "MOSSPinnedTCFGScheduler" in types_present:
                sched = next(n for n in wf["nodes"] if n["type"] == "MOSSPinnedTCFGScheduler")["widgets_values_named"]
                samp = next(n for n in wf["nodes"] if n["type"] == "MOSSRestartedAB2Sampler")["widgets_values_named"]
                self.assertAlmostEqual(sched["cutoff_sigma"], samp["cfg_cutoff_sigma"], places=9, msg=name)
            if name == "moss_base_quant_lora_ab2_24nfe.json":
                qlora = next(n for n in wf["nodes"] if n["type"] == "MOSSQuantLoRADelivery")["widgets_values_named"]
                self.assertEqual(qlora["mode"], "packed_bf16")
                self.assertEqual((qlora["style"], qlora["speed"], qlora["character"]), ("(none)", "(none)", "(none)"))


class BaseReferenceAndTurboTest(unittest.TestCase):
    def test_base_canvases_load_style_loras_with_the_built_in_node_and_ship_them_bypassed(self):
        for stem in ("moss_base_tcfg20", "moss_base_ab2_20nfe", "moss_base_ab2_17nfe"):
            canvas = load_workflow(WORKFLOW_DIR / f"{stem}.json")
            nodes = {n["id"]: n for n in canvas["nodes"]}
            links = {link[0]: link for link in canvas["links"]}
            node = next(n for n in nodes.values() if n["type"] == "ModelSamplingAuraFlow")
            chain = []
            while node["type"] != "UNETLoader":
                link = links[node["inputs"][0]["link"]]
                self.assertEqual(link[3], node["id"], stem)
                node = nodes[link[1]]
                self.assertIn(link[0], node["outputs"][link[2]]["links"], stem)
                chain.append((node["type"], node["mode"]))
            self.assertEqual(chain, [("LoraLoaderModelOnly", 4), ("LoraLoaderModelOnly", 4), ("UNETLoader", 0)], stem)
            self.assertNotIn("MOSSQuantLoRADelivery", {n["type"] for n in nodes.values()}, stem)

    def test_only_tcfg20_is_the_training_free_reference(self):
        for stem, label in (("moss_base_tcfg20", "Training-free reference"),
                            ("moss_base_ab2_20nfe", "Speed comparison")):
            api = load_workflow(WORKFLOW_DIR / f"{stem}.api.json")
            canvas = load_workflow(WORKFLOW_DIR / f"{stem}.json")
            nodes = {n["type"]: n for n in canvas["nodes"]}
            title = single_node(api, "MOSSImageAccelerate")[1]["_meta"]["title"]
            self.assertTrue(title.startswith(label), title)
            self.assertEqual(nodes["MOSSImageAccelerate"]["title"], title)

    def test_v13_canvas_and_api_use_the_same_positive_only_eight_step_grid(self):
        stem = "moss_base_turbo_v13_8nfe"
        api = load_workflow(WORKFLOW_DIR / f"{stem}.api.json")
        canvas = load_workflow(WORKFLOW_DIR / f"{stem}.json")
        for n in canvas["nodes"]:
            if n["type"] == "MarkdownNote":
                continue
            node = api[str(n["id"])]
            self.assertEqual(n["type"], node["class_type"])
            for name, value in node["inputs"].items():
                if is_link(value):
                    link = next(i for i in n["inputs"] if i["name"] == name)["link"]
                    wire = next(w for w in canvas["links"] if w[0] == link)
                    self.assertEqual([str(wire[1]), wire[2]], value)
                else:
                    self.assertEqual(n["widgets_values_named"][name], value)
        self.assertEqual(len(nodes_of(api, "CLIPTextEncode")), 1)
        self.assertEqual(source_of(api, "SamplerCustomAdvanced", "guider"), "BasicGuider")
        self.assertEqual(source_of(api, "BasicGuider", "model"), "ModelSamplingAuraFlow")
        self.assertEqual(source_of(api, "ModelSamplingAuraFlow", "model"), "MOSSQuantLoRADelivery")
        self.assertEqual(single_node(api, "MOSSQuantLoRADelivery")[1]["inputs"]["speed"], "(none)")
        self.assertEqual(single_node(api, "UNETLoader")[1]["inputs"]["unet_name"],
                         "moss_base_turbo_v13_int8_convrot.safetensors")
        self.assertEqual(single_node(api, "KSamplerSelect")[1]["inputs"]["sampler_name"], "euler")
        schedule = single_node(api, "MOSSTailDenseScheduler")[1]["inputs"]
        self.assertEqual(schedule, {"steps": 8, "shift": 5.0, "tail_power": 1.4, "mode": "tail_dense"})
        self.assertEqual(tuple(round(x, 6) for x in plan.tail_dense_sigmas(8, 5, 1.4)),
                         (1.0, 0.960380, 0.909586, 0.843099, 0.753180, 0.628728, 0.456853, 0.222039, 0.0))


class TurboWorkflowTest(unittest.TestCase):
    """Verify bundled MOSS-Image-Base Turbo v1 (10-NFE BasicGuider + tail-dense) API and canvas workflows."""

    CASES = (
        ("moss_base_turbo_10nfe", "moss_base_turbo_v1_int8_convrot.safetensors", "(none)"),
        ("moss_base_turbo_lora_10nfe", "moss_image_base_int8_convrot.safetensors", "moss_base_turbo_v1_split_qkv.safetensors"),
    )

    def test_api_workflows_ship_and_match_10nfe_turbo_spec(self):
        expected_types = {
            "UNETLoader",
            "MOSSQuantLoRADelivery",
            "ModelSamplingAuraFlow",
            "CLIPLoader",
            "VAELoader",
            "CLIPTextEncode",
            "EmptyFlux2LatentImage",
            "BasicGuider",
            "RandomNoise",
            "MOSSTailDenseScheduler",
            "KSamplerSelect",
            "SamplerCustomAdvanced",
            "VAEDecode",
            "SaveImage",
        }
        for stem, unet_name, speed in self.CASES:
            name = f"{stem}.api.json"
            wf = load_workflow(WORKFLOW_DIR / name)
            self.assertEqual({node["class_type"] for node in wf.values()}, expected_types, name)
            self.assertEqual(len(nodes_of(wf, "CLIPTextEncode")), 1, name)
            _, unet = single_node(wf, "UNETLoader", name)
            self.assertEqual(unet["inputs"]["unet_name"], unet_name, name)
            _, qlora = single_node(wf, "MOSSQuantLoRADelivery", name)
            self.assertEqual(qlora["inputs"]["mode"], "packed_bf16", name)
            self.assertEqual((qlora["inputs"]["style"], qlora["inputs"]["speed"], qlora["inputs"]["character"]), ("(none)", speed, "(none)"), name)
            _, aura = single_node(wf, "ModelSamplingAuraFlow", name)
            self.assertEqual(aura["inputs"]["shift"], 5.0, name)
            self.assertEqual(aura["inputs"]["sampling"], "flow", name)
            _, sched = single_node(wf, "MOSSTailDenseScheduler", name)
            self.assertEqual(sched["inputs"]["steps"], 10, name)
            self.assertEqual(sched["inputs"]["shift"], 5.0, name)
            self.assertEqual(sched["inputs"]["tail_power"], 1.4, name)
            _, samp = single_node(wf, "KSamplerSelect", name)
            self.assertEqual(samp["inputs"]["sampler_name"], "euler", name)
            self.assertEqual(source_of(wf, "MOSSQuantLoRADelivery", "model", name), "UNETLoader")
            self.assertEqual(source_of(wf, "ModelSamplingAuraFlow", "model", name), "MOSSQuantLoRADelivery")
            self.assertEqual(source_of(wf, "BasicGuider", "model", name), "ModelSamplingAuraFlow")
            self.assertEqual(source_of(wf, "BasicGuider", "conditioning", name), "CLIPTextEncode")
            self.assertEqual(source_of(wf, "SamplerCustomAdvanced", "guider", name), "BasicGuider")
            self.assertEqual(source_of(wf, "SamplerCustomAdvanced", "sigmas", name), "MOSSTailDenseScheduler")

    def test_canvas_workflows_ship_and_match_10nfe_turbo_spec(self):
        for stem, unet_name, speed in self.CASES:
            name = f"{stem}.json"
            wf = load_workflow(WORKFLOW_DIR / name)
            clip_nodes = [n for n in wf["nodes"] if n["type"] == "CLIPTextEncode"]
            self.assertEqual(len(clip_nodes), 1, name)
            nodes_by_type = {n["type"]: n for n in wf["nodes"]}
            self.assertNotIn("CFGGuider", nodes_by_type, name)
            self.assertNotIn("BasicScheduler", nodes_by_type, name)
            self.assertIn("BasicGuider", nodes_by_type, name)
            self.assertIn("MOSSTailDenseScheduler", nodes_by_type, name)
            self.assertEqual(nodes_by_type["UNETLoader"]["widgets_values_named"]["unet_name"], unet_name, name)
            qlora = nodes_by_type["MOSSQuantLoRADelivery"]["widgets_values_named"]
            self.assertEqual(qlora["mode"], "packed_bf16", name)
            self.assertEqual((qlora["style"], qlora["speed"], qlora["character"]), ("(none)", speed, "(none)"), name)
            sched_node = nodes_by_type["MOSSTailDenseScheduler"]
            self.assertEqual(sched_node["widgets_values"], [10, 5.0, 1.4], name)
            self.assertEqual(
                sched_node["widgets_values_named"],
                {"steps": 10, "shift": 5.0, "tail_power": 1.4},
                name,
            )
            self.assertEqual(nodes_by_type["KSamplerSelect"]["widgets_values_named"]["sampler_name"], "euler", name)
            note = nodes_by_type["MarkdownNote"]["widgets_values_named"]["text"]
            self.assertIn("MOSSTailDenseScheduler", note, name)
            self.assertIn("BasicGuider", note, name)
            self.assertNotIn("euler` + `simple", note, name)


class ModelFilesTest(unittest.TestCase):
    """Every file a workflow loads can be downloaded: models.json says where, and the canvas says the same."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((_ROOT / "models.json").read_text(encoding="utf-8"))
        cls.files = {f["name"]: f for f in MODEL_FILES}

    @staticmethod
    def loaded(values):
        return {v for v in values if isinstance(v, str) and v.endswith(".safetensors")}

    def test_every_workflow_loads_exactly_its_listed_files(self):
        listed = self.manifest["workflows"]
        unreleased = self.manifest["unreleased"]
        self.assertEqual(set(unreleased), {"moss_base_turbo_v13_8nfe"})
        self.assertEqual({p.name.split(".")[0] for p in WORKFLOW_DIR.glob("*.json")}, set(listed) | set(unreleased))
        for path in sorted(WORKFLOW_DIR.glob("*.json")):
            stem, graph = path.name.split(".")[0], load_workflow(path)
            if path in API_FILES:
                found = self.loaded(v for n in graph.values() for v in n["inputs"].values() if not is_link(v))
            else:
                found = self.loaded(v for n in graph["nodes"] if n.get("mode", 0) == 0 for v in n.get("widgets_values") or [])
            if stem in unreleased:
                self.assertEqual(found - set(self.files), set(unreleased[stem]), path.name)
            else:
                self.assertEqual(found, set(listed[stem]), path.name)

    def test_canvas_download_links_are_the_listed_ones(self):
        for path in sorted(set(WORKFLOW_DIR.glob("*.json")) - set(API_FILES)):
            for node in load_workflow(path)["nodes"]:
                want = [] if node.get("mode", 0) else [
                    {"name": v, "url": self.files[v]["url"], "directory": self.files[v]["folder"]}
                    for v in node.get("widgets_values") or [] if isinstance(v, str) and v in self.files]
                self.assertEqual(node.get("properties", {}).get("models", []), want, f"{path.name}: node {node['id']}")

    def test_entries_are_complete(self):
        for f in self.files.values():
            self.assertEqual(set(f), {"name", "folder", "bytes", "sha256", "url"}, f["name"])
            self.assertRegex(f["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(f["url"].startswith(("https://huggingface.co/", "https://civitai.com/api/download/")), f["url"])
            self.assertGreater(f["bytes"], 0)

    def test_the_agent_guide_lists_the_starter_files(self):
        guide = (_ROOT / "AGENT_SETUP.md").read_text(encoding="utf-8")
        for name in self.manifest["workflows"]["moss_base_guide_17nfe"]:
            f = self.files[name]
            self.assertIn(f"| [{name}]({f['url']}) | `{f['folder']}` | {f['bytes']} | `{f['sha256']}` |", guide)
        for name in self.manifest["workflows"]:
            self.assertIn(f"`{name}`", guide)


if __name__ == "__main__":
    unittest.main()
