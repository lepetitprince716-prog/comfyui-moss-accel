"""The example workflows in workflows/: they parse, carry no local or private value, and name only known nodes.

Runs on the standard library alone. The ComfyUI schema is not available here, so a node's outputs are not
checked against a live ComfyUI checkout (tests/test_comfy.py does that when COMFYUI_PATH is set); what is
checked is everything a reader of the published file can be promised without it.
"""

import importlib.util
import json
import pathlib
import re
import sys
import types
import unittest

_ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKFLOW_DIR = _ROOT / "workflows"
API_FILES = sorted(WORKFLOW_DIR.glob("*.api.json"))

# The node IDs this package registers (node.py, MOSSImageAccelerateExtension). Importing node.py needs
# comfy_api and folder_paths, so the list is kept here; the two new workflow tests below fail if a MOSS*
# class_type is anything else.
MOSS_NODE_IDS = frozenset(
    {
        "MOSSImageAccelerate",
        "MOSSRestartedAB2Sampler",
        "MOSSPinnedTCFGScheduler",
        "MOSSRowW8A16CLIPLoader",
        "MOSSSlimCLIPLoader",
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

# Matched without regard to case: a canary line or a key copied into a workflow is not made harmless by being
# upper-cased.
PRIVATE_MARKERS = (
    (re.compile(r"mono-canary", re.IGNORECASE), "repository canary line"),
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
                if preset != "custom":
                    self.assertIn(preset, plan.PRESETS, f"{name}: {node_id} preset {preset!r} has no settings")
                if preset == "custom":
                    # The node only reaches its custom settings through the four inputs below.
                    for input_name in ("warmup", "pattern", "skip_mode", "cache_space"):
                        self.assertIn(input_name, node["inputs"], f"{name}: {node_id} custom preset lacks {input_name}")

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
                "MOSSRowW8A16CLIPLoader",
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
        _, clip = single_node(self.workflow, "MOSSRowW8A16CLIPLoader", self.name)
        _, vae = single_node(self.workflow, "VAELoader", self.name)
        self.assertEqual(unet["inputs"]["unet_name"], "moss_image_base_int8_convrot.safetensors")
        self.assertEqual(clip["inputs"]["clip_name"], "qwen3.5_9b_row_w8a16_slim.safetensors")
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
                "MOSSRowW8A16CLIPLoader",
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
        _, clip = single_node(self.workflow, "MOSSRowW8A16CLIPLoader", self.name)
        _, vae = single_node(self.workflow, "VAELoader", self.name)
        self.assertEqual(unet["inputs"]["unet_name"], "moss_image_base_int8_convrot.safetensors")
        self.assertEqual(clip["inputs"]["clip_name"], "qwen3.5_9b_row_w8a16_slim.safetensors")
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


if __name__ == "__main__":
    unittest.main()
