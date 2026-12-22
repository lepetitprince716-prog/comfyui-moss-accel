"""Regime-restarted variable-step Adams-Bashforth-2 flow sampler and pinned TCFG sigma schedule."""

from __future__ import annotations

from typing import Any

from .plan import RUN_KEY, nested_aligned_sigmas, pinned_tcfg_sigmas, tail_dense_sigmas

# Guided steps starting below this sigma may take a larger AB2 weight than the ones above it.
LATE_SIGMA = 0.95


def step_restarted_ab2(
    x: Any,
    v_cur: Any,
    sigma_cur: float,
    sigma_next: float,
    v_prev: Any | None,
    h_prev: float | None,
    restart: bool,
    ratio_cap: float = 0.50,
) -> tuple[Any, float]:
    """One variable-step AB2 flow-velocity step, falling back to Euler on first step or regime restart."""
    h_cur = float(sigma_next) - float(sigma_cur)
    if v_prev is not None and not restart and ratio_cap > 0.0 and h_prev is not None and h_prev != 0.0:
        ratio = min(h_cur / (2.0 * float(h_prev)), float(ratio_cap))
        step_v = v_cur + ratio * (v_cur - v_prev)
    else:
        step_v = v_cur
    return x + h_cur * step_v, h_cur


def sample_restarted_ab2(
    model,
    x,
    sigmas,
    extra_args: dict | None = None,
    callback=None,
    disable: bool | None = None,
    cfg_cutoff_sigma: float = 0.701,
    ratio_cap: float = 0.50,
    late_ratio_cap: float | None = None,
    tail_ratio_cap: float | None = None,
):
    """ComfyUI k_diffusion-compatible variable-step AB2 sampler that restarts to Euler at the CFG cutoff.

    late_ratio_cap replaces ratio_cap on guided steps that start below LATE_SIGMA, tail_ratio_cap after the cutoff.
    """
    extra_args = {} if extra_args is None else extra_args
    late_cap = ratio_cap if late_ratio_cap is None else late_ratio_cap
    tail_cap = ratio_cap if tail_ratio_cap is None else tail_ratio_cap
    run = extra_args.get("model_options", {}).get("transformer_options", {}).get(RUN_KEY)
    s_in = x.new_ones([x.shape[0]])
    v_prev = None
    h_prev: float | None = None
    prev_in_guided = False
    cutoff_thresh = float(cfg_cutoff_sigma) + 1e-4

    total = len(sigmas) - 1
    for i in range(total):
        sigma_cur = float(sigmas[i])
        sigma_next = float(sigmas[i + 1])
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})
        if sigma_cur <= 0.0:
            x = denoised
            break
        v_cur = (x - denoised) / sigmas[i]
        # The model call advances the same cursor that selects CFG vs. positive-only.
        in_guided = run.cursor.tcfg_guided if run is not None and run.cursor is not None else None
        if in_guided is None:
            in_guided = sigma_cur > cutoff_thresh
        restart = prev_in_guided and not in_guided
        cap = tail_cap if not in_guided else late_cap if sigma_cur < LATE_SIGMA else ratio_cap
        x, h_cur = step_restarted_ab2(
            x, v_cur, sigma_cur, sigma_next, v_prev, h_prev, restart=restart, ratio_cap=cap
        )
        v_prev = v_cur
        h_prev = h_cur
        prev_in_guided = in_guided
    return x


def make_restarted_ab2_sampler(
    cfg_cutoff_sigma: float = 0.701,
    ratio_cap: float = 0.50,
    late_ratio_cap: float | None = None,
    tail_ratio_cap: float | None = None,
):
    import comfy.samplers

    return comfy.samplers.KSAMPLER(
        sample_restarted_ab2,
        extra_options={
            "cfg_cutoff_sigma": float(cfg_cutoff_sigma),
            "ratio_cap": float(ratio_cap),
            "late_ratio_cap": late_ratio_cap,
            "tail_ratio_cap": tail_ratio_cap,
        },
    )


def make_pinned_tcfg_sigmas_tensor(
    steps: int = 15,
    guided_steps: int = 9,
    cutoff_sigma: float = 0.701,
    shift: float = 5.0,
    timesteps: int = 1000,
):
    import torch

    values = pinned_tcfg_sigmas(
        steps=steps,
        guided_steps=guided_steps,
        cutoff_sigma=cutoff_sigma,
        shift=shift,
        timesteps=timesteps,
    )
    return torch.tensor(values, dtype=torch.float32)


def make_tail_dense_sigmas_tensor(
    steps: int = 10,
    shift: float = 5.0,
    tail_power: float = 1.4,
    timesteps: int = 1000,
    mode: str = "tail_dense",
):
    import torch

    if mode == "tail_dense":
        values = tail_dense_sigmas(
            steps=steps,
            shift=shift,
            tail_power=tail_power,
            timesteps=timesteps,
        )
    elif mode == "nested_aligned":
        values = nested_aligned_sigmas(
            steps=steps,
            shift=shift,
            tail_power=tail_power,
            timesteps=timesteps,
        )
    else:
        raise ValueError(f"unknown tail-dense schedule mode: {mode!r}")
    return torch.tensor(values, dtype=torch.float32)
