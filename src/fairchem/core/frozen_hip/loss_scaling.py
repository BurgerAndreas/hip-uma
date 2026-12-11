"""Complete an accumulated AMP update without changing weights on overflow."""

from __future__ import annotations

import torch


def restore_loss_scale(scaler, state, *, initial_scale=None):
    """Restore AMP state, optionally resetting a scale after a precision fix."""
    state = dict(state)
    if initial_scale is not None:
        state.update(scale=initial_scale, _growth_tracker=0)
    scaler.load_state_dict(state)


def scaled_update(optimizer, scaler, parameters, *, max_norm=10.0):
    """Unscale once, clip FP32 gradients, and reject a nonfinite update.

    Return the unclipped norm and whether the optimizer applied the update.
    A rejected update resets the growth counter and halves the loss scale.
    The explicit norm check also catches overflow in the norm reduction.
    """
    parameters = list(parameters)
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(
        parameters, max_norm=max_norm, error_if_nonfinite=False
    )
    finite = bool(torch.isfinite(norm))
    if finite:
        scaler.step(optimizer)
        scaler.update()
    else:
        state = scaler.state_dict()
        state["scale"] *= 0.5
        state["_growth_tracker"] = 0
        # update clears the per-optimizer state; load restores the growth counter.
        scaler.update(new_scale=state["scale"])
        scaler.load_state_dict(state)
    return norm, finite


class AsyncScaledUpdate:
    """Run single-device fused AdamW and defer reading its acceptance flag."""

    def __init__(self, optimizer, scaler, parameters):
        self.optimizer = optimizer
        self.scaler = scaler
        self.parameters = tuple(parameters)
        self.status = torch.empty((), dtype=torch.float32, pin_memory=True)
        self.ready = torch.cuda.Event()

    def launch(self, *, max_norm=10.0):
        optimizer, scaler = self.optimizer, self.scaler
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, max_norm)
        # PyTorch 2.8's fused optimizer receives this flag from GradScaler.step.
        # Keep it binary: fused AdamW also subtracts it from its step counters.
        (found_inf,) = scaler._found_inf_per_device(optimizer).values()
        found_inf.masked_fill_(~torch.isfinite(norm), 1.0)

        # Fused AdamW initializes state even on a skipped first update.
        state = optimizer.state
        self.new_state = (
            [p for p in self.parameters if p.grad is not None and p not in state]
            if len(state) < len(self.parameters)
            else ()
        )
        scaler.step(optimizer)
        scaler.update()
        self.status.copy_(found_inf, non_blocking=True)
        self.ready.record()
        return norm

    def resolve(self):
        self.ready.synchronize()
        finite = self.status.item() == 0
        if not finite:
            for param in self.new_state:
                del self.optimizer.state[param]
        self.new_state = ()
        return finite
