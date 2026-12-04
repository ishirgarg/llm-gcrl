"""Tunix's GRPO CLI with the WebShop learner (src/webshop_tunix.py) and our fixes to Tunix installed; one independent run
per 4-chip TPU host (scripts/single_host_env.sh). scripts/webshop.sh runs it:

  python src/tunix_run.py <Tunix base config yaml> override_config_file=configs/webshop.yaml key=value ...
"""
import dataclasses
import functools
import os

from absl import app
import flax.nnx as nnx
from huggingface_hub import snapshot_download
import jax
import numpy as np
import optax
from tpu_utils import prevent_cross_region
from tunix.cli import config as cli_config
from tunix.cli import grpo_main
from tunix.oss import utils as oss_utils
from tunix.rl import algo_core
from tunix.rl import common
from tunix.rl import packing
from tunix.rl import rl_cluster
from tunix.rl import utils as rl_utils

import webshop_tunix

webshop_tunix.install()


class _NoEntropyCommon:
  """Tunix's GRPO loss asks for per-token entropy only to log it (it is not in the loss): a second full-vocabulary
  pass over every token inside the differentiated step, about 2x the step's memory. Skip it; logged entropy reads 0."""

  def __getattr__(self, name):
    return getattr(common, name)

  @staticmethod
  def compute_per_token_logps(*args, **kwargs):
    if kwargs.get("return_entropy") and not kwargs.get("stop_gradient", True):
      logps = common.compute_per_token_logps(*args, **dict(kwargs, return_entropy=False))
      return logps, jax.numpy.zeros_like(logps)
    return common.compute_per_token_logps(*args, **kwargs)


algo_core.common = _NoEntropyCommon()

# Tunix's CLI builds each optimizer as optax.<opt_type>(**kwargs) and drops max_grad_norm, so it never clips. Chain
# clip_by_global_norm in front of the optimizer, inside inject_hyperparams so the learning rate stays logged.
_create_optimizer = cli_config.HyperParameters.create_optimizer


def _create_optimizer_clipped(self, *optimizer_keys):
  optimizer_config = self._get_nested_config(optimizer_keys)  # pylint: disable=protected-access
  max_norm = optimizer_config.get("max_grad_norm")
  if max_norm is None:
    return _create_optimizer(self, *optimizer_keys)
  opt_type = optimizer_config["opt_type"].lower()
  base = getattr(optax, opt_type)

  @functools.wraps(base)  # keeps base's signature, which Tunix inspects for the optimizer's arguments
  def clipped(*args, **kwargs):
    return optax.chain(optax.clip_by_global_norm(float(max_norm)), base(*args, **kwargs))

  setattr(optax, opt_type, clipped)
  try:
    return _create_optimizer(self, *optimizer_keys)
  finally:
    setattr(optax, opt_type, base)


cli_config.HyperParameters.create_optimizer = _create_optimizer_clipped


# Sequence packing: training micro-steps run on rows of whole sequences packed up to the token budget. Tunix unpads
# each TrainExample first, cutting each completion at the sum of its mask (which drops the end of a multi-turn
# episode, whose environment tokens are masked out) and keeping only some per-token fields (dropping e.g. the TIS
# weights). Cut after the last trained token instead, and keep every field the packer carries.
def _unpad(example):
  fields = {f.name: None if getattr(example, f.name) is None else np.asarray(getattr(example, f.name))
            for f in dataclasses.fields(example) if f.name not in ("num_segments", "is_update_step")}
  prompt_mask, completion_mask, advantages = fields["prompt_mask"], fields["completion_mask"], fields["advantages"]
  items = []
  for i in range(completion_mask.shape[0]):
    start = prompt_mask.shape[1] - int(prompt_mask[i].sum())  # prompts are left-padded
    trained = np.flatnonzero(completion_mask[i])
    c_len = int(trained[-1]) + 1 if trained.size else 0
    item = {"prompt_ids": fields["prompt_ids"][i, start:], "prompt_mask": prompt_mask[i, start:],
            "completion_ids": fields["completion_ids"][i, :c_len], "completion_mask": completion_mask[i, :c_len],
            "advantages": advantages[i, :c_len] if advantages.ndim == 2 else advantages[i],
            "adv_is_per_token": advantages.ndim == 2,
            "policy_version": None if fields.get("policy_version") is None else fields["policy_version"][i:i + 1]}
    for name in packing.PER_TOKEN_FIELDS:
      item[name] = None if fields.get(name) is None else fields[name][i, :c_len]
    items.append(item)
  return items


rl_utils.unpad_train_example = _unpad


class _JnpNoCopyFalse:
  """Tunix builds each packed completion_mask with jnp.asarray(..., copy=False), which the TPU backend rejects; a
  host-to-device transfer always copies."""

  def __getattr__(self, name):
    return getattr(jax.numpy, name)

  @staticmethod
  def asarray(x, *args, copy=None, **kwargs):
    return jax.numpy.asarray(x, *args, copy=None if copy is False else copy, **kwargs)


rl_utils.jnp = _JnpNoCopyFalse()


def _with_pack_norm(reduce):
  """Dr. GRPO's "sequence-mean-token-scale" divides each sequence's token-loss sum by a constant, unpacked the row
  width (the completion cap). Packed rows are budget wide, so Tunix needs the constant explicitly: give it the
  completion cap (PACK_NORM), so the packed loss equals the unpacked one. Both the gradient (aggregate_loss) and the
  logged reduced_pg_loss (reduced_loss_agg) use it."""
  norm = float(os.environ["PACK_NORM"])

  def wrapped(per_token_loss, completion_mask, loss_agg_mode, segment_ids=None, num_segments=None, **kwargs):
    if segment_ids is not None and loss_agg_mode == "sequence-mean-token-scale":
      kwargs.setdefault("norm", norm)
    return reduce(per_token_loss, completion_mask, loss_agg_mode, segment_ids=segment_ids, num_segments=num_segments,
                  **kwargs)
  return wrapped


common.aggregate_loss = _with_pack_norm(common.aggregate_loss)
common.reduced_loss_agg = _with_pack_norm(common.reduced_loss_agg)


def _merged_param_state(model, scale):
  """Flat {dotted path: array} of all nnx.Param weights with the LoRA deltas (alpha / rank) * A @ B merged in, and how
  much of the update rounding to the weights' dtype (bf16) loses."""
  flat = {tuple(k): (v.value if hasattr(v, "value") else v) for k, v in nnx.to_flat_state(nnx.state(model, nnx.Param))
          if not isinstance(v, nnx.LoRAParam) and "lora" not in str(k[-1])}  # LoRAParam subclasses Param
  pairs = {}
  for path, value in nnx.iter_graph(model):
    if isinstance(value, nnx.LoRAParam):
      name = str(path[-1])
      base = name.replace("_lora_a", "").replace("_lora_b", "")
      pairs.setdefault(tuple(path[:-1]) + (base,), {})["a" if "lora_a" in name else "b"] = (
          value.value if hasattr(value, "value") else value)
  by_name = {tuple(str(p) for p in k): k for k in flat}
  delta_sq, lost_sq = 0.0, 0.0
  for base_path, ab in pairs.items():
    key = by_name.get(tuple(str(p) for p in base_path))
    if key is None or "a" not in ab or "b" not in ab:
      raise RuntimeError(f"LoRA merge: no base weight for {base_path}")
    w, a, b = flat[key], ab["a"], ab["b"]
    rank = a.shape[-1]
    delta = (a.reshape(-1, rank) @ b.reshape(rank, -1)).reshape(w.shape) * scale
    flat[key] = w + delta.astype(w.dtype)
    delta32 = delta.astype(jax.numpy.float32)
    delta_sq += jax.numpy.sum(delta32 ** 2)
    lost_sq += jax.numpy.sum((flat[key].astype(jax.numpy.float32) - w.astype(jax.numpy.float32) - delta32) ** 2)
  # Dotted string keys: tuple keys mix str and int, which jax cannot sort when walking the dict as a pytree.
  merged = {".".join(str(p) for p in k): v for k, v in flat.items()}
  return merged, float(delta_sq) ** 0.5, (float(lost_sq) / max(float(delta_sq), 1e-30)) ** 0.5


_sync_weights = rl_cluster.RLEngine.sync_weights


def _sync_weights_merged(self):
  """Tunix's sync sends only the LoRA tensors, which vLLM drops ("No mapping for source key") unless it was built
  with LoRA support. Send the merged full weights through the regular path instead (keeping Tunix's bookkeeping:
  step counter, anchor policy), so vLLM samples from the current policy."""
  rollout, scale = self.rollout, float(os.environ["LORA_ALPHA"]) / float(os.environ["LORA_RANK"])

  def update_with_merged(params, filter_types=None):  # pylint: disable=unused-argument
    merged, update_norm, lost_fraction = _merged_param_state(self.actor_trainer.model, scale)
    # lost_fraction: |merged - (W + delta)| / |delta| (1 = vLLM sees none of the update)
    print(f"[tunix_run] LoRA sync update_norm={update_norm:.4g} lost_fraction={lost_fraction:.4f}", flush=True)
    return type(rollout).update_params(rollout, merged, (nnx.Param,))

  rollout.update_params = update_with_merged
  try:
    return _sync_weights(self)
  finally:
    del rollout.update_params  # back to the class method


rl_cluster.RLEngine.sync_weights = _sync_weights_merged


def _hf_from_cache(model_id, model_download_path):  # pylint: disable=unused-argument
  """Load from the worker-local HF cache (the copy vLLM uses), not a second full copy in model_download_path."""
  return snapshot_download(model_id, ignore_patterns=["original/*"])


oss_utils.hf_pipeline = _hf_from_cache


def main(argv):
  prevent_cross_region(*[a.split("=", 1)[1] for a in argv[2:] if "=" in a and a.split("=", 1)[1].startswith("gs://")])
  grpo_main.main(argv)


if __name__ == "__main__":
  app.run(main)
