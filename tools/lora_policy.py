"""LoRA policy trainer (PyTorch) for token sequences with a trainable mask.

Each sample is either a policy-gradient sample trained with a PPO-clip loss, or an imitation sample trained with
negative log-likelihood. The PPO ratio is taken against the trainer's logprobs before the update, and each token's
loss is weighted by the truncated importance weight min(pi_trainer / pi_rollout, tis_cap) (TIS), which corrects for
vLLM sampling with different numerics (and, for relabeled samples, under another instruction), as Tunix's GRPO does
with grpo_config.sampler_is=token. Logits are computed only at the trainable positions, so long prompts with short
responses stay cheap. The adapter is saved for vLLM to load as a LoRA.
"""
import math

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


class LoraPolicy:
    def __init__(self, model_name, device, dtype, lora_rank, lora_alpha, learning_rate, final_learning_rate,
                 warmup_updates, total_updates, clip_eps, dual_clip, max_grad_norm, micro_batch_tokens, tis_cap):
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=self.dtype, attn_implementation='sdpa')
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=LORA_TARGETS, lora_dropout=0.0)
        self.model = get_peft_model(base, config).to(self.device)
        self.trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.trainable, lr=learning_rate, weight_decay=0.0)
        final_ratio = final_learning_rate / learning_rate

        def lr_factor(update):  # linear warmup, then cosine decay to final_learning_rate (as the TPU launcher)
            if update < warmup_updates:
                return (update + 1) / warmup_updates
            progress = min((update - warmup_updates) / max(total_updates - warmup_updates, 1), 1.0)
            return final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_factor)
        # fp16 needs loss scaling; bf16 does not.
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.dtype == torch.float16)
        self.clip_eps, self.dual_clip, self.max_grad_norm = clip_eps, dual_clip, max_grad_norm
        self.micro_batch_tokens, self.tis_cap = micro_batch_tokens, tis_cap

    def _token_logprobs(self, samples):
        """Logprobs of the masked tokens of each sample (list of 1-D tensors), with gradients."""
        causal_lm = self.model.get_base_model()
        width = max(len(s.ids) for s in samples)
        ids = torch.zeros(len(samples), width, dtype=torch.long)
        for row, sample in enumerate(samples):
            ids[row, :len(sample.ids)] = torch.tensor(sample.ids)
        ids = ids.to(self.device)
        # Right padding needs no attention mask: causal attention never lets a real token see the padding after it.
        with torch.autocast('cuda', dtype=self.dtype):
            hidden = causal_lm.model(input_ids=ids, use_cache=False).last_hidden_state
        rows = torch.tensor([row for row, s in enumerate(samples) for m in s.mask if m], device=self.device)
        positions = torch.tensor([i for s in samples for i, m in enumerate(s.mask) if m], device=self.device)
        # fp32 logits (fp16 loses ~0.03 nats at typical magnitudes), with the head cast once per micro-batch.
        logits = torch.nn.functional.linear(hidden[rows, positions - 1].float(), causal_lm.lm_head.weight.float())
        logprobs = torch.log_softmax(logits, dim=-1).gather(1, ids[rows, positions, None]).squeeze(1)
        return list(logprobs.split([sum(s.mask) for s in samples]))

    def _micro_batches(self, samples):
        """Index groups of samples whose padded size stays under micro_batch_tokens (sorted by length)."""
        batches, current = [], []
        for index in sorted(range(len(samples)), key=lambda i: len(samples[i].ids)):
            if current and len(samples[index].ids) * (len(current) + 1) > self.micro_batch_tokens:
                batches.append(current)
                current = []
            current.append(index)
        if current:
            batches.append(current)
        return batches

    @torch.no_grad()
    def _anchors(self, samples):
        """Per policy-gradient sample: the trainer's logprobs before the update (the PPO ratio's reference) and the TIS
        weights; (None, None) for imitation samples. Also the importance-weight statistics."""
        anchors, weights = [None] * len(samples), [None] * len(samples)
        log_ratios = {False: [], True: []}  # by relabeled
        policy_gradient = [i for i, s in enumerate(samples) if s.imitation_coef == 0]
        self.model.eval()
        for indices in self._micro_batches([samples[i] for i in policy_gradient]):
            for i, logprobs in zip(indices, self._token_logprobs([samples[policy_gradient[i]] for i in indices])):
                sample = samples[policy_gradient[i]]
                behaviour = torch.tensor([lp for lp, m in zip(sample.behaviour_logprobs, sample.mask) if m],
                                         device=self.device)
                if not (torch.isfinite(behaviour).all() and torch.isfinite(logprobs).all()):
                    raise FloatingPointError('non-finite logprobs in a policy-gradient sample')
                log_ratio = (logprobs - behaviour).clamp(-20.0, 20.0)
                anchors[policy_gradient[i]] = logprobs
                weights[policy_gradient[i]] = log_ratio.exp().clamp(max=self.tis_cap)
                log_ratios[sample.relabeled].append(log_ratio)
        stats = {}
        for relabeled, name in ((False, 'real'), (True, 'relabeled')):
            if log_ratios[relabeled]:
                log_ratio = torch.cat(log_ratios[relabeled])
                stats[f'is_weight_{name}'] = log_ratio.exp().clamp(max=self.tis_cap).mean().item()
                stats[f'is_clipped_{name}'] = (log_ratio.exp() > self.tis_cap).float().mean().item()
                if not relabeled:  # trainer vs vLLM numerics on the same tokens and instruction
                    stats['rollout_logprob_gap'] = log_ratio.abs().mean().item()
        return anchors, weights, stats

    def update(self, samples, num_minibatches, rng):
        """One pass over the samples in num_minibatches optimizer steps. Loss is a mean over trainable tokens."""
        anchors, weights, is_stats = self._anchors(samples)
        self.model.train()
        order = list(range(len(samples)))
        rng.shuffle(order)
        stats = dict(pg_loss=0.0, imitation_loss=0.0, clip_fraction=0.0, ratio_mean=0.0, pg_tokens=0,
                     imitation_tokens=0, grad_norm=0.0, skipped_steps=0,
                     learning_rate=self.scheduler.get_last_lr()[0])  # the next update's, if every step is skipped
        steps = 0
        for minibatch_index in range(num_minibatches):
            minibatch = order[minibatch_index::num_minibatches]
            if not minibatch:
                continue
            steps += 1
            total_tokens = sum(sum(samples[i].mask) for i in minibatch)
            self.optimizer.zero_grad(set_to_none=True)
            for indices in self._micro_batches([samples[i] for i in minibatch]):
                micro = [minibatch[i] for i in indices]
                loss = 0.0
                for sample_index, logprobs in zip(micro, self._token_logprobs([samples[i] for i in micro])):
                    sample = samples[sample_index]
                    if sample.imitation_coef > 0:
                        loss = loss - sample.imitation_coef * logprobs.sum()
                        stats['imitation_loss'] -= logprobs.sum().item()
                        stats['imitation_tokens'] += len(logprobs)
                        continue
                    ratio = torch.exp(logprobs - anchors[sample_index])
                    advantage = sample.advantage
                    objective = torch.minimum(ratio * advantage,
                                              ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * advantage)
                    if advantage < 0:
                        objective = torch.maximum(objective, torch.full_like(objective, self.dual_clip * advantage))
                    objective = objective * weights[sample_index]
                    loss = loss - objective.sum()
                    stats['pg_loss'] -= objective.sum().item()
                    stats['pg_tokens'] += len(logprobs)
                    stats['ratio_mean'] += ratio.sum().item()
                    stats['clip_fraction'] += ((ratio - 1).abs() > self.clip_eps).sum().item()
                self.scaler.scale(loss / total_tokens).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.trainable, self.max_grad_norm).item()
            if math.isfinite(grad_norm):
                stats['grad_norm'] += grad_norm
            else:
                stats['skipped_steps'] += 1
            # The fp16 scaler skips non-finite steps itself (and lowers its scale); without it, skip them here.
            if math.isfinite(grad_norm) or self.scaler.is_enabled():
                self.scaler.step(self.optimizer)
            self.scaler.update()
            if math.isfinite(grad_norm):  # the schedule counts applied updates, not ones the fp16 scaler skipped
                stats['learning_rate'] = self.scheduler.get_last_lr()[0]
                self.scheduler.step()
        steps = max(steps - stats['skipped_steps'], 1)
        pg_tokens, imitation_tokens = max(stats['pg_tokens'], 1), max(stats['imitation_tokens'], 1)
        return dict(pg_loss=stats['pg_loss'] / pg_tokens, imitation_nll=stats['imitation_loss'] / imitation_tokens,
                    clip_fraction=stats['clip_fraction'] / pg_tokens, ratio_mean=stats['ratio_mean'] / pg_tokens,
                    pg_tokens=stats['pg_tokens'], imitation_tokens=stats['imitation_tokens'],
                    grad_norm=stats['grad_norm'] / steps, skipped_steps=stats['skipped_steps'],
                    learning_rate=stats['learning_rate'], **is_stats)

    def save(self, path):
        self.model.save_pretrained(path)
