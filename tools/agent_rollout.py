"""Multi-turn agent rollouts with vLLM, kept at the token level so trajectories can be trained on and relabeled.

Each turn's prompt holds the instruction, the episode's previous actions and the current page, so prompts stay short
however long an episode runs (carrying full page histories exhausts the KV cache and serialises rollouts). A turn is
trained as its own sample: that prompt plus the generated tokens, rebuilt by ChatFormat.samples with the same
functions the rollout used, so training sees exactly the generated tokens. Swapping the instruction (hindsight
relabeling, imitation under another goal) only changes the instruction line of each prompt.

Environment episodes need: .observation (str), .available_actions() (list[str]), .step(action) -> bool (valid),
.done (bool) and .close(). The caller supplies parse_action(text) -> action string or None.
"""
from dataclasses import dataclass, field

from vllm.inputs import TokensPrompt


@dataclass
class Turn:
    observation: str
    actions: list
    response_ids: list  # generated token ids; for a forced turn, the tokenized forced action
    behaviour_logprobs: list  # per generated token; empty for a forced turn
    action: str | None  # the parsed action, None if the response held none
    valid: bool  # the action was available on the page
    forced: bool


@dataclass
class Sample:
    """A training sample: token ids with a mask over the trained tokens (one turn's response)."""
    ids: list
    mask: list
    # Aligned with ids (NaN over the prompt): the rollout engine's logprobs of the response tokens, the denominator
    # of the truncated importance weight.
    behaviour_logprobs: list
    advantage: float  # policy-gradient samples
    imitation_coef: float  # > 0 marks an imitation sample (advantage unused)
    relabeled: bool  # trained under another instruction than it was sampled with (hindsight, imitation)


@dataclass
class Trajectory:
    instruction: str
    episode: object
    turns: list = field(default_factory=list)
    truncated: bool = False  # stopped because a prompt would not fit the context


class ChatFormat:
    """Qwen3-style chat with thinking disabled; one system and one user message per turn."""

    def __init__(self, tokenizer, system_prompt, max_observation_chars):
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.max_observation_chars = max_observation_chars
        self.end_id = tokenizer.convert_tokens_to_ids('<|im_end|>')

    def prompt(self, instruction, previous_turns, observation, actions):
        history = [f'{i}. {t.action}' if t.valid else f"{i}. {t.action or 'no action'} (invalid, nothing happened)"
                   for i, t in enumerate(previous_turns, 1)]
        content = (f"Instruction: {instruction}\n\nPrevious actions:\n{chr(10).join(history) or 'none'}\n\n"
                   f'Current page:\n{observation[:self.max_observation_chars]}\n\nAvailable actions:\n'
                   + '\n'.join(actions))
        messages = [dict(role='system', content=self.system_prompt), dict(role='user', content=content)]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def forced_response(self, action):
        return self.tokenizer.encode(action, add_special_tokens=False) + [self.end_id]

    def samples(self, instruction, turns, only_valid):
        """Per sampled turn: token ids (prompt + response), a mask over the response and behaviour logprobs.

        Forced turns are never included: the policy did not sample them. only_valid (imitation) also leaves out turns
        whose action was invalid or missing and responses cut off before their end token, which must not be cloned.
        """
        samples = []
        for i, turn in enumerate(turns):
            if turn.forced or (only_valid and not (turn.valid and turn.response_ids[-1] == self.end_id)):
                continue
            prompt = self.prompt(instruction, turns[:i], turn.observation, turn.actions)
            samples.append((prompt + turn.response_ids, [False] * len(prompt) + [True] * len(turn.response_ids),
                            [float('nan')] * len(prompt) + turn.behaviour_logprobs))
        return samples


def run_episodes(llm, sampling, lora_request, chat, trajectories, parse_action, max_turns, max_context,
                 force_final_action):
    """Step all trajectories in lockstep until each episode ends, hits max_turns, or its prompt would not fit.

    force_final_action: an action applied (as a forced, non-sampled turn) to episodes that reach max_turns without
    finishing, if it is available on the page; None to disable.
    """
    active = list(trajectories)
    while active:
        prompts = {}
        for trajectory in active:
            episode = trajectory.episode
            prompts[id(trajectory)] = chat.prompt(trajectory.instruction, trajectory.turns, episode.observation,
                                                  episode.available_actions())
        fitting = [t for t in active if len(prompts[id(t)]) + sampling.max_tokens <= max_context]
        for trajectory in active:
            trajectory.truncated = len(prompts[id(trajectory)]) + sampling.max_tokens > max_context
        outputs = llm.generate([TokensPrompt(prompt_token_ids=prompts[id(t)]) for t in fitting], sampling,
                               lora_request=lora_request, use_tqdm=False)
        active = []
        for trajectory, output in zip(fitting, outputs):
            completion = output.outputs[0]
            response_ids = list(completion.token_ids)
            logprobs = [step[token].logprob for step, token in zip(completion.logprobs, response_ids)]
            episode = trajectory.episode
            observation, actions = episode.observation, episode.available_actions()
            action = parse_action(completion.text)
            valid = action is not None and episode.step(action)
            trajectory.turns.append(Turn(observation, actions, response_ids, logprobs, action, valid, forced=False))
            if episode.done:
                continue
            if len(trajectory.turns) >= max_turns:
                force_turn(trajectory, chat, force_final_action)
                continue
            active.append(trajectory)
    for trajectory in trajectories:
        trajectory.episode.close()
    return trajectories


def force_turn(trajectory, chat, action):
    episode = trajectory.episode
    if action is None or action not in episode.available_actions():
        return
    observation, actions = episode.observation, episode.available_actions()
    valid = episode.step(action)
    trajectory.turns.append(Turn(observation, actions, chat.forced_response(action), [], action, valid, forced=True))
