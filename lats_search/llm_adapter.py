"""Action proposal, state evaluation, and failure reflection adapters (offline + stdlib HTTP)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import os
import re
from typing import Any
import urllib.error
import urllib.request

from .tree import FailureReflection


class LanguageModelAdapter(ABC):
    """Unified LATS policy interface for proposing actions, scoring states, and reflecting."""

    @abstractmethod
    def propose_actions(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        available_actions: list[str],
        reflections: list[FailureReflection],
        k: int,
        excluded_actions: set[str] | None = None,
        action_descriptions: dict[str, str] | None = None,
    ) -> list[str]:
        """Sample up to `k` distinct candidate actions conditioned on failure reflections."""

    @abstractmethod
    def score_state(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        observation: str,
        reflections: list[FailureReflection],
    ) -> float:
        """Return heuristic/LM state value estimate in [0.0, 1.0]."""

    @abstractmethod
    def reflect_on_failure(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        final_observation: str,
        info: dict[str, Any] | None = None,
    ) -> FailureReflection:
        """Produce a structured FailureReflection for a failed terminal trajectory."""


class HeuristicOfflineAdapter(LanguageModelAdapter):
    """Deterministic offline proposer, value scorer, and diagnostic failure reflector."""

    _SHORTCUT_TOKENS: tuple[str, ...] = (
        "express",
        "quick",
        "shortcut",
        "rush",
        "boot",
        "unpowered",
    )
    _GOAL_TOKENS: tuple[str, ...] = (
        "calibrate_control_core",
        "advance_to_control_core",
        "inclusive_max_end_sum_merge",
        "filter_invalid_spans",
        "sort_by_start_end",
    )
    _CONSTRUCTIVE_TOKENS: tuple[str, ...] = (
        "insulated_key",
        "substation",
        "route_power",
        "corridor",
        "inclusive",
        "max_end",
        "filter_invalid",
        "sort_by_start",
    )
    _RISKY_TOKENS: tuple[str, ...] = (
        "barehanded",
        "negative_starts_only",
        "strict_overlap_only",
    )

    def propose_actions(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        available_actions: list[str],
        reflections: list[FailureReflection],
        k: int,
        excluded_actions: set[str] | None = None,
        action_descriptions: dict[str, str] | None = None,
    ) -> list[str]:
        if k <= 0 or not available_actions:
            return []

        excluded = excluded_actions or set()
        descriptions = action_descriptions or {}
        candidates = [act for act in available_actions if act not in excluded]
        if not candidates:
            return []

        done_actions = {act for act, _ in trajectory}
        avoided_actions: set[str] = set()
        ordered_focus: list[str] = []

        for ref in reflections:
            avoided_actions.update(ref.avoid_actions)
            for item in ref.recommended_focus:
                if item not in ordered_focus:
                    ordered_focus.append(item)

        pending_focus = [item for item in ordered_focus if not self._is_focus_satisfied(item, done_actions)]

        scored: list[tuple[float, int, str]] = []
        for idx, action in enumerate(candidates):
            surface = f"{action} {descriptions.get(action, '')}".lower()
            score = 0.20

            # Base greedy goal-alignment heuristic prior (favors direct shortcuts before reflection).
            shortcut_hits = sum(1 for tok in self._SHORTCUT_TOKENS if tok in surface)
            if shortcut_hits > 0:
                score += min(0.75, 0.42 * shortcut_hits)

            if any(tok in action.lower() for tok in self._GOAL_TOKENS):
                score += 0.36
            elif any(tok in surface for tok in self._CONSTRUCTIVE_TOKENS):
                score += 0.28

            if any(tok in action.lower() for tok in self._RISKY_TOKENS):
                score -= 0.12

            # Reflection-conditioned adjustments from sibling and ancestor failures.
            if reflections:
                if action in avoided_actions:
                    score -= 2.50

                if pending_focus:
                    first_needed = pending_focus[0].lower()
                    if first_needed in action.lower() or action.lower() in first_needed:
                        score += 1.85
                    elif any(
                        req.lower() in action.lower() or action.lower() in req.lower()
                        for req in pending_focus[1:]
                    ):
                        score += 1.25

                    # Suppress premature shortcut/rush sub-plans while prerequisites remain unmet.
                    if shortcut_hits > 0:
                        score -= 1.35

            scored.append((score, -idx, action))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        selected: list[str] = []
        for _, _, act in scored:
            if act not in selected:
                selected.append(act)
            if len(selected) >= k:
                break
        return selected

    @staticmethod
    def _is_focus_satisfied(focus_item: str, done_actions: set[str]) -> bool:
        target = focus_item.lower()
        return any(target in act.lower() or act.lower() in target for act in done_actions)

    def score_state(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        observation: str,
        reflections: list[FailureReflection],
    ) -> float:
        _ = task
        obs_lower = observation.lower()
        if obs_lower.startswith("success:"):
            return 1.0
        if "dead-end" in obs_lower or "terminal test failure" in obs_lower or "terminal hardware fault" in obs_lower:
            return 0.05

        score = 0.35

        # Parse deterministic test ratio like "4/6 tests passed" or "4/6 passed".
        ratio_match = re.search(r"(\d+)/(\d+)\s+(?:unit\s+)?(?:tests\s+)?passed", obs_lower)
        if ratio_match:
            passed = int(ratio_match.group(1))
            total = max(1, int(ratio_match.group(2)))
            score = 0.20 + 0.70 * (passed / total)

        # Parse distance/progress indicators in planning observations.
        if "distance_to_core=1" in obs_lower:
            score = max(score, 0.68)
        if "picked up insulated_key" in obs_lower or "holding insulated_key" in obs_lower:
            score = max(score, 0.55)
        if "substation power routed" in obs_lower or "ready to calibrate" in obs_lower:
            score = max(score, 0.85)

        # Penalize trajectories repeating actions disproven by reflections.
        if reflections and trajectory:
            avoided = {item for ref in reflections for item in ref.avoid_actions}
            taken = {act for act, _ in trajectory}
            if avoided & taken:
                score = max(0.05, score - 0.45)

        return round(min(1.0, max(0.0, score)), 4)

    def reflect_on_failure(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        final_observation: str,
        info: dict[str, Any] | None = None,
    ) -> FailureReflection:
        _ = task
        meta = info or {}
        traj_actions = tuple(act for act, _ in trajectory)
        leaf_action = str(meta.get("failed_action") or (traj_actions[-1] if traj_actions else "root"))
        trap_action = meta.get("trap_action")
        root_cause = str(trap_action) if trap_action else leaf_action

        avoid_list: list[str] = []
        if trap_action:
            avoid_list.append(str(trap_action))
        if leaf_action not in avoid_list:
            avoid_list.append(leaf_action)

        missing_raw = meta.get("missing_prerequisites") or ()
        focus_list: list[str] = [str(item) for item in missing_raw if item]

        # Fallback extraction from raw failure observation text for custom environments.
        if not focus_list:
            prereq_match = re.findall(r"must acquire ([a-z0-9_]+)", final_observation.lower())
            focus_list.extend(prereq_match)

        failed_tests = meta.get("failed_tests") or ()
        if failed_tests:
            reason = f"Failed tests {', '.join(str(t) for t in failed_tests)}"
        else:
            reason = final_observation.strip()

        if focus_list:
            critique = (
                f"Sub-plan starting with '{root_cause}' failed at '{leaf_action}' ({reason}). "
                f"Avoid [{', '.join(avoid_list)}] and satisfy [{', '.join(focus_list)}] first."
            )
        else:
            critique = (
                f"Sub-plan via '{root_cause}' terminated in failure at '{leaf_action}' ({reason}). "
                f"Avoid repeating [{', '.join(avoid_list)}]."
            )

        return FailureReflection(
            failed_action=leaf_action,
            critique=critique,
            avoid_actions=tuple(avoid_list),
            recommended_focus=tuple(dict.fromkeys(focus_list)),
            root_cause_action=root_cause,
            trajectory_actions=traj_actions,
        )


class _BaseStdlibHTTPAdapter(LanguageModelAdapter):
    """Shared JSON prompt builder and resilient parser for stdlib urllib LLM adapters."""

    def __init__(self, timeout_seconds: float = 30.0, fallback: LanguageModelAdapter | None = None) -> None:
        self.timeout_seconds = timeout_seconds
        self._fallback = fallback or HeuristicOfflineAdapter()

    @abstractmethod
    def _complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Issue an HTTP request via `urllib.request` and parse a JSON object response."""

    @staticmethod
    def _extract_json_object(raw_text: str) -> dict[str, Any]:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise ValueError(f"Model response did not contain a JSON object: {raw_text!r}")
        parsed = json.loads(cleaned[start : end + 1])
        if not isinstance(parsed, dict):
            raise ValueError("Parsed JSON payload must be an object.")
        return parsed

    def propose_actions(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        available_actions: list[str],
        reflections: list[FailureReflection],
        k: int,
        excluded_actions: set[str] | None = None,
        action_descriptions: dict[str, str] | None = None,
    ) -> list[str]:
        excluded = excluded_actions or set()
        candidates = [a for a in available_actions if a not in excluded]
        if k <= 0 or not candidates:
            return []

        descriptions = action_descriptions or {}
        ref_lines = "\n".join(f"- {r.format_for_prompt()}" for r in reflections) or "None"
        traj_lines = "\n".join(f"{idx + 1}. {a} -> {o}" for idx, (a, o) in enumerate(trajectory)) or "Root state"
        cand_lines = "\n".join(f"- {a}: {descriptions.get(a, a)}" for a in candidates)

        system_prompt = (
            "You are a Language Agent Tree Search proposer. Return strict JSON "
            '{"actions": ["action_1", ...]} picking distinct legal actions while avoiding '
            "failed sub-plans noted in failure reflections."
        )
        user_prompt = (
            f"Task: {task}\n"
            f"Trajectory so far:\n{traj_lines}\n"
            f"Failure reflections:\n{ref_lines}\n"
            f"Legal candidate actions (choose up to {k}):\n{cand_lines}\n"
        )
        payload = self._complete_json(system_prompt, user_prompt)
        raw_actions = payload.get("actions", [])
        chosen: list[str] = []
        if isinstance(raw_actions, list):
            for item in raw_actions:
                act = str(item).strip()
                if act in candidates and act not in chosen:
                    chosen.append(act)
                if len(chosen) >= k:
                    break

        if len(chosen) < min(k, len(candidates)):
            extra = self._fallback.propose_actions(
                task=task,
                trajectory=trajectory,
                available_actions=candidates,
                reflections=reflections,
                k=k - len(chosen),
                excluded_actions=set(chosen),
                action_descriptions=descriptions,
            )
            chosen.extend(a for a in extra if a not in chosen)
        return chosen[:k]

    def score_state(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        observation: str,
        reflections: list[FailureReflection],
    ) -> float:
        ref_lines = "\n".join(f"- {r.format_for_prompt()}" for r in reflections) or "None"
        traj_lines = "\n".join(f"{idx + 1}. {a} -> {o}" for idx, (a, o) in enumerate(trajectory)) or "Root state"
        system_prompt = (
            "You are a LATS value evaluator. Score how promising the current state is "
            'between 0.0 and 1.0 as strict JSON: {"score": 0.75}.'
        )
        user_prompt = (
            f"Task: {task}\n"
            f"Trajectory:\n{traj_lines}\n"
            f"Latest observation: {observation}\n"
            f"Failure reflections:\n{ref_lines}\n"
        )
        payload = self._complete_json(system_prompt, user_prompt)
        raw_score = float(payload.get("score", 0.5))
        return round(min(1.0, max(0.0, raw_score)), 4)

    def reflect_on_failure(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        final_observation: str,
        info: dict[str, Any] | None = None,
    ) -> FailureReflection:
        traj_actions = tuple(act for act, _ in trajectory)
        leaf_action = traj_actions[-1] if traj_actions else "root"
        traj_lines = "\n".join(f"{idx + 1}. {a} -> {o}" for idx, (a, o) in enumerate(trajectory)) or "Root state"
        system_prompt = (
            "You are a LATS failure reflector. Diagnose why the trajectory failed and "
            "respond with strict JSON: "
            '{"critique": "...", "avoid_actions": ["..."], "recommended_focus": ["..."], "root_cause_action": "..."}.'
        )
        user_prompt = (
            f"Task: {task}\n"
            f"Failed trajectory:\n{traj_lines}\n"
            f"Terminal failure observation: {final_observation}\n"
            f"Diagnostics: {json.dumps(info or {}, sort_keys=True)}\n"
        )
        payload = self._complete_json(system_prompt, user_prompt)
        critique = str(payload.get("critique") or f"Trajectory failed at {leaf_action}: {final_observation}")
        avoid_raw = payload.get("avoid_actions") or [leaf_action]
        focus_raw = payload.get("recommended_focus") or []
        root_cause = str(payload.get("root_cause_action") or leaf_action)
        return FailureReflection(
            failed_action=leaf_action,
            critique=critique,
            avoid_actions=tuple(str(x) for x in avoid_raw if x),
            recommended_focus=tuple(str(x) for x in focus_raw if x),
            root_cause_action=root_cause,
            trajectory_actions=traj_actions,
        )


class OpenAIAdapter(_BaseStdlibHTTPAdapter):
    """Stdlib `urllib.request` adapter for OpenAI Chat Completions endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = "https://api.openai.com/v1/chat/completions",
        timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__(timeout_seconds=timeout_seconds)
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "").strip()
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY is required to initialize OpenAIAdapter.")
        self.api_key = resolved_key
        self.model = (model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")).strip()
        self.base_url = base_url

    def _complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenAI HTTP request failed: {exc}") from exc

        content = data["choices"][0]["message"]["content"]
        return self._extract_json_object(str(content))


class AnthropicAdapter(_BaseStdlibHTTPAdapter):
    """Stdlib `urllib.request` adapter for Anthropic Messages endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = "https://api.anthropic.com/v1/messages",
        timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__(timeout_seconds=timeout_seconds)
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not resolved_key:
            raise ValueError("ANTHROPIC_API_KEY is required to initialize AnthropicAdapter.")
        resolved_model = (model or os.environ.get("ANTHROPIC_MODEL", "")).strip()
        if not resolved_model:
            raise ValueError("ANTHROPIC_MODEL must be set in the environment when ANTHROPIC_API_KEY is used.")
        self.api_key = resolved_key
        self.model = resolved_model
        self.base_url = base_url

    def _complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        body = json.dumps(
            {
                "model": self.model,
                "max_tokens": 512,
                "temperature": 0.0,
                "system": system_prompt,
                "messages": [
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Anthropic HTTP request failed: {exc}") from exc

        blocks = data.get("content", [])
        text = "".join(str(block.get("text", "")) for block in blocks if isinstance(block, dict))
        return self._extract_json_object(text)


def build_default_adapter(prefer_offline: bool = False) -> LanguageModelAdapter:
    """Resolve OpenAI, Anthropic, or deterministic offline adapter from environment."""
    if prefer_offline:
        return HeuristicOfflineAdapter()

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        return OpenAIAdapter(api_key=openai_key)

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    anthropic_model = os.environ.get("ANTHROPIC_MODEL", "").strip()
    if anthropic_key and anthropic_model:
        return AnthropicAdapter(api_key=anthropic_key, model=anthropic_model)

    return HeuristicOfflineAdapter()
