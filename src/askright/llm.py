"""LLM clients behind one small interface: ask for JSON that matches a Pydantic schema.

- ClaudeLLM: generator and grader (Anthropic SDK, structured outputs).
- OpenAICompatLLM: the judge, from a different model family (Gemini, OpenAI, Groq, Ollama...);
  also the generator or grader when their model isn't Claude.
- FakeLLM: deterministic stand-in for tests and offline dry runs (AR_LLM_MODE=fake).

Responses can be cached on disk by content hash, so CI re-judges only new or changed items.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

from askright import config

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    model: str
    family: str

    def structured(self, system: str, user: str, schema: type[T], cache: bool = True) -> T: ...


class _DiskCache:
    def __init__(self, root: Path):
        self.root = root

    def _path(self, model: str, system: str, user: str, schema: type[BaseModel]) -> Path:
        h = hashlib.sha256("\x1f".join([model, schema.__name__, system, user]).encode()).hexdigest()
        return self.root / model.replace("/", "_") / f"{h[:24]}.json"

    def get(self, model, system, user, schema):
        p = self._path(model, system, user, schema)
        if p.exists():
            return schema.model_validate_json(p.read_text(encoding="utf-8"))
        return None

    def put(self, model, system, user, schema, value: BaseModel) -> None:
        p = self._path(model, system, user, schema)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value.model_dump_json(), encoding="utf-8")


_cache = _DiskCache(config.CACHE / "llm")


class ClaudeLLM:
    family = "anthropic"

    def __init__(self, model: str):
        import anthropic

        self.model = model
        self._client = anthropic.Anthropic()  # ANTHROPIC_API_KEY or an `ant auth login` profile

    def structured(self, system: str, user: str, schema: type[T], cache: bool = True) -> T:
        if cache and (hit := _cache.get(self.model, system, user, schema)) is not None:
            return hit
        # Server-side fallback: if the model declines, the API retries on a fallback model.
        response = self._client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise LLMError(f"{self.model} declined the request")
        if response.stop_reason == "max_tokens":
            raise LLMError(f"{self.model} hit max_tokens; output was cut off")
        out = response.parsed_output
        if out is None:
            raise LLMError(f"{self.model} returned no parseable output")
        if cache:
            _cache.put(self.model, system, user, schema, out)
        return out


_FAMILIES = {"claude": "anthropic", "gemini": "google", "gemma": "google", "gpt": "openai", "o1": "openai",
             "o3": "openai", "o4": "openai", "chatgpt": "openai", "llama": "meta", "mistral": "mistral",
             "mixtral": "mistral", "qwen": "alibaba", "deepseek": "deepseek"}


def model_family(model: str) -> str:
    """The vendor that trained a model, from its name (e.g. models/gemini-3.5-flash-lite -> google)."""
    name = model.lower().rsplit("/", 1)[-1]
    return next((fam for prefix, fam in _FAMILIES.items() if name.startswith(prefix)), name)


MAX_RATE_LIMIT_WAIT = 900  # seconds; longer waits fail fast so a run doesn't hang for hours
_RETRY_RE = re.compile(r"(?:retry|try again) in\s*((?:[\d.]+h)?\s*(?:[\d.]+m(?!s))?\s*(?:[\d.]+s)?)", re.I)


def retry_after_seconds(message: str) -> float | None:
    """'Please try again in 1m14.3s' / 'Please retry in 18h45m33s' -> seconds; None if no wait is given."""
    m = _RETRY_RE.search(message or "")
    if not m or not m.group(1).strip():
        return None
    parts = {unit: value for value, unit in re.findall(r"([\d.]+)([hms])", m.group(1))}
    return float(parts.get("h", 0)) * 3600 + float(parts.get("m", 0)) * 60 + float(parts.get("s", 0))


class OpenAICompatLLM:
    # Free tiers allow a few requests a minute; wait it out rather than fail the run.
    RATE_LIMIT_WAITS = (10, 20, 40, 60, 60, 60)

    def __init__(self, model: str, base_url: str, api_key_env: str):
        import openai

        key = os.environ.get(api_key_env)
        if not key:
            raise LLMError(f"set {api_key_env} for {model}")
        self.model = model
        self.family = model_family(model)
        self._client = openai.OpenAI(base_url=base_url, api_key=key)

    def _parse_with_backoff(self, system: str, user: str, schema: type[T]):
        import time

        import openai

        for wait in (*self.RATE_LIMIT_WAITS, None):
            try:
                return self._client.chat.completions.parse(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    response_format=schema,
                )
            except (openai.RateLimitError, openai.InternalServerError) as e:
                body = getattr(getattr(e, "response", None), "text", "") or ""
                if "Request too large" in body:   # bigger than the per-minute limit itself: waiting never helps
                    raise LLMError(f"{self.model}: request is over the per-minute limit. {body[:200]}") from e
                told = retry_after_seconds(body)
                if told is not None and told > MAX_RATE_LIMIT_WAIT:   # e.g. a daily cap that resets tomorrow
                    raise LLMError(f"{self.model}: limit reached, resets in {told / 3600:.1f} h. {body[:300]}") from e
                if told is not None and wait is not None:
                    wait = max(wait, told + 2)                        # rolling windows: wait what the provider says
                if wait is None:
                    raise LLMError(f"{self.model}: still rate-limited or overloaded after retries ({e})") from e
                print(f"  {self.model}: {type(e).__name__}, waiting {wait}s", file=sys.stderr, flush=True)
                time.sleep(wait)

    def structured(self, system: str, user: str, schema: type[T], cache: bool = True) -> T:
        if cache and (hit := _cache.get(self.model, system, user, schema)) is not None:
            return hit
        completion = self._parse_with_backoff(system, user, schema)
        msg = completion.choices[0].message
        if msg.refusal or msg.parsed is None:
            raise LLMError(f"{self.model} returned no parseable output: {msg.refusal or msg.content!r}")
        if cache:
            _cache.put(self.model, system, user, schema, msg.parsed)
        return msg.parsed


Responder = Callable[[str, str, type[BaseModel]], BaseModel]


class FakeLLM:
    """Returns whatever `responder(system, user, schema)` builds. Records every call."""

    def __init__(self, responder: Responder | None = None, family: str = "fake", model: str = "fake"):
        self.responder = responder or default_fake_responder
        self.family = family
        self.model = model
        self.calls: list[tuple[str, str, str]] = []

    def structured(self, system: str, user: str, schema: type[T], cache: bool = True) -> T:
        self.calls.append((system, user, schema.__name__))
        out = self.responder(system, user, schema)
        return schema.model_validate(out.model_dump() if isinstance(out, BaseModel) else out)


def default_fake_responder(system: str, user: str, schema: type[BaseModel]) -> BaseModel:
    """Plausible canned output so the whole pipeline can run offline."""
    from askright import schema as s

    if schema is s.JudgeVerdict:
        return s.JudgeVerdict(
            correctness=4, clarity=4, level_fit=4, key_accuracy=4,
            bias_flag=False, bias_reason="", notes="fake judge",
        )
    if schema is s.AnswerPair:
        return s.AnswerPair(strong_answer="A complete, correct answer.", weak_answer="I am not sure.")
    if schema is s.Grade:
        weak = "not sure" in user.lower() or len(user) < 50
        return s.Grade(
            score=1 if weak else 4, essentials_hit=[not weak], method="no_attempt" if weak else "key_method",
            confidence=0.9, rationale="fake grader",
        )
    if schema is s.SyntheticAnswers:
        return s.SyntheticAnswers(weak="I am not sure.", average="Partly right answer with one idea.",
                                  strong="A complete, correct answer covering every essential idea.")
    if schema is s.BaselineBatch:
        return s.BaselineBatch(questions=["What is a JOIN in SQL?", "Explain GROUP BY with an example."])
    if schema is s.SkillExtraction:
        return s.SkillExtraction(skills=[])
    if schema is s.QuestionBatch:
        return s.QuestionBatch(questions=[])
    raise LLMError(f"no fake response for {schema.__name__}")


def get_llm(role: str) -> LLM:
    """role: 'generator', 'grader', 'judge' or 'baseline' (comparison source A)."""
    if config.LLM_MODE == "fake":
        return FakeLLM(family="fake-judge" if role == "judge" else "fake", model=f"fake-{role}")
    if role == "generator":
        return _model(config.GENERATOR_MODEL, config.GENERATOR_BASE_URL, config.GENERATOR_API_KEY_ENV)
    if role == "grader":
        return _model(config.GRADER_MODEL, config.GRADER_BASE_URL, config.GRADER_API_KEY_ENV)
    if role == "judge":
        return OpenAICompatLLM(config.JUDGE_MODEL, config.JUDGE_BASE_URL, config.JUDGE_API_KEY_ENV)
    if role == "baseline":
        return OpenAICompatLLM(config.BASELINE_MODEL, config.BASELINE_BASE_URL, config.BASELINE_API_KEY_ENV)
    raise ValueError(role)


def _model(model: str, base_url: str, api_key_env: str) -> LLM:
    if model_family(model) == "anthropic":
        return ClaudeLLM(model)
    return OpenAICompatLLM(model, base_url, api_key_env)


def check_families(generator: LLM, judge: LLM) -> None:
    if generator.family == judge.family:
        raise LLMError(
            f"judge ({judge.model}) must come from a different model family than the generator "
            f"({generator.model}); both are {generator.family}"
        )


def render(template_name: str, **values) -> str:
    """Load prompts/<name>.txt and fill $placeholders. Missing values raise KeyError."""
    from string import Template

    text = (config.PROMPTS / f"{template_name}.txt").read_text(encoding="utf-8")
    return Template(text).substitute(
        {k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, indent=2) for k, v in values.items()}
    )


def split_prompt(rendered: str) -> tuple[str, str]:
    """Prompt files hold a system part and a user part separated by a line '---USER---'."""
    system, _, user = rendered.partition("\n---USER---\n")
    if not user:
        raise ValueError("prompt file must contain a '---USER---' separator line")
    return system.strip(), user.strip()
