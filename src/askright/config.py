"""Paths, models and thresholds in one place. Override models with environment variables."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("AR_ROOT", Path(__file__).resolve().parents[2]))


def _load_dotenv(path: Path) -> None:
    """Read KEY=value lines from .env (gitignored). Real environment variables win; blank values are skipped."""
    if os.environ.get("AR_NO_DOTENV") or not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.removeprefix("export ").strip(), value.split(" #", 1)[0].strip().strip("'\"")
        if value:
            os.environ.setdefault(key, value)


_load_dotenv(ROOT / ".env")
DATA = ROOT / "data"
# AR_STUDY=synthetic runs everything in study/synthetic/: a copy of the bank, its own gold files, answers and
# reports, with simulated people instead of real ones. Real metrics never read from there.
STUDY = os.environ.get("AR_STUDY", "").strip()
WORK = ROOT / "study" / STUDY if STUDY else ROOT
BANK = Path(os.environ.get("AR_BANK_DIR", WORK / "bank"))
EXAMPLE_BANK = ROOT / "bank" / "examples"   # made-up sample questions, safe to publish
PROMPTS = ROOT / "prompts"
GOLD = WORK / "gold"
REPORTS = WORK / "reports"
CACHE = ROOT / ".cache"

SKILL_MAP_CSV = DATA / "skill_map.csv"
DISABLED_TXT = BANK / "disabled.txt"
SEED_BANK = DATA / "seed_questions.jsonl"
ANSWERS_DIR = (WORK / "answers") if STUDY else DATA / "answers"
ANSWERS_JSONL = ANSWERS_DIR / "answers.jsonl"
USER_REPORTS_JSONL = ANSWERS_DIR / "question_reports.jsonl"
SYNTHETIC_JSONL = ANSWERS_DIR / "synthetic.jsonl"
COMPARISON = WORK / "comparison"
CHECKS = (WORK / "checks") if STUDY else DATA / "checks"

# Hosted demo: answers and reports are pushed to this private Hugging Face dataset repo,
# because a Space's disk is wiped on restart. The disabled list is read from it too.
ANSWERS_DATASET = os.environ.get("AR_ANSWERS_DATASET")   # e.g. "your-hf-name/askright-answers"
SPACE_ID = os.environ.get("AR_SPACE_ID")                 # e.g. "your-hf-name/askright"

# Generator and grader come from one model family, the judge from another,
# so no model approves its own output.
GENERATOR_MODEL = os.environ.get("AR_GENERATOR_MODEL", "claude-opus-5-5")
GRADER_MODEL = os.environ.get("AR_GRADER_MODEL", "claude-opus-5-5")
JUDGE_MODEL = os.environ.get("AR_JUDGE_MODEL", "gemini-3.5-flash-lite")
# Any OpenAI-compatible endpoint works for the judge (Gemini, OpenAI, Groq, a local Ollama).
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
JUDGE_BASE_URL = os.environ.get("AR_JUDGE_BASE_URL", GEMINI_BASE_URL)
JUDGE_API_KEY_ENV = os.environ.get("AR_JUDGE_API_KEY_ENV", "GEMINI_API_KEY")
# Comparison source A ("made on the fly, the way it's done today"). To mirror a ChatGPT-based flow, point
# these at OpenAI: AR_BASELINE_BASE_URL=https://api.openai.com/v1, AR_BASELINE_API_KEY_ENV=OPENAI_API_KEY.
BASELINE_MODEL = os.environ.get("AR_BASELINE_MODEL", JUDGE_MODEL)
BASELINE_BASE_URL = os.environ.get("AR_BASELINE_BASE_URL", JUDGE_BASE_URL)
BASELINE_API_KEY_ENV = os.environ.get("AR_BASELINE_API_KEY_ENV", JUDGE_API_KEY_ENV)
# A generator or grader model whose name doesn't start with "claude" goes through an OpenAI-compatible
# endpoint too, by default Gemini's: AR_GRADER_MODEL=gemini-3.5-flash-lite is enough to grade with only a
# Gemini key. The generator must still come from a different family than the judge.
GENERATOR_BASE_URL = os.environ.get("AR_GENERATOR_BASE_URL", GEMINI_BASE_URL)
GENERATOR_API_KEY_ENV = os.environ.get("AR_GENERATOR_API_KEY_ENV", "GEMINI_API_KEY")
GRADER_BASE_URL = os.environ.get("AR_GRADER_BASE_URL", GEMINI_BASE_URL)
GRADER_API_KEY_ENV = os.environ.get("AR_GRADER_API_KEY_ENV", "GEMINI_API_KEY")

# "fake" makes every LLM call return canned output: used by tests and offline dry runs.
LLM_MODE = os.environ.get("AR_LLM_MODE", "live")

LEVELS = ("beginner", "intermediate", "advanced")
LEVEL_CODES = {"beginner": "beg", "intermediate": "int", "advanced": "adv"}
QUESTION_TYPES = ("concept", "scenario", "behavioural", "numeric")
DEMANDS = ("recall", "concept", "application", "debugging", "problem-solving")

# Gate thresholds (starting values; tune after the first 50 human-reviewed questions).
DUPLICATE_COSINE = 0.90
JUDGE_PASS_MIN = 4          # every judge score >= 4 -> pass
JUDGE_REJECT_MAX = 2        # any judge score <= 2 -> rejected
BATCH_FIRST_PASS_MIN = 0.80
ANSWERABILITY_STRONG_MIN = 4
ANSWERABILITY_WEAK_MAX = 2

# Coverage per role/skill/level cell.
CELL_MIN_QUESTIONS = 5
CELL_MIN_SUBTOPICS = 3
CELL_MIN_DEMANDS = 2
CELL_MAX_SUBTOPIC_SHARE = 0.40
CELL_MAX_RECALL_NONBEGINNER = 1
GEN_ROUND_SIZE = 10
GEN_MAX_ROUNDS = 3

# Grader.
GRADER_LOW_CONFIDENCE = 0.6
KAPPA_OVERALL_MIN = 0.70
KAPPA_SLICE_MIN = 0.60

# Calibration.
PASS_SCORE = 4              # rubric score counted as "passed" for difficulty p
CALIBRATION_MIN_ANSWERS = 30
# answer sources that count in calibration and simulation; simulated ones only inside a study
COUNTED_SOURCES = ("real", "simulated") if STUDY else ("real",)
P_RANGE = (0.3, 0.8)
R_MIN = 0.2

# Judge accuracy on planted bad questions.
PLANTED_MAX_APPROVED_SHARE = 0.10   # 4 of 40 in the full plan, 2 of 20 in the solo plan
PLANTED_MAX_PER_TYPE = 2
