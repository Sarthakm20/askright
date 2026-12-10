"""Mock-interview demo. Run: streamlit run app/streamlit_app.py

Stores no names: each volunteer gets a random id. Every question has a "Report this question" box.
The disabled list is re-read every 5 minutes, so a reported question stops being served without a release.
"""

from __future__ import annotations

import datetime as dt
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from askright import bank, config, hosted  # noqa: E402
from askright.interview import MockInterview, ScreeningForm  # noqa: E402
from askright.schema import append_jsonl  # noqa: E402

FORMS_DIR = config.BANK / "forms"


@st.cache_data(ttl=300)   # re-read every 5 minutes, so a disabled question stops being served without a release
def load_questions(include_drafts: bool):
    hosted.pull_bank()   # hosted demo only: questions and disabled list come from the private dataset repo
    return bank.served(bank.load(), bank.disabled_ids(), include_drafts=include_drafts)


ANSWERS_FILE, REPORTS_FILE = hosted.answer_paths()
UPLOADER = hosted.scheduler()   # None when running locally


def log(path, record: dict) -> None:
    if UPLOADER is None:
        append_jsonl(path, record)
        return
    with UPLOADER.lock:   # don't let an upload read a half-written line
        append_jsonl(path, record)


@st.cache_resource
def grader_llm():
    try:
        from askright.llm import get_llm

        return get_llm("grader")
    except Exception as e:  # no key configured: answers are stored ungraded
        st.session_state["grader_error"] = str(e)
        return None


def new_session(mode: str, questions, skills, form: str | None):
    st.session_state.candidate_id = st.session_state.get("candidate_id") or f"c-{uuid.uuid4().hex[:8]}"
    st.session_state.session_id = uuid.uuid4().hex[:10]
    if mode == "Mock (adaptive)":
        st.session_state.engine = MockInterview(questions, skills=skills, max_questions=8)
    else:
        lines = (FORMS_DIR / form).read_text().splitlines()
        ids = [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]
        st.session_state.engine = ScreeningForm(questions, ids)
    st.session_state.current = st.session_state.engine.next_question()
    st.session_state.last = None


st.set_page_config(page_title="AskRight · mock interview", page_icon="🎯")
st.title("Mock interview · Data Analyst")
st.caption(
    "Pilot version. Your answers are stored under a random id, with no name or contact details, "
    "and are used to improve the questions and the grader. By continuing you agree to this."
)

with st.sidebar:
    mode = st.radio("Mode", ["Mock (adaptive)", "Screening (fixed set)"])
    phase = st.selectbox("Session type", ["mock", "pilot", "calibration"], help="Tags answers for later analysis")
    # The hosted demo only ever serves approved questions; drafts are a local development aid.
    include_drafts = not hosted.enabled() and st.checkbox("Include questions not yet approved (development only)",
                                                          value=False)
    questions = load_questions(include_drafts)
    skills = sorted({q.skill for q in questions})
    chosen = st.multiselect("Skills", skills, default=skills) if mode.startswith("Mock") else skills
    forms = sorted(p.name for p in FORMS_DIR.glob("*.txt")) if FORMS_DIR.exists() else []
    form = st.selectbox("Screening form", forms) if mode.startswith("Screening") and forms else None
    can_start = bool(questions) and (mode.startswith("Mock") or form)
    if st.button("Start new session", type="primary", disabled=not can_start):
        new_session(mode, [q for q in questions if q.skill in chosen], chosen, form)
    st.caption(f"{len(questions)} questions available")

if not questions:
    st.info("No approved questions yet." + ("" if hosted.enabled() else
            " Tick 'Include questions not yet approved' to try the demo with drafts."))
    st.stop()
if "engine" not in st.session_state:
    st.info("Choose a mode and press **Start new session**.")
    st.stop()

engine = st.session_state.engine
q = st.session_state.current

if st.session_state.last:
    st.success(st.session_state.last)

if q is None:
    st.header("Session complete")
    if isinstance(engine, MockInterview):
        st.table(engine.summary())
    else:
        st.metric("Average score", f"{engine.total():.2f} / 5")
    st.caption(f"Your id: {st.session_state.candidate_id}")
    st.stop()

st.subheader(f"{q.skill.replace('_', ' ').title()} · {q.level}")
st.write(q.question)
answer = st.text_area("Your answer", key=f"ans-{q.id}", height=180)

if st.button("Submit answer", disabled=not answer.strip()):
    llm = grader_llm()
    score = confidence = None
    needs_human, reason = True, "not graded (grader unavailable)"
    if llm is not None:
        from askright.grader import grade_answer

        res = grade_answer(llm, q, answer)
        score, confidence = res.grade.score, res.grade.confidence
        needs_human, reason = res.needs_human, res.reason
    log(ANSWERS_FILE, {
        "candidate_id": st.session_state.candidate_id, "session_id": st.session_state.session_id,
        "question_id": q.id, "answer": answer, "ai_score": score, "score": score, "confidence": confidence,
        "needs_human": needs_human, "reason": reason, "phase": phase, "source": "real",
        "mode": "mock" if isinstance(engine, MockInterview) else "screening",
        "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    })
    move = engine.record(q, score or 0, confident=score is not None and not needs_human)
    st.session_state.last = (f"Scored {score}/5." if score is not None else "Answer saved for grading.") + (
        f" Level {move}." if move else "")
    st.session_state.current = engine.next_question()
    st.rerun()

with st.expander("Report this question"):
    why = st.text_area("What is wrong with it?", key=f"rep-{q.id}")
    if st.button("Send report", disabled=not why.strip()):
        log(REPORTS_FILE, {
            "question_id": q.id, "reason": why, "candidate_id": st.session_state.candidate_id,
            "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        })
        st.toast("Thanks. A person will check this question today.")
