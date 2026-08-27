"""HTTP-контракт Gateway (L4b) и сквозной проход урока (I4)."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf
import yaml
from fastapi.testclient import TestClient

from core.config import load_config
from core.types import AnalysisReport, Quality, Verdict, VerdictStatus, WordSpan
from server.app import create_app
from server.services import build_services

ROOT_CONFIG = {"app": {"data_dir": None}}


class StubAnalyzer:
    """Заглушка конвейера: маршруты проверяются без ML-моделей."""

    def __init__(self, pack) -> None:
        self._pack = pack
        self.settings = type("S", (), {"repeats": 1})()
        self.quality = Quality.OK

    def analyze(self, request):
        if self.quality is not Quality.OK:
            return AnalysisReport(
                quality=self.quality, alignment="failed", target_text=request.target_text,
                quality_reason="тестовый отказ",
            )
        phones = self._pack.g2p().to_phones(request.target_text)
        report = AnalysisReport(quality=Quality.OK, alignment="ok", target_text=request.target_text)
        report.target_phones = phones
        report.verdicts = [
            Verdict(index, phone.ipa, phone.ipa, VerdictStatus.CORRECT, 0.9, index * 100,
                    index * 100 + 80, phone.char_start, phone.char_end, phone.word_idx)
            for index, phone in enumerate(phones)
        ]
        report.words = [WordSpan(request.target_text, 0, len(request.target_text), False)]
        report.duration_ms = 900
        return report


@pytest.fixture
def client(tmp_path, config):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({"app": {"data_dir": str(tmp_path / "data")}}), encoding="utf-8"
    )
    services = build_services(load_config(config_path, root=config.root))
    services.analyzer = StubAnalyzer(services.pack)
    app = create_app(services)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client
    services.shutdown()


def wav_bytes(seconds: float = 1.0) -> io.BytesIO:
    buffer = io.BytesIO()
    times = np.arange(int(16000 * seconds)) / 16000
    signal = (0.2 * np.sin(2 * np.pi * 160 * times)).astype("float32")
    sf.write(buffer, signal, 16000, format="WAV")
    buffer.seek(0)
    return buffer


# --- курс ------------------------------------------------------------------


def test_health_reports_loaded_content(client):
    payload = client.get("/api/health").json()

    assert payload["lessons"] >= 8
    assert payload["pack"]


def test_course_map_marks_first_lesson_open(client):
    units = client.get("/api/course").json()["units"]

    assert units[0]["lessons"][0]["status"] == "open"


def test_lesson_hides_correct_answers(client):
    lesson = client.get("/api/lessons/l01-vowels").json()

    for exercise in lesson["exercises"]:
        assert "accepted" not in exercise
        assert "correct_idx" not in exercise


def test_locked_lesson_returns_error_envelope(client):
    response = client.get("/api/lessons/l03-consonants")

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "locked"


def test_missing_lesson_returns_not_found(client):
    response = client.get("/api/lessons/nope")

    assert response.status_code == 404
    assert set(response.json()["error"]) == {"code", "message"}


def test_exercise_check_reports_result(client):
    lesson = client.get("/api/lessons/l01-vowels").json()
    choice = next(item for item in lesson["exercises"] if item["type"] == "choice")

    response = client.post(
        "/api/exercises/check", json={"exercise_ref": f"l01-vowels:{choice['id']}", "answer": 0}
    )

    assert response.status_code == 200
    assert "passed" in response.json()


def test_speak_exercise_cannot_be_checked_as_text(client):
    lesson = client.get("/api/lessons/l01-vowels").json()
    speak = next(item for item in lesson["exercises"] if item["type"] == "speak")

    response = client.post(
        "/api/exercises/check", json={"exercise_ref": f"l01-vowels:{speak['id']}", "answer": "x"}
    )

    assert response.status_code == 400


# --- сквозной проход -------------------------------------------------------


def test_completing_lesson_creates_cards_and_opens_next(client):
    result = client.post("/api/lessons/l01-vowels/complete", json={"mistakes": 1}).json()

    assert result["next_lesson"] == "l02-stops"
    assert result["cards_created"] > 0
    assert client.get("/api/vocab/queue").json()["tasks"]


def test_review_moves_the_card_forward(client):
    client.post("/api/lessons/l01-vowels/complete", json={"mistakes": 0})
    task = client.get("/api/vocab/queue").json()["tasks"][0]

    result = client.post(
        "/api/vocab/review", json={"card_id": task["card_id"], "rating": "good", "kind": task["kind"]}
    ).json()

    assert result["due"]
    assert result["rating"] == "good"


def test_today_plan_is_assembled(client):
    plan = client.get("/api/today").json()

    assert [step["kind"] for step in plan["steps"]]


def test_progress_reports_lessons_and_vocabulary(client):
    client.post("/api/lessons/l01-vowels/complete", json={"mistakes": 0})

    progress = client.get("/api/progress?window=30d").json()

    assert progress["lessons"]["done"] == 1
    assert progress["vocabulary"]["total"] > 0


# --- звучание --------------------------------------------------------------


def test_attempt_returns_full_report(client):
    response = client.post(
        "/api/attempts",
        files={"audio": ("rec.wav", wav_bytes(), "audio/wav")},
        data={"target_text": "Ես թեյ եմ ուզում"},
    )

    payload = response.json()
    assert response.status_code == 200
    assert payload["quality"] == "ok"
    assert payload["summary"]["seen"] > 0
    assert payload["verdicts"][0]["char_start"] is not None


def test_attempt_without_target_is_rejected(client):
    response = client.post("/api/attempts", files={"audio": ("rec.wav", wav_bytes(), "audio/wav")})

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_rejected_recording_reports_reason(client):
    client.app.state.services.analyzer.quality = Quality.NOISY

    payload = client.post(
        "/api/attempts",
        files={"audio": ("rec.wav", wav_bytes(), "audio/wav")},
        data={"target_text": "Ես թեյ եմ ուզում"},
    ).json()

    assert payload["quality"] == "noisy"
    assert payload["quality_reason"]


def test_verdict_feedback_is_saved(client):
    attempt = client.post(
        "/api/attempts",
        files={"audio": ("rec.wav", wav_bytes(), "audio/wav")},
        data={"target_text": "թեյ"},
    ).json()

    response = client.post(
        f"/api/verdicts/{attempt['attempt_id']}/0/feedback", json={"feedback": "disagree"}
    )

    assert response.json() == {"saved": True}


def test_unknown_feedback_value_is_rejected(client):
    attempt = client.post(
        "/api/attempts",
        files={"audio": ("rec.wav", wav_bytes(), "audio/wav")},
        data={"target_text": "թեյ"},
    ).json()

    response = client.post(
        f"/api/verdicts/{attempt['attempt_id']}/0/feedback", json={"feedback": "maybe"}
    )

    assert response.status_code == 400


def test_phrases_can_be_filtered_by_contrast(client):
    payload = client.get("/api/phrases?contrast_id=aspirated-t").json()

    assert payload["phrases"]
    assert {phrase["contrast_id"] for phrase in payload["phrases"]} == {"aspirated-t"}


def test_abx_without_dataset_explains_itself(client):
    payload = client.post("/api/abx/next", json={}).json()

    assert payload["task"] is None
    assert "build_abx" in payload["message"]


# --- разговор --------------------------------------------------------------


def test_topics_are_listed(client):
    topics = client.get("/api/dialogue/topics").json()["topics"]

    assert topics and {"id", "title", "opening"} <= set(topics[0])


def test_dialogue_start_creates_session(client):
    topic = client.get("/api/dialogue/topics").json()["topics"][0]

    payload = client.post("/api/dialogue/start", json={"topic_id": topic["id"]}).json()

    assert payload["session_id"] > 0


def test_unknown_topic_is_not_found(client):
    response = client.post("/api/dialogue/start", json={"topic_id": "nope"})

    assert response.status_code == 404


# --- безопасность раздачи файлов -------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/api/abx/clip/..%2F..%2Fapp.db",
        "/api/dialogue/audio/..%2F..%2Fapp.db",
        "/api/audio/..%2F..%2F..%2Fconfig.default.yaml",
    ],
)
def test_file_endpoints_refuse_to_leave_their_directory(client, path):
    response = client.get(path)

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
