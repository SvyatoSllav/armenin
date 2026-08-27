"""Dialogue Engine: голосовой каскад и трёхслойная сводка (E4).

Только каскад ASR → LLM → TTS (D-06). Фонетических суждений LLM не выносит:
слой «звуки» собирается из вердиктов конвейера (D-16), а слой «грамматика
и слова» помечается как сгенерированный без гарантии.
"""

from __future__ import annotations

import json
import logging
import subprocess
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path

import httpx

from core.tts import LocalTts as Tts
from core.types import AnalysisRequest, Mode, SessionSummary, SoundNote, TurnResult

log = logging.getLogger(__name__)

MAX_LLM_NOTES = 5
LLM_DISCLAIMER = "от ИИ, без гарантии"


class LlmUnavailable(RuntimeError):
    """Собеседник недоступен: таймаут или ошибка endpoint (F4.1-С2)."""


class AsrUnavailable(RuntimeError):
    """Распознаватель речи не установлен."""


# --------------------------------------------------------------------------
# внешние сервисы каскада
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Transcript:
    """Расшифровка реплики и её надёжность (ОПТ-11)."""

    text: str
    avg_logprob: float = 0.0
    reliable: bool = True
    reason: str | None = None


class WhisperAsr:
    """Трек 1: распознавание реплики (faster-whisper, CPU int8)."""

    def __init__(self, model_id: str, compute_type: str, language: str,
                 min_avg_logprob: float = -1.0) -> None:
        self.model_id = model_id
        self.compute_type = compute_type
        self.language = language
        self.min_avg_logprob = min_avg_logprob

    @cached_property
    def _model(self):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise AsrUnavailable("faster-whisper не установлен") from exc
        try:
            return WhisperModel(self.model_id, device="cpu", compute_type=self.compute_type)
        except Exception as exc:  # noqa: BLE001 — модель может быть не скачана
            raise AsrUnavailable(f"модель ASR {self.model_id!r} не загружается: {exc}") from exc

    def transcribe(self, wav: Path) -> Transcript:
        segments, _ = self._model.transcribe(str(wav), language=self.language, vad_filter=True)
        collected = list(segments)
        text = " ".join(segment.text.strip() for segment in collected).strip()
        if not collected:
            return Transcript("", 0.0, False, "речь не распознана")
        confidence = sum(s.avg_logprob for s in collected) / len(collected)
        reliable = confidence >= self.min_avg_logprob
        return Transcript(
            text, confidence, reliable,
            None if reliable else "распознавание неуверенное — реплика не разбирается",
        )


class CrossCheckAsr:
    """ОПТ-4: вторая, независимая расшифровка реплики облачной моделью.

    Совпадение двух расшифровок означает, что цель для конвейера надёжна.
    Расхождение — реплика в анализ не идёт; беседа при этом не прерывается.
    """

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float,
                 max_distance: float, normalize=None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_distance = max_distance
        self._normalize = normalize or (lambda text: text.strip().lower())

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.model)

    def verify(self, wav: Path, text: str) -> tuple[bool, str | None]:
        if not self.configured:
            return True, None
        try:
            with open(wav, "rb") as handle:
                response = httpx.post(
                    f"{self.base_url}/audio/transcriptions",
                    files={"file": (wav.name, handle, "audio/wav")},
                    data={"model": self.model},
                    headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
                    timeout=self.timeout_s,
                )
            response.raise_for_status()
            other = response.json().get("text", "")
        except Exception as exc:  # noqa: BLE001 — недоступность облака не рушит беседу
            log.info("кросс-проверка недоступна (%s): реплика принимается как есть", exc)
            return True, None
        distance = _relative_distance(self._normalize(text), self._normalize(other))
        if distance <= self.max_distance:
            return True, None
        return False, f"расшифровки разошлись (расстояние {distance:.2f})"


def _relative_distance(left: str, right: str) -> float:
    """Расстояние Левенштейна, нормированное на длину."""
    if left == right:
        return 0.0
    if not left or not right:
        return 1.0
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        current = [i]
        for j, right_char in enumerate(right, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (left_char != right_char))
            )
        previous = current
    return previous[-1] / max(len(left), len(right))


class LlmClient:
    """OpenAI-совместимый endpoint из конфига. Роли: собеседник и слой сводки."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float,
                 max_tokens: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.model)

    def chat(self, messages: list[dict], max_tokens: int | None = None) -> str:
        if not self.configured:
            raise LlmUnavailable("LLM не настроен: заполните llm.base_url и llm.model")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": max_tokens or self.max_tokens,
                    "temperature": 0.7,
                },
                headers=headers,
                timeout=self.timeout_s,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:  # noqa: BLE001 — любая беда endpoint'а одинакова для UI
            raise LlmUnavailable(f"собеседник недоступен: {exc}") from exc


# --------------------------------------------------------------------------
# движок
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Turn:
    idx: int
    user_text: str
    reply_text: str
    reply_audio: str | None
    attempt_id: int | None = None
    analysis: str = "queued"

    def as_dict(self) -> dict:
        return {
            "idx": self.idx, "user_text": self.user_text, "reply_text": self.reply_text,
            "reply_audio": self.reply_audio, "attempt_id": self.attempt_id,
            "analysis": self.analysis,
        }


@dataclass(slots=True)
class Session:
    id: int
    topic_id: str
    turns: list[Turn] = field(default_factory=list)


class DialogueEngine:
    """Реализация протокола DialogueEngine."""

    def __init__(self, store, pack, stats, asr: WhisperAsr, tts: Tts, llm: LlmClient,
                 queue, analyzer, config, cross_check: "CrossCheckAsr | None" = None) -> None:
        self._store = store
        self._pack = pack
        self._stats = stats
        self._asr = asr
        self._tts = tts
        self._llm = llm
        self._queue = queue
        self._analyzer = analyzer
        self._config = config
        self._cross_check = cross_check
        self._sessions: dict[int, Session] = {}
        self._rejected = 0
        self._analyzed = 0

    # --- сессия ------------------------------------------------------------

    def start(self, user: int, topic_id: str) -> int:
        topic = self._pack.topic(topic_id)
        if topic is None:
            raise KeyError(f"нет темы {topic_id}")
        cursor = self._store.execute(
            "INSERT INTO dialogue_sessions (user_id, topic_id, started_at) VALUES (?,?,?)",
            (user, topic_id, datetime.now(timezone.utc).isoformat()),
        )
        session_id = int(cursor.lastrowid)
        self._sessions[session_id] = Session(session_id, topic_id)
        return session_id

    def opening(self, topic_id: str) -> str:
        topic = self._pack.topic(topic_id)
        return topic.opening if topic else ""

    # --- реплика -----------------------------------------------------------

    def turn(self, session_id: int, wav: Path, user: int = 1) -> TurnResult:
        session = self._session(session_id)
        transcript = self._asr.transcribe(wav)
        user_text = transcript.text
        reply_text = self._reply(session, user_text)
        audio_name = f"reply-{session_id}-{len(session.turns) + 1}.wav"
        audio_path = self._tts.synth(reply_text, self._store.audio_dir / audio_name)
        turn = Turn(
            idx=len(session.turns) + 1,
            user_text=user_text,
            reply_text=reply_text,
            reply_audio=audio_name if audio_path else None,
        )
        session.turns.append(turn)
        self._enqueue_analysis(session, turn, wav, user, transcript)
        self._save_transcript(session)
        return TurnResult(
            user_text=turn.user_text,
            reply_text=turn.reply_text,
            reply_audio_path=turn.reply_audio,
            turn_idx=turn.idx,
            attempt_id=turn.attempt_id,
            analysis=turn.analysis,
        )

    def _reply(self, session: Session, user_text: str) -> str:
        messages = [{"role": "system", "content": self._system_prompt(session.topic_id)}]
        history = int(self._config("dialogue.history_turns", 8))
        for turn in session.turns[-history:]:
            messages.append({"role": "user", "content": turn.user_text})
            messages.append({"role": "assistant", "content": turn.reply_text})
        messages.append({"role": "user", "content": user_text})
        return self._llm.chat(messages)

    def _system_prompt(self, topic_id: str) -> str:
        topic = self._pack.topic(topic_id)
        vocabulary = ", ".join(self._known_words(topic))
        base = self._pack.base_prompt().replace("{vocab}", vocabulary)
        return f"{base}\n\n{topic.prompt if topic else ''}"

    def _known_words(self, topic, limit: int = 120) -> list[str]:
        """Словарь собеседника — слова пройденных юнитов (F4.1)."""
        rows = self._store.query(
            "SELECT word FROM vocab_cards ORDER BY COALESCE(freq_rank, 999999) LIMIT ?", (limit,)
        )
        return [row["word"] for row in rows]

    # --- фоновый анализ ----------------------------------------------------

    def _enqueue_analysis(
        self, session: Session, turn: Turn, wav: Path, user: int, transcript: Transcript
    ) -> None:
        """Разбор реплики не задерживает ответ (F4.2-С1).

        Ненадёжная цель в конвейер не идёт: её вклад — только шум в статистике
        (ОПТ-11), а расхождение двух расшифровок означает то же самое (ОПТ-4).
        """
        if self._config("dialogue.analysis", "full") != "full" or not turn.user_text:
            turn.analysis = "skipped"
            return
        if not transcript.reliable:
            turn.analysis = "skipped"
            self._rejected += 1
            log.info("реплика %d не разбирается: %s", turn.idx, transcript.reason)
            return
        if self._cross_check is not None:
            agreed, reason = self._cross_check.verify(wav, turn.user_text)
            if not agreed:
                turn.analysis = "skipped"
                self._rejected += 1
                log.info("реплика %d не разбирается: %s", turn.idx, reason)
                return
        self._analyzed += 1
        stored = self._store.audio_dir / f"turn-{session.id}-{turn.idx}.wav"
        stored.write_bytes(wav.read_bytes())
        self._queue.submit(session.id, lambda: self._analyze_turn(session, turn, stored, user))

    def _analyze_turn(self, session: Session, turn: Turn, wav: Path, user: int) -> None:
        turn.analysis = "running"
        report = self._analyzer.analyze(AnalysisRequest(wav, turn.user_text, Mode.DIALOGUE))
        from server.persistence import save_attempt

        turn.attempt_id = save_attempt(
            self._store, report, user=user, mode=Mode.DIALOGUE, session_id=session.id,
            asr_text=turn.user_text,
        )
        turn.analysis = "done"
        self._save_transcript(session)

    # --- сводка ------------------------------------------------------------

    @property
    def rejection_share(self) -> float:
        """Доля отсеянных реплик — гейт ОПТ-4 требует не больше 25%."""
        total = self._analyzed + self._rejected
        return self._rejected / total if total else 0.0

    def finish(self, session_id: int, user: int = 1) -> SessionSummary:
        session = self._session(session_id)
        self._queue.drain(session_id, timeout=120)
        self._store.execute(
            "UPDATE dialogue_sessions SET finished_at = ? WHERE id = ?",
            (datetime.now(timezone.utc).isoformat(), session_id),
        )
        sounds, message = self._sounds_layer(session_id, user)
        return SessionSummary(
            session_id=session_id,
            turns=len(session.turns),
            sounds=sounds,
            sounds_message=message,
            llm_notes=self._llm_layer(session),
            words=self._words_layer(session),
        )

    def _sounds_layer(self, session_id: int, user: int) -> tuple[list[SoundNote], str | None]:
        stats = self._stats.session_phonemes(session_id, user)
        published = self._stats.stable_problems(stats)
        if not published:
            return [], "мало материала, поговорим дольше"
        contrasts = self._pack.contrasts()
        notes = []
        for stat in published:
            contrast = contrasts.by_id(stat.contrast_id) if stat.contrast_id else None
            notes.append(
                SoundNote(
                    phoneme=self._pack.inventory.display(stat.phoneme),
                    contrast_id=stat.contrast_id,
                    seen=stat.seen,
                    wrong=stat.wrong,
                    weight=stat.weight,
                    instruction=contrast.instruction if contrast else "",
                )
            )
        return notes, None

    def _llm_layer(self, session: Session) -> list[dict]:
        """Грамматика и слова — от LLM, с пометкой и без фонетики (D-16)."""
        if not session.turns:
            return []
        transcript = "\n".join(f"{t.idx}. {t.user_text}" for t in session.turns if t.user_text)
        prompt = (
            "Ниже реплики изучающего восточноармянский язык, распознанные автоматически.\n"
            f"{transcript}\n\n"
            f"Дай не более {MAX_LLM_NOTES} замечаний по грамматике и выбору слов, по-русски. "
            "О произношении и звуках не пиши ничего — их оценивает другая система. "
            "Ответ верни строгим JSON-массивом объектов "
            '[{"turn": номер_реплики, "note": "замечание", "better": "как сказать лучше"}].'
        )
        try:
            raw = self._llm.chat([{"role": "user", "content": prompt}], max_tokens=600)
        except LlmUnavailable as exc:
            log.info("слой сводки от LLM не собран: %s", exc)
            return []
        return [note | {"source": LLM_DISCLAIMER} for note in self._parse_notes(raw)]

    def _parse_notes(self, raw: str) -> list[dict]:
        start, end = raw.find("["), raw.rfind("]")
        if start < 0 or end < 0:
            return []
        try:
            notes = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return []
        return [note for note in notes if isinstance(note, dict)][:MAX_LLM_NOTES]

    def _words_layer(self, session: Session) -> list[dict]:
        """Слова, сказанные не на изучаемом языке: кандидаты в карточки (F2.1-С2)."""
        low, high = self._pack.manifest.get("unicode_range", [0, 0])
        foreign: dict[str, int] = {}
        for turn in session.turns:
            for token in turn.user_text.split():
                word = token.strip(".,!?;:՞՜։\"'()").lower()
                if word and not self._in_script(word, low, high):
                    foreign[word] = foreign.get(word, 0) + 1
        return [
            {"word": word, "count": count, "translation": None}
            for word, count in sorted(foreign.items(), key=lambda item: -item[1])
        ]

    def _in_script(self, word: str, low: int, high: int) -> bool:
        letters = [ch for ch in word if unicodedata.category(ch).startswith("L")]
        if not letters:
            return True
        return all(low <= ord(ch) <= high for ch in letters)

    # --- служебное ---------------------------------------------------------

    def _session(self, session_id: int) -> Session:
        session = self._sessions.get(session_id)
        if session is None:
            row = self._store.one(
                "SELECT topic_id, transcript FROM dialogue_sessions WHERE id = ?", (session_id,)
            )
            if row is None:
                raise KeyError(f"нет сессии {session_id}")
            session = Session(session_id, row["topic_id"])
            for item in json.loads(row["transcript"] or "[]"):
                session.turns.append(Turn(**item))
            self._sessions[session_id] = session
        return session

    def _save_transcript(self, session: Session) -> None:
        self._store.execute(
            "UPDATE dialogue_sessions SET transcript = ? WHERE id = ?",
            (json.dumps([turn.as_dict() for turn in session.turns], ensure_ascii=False),
             session.id),
        )
