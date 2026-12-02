"""VTT transcript parser and local faster-whisper speech-to-text."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

TS_RE = re.compile(
	r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
TAG_RE = re.compile(r"<[^>]+>")


@dataclass
class Utterance:
	start: float
	end: float
	speaker: str
	text: str
	confidence: float = 1.0

	@property
	def duration(self) -> float:
		return max(0.0, self.end - self.start)


def format_ts(sec: float) -> str:
	sec = max(0, int(round(sec)))
	h, rem = divmod(sec, 3600)
	m, s = divmod(rem, 60)
	return f"{h:02d}:{m:02d}:{s:02d}"


def _to_sec(h: str | None, m: str, s: str, ms: str) -> float:
	return (int(h) if h else 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_vtt(content: str) -> list[Utterance]:
	"""Parse WebVTT (Zoom/Meet style `Speaker: text` or plain cues) into Utterance list."""
	utterances: list[Utterance] = []
	blocks = re.split(r"\r?\n\r?\n+", content.lstrip("\ufeff").strip())
	for block in blocks:
		lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
		if not lines or lines[0].upper().startswith("WEBVTT") or lines[0].upper().startswith("NOTE"):
			continue
		ts_idx = None
		for i, ln in enumerate(lines):
			if "-->" in ln:
				ts_idx = i
				break
		if ts_idx is None:
			continue
		m = TS_RE.search(lines[ts_idx])
		if not m:
			continue
		start = _to_sec(m.group(1), m.group(2), m.group(3), m.group(4))
		end = _to_sec(m.group(5), m.group(6), m.group(7), m.group(8))
		body = " ".join(lines[ts_idx + 1 :])
		body = TAG_RE.sub("", body).strip()
		if not body:
			continue

		speaker = "Unknown"
		text = body
		if ":" in body:
			head, rest = body.split(":", 1)
			# Avoid splitting timestamps or URLs; speaker names are short
			if 1 <= len(head.strip()) <= 45 and not head.strip().isdigit() and rest.strip():
				speaker = head.strip()
				text = rest.strip()

		utterances.append(Utterance(start=start, end=end, speaker=speaker, text=text, confidence=1.0))
	return utterances


def parse_vtt_file(path: str) -> list[Utterance]:
	if not os.path.exists(path):
		raise ValueError("Transcript file not found.")
	with open(path, encoding="utf-8", errors="replace") as f:
		return parse_vtt(f.read())


_WHISPER_CACHE: dict[tuple[str, str], object] = {}


def _get_whisper_model(model_size: str, compute_type: str):
	key = (model_size, compute_type)
	if key not in _WHISPER_CACHE:
		from faster_whisper import WhisperModel

		_WHISPER_CACHE[key] = WhisperModel(model_size, device="cpu", compute_type=compute_type)
	return _WHISPER_CACHE[key]


def transcribe_audio(
	audio: np.ndarray,
	model_size: str = "small",
	compute_type: str = "int8",
	language: str | None = None,
	cache_model: bool = True,
) -> tuple[list[Utterance], str, float]:
	"""Transcribe float32 16 kHz mono audio locally with faster-whisper.

	Returns (utterances, detected_language, avg_confidence).
	"""
	if cache_model:
		model = _get_whisper_model(model_size or "small", compute_type or "int8")
	else:
		from faster_whisper import WhisperModel

		model = WhisperModel(model_size or "small", device="cpu", compute_type=compute_type or "int8")
	lang_arg = (language or "").strip() or None
	segments, info = model.transcribe(
		audio,
		language=lang_arg,
		vad_filter=True,
		vad_parameters={"min_silence_duration_ms": 600},
		beam_size=1,
	)
	utterances: list[Utterance] = []
	probs: list[float] = []
	for seg in segments:
		txt = (seg.text or "").strip()
		if not txt:
			continue
		# Convert avg_logprob (~ -2..0) into a 0..1 confidence heuristic
		lp = getattr(seg, "avg_logprob", -0.5)
		conf = max(0.0, min(1.0, float(np.exp(lp))))
		probs.append(conf)
		utterances.append(
			Utterance(
				start=float(seg.start),
				end=float(seg.end),
				speaker="Speaker",
				text=txt,
				confidence=round(conf, 3),
			)
		)

	detected = getattr(info, "language", None) or lang_arg or "en"
	avg_conf = round(float(np.mean(probs)), 3) if probs else 0.0
	return utterances, detected, avg_conf


def format_transcript(utterances: list[Utterance], max_chars: int = 120_000) -> str:
	lines = [f"[{format_ts(u.start)}] {u.speaker}: {u.text}" for u in utterances]
	out = "\n".join(lines)
	if len(out) > max_chars:
		out = out[:max_chars] + "\n... [truncated]"
	return out
