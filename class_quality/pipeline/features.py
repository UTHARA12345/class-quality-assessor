"""Deterministic, explainable features from the transcript and the audio track."""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

import numpy as np

from class_quality.pipeline.transcript import Utterance, format_ts

AUDIO_PREFIX_RE = re.compile(r"^\s*audio shared by\s+", re.I)

GREETING_RE = re.compile(
	r"\b(hello|hi|hey|good\s+(morning|evening|afternoon|night)|welcome|namaste|namaskaram)\b", re.I
)
CHECKIN_RE = re.compile(
	r"\b(how\s+are\s+you|how\s+was\s+your|how'?s\s+your|how\s+is\s+your|how\s+have\s+you|"
	r"how\s+do\s+you\s+do|are\s+you\s+(fine|good|ready)|what\s+did\s+you\s+do|what'?s\s+your\s+name|"
	r"how\s+old\s+are\s+you|where\s+are\s+you\s+from)\b",
	re.I,
)
CLOSING_RE = re.compile(
	r"\b(bye|good\s*night|see\s+you|take\s+care|all\s+the\s+best|thank\s+you|thanks|next\s+class|next\s+session|"
	r"that'?s\s+all\s+for\s+today|we\s+will\s+meet|we'?ll\s+meet)\b",
	re.I,
)
WRAPUP_RE = re.compile(
	r"\b(any\s+(doubt|question|query)|do\s+you\s+have\s+any|today\s+we\s+(learned|learnt|did|covered)|"
	r"in\s+today'?s\s+class|to\s+(summari[sz]e|recap)|what\s+did\s+we\s+learn)\b",
	re.I,
)
HOMEWORK_RE = re.compile(
	r"\b(home\s*work|assignment|practice\s+(at\s+home|daily|everyday|these|this)|worksheet|"
	r"i\s+will\s+(send|share|give)|i'?ll\s+(send|share|give)|puzzles?\s+(for|to)\s+(practice|solve)|"
	r"solve\s+(these|this|some)\s+(at\s+home|puzzles?)|do\s+it\s+at\s+home|for\s+practice)\b",
	re.I,
)
MATERIAL_RE = re.compile(r"\b(video|youtube|link|pdf|article|share\s+(a|the)\s+(video|link))\b", re.I)
NEWJOINER_RE = re.compile(
	r"\b(new\s+(student|joiner|member|friend|kid)|just\s+join(ed)?|first\s+class|introduce\s+yourself|"
	r"tell\s+(me|us)\s+about\s+yourself|self[-\s]?introduction|welcome\s+to\s+(the|our)\s+class)\b",
	re.I,
)
PRAISE_RE = re.compile(
	r"\b(good|great|excellent|well\s+done|very\s+nice|nice|super|awesome|perfect|wonderful|fantastic|"
	r"correct|right|brilliant|amazing|superb|bravo|that'?s\s+it|keep\s+it\s+up|proud)\b",
	re.I,
)
NEGATIVE_RE = re.compile(
	r"\b(no\s*,?\s*no|wrong|i\s+told\s+you|listen\s+to\s+me|pay\s+attention|stop\s+it|don'?t\s+do|"
	r"what\s+are\s+you\s+doing|concentrate|you\s+are\s+not\s+listening)\b",
	re.I,
)
POLITE_RE = re.compile(r"\b(please|thank\s+you|thanks|sorry|excuse\s+me|welcome)\b", re.I)
EXPLAIN_RE = re.compile(
	r"\b(because|so\s+that|for\s+example|let'?s\s+see|look\s+at|you\s+can\s+see|first|second|then|next|"
	r"remember|the\s+reason|that\s+means|which\s+means)\b",
	re.I,
)


# ------------------------------------------------------------------ helpers


def norm_speaker(name: str) -> str:
	return AUDIO_PREFIX_RE.sub("", name or "").strip() or "Unknown"


def _words(text: str) -> list[str]:
	return re.findall(r"[A-Za-z']+", text)


def _ev(u: Utterance) -> dict:
	return {"ts": format_ts(u.start), "sec": round(u.start, 1), "speaker": u.speaker, "text": u.text[:220]}


def _name_tokens(name: str) -> list[str]:
	return [t.lower() for t in re.findall(r"[A-Za-z]{3,}", name)]


def _mentions_name(text_words: set[str], tokens: list[str]) -> bool:
	for tok in tokens:
		if tok in text_words:
			return True
		for w in text_words:
			if abs(len(w) - len(tok)) <= 2 and SequenceMatcher(None, w, tok).ratio() >= 0.8:
				return True
	return False


def identify_tutor(utts: list[Utterance], hint: str | None = None) -> str:
	"""Pick the tutor speaker. Uses the supplied tutor name when it matches a speaker, else a heuristic."""
	speakers = Counter(u.speaker for u in utts)
	if not speakers:
		return "Unknown"
	if hint:
		hint_tokens = set(_name_tokens(hint))
		best, best_score = None, 0.0
		for spk in speakers:
			toks = set(_name_tokens(spk))
			score = len(hint_tokens & toks)
			if not score:
				for a in hint_tokens:
					for b in toks:
						if SequenceMatcher(None, a, b).ratio() >= 0.8:
							score = max(score, 0.5)
			if score > best_score:
				best, best_score = spk, score
		if best:
			return best

	score: dict[str, float] = {}
	for spk in speakers:
		spk_utts = [u for u in utts if u.speaker == spk]
		words = sum(len(_words(u.text)) for u in spk_utts)
		questions = sum(1 for u in spk_utts if u.text.rstrip().endswith("?"))
		instr = sum(1 for u in spk_utts if EXPLAIN_RE.search(u.text) or HOMEWORK_RE.search(u.text))
		score[spk] = words + 4 * questions + 6 * instr
	return max(score, key=score.get)


# ------------------------------------------------------------------ transcript features


def transcript_features(utts: list[Utterance], tutor_hint: str | None, duration_sec: float) -> dict:
	"""Return a JSON-serialisable feature dict, including quotable evidence with timestamps."""
	utts = sorted(utts, key=lambda u: u.start)
	for u in utts:
		u.speaker = norm_speaker(u.speaker)

	if not utts:
		return {"empty": True, "evidence": {}}

	tutor = identify_tutor(utts, tutor_hint)
	span_end = max(duration_sec, utts[-1].end)
	span_min = max(span_end / 60.0, 1.0)

	tutor_utts = [u for u in utts if u.speaker == tutor]
	other = [u for u in utts if u.speaker != tutor]
	student_counts = Counter(u.speaker for u in other)
	students = [s for s, c in student_counts.items() if c >= 2]
	speakers_labelled = len({u.speaker for u in utts}) > 1

	tutor_words = sum(len(_words(u.text)) for u in tutor_utts)
	other_words = sum(len(_words(u.text)) for u in other)
	total_words = max(1, tutor_words + other_words)

	first_tutor = tutor_utts[0].start if tutor_utts else span_end
	open_window = first_tutor + 240  # first 4 min after tutor starts
	if tutor_utts:
		open_window = max(open_window, 240)
	last_window_start = max(0.0, span_end - 240)

	ev: dict[str, list[dict]] = {}

	# --- opening / rapport
	greet = [u for u in tutor_utts if u.start <= open_window and GREETING_RE.search(u.text)]
	checkin = [u for u in tutor_utts if u.start <= open_window and CHECKIN_RE.search(u.text)]
	ev["greeting"] = [_ev(u) for u in greet[:3]]
	ev["checkin"] = [_ev(u) for u in checkin[:3]]
	chitchat_students = {u.speaker for u in other if u.start <= open_window}

	# --- closing
	end_tutor = [u for u in tutor_utts if u.start >= last_window_start]
	closing = [u for u in end_tutor if CLOSING_RE.search(u.text)]
	wrapup = [u for u in tutor_utts if u.start >= span_end * 0.8 and WRAPUP_RE.search(u.text)]
	ev["closing"] = [_ev(u) for u in closing[-3:]]
	ev["wrapup"] = [_ev(u) for u in wrapup[:3]]

	# --- homework / material
	hw = [u for u in tutor_utts if HOMEWORK_RE.search(u.text)]
	mat = [u for u in tutor_utts if MATERIAL_RE.search(u.text)]
	ev["homework"] = [_ev(u) for u in hw[:3]]
	ev["material"] = [_ev(u) for u in mat[:3]]

	# --- new joiner
	nj = [u for u in utts if NEWJOINER_RE.search(u.text)]
	ev["new_joiner"] = [_ev(u) for u in nj[:3]]

	# --- individual attention
	call_counts: Counter = Counter()
	call_evidence: dict[str, dict] = {}
	for u in tutor_utts:
		words = {w.lower() for w in _words(u.text) if len(w) >= 3}
		for stu in students:
			if _mentions_name(words, _name_tokens(stu)):
				call_counts[stu] += 1
				call_evidence.setdefault(stu, _ev(u))
	ev["name_calls"] = list(call_evidence.values())[:6]

	# tutor question -> distinct student responders within 20s
	responders: set[str] = set()
	questions = [u for u in tutor_utts if u.text.rstrip().endswith("?")]
	q_with_reply = 0
	other_sorted = other
	j = 0
	for q in questions:
		replied = False
		while j < len(other_sorted) and other_sorted[j].start < q.start:
			j += 1
		k = j
		while k < len(other_sorted) and other_sorted[k].start <= q.end + 20:
			if other_sorted[k].speaker in students:
				responders.add(other_sorted[k].speaker)
				replied = True
			k += 1
		q_with_reply += replied
	ev["questions"] = [_ev(u) for u in questions[:4]]

	# --- participation
	student_turn_lens = [len(_words(u.text)) for u in other]
	student_long_turns = sum(1 for n in student_turn_lens if n >= 6)

	# --- tone (text)
	praise = [u for u in tutor_utts if PRAISE_RE.search(u.text)]
	negative = [u for u in tutor_utts if NEGATIVE_RE.search(u.text)]
	polite = [u for u in tutor_utts if POLITE_RE.search(u.text)]
	exclam = sum(u.text.count("!") for u in tutor_utts)
	ev["praise"] = [_ev(u) for u in praise[:4]]
	ev["negative"] = [_ev(u) for u in negative[:3]]

	# --- clarity (text): explanations and dead air between utterances
	explain = [u for u in tutor_utts if EXPLAIN_RE.search(u.text) and len(_words(u.text)) >= 6]
	ev["explanations"] = [_ev(u) for u in explain[:3]]
	gaps = []
	for a, b in zip(utts, utts[1:]):
		gap = b.start - a.end
		if gap >= 10:
			gaps.append({"start": round(a.end, 1), "ts": format_ts(a.end), "gap_sec": round(gap, 1)})
	asr_conf = float(np.mean([u.confidence for u in utts])) if utts else 0.0

	tutor_min = max(1.0, span_min)
	return {
		"empty": False,
		"speakers_labelled": speakers_labelled,
		"tutor": tutor,
		"students": students,
		"n_utterances": len(utts),
		"span_min": round(span_min, 1),
		"first_tutor_sec": round(first_tutor, 1),
		"tutor_word_share": round(tutor_words / total_words, 3),
		"tutor_words": tutor_words,
		"student_words": other_words,
		"student_speaker_count": len(students),
		"student_turns": len(other),
		"student_long_turns": student_long_turns,
		"tutor_questions": len(questions),
		"tutor_questions_per_min": round(len(questions) / tutor_min, 2),
		"questions_answered": q_with_reply,
		"distinct_responders": len(responders),
		"students_named": len(call_counts),
		"name_calls": int(sum(call_counts.values())),
		"greeting": bool(greet),
		"checkin": bool(checkin),
		"students_spoke_in_opening": len(chitchat_students),
		"closing_phrase": bool(closing),
		"wrapup_phrase": bool(wrapup),
		"homework_mentions": len(hw),
		"material_mentions": len(mat),
		"new_joiner_mentions": len(nj),
		"praise_count": len(praise),
		"praise_per_min": round(len(praise) / tutor_min, 2),
		"negative_count": len(negative),
		"polite_count": len(polite),
		"exclamations": exclam,
		"exclamations_per_min": round(exclam / tutor_min, 2),
		"explain_count": len(explain),
		"long_gaps": gaps[:10],
		"long_gap_count": len(gaps),
		"asr_confidence": round(asr_conf, 3),
		"evidence": ev,
	}


# ------------------------------------------------------------------ audio features


def _frame_db(audio: np.ndarray, sr: int, win_ms: int = 20) -> np.ndarray:
	n = int(sr * win_ms / 1000)
	usable = (len(audio) // n) * n
	if usable == 0:
		return np.array([-90.0])
	frames = audio[:usable].reshape(-1, n)
	# Compute RMS in chunks to avoid allocating a full float32 copy of long audio tracks.
	out = np.empty(len(frames), dtype=np.float32)
	step = 10000
	for i in range(0, len(frames), step):
		chunk = frames[i : i + step]
		rms = np.sqrt(np.mean(chunk * chunk, axis=1) + 1e-12)
		out[i : i + len(chunk)] = 20.0 * np.log10(rms)
	return out


def _pitch_semitone_std(audio: np.ndarray, sr: int, voiced_idx: np.ndarray, win_ms: int = 20) -> float:
	"""Rough pitch variability (semitone std) from autocorrelation on a sample of voiced frames."""
	if len(voiced_idx) < 50:
		return 0.0
	rng = np.random.default_rng(0)
	pick = rng.choice(voiced_idx, size=min(1500, len(voiced_idx)), replace=False)
	n = int(sr * win_ms / 1000)
	span = 2 * n  # 40 ms window for autocorrelation
	lo, hi = int(sr / 400), int(sr / 70)
	pitches = []
	for idx in pick:
		start = idx * n
		seg = audio[start : start + span]
		if len(seg) < span:
			continue
		seg = seg - seg.mean()
		if np.max(np.abs(seg)) < 1e-4:
			continue
		ac = np.correlate(seg, seg, mode="full")[span - 1 :]
		if ac[0] <= 0:
			continue
		ac = ac / ac[0]
		lag = lo + int(np.argmax(ac[lo:hi]))
		if ac[lag] > 0.4:
			pitches.append(sr / lag)
	if len(pitches) < 30:
		return 0.0
	semis = 12 * np.log2(np.array(pitches) / np.median(pitches))
	return float(np.std(semis))


def audio_features(audio: np.ndarray, sr: int, long_silence_sec: int = 10) -> dict:
	"""Loudness, silence and expressiveness proxies. These are weak, class-agnostic signals."""
	db = _frame_db(audio, sr)
	frame_sec = 0.02
	floor = float(np.percentile(db, 10))
	peak = float(np.percentile(db, 95))
	thr = floor + 0.30 * max(1.0, peak - floor)
	voiced = db > thr
	# 200 ms smoothing so gaps between words do not count as silence
	k = 10
	smooth = np.convolve(voiced.astype(np.float32), np.ones(k, dtype=np.float32) / k, mode="same") > 0.2

	# silences: runs of unvoiced frames >= threshold, ignoring the first/last 30 s
	long_runs = []
	run_start = None
	n = len(smooth)
	for i in range(n + 1):
		v = smooth[i] if i < n else True
		if not v and run_start is None:
			run_start = i
		elif v and run_start is not None:
			dur = (i - run_start) * frame_sec
			s_sec = run_start * frame_sec
			if dur >= long_silence_sec and s_sec > 30 and (n * frame_sec - s_sec) > 30:
				long_runs.append({"start": round(s_sec, 1), "ts": format_ts(s_sec), "sec": round(dur, 1)})
			run_start = None

	voiced_idx = np.where(smooth)[0]
	per_sec = []
	spf = int(1 / frame_sec)
	for s in range(0, n - spf, spf):
		seg = smooth[s : s + spf]
		if seg.mean() > 0.5:
			per_sec.append(float(db[s : s + spf][seg].mean()))
	loud_std = float(np.std(per_sec)) if len(per_sec) > 10 else 0.0

	return {
		"duration_sec": round(len(audio) / sr, 1),
		"noise_floor_db": round(floor, 1),
		"peak_db": round(peak, 1),
		"voiced_ratio": round(float(smooth.mean()), 3),
		"long_silence_count": len(long_runs),
		"long_silence_total_sec": round(sum(r["sec"] for r in long_runs), 1),
		"long_silences": long_runs[:10],
		"loudness_std_db": round(loud_std, 2),
		"pitch_std_semitones": round(_pitch_semitone_std(audio, sr, voiced_idx), 2),
		"signal_to_noise_db": round(peak - floor, 1),
	}
