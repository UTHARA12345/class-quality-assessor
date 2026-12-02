"""Framework-free assessment engine.

One function, `assess_media`, turns a local media file (and optional .vtt) into a full assessment.
The Frappe runner and the Streamlit app both call it, so both produce identical results.
No database, no web framework: everything the caller must supply is a plain argument.
"""

from __future__ import annotations

import gc
import time
from typing import Callable

from class_quality.pipeline import features as F
from class_quality.pipeline import media as M
from class_quality.pipeline import rubric as R
from class_quality.pipeline import scoring as S
from class_quality.pipeline import transcript as T
from class_quality.pipeline import video as V
from class_quality.pipeline.improvement import build_improvement_plan
from class_quality.pipeline.insights import build_insights

Progress = Callable[[int, str], None]
Refiner = Callable[[list, dict, "dict | None", "dict | None", str], tuple]


def assess_media(
	media_path: str,
	*,
	settings: dict,
	rubric: list[dict],
	vtt_path: str | None = None,
	tutor: str | None = None,
	language: str | None = None,
	benchmarks: dict | None = None,
	refiner: Refiner | None = None,
	progress: Progress | None = None,
) -> dict:
	"""Analyse one recording. Raises ValueError for unusable input.

	settings: keys of defaults.DEFAULT_SETTINGS. rubric: enabled rubric dimension dicts.
	refiner: optional (items, tf, af, vf, transcript_text) -> (items, summary_or_None), e.g. an LLM.
	progress: optional callback (percent, message).
	"""
	say = progress or (lambda pct, msg: None)
	if not rubric:
		raise ValueError("No enabled rubric dimensions.")
	t0 = time.time()

	say(18, "Inspecting media container...")
	meta = M.probe_media(media_path)
	duration_sec = meta["duration_sec"]

	audio = None
	af = None
	if meta["has_audio"]:
		say(28, "Extracting audio track...")
		audio, sr = M.extract_mono_audio(media_path, sample_rate=16000)
		if not duration_sec:
			duration_sec = round(len(audio) / float(sr), 2)
		af = F.audio_features(audio, sr, long_silence_sec=int(settings.get("long_silence_sec") or 10))
	elif not vtt_path:
		raise ValueError("Recording has no audio track and no .vtt transcript was supplied.")

	asr_used = False
	asr_conf = 1.0
	detected_lang = language or ""
	if vtt_path:
		say(45, "Parsing supplied VTT transcript...")
		utterances = T.parse_vtt_file(vtt_path)
		if not utterances:
			raise ValueError("Supplied .vtt transcript contained no readable cues.")
	else:
		model = settings.get("whisper_model") or "small"
		say(45, f"Transcribing audio locally with Whisper ({model})...")
		asr_used = True
		utterances, detected_lang, asr_conf = T.transcribe_audio(
			audio,
			model_size=model,
			compute_type=settings.get("whisper_compute_type") or "int8",
			language=language,
			cache_model=bool(settings.get("cache_whisper_model", True)),
		)
		if not utterances:
			raise ValueError("No speech could be transcribed from the recording.")

	# Release decoded audio buffer (can exceed 200 MB on long recordings) before video decoding.
	audio = None
	gc.collect()

	tf = F.transcript_features(utterances, tutor_hint=tutor, duration_sec=duration_sec)
	transcript_text = T.format_transcript(utterances)

	vf = None
	if meta["has_video"]:
		say(68, "Sampling video frames and checking face/background...")
		frames = M.iter_video_frames(
			media_path,
			interval_sec=int(settings.get("frame_interval_sec") or 30),
			max_frames=int(settings.get("max_frames") or 120),
		)
		vf = V.video_features(frames)
		gc.collect()
	say(82, "Scoring rubric dimensions...")
	items = R.score_dimensions(rubric, tf, af, vf)
	llm_used = False
	llm_summary = None
	if refiner:
		say(88, "Refining evidence...")
		refined = refiner(items, tf, af, vf, transcript_text)
		if refined:
			items, llm_summary = refined
			llm_used = True

	say(94, "Computing final rating...")
	th = {
		"poor_below": float(settings["poor_below"]),
		"average_below": float(settings["average_below"]),
		"good_below": float(settings["good_below"]),
	}
	score = S.weighted_score(items)
	raw_rating = S.rating_for(score, th)
	rating, cap_reason = S.apply_visual_cap(
		raw_rating,
		vf,
		cap_enabled=bool(settings.get("visual_cap_enabled", True)),
		min_face_pct=float(settings.get("min_face_visible_pct") or 80.0),
	)
	tags = S.issue_tags(items, tf, af, vf)
	if cap_reason and "Visual quality cap" not in tags:
		tags.insert(0, "Visual quality cap")
	conf = S.confidence(score, th, tf, vf, items, asr_used, asr_conf)
	summary_html = S.build_summary(rating, score, items, cap_reason, tf)
	insights_html, insights_data = build_insights(
		utterances, tf, af, vf, items, score, rating, duration_sec, benchmarks or {}
	)
	plan_html, tips_html, plan_data = build_improvement_plan(
		items, tf, vf, insights_data, score, rating, th, cap_reason
	)

	return {
		"rating": rating,
		"score": score,
		"confidence": conf,
		"summary_html": summary_html,
		"llm_summary": llm_summary,
		"tags": tags,
		"plan_html": plan_html,
		"tips_html": tips_html,
		"plan_data": plan_data,
		"insights_html": insights_html,
		"insights_data": insights_data,
		"items": items,
		"transcript_text": transcript_text,
		"duration_sec": duration_sec,
		"language": detected_lang,
		"tutor": tf.get("tutor"),
		"raw_rating": raw_rating,
		"cap_reason": cap_reason,
		"thresholds": th,
		"seconds": int(round(time.time() - t0)),
		"features": {
			"media": meta,
			"transcript": tf,
			"audio": af,
			"video": vf,
			"meta": {
				"asr_used": asr_used,
				"asr_confidence": asr_conf,
				"llm_used": llm_used,
				"raw_rating_before_cap": raw_rating,
				"cap_reason": cap_reason,
			},
			"insights": insights_data,
			"improvement_plan": plan_data,
		},
	}
