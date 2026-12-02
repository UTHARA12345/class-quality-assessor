"""End-to-end Class Recording assessment runner (invoked from RQ worker or directly in tests/CLI)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import frappe

from class_quality.pipeline import features as F
from class_quality.pipeline import llm as L
from class_quality.pipeline import media as M
from class_quality.pipeline import rubric as R
from class_quality.pipeline import scoring as S
from class_quality.pipeline import transcript as T
from class_quality.pipeline import video as V
from class_quality.pipeline.improvement import build_improvement_plan
from class_quality.pipeline.insights import build_insights


def _resolve_site_file(file_url: str) -> str:
	if not file_url:
		raise ValueError("File URL is empty.")
	if file_url.startswith("/private/files/"):
		return frappe.get_site_path("private", "files", file_url.split("/private/files/", 1)[1])
	if file_url.startswith("/files/"):
		return frappe.get_site_path("public", "files", file_url.split("/files/", 1)[1])
	raise ValueError(f"Unsupported local file URL: {file_url}")


def _publish(name: str, pct: int, msg: str, user: str | None = None, done: bool = False):
	frappe.db.set_value("Class Recording", name, "progress", pct, update_modified=False)
	frappe.db.commit()
	frappe.publish_realtime(
		"class_quality_progress",
		{"name": name, "pct": pct, "msg": msg, "done": done},
		user=user,
	)


def _benchmarks(exclude_name: str) -> dict:
	"""Average score per human label across other labelled reference classes (leave-one-out)."""
	rows = frappe.get_all(
		"Class Recording",
		filters={"is_reference": 1, "status": "Done", "name": ["!=", exclude_name]},
		fields=["human_label", "score"],
	)
	by: dict[str, list[float]] = {}
	for r in rows:
		if r.score is not None:
			by.setdefault(r.human_label, []).append(float(r.score))
	avg = lambda k: round(sum(by[k]) / len(by[k]), 1) if by.get(k) else None
	return {
		"excellent_avg_score": avg("Excellent"),
		"good_avg_score": avg("Good"),
		"average_avg_score": avg("Average"),
		"poor_avg_score": avg("Poor"),
		"n_reference": len(rows),
	}


def _load_reference_examples(exclude_name: str) -> list[dict]:
	"""Fetch up to 3 already-processed reference samples (leave-one-out: never includes exclude_name)."""
	rows = frappe.get_all(
		"Class Recording",
		filters={"is_reference": 1, "status": "Done", "name": ["!=", exclude_name]},
		fields=["name", "human_label", "human_notes", "score", "features_json"],
		limit=6,
	)
	picked = []
	seen_labels = set()
	for r in rows:
		if r.human_label in seen_labels:
			continue
		seen_labels.add(r.human_label)
		summary_feats = {}
		if r.features_json:
			try:
				parsed = json.loads(r.features_json)
				tf = parsed.get("transcript") or {}
				vf = parsed.get("video") or {}
				summary_feats = {
					"tutor_word_share": tf.get("tutor_word_share"),
					"students_named": tf.get("students_named"),
					"praise_per_min": tf.get("praise_per_min"),
					"homework_mentions": tf.get("homework_mentions"),
					"bg_8x8_pct": vf.get("bg_8x8_pct"),
					"face_visible_pct": vf.get("face_visible_pct"),
				}
			except Exception:
				pass
		picked.append(
			{
				"human_label": r.human_label,
				"reviewer_notes": r.human_notes or "",
				"features": summary_feats,
			}
		)
		if len(picked) >= 3:
			break
	return picked


def run(name: str, user: str | None = None):
	"""Execute the assessment pipeline for Class Recording `name`."""
	t0 = time.time()
	user = user or frappe.session.user
	doc = frappe.get_doc("Class Recording", name)
	settings = frappe.get_single("Class Quality Settings")

	frappe.db.set_value(
		"Class Recording",
		name,
		{"status": "Processing", "progress": 5, "error_message": ""},
		update_modified=False,
	)
	frappe.db.commit()

	try:
		with M.create_temp_dir() as tmp:
			# 1. Resolve media path (local private upload OR download link)
			if doc.source_type == "Link":
				_publish(name, 10, "Downloading recording from link...", user)
				max_bytes = int(settings.max_upload_mb or 2048) * 1024 * 1024
				media_path = str(M.download_recording(doc.video_url, tmp, max_bytes=max_bytes))
			else:
				if not doc.video:
					raise ValueError("No recording attached.")
				media_path = _resolve_site_file(doc.video)
				if not os.path.exists(media_path):
					raise ValueError("Attached recording file was not found on disk.")

			# 2. Probe media
			_publish(name, 18, "Inspecting media container...", user)
			meta = M.probe_media(media_path)
			duration_sec = meta["duration_sec"]

			# 3. Audio extraction
			audio = None
			sr = 16000
			af = None
			if meta["has_audio"]:
				_publish(name, 28, "Extracting audio track...", user)
				audio, sr = M.extract_mono_audio(media_path, sample_rate=16000)
				if not duration_sec:
					duration_sec = round(len(audio) / float(sr), 2)
				af = F.audio_features(audio, sr, long_silence_sec=int(settings.long_silence_sec or 10))
			elif not doc.transcript_file:
				raise ValueError("Recording has no audio track and no .vtt transcript was supplied.")

			# 4. Transcript: prefer supplied .vtt, else local faster-whisper
			asr_used = False
			asr_conf = 1.0
			detected_lang = doc.language or ""
			if doc.transcript_file:
				_publish(name, 45, "Parsing supplied VTT transcript...", user)
				vtt_path = _resolve_site_file(doc.transcript_file)
				utterances = T.parse_vtt_file(vtt_path)
				if not utterances:
					raise ValueError("Supplied .vtt transcript contained no readable cues.")
			else:
				_publish(name, 45, f"Transcribing audio locally with Whisper ({settings.whisper_model})...", user)
				asr_used = True
				utterances, detected_lang, asr_conf = T.transcribe_audio(
					audio,
					model_size=settings.whisper_model or "small",
					compute_type=settings.whisper_compute_type or "int8",
					language=doc.language,
				)
				if not utterances:
					raise ValueError("No speech could be transcribed from the recording.")

			tf = F.transcript_features(utterances, tutor_hint=doc.tutor, duration_sec=duration_sec)
			transcript_text = T.format_transcript(utterances)

			# 5. Video sampling + visual checks
			vf = None
			if meta["has_video"]:
				_publish(name, 68, "Sampling video frames & checking face/background...", user)
				frames = M.sample_video_frames(
					media_path,
					interval_sec=int(settings.frame_interval_sec or 30),
					max_frames=120,
				)
				vf = V.video_features(frames)

			# 6. Rubric scoring (deterministic baseline + optional LLM refinement)
			_publish(name, 82, "Scoring rubric dimensions...", user)
			rubric_docs = frappe.get_all(
				"Class Rubric Dimension",
				filters={"enabled": 1},
				fields=["dimension", "channel", "weight", "description", "anchor_low", "anchor_mid", "anchor_high"],
				order_by="creation asc",
			)
			if not rubric_docs:
				raise ValueError("No enabled Class Rubric Dimension records found.")

			items = R.score_dimensions(rubric_docs, tf, af, vf)
			llm_used = False
			llm_summary = None
			if L.is_llm_active(settings):
				_publish(name, 88, f"Refining evidence with {settings.llm_provider}...", user)
				try:
					refs = _load_reference_examples(exclude_name=name)
					items, llm_summary = L.refine_with_llm(
						settings, rubric_docs, items, tf, af, vf, transcript_text, refs
					)
					llm_used = True
				except Exception:
					frappe.log_error(title=f"Class Quality LLM fallback ({name})")

			# 7. Deterministic aggregation, visual cap, confidence, summary
			_publish(name, 94, "Computing final rating...", user)
			th = {
				"poor_below": float(settings.poor_below),
				"average_below": float(settings.average_below),
				"good_below": float(settings.good_below),
			}
			final_score = S.weighted_score(items)
			raw_rating = S.rating_for(final_score, th)
			final_rating, cap_reason = S.apply_visual_cap(
				raw_rating,
				vf,
				cap_enabled=bool(settings.visual_cap_enabled),
				min_face_pct=float(settings.min_face_visible_pct or 80.0),
			)
			tags = S.issue_tags(items, tf, af, vf)
			if cap_reason and "Visual quality cap" not in tags:
				tags.insert(0, "Visual quality cap")
			conf = S.confidence(final_score, th, tf, vf, items, asr_used, asr_conf)
			summary_html = S.build_summary(final_rating, final_score, items, cap_reason, tf)
			if llm_summary:
				summary_html = f"<p>{frappe.utils.escape_html(llm_summary)}</p>" + summary_html
			insights_html, insights_data = build_insights(
				utterances, tf, af, vf, items, final_score, final_rating, duration_sec, _benchmarks(name)
			)
			plan_html, tips_html, plan_data = build_improvement_plan(
				items, tf, vf, insights_data, final_score, final_rating, th, cap_reason
			)

			features_blob = {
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
			}
			features_blob["insights"] = insights_data
			features_blob["improvement_plan"] = plan_data

			# 8. Persist results on Class Recording
			doc.reload()
			doc.duration_min = round(duration_sec / 60.0, 1)
			if detected_lang and not doc.language:
				doc.language = detected_lang
			if not doc.tutor and tf.get("tutor") and tf["tutor"] not in ("Unknown", "Speaker"):
				doc.tutor = tf["tutor"]
			doc.status = "Done"
			doc.progress = 100
			doc.predicted_rating = final_rating
			doc.score = final_score
			doc.confidence = conf
			doc.summary = summary_html
			doc.issue_tags = ", ".join(tags)
			doc.improvement_plan = plan_html
			doc.improvement_tips = tips_html
			doc.insights = insights_html
			doc.transcript = transcript_text
			doc.features_json = json.dumps(features_blob, indent=2)
			doc.rubric_version = settings.rubric_version or "v1"
			doc.processed_on = frappe.utils.now_datetime()
			doc.processing_seconds = int(round(time.time() - t0))
			doc.error_message = ""
			doc.set("assessment", [])
			for item in items:
				doc.append(
					"assessment",
					{
						"dimension": item["dimension"],
						"score": item["score"],
						"verdict": item["verdict"],
						"evidence": item["evidence"],
						"timestamp": item["timestamp"],
					},
				)
			doc.save(ignore_permissions=True)
			frappe.db.commit()
			_publish(name, 100, f"Done: {final_rating} ({final_score}/100)", user, done=True)
			return {"name": name, "rating": final_rating, "score": final_score}

	except Exception as exc:
		frappe.db.rollback()
		msg = str(exc)[:480] or exc.__class__.__name__
		frappe.log_error(title=f"Class Recording assessment failed: {name}")
		frappe.db.set_value(
			"Class Recording",
			name,
			{
				"status": "Failed",
				"progress": 0,
				"error_message": msg,
				"processing_seconds": int(round(time.time() - t0)),
			},
		)
		frappe.db.commit()
		frappe.publish_realtime(
			"class_quality_progress",
			{"name": name, "pct": 0, "msg": f"Failed: {msg}", "done": True},
			user=user,
		)
		raise
