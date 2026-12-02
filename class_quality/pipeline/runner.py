"""End-to-end Class Recording assessment runner (invoked from RQ worker or directly in tests/CLI)."""

from __future__ import annotations

import json
import os
import time

import frappe

from class_quality.pipeline import llm as L
from class_quality.pipeline import media as M
from class_quality.pipeline.engine import assess_media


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

			vtt_path = _resolve_site_file(doc.transcript_file) if doc.transcript_file else None
			rubric_docs = frappe.get_all(
				"Class Rubric Dimension",
				filters={"enabled": 1},
				fields=["dimension", "channel", "weight", "description", "anchor_low", "anchor_mid", "anchor_high"],
				order_by="creation asc",
			)

			def refiner(items, tf, af, vf, transcript_text):
				if not L.is_llm_active(settings):
					return None
				try:
					refs = _load_reference_examples(exclude_name=name)
					return L.refine_with_llm(settings, rubric_docs, items, tf, af, vf, transcript_text, refs)
				except Exception:
					frappe.log_error(title=f"Class Quality LLM fallback ({name})")
					return None

			r = assess_media(
				media_path,
				settings={
					"whisper_model": settings.whisper_model,
					"whisper_compute_type": settings.whisper_compute_type,
					"frame_interval_sec": settings.frame_interval_sec,
					"long_silence_sec": settings.long_silence_sec,
					"poor_below": settings.poor_below,
					"average_below": settings.average_below,
					"good_below": settings.good_below,
					"visual_cap_enabled": settings.visual_cap_enabled,
					"min_face_visible_pct": settings.min_face_visible_pct,
				},
				rubric=rubric_docs,
				vtt_path=vtt_path,
				tutor=doc.tutor,
				language=doc.language,
				benchmarks=_benchmarks(name),
				refiner=refiner,
				progress=lambda pct, msg: _publish(name, pct, msg, user),
			)
			summary_html = r["summary_html"]
			if r["llm_summary"]:
				summary_html = f"<p>{frappe.utils.escape_html(r['llm_summary'])}</p>" + summary_html

			# Persist results on Class Recording
			doc.reload()
			doc.duration_min = round(r["duration_sec"] / 60.0, 1)
			if r["language"] and not doc.language:
				doc.language = r["language"]
			if not doc.tutor and r["tutor"] and r["tutor"] not in ("Unknown", "Speaker"):
				doc.tutor = r["tutor"]
			doc.status = "Done"
			doc.progress = 100
			doc.predicted_rating = r["rating"]
			doc.score = r["score"]
			doc.confidence = r["confidence"]
			doc.summary = summary_html
			doc.issue_tags = ", ".join(r["tags"])
			doc.improvement_plan = r["plan_html"]
			doc.improvement_tips = r["tips_html"]
			doc.insights = r["insights_html"]
			doc.transcript = r["transcript_text"]
			doc.features_json = json.dumps(r["features"], indent=2)
			doc.rubric_version = settings.rubric_version or "v1"
			doc.processed_on = frappe.utils.now_datetime()
			doc.processing_seconds = int(round(time.time() - t0))
			doc.error_message = ""
			doc.set("assessment", [])
			for item in r["items"]:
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
			_publish(name, 100, f"Done: {r['rating']} ({r['score']}/100)", user, done=True)
			return {"name": name, "rating": r["rating"], "score": r["score"]}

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
