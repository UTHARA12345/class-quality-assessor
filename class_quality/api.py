"""Whitelisted API for Desk UI and external ERP/LMS integrations."""

from __future__ import annotations

import frappe
from frappe import _


@frappe.whitelist()
def assess(name: str, sync: int = 0):
	"""Queue assessment for a Class Recording (pass sync=1 only for tests/CLI)."""
	frappe.has_permission("Class Recording", "write", name, throw=True)
	doc = frappe.get_doc("Class Recording", name)
	doc.assert_ready()

	if doc.status == "Processing":
		frappe.throw(_("Assessment is already running for {0}").format(name))

	if frappe.utils.cint(sync):
		from class_quality.pipeline.runner import run

		return run(name=name, user=frappe.session.user)

	frappe.db.set_value("Class Recording", name, {"status": "Queued", "progress": 0, "error_message": ""})
	frappe.enqueue(
		"class_quality.pipeline.runner.run",
		queue="long",
		timeout=3600,
		job_id=f"class_quality:{name}",
		name=name,
		user=frappe.session.user,
		enqueue_after_commit=True,
	)
	return {"name": name, "status": "Queued"}


@frappe.whitelist()
def submit_recording(
	title: str,
	video_url: str,
	tutor: str | None = None,
	batch: str | None = None,
	level: str | None = None,
	class_date: str | None = None,
	auto_assess: int = 1,
):
	"""ERP/LMS integration endpoint: create a link-based Class Recording and queue assessment."""
	frappe.has_permission("Class Recording", "create", throw=True)
	doc = frappe.get_doc(
		{
			"doctype": "Class Recording",
			"title": title,
			"tutor": tutor,
			"batch": batch,
			"level": level,
			"class_date": class_date,
			"source_type": "Link",
			"video_url": video_url,
		}
	).insert()

	if frappe.utils.cint(auto_assess):
		assess(doc.name)
		doc.reload()

	return {"name": doc.name, "status": doc.status}


@frappe.whitelist()
def get_assessment(name: str):
	"""ERP/LMS integration endpoint: return structured rating, score, issue tags, and dimension evidence."""
	frappe.has_permission("Class Recording", "read", name, throw=True)
	doc = frappe.get_doc("Class Recording", name)
	return {
		"name": doc.name,
		"title": doc.title,
		"tutor": doc.tutor,
		"batch": doc.batch,
		"level": doc.level,
		"status": doc.status,
		"progress": doc.progress,
		"predicted_rating": doc.predicted_rating,
		"score": doc.score,
		"confidence": doc.confidence,
		"duration_min": doc.duration_min,
		"issue_tags": [t.strip() for t in (doc.issue_tags or "").split(",") if t.strip()],
		"error_message": doc.error_message,
		"processed_on": str(doc.processed_on) if doc.processed_on else None,
		"insights": frappe.parse_json(doc.features_json or "{}").get("insights"),
		"dimensions": [
			{
				"dimension": r.dimension,
				"channel": r.channel,
				"score": r.score,
				"verdict": r.verdict,
				"evidence": r.evidence,
				"timestamp": r.timestamp,
			}
			for r in doc.assessment
		],
	}


@frappe.whitelist()
def tutor_summary(tutor: str | None = None):
	"""ERP/HR/Ops reporting endpoint: aggregate quality stats per tutor across completed assessments."""
	frappe.has_permission("Class Recording", "read", throw=True)
	filters = {"status": "Done"}
	if tutor:
		filters["tutor"] = tutor
	rows = frappe.get_all(
		"Class Recording",
		filters=filters,
		fields=["name", "tutor", "batch", "predicted_rating", "score", "issue_tags", "class_date"],
		order_by="class_date desc",
	)
	grouped: dict[str, dict] = {}
	for r in rows:
		key = r.tutor or "Unknown"
		bucket = grouped.setdefault(
			key,
			{"tutor": key, "classes": 0, "avg_score": 0.0, "ratings": {}, "recent_issues": []},
		)
		bucket["classes"] += 1
		bucket["avg_score"] += float(r.score or 0.0)
		bucket["ratings"][r.predicted_rating] = bucket["ratings"].get(r.predicted_rating, 0) + 1
		if r.issue_tags:
			for tag in r.issue_tags.split(","):
				t = tag.strip()
				if t and t not in bucket["recent_issues"] and len(bucket["recent_issues"]) < 5:
					bucket["recent_issues"].append(t)
	for b in grouped.values():
		b["avg_score"] = round(b["avg_score"] / b["classes"], 1)
	return sorted(grouped.values(), key=lambda x: -x["avg_score"])


@frappe.whitelist()
def recording_dashboard(name: str):
	"""Data for the per-recording dashboard panel: per-dimension scores, priorities and gaps to target."""
	frappe.has_permission("Class Recording", "read", name, throw=True)
	doc = frappe.get_doc("Class Recording", name)
	if doc.status != "Done":
		return None
	feats = frappe.parse_json(doc.features_json or "{}")
	plan = feats.get("improvement_plan") or {}
	ins = feats.get("insights") or {}
	vf = feats.get("video") or {}
	tf = feats.get("transcript") or {}
	weights = {
		r.dimension: r.weight
		for r in frappe.get_all("Class Rubric Dimension", fields=["dimension", "weight"])
	}
	priority = {a["dimension"]: a["priority"] for a in plan.get("actions", [])}
	return {
		"rating": doc.predicted_rating,
		"score": doc.score,
		"confidence": doc.confidence,
		"duration_min": doc.duration_min,
		"human_label": doc.human_label,
		"issue_tags": [t.strip() for t in (doc.issue_tags or "").split(",") if t.strip()],
		"next_rating": plan.get("next_rating"),
		"points_needed": plan.get("points_needed"),
		"top3_gain": plan.get("top3_gain"),
		"cap_reason": plan.get("cap_reason"),
		"benchmarks": ins.get("benchmarks") or {},
		"dimensions": [
			{
				"dimension": r.dimension,
				"score": r.score,
				"verdict": r.verdict,
				"weight": weights.get(r.dimension),
				"priority": priority.get(r.dimension),
				"timestamp": r.timestamp,
			}
			for r in doc.assessment
		],
		"stats": {
			"tutor_share": tf.get("tutor_word_share"),
			"students": tf.get("student_speaker_count"),
			"questions_per_min": tf.get("tutor_questions_per_min"),
			"praise_per_min": tf.get("praise_per_min"),
			"bg_pct": vf.get("bg_8x8_pct"),
			"face_pct": vf.get("face_visible_pct"),
			"camera_off_pct": vf.get("camera_off_pct"),
		},
	}
