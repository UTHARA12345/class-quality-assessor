"""Deterministic aggregation: weighted score, rating thresholds, visual cap, issue tags, confidence, summary.

The rating is always computed here, in plain code, from the per-dimension scores. An LLM (if enabled) may
adjust dimension scores and write evidence, but it never picks the final rating.
"""

from __future__ import annotations

from html import escape

RATINGS = ["Poor", "Average", "Good", "Excellent"]
DEFAULT_THRESHOLDS = {"poor_below": 55.0, "average_below": 72.0, "good_below": 80.0}


def weighted_score(items: list[dict]) -> float:
	"""0-100. Dimensions that could not be measured are excluded and the weights re-normalised."""
	measured = [i for i in items if i["measured"]]
	total_w = sum(i["weight"] for i in measured)
	if total_w <= 0:
		return 0.0
	return round(sum(i["weight"] * i["score"] / 5.0 for i in measured) / total_w * 100.0, 1)


def rating_for(score: float, th: dict) -> str:
	if score < th["poor_below"]:
		return "Poor"
	if score < th["average_below"]:
		return "Average"
	if score < th["good_below"]:
		return "Good"
	return "Excellent"


def apply_visual_cap(rating: str, vf: dict | None, cap_enabled: bool, min_face_pct: float) -> tuple[str, str]:
	"""Cap at Poor on severe visual quality issues (camera off, face missing, or 8x8 background absent)."""
	if not cap_enabled or not vf or not vf.get("has_video") or vf["frames_sampled"] < 10:
		return rating, ""
	off = vf["camera_off_pct"]
	face_cam = vf["face_on_camera_pct"]
	bg = vf.get("bg_8x8_pct", 100.0)
	reason = ""
	if off >= 20:
		reason = f"camera off/blank in {off:.0f}% of sampled frames"
	elif vf["non_share_frames"] >= 5 and face_cam < min_face_pct:
		reason = f"tutor face visible in only {face_cam:.0f}% of frames where the camera is the main view"
	elif bg < 20:
		reason = f"8x8 branded background detected in only {bg:.0f}% of sampled frames"
	if reason and RATINGS.index(rating) > RATINGS.index("Poor"):
		return "Poor", reason
	return rating, reason


def issue_tags(items: list[dict], tf: dict, af: dict | None, vf: dict | None) -> list[str]:
	by = {i["dimension"]: i for i in items if i["measured"]}
	tags = []

	def weak(name, limit=2.25):
		return name in by and by[name]["score"] < limit

	if vf and vf.get("has_video"):
		if weak("Branded 8x8 Background", 2.5):
			tags.append("8x8 background missing")
		if vf["camera_off_pct"] >= 15:
			tags.append("Camera off during class")
		if weak("Camera, Face & Lighting", 2.25) and vf["camera_off_pct"] < 15:
			tags.append("Face not clearly visible")
		if vf["avg_face_luma"] and vf["avg_face_luma"] < 60:
			tags.append("Poor lighting")
	if not tf.get("empty"):
		if weak("Opening & Rapport"):
			tags.append("No rapport building")
		if weak("Closing & Wrap-up"):
			tags.append("Weak closing")
		if weak("Individual Attention"):
			tags.append("Little individual attention")
		if weak("Student Participation"):
			tags.append("Low student participation")
		if weak("Homework & Extra Material", 1.5):
			tags.append("No homework")
		if weak("Energy & Pleasant Tone"):
			tags.append("Low energy")
		if weak("Teaching Clarity & Pacing"):
			tags.append("Long silences / unclear pacing")
	return tags


def confidence(
	score: float, th: dict, tf: dict, vf: dict | None, items: list[dict], asr_used: bool, asr_conf: float
) -> float:
	c = 0.90
	if asr_used and asr_conf < 0.6:
		c -= 0.20
	if not tf.get("empty") and not tf.get("speakers_labelled", True):
		c -= 0.15
	if not vf or not vf.get("has_video"):
		c -= 0.10
	elif vf["frames_sampled"] < 20:
		c -= 0.10
	c -= 0.03 * sum(1 for i in items if not i["measured"])
	margin = min(abs(score - th[k]) for k in ("poor_below", "average_below", "good_below"))
	if margin < 3:
		c -= 0.15
	return round(max(0.2, min(0.95, c)) * 100, 0)


def build_summary(rating: str, score: float, items: list[dict], cap_reason: str, tf: dict) -> str:
	measured = [i for i in items if i["measured"]]
	strong = sorted((i for i in measured if i["verdict"] == "Strength"), key=lambda i: -i["score"] * i["weight"])[:3]
	weak = sorted((i for i in measured if i["verdict"] == "Weakness"), key=lambda i: i["score"] * 1.0)[:3]
	out = [f"<p><b>{escape(rating)}</b> overall ({score:.0f}/100)."]
	if cap_reason:
		out.append(f" Rating capped at Poor because {escape(cap_reason)}.")
	out.append("</p>")
	if not tf.get("empty"):
		out.append(
			f"<p>Tutor: {escape(str(tf.get('tutor')))}. Class length about {tf['span_min']:.0f} min, "
			f"{tf['student_speaker_count']} student speakers.</p>"
		)
	if strong:
		out.append("<p><b>What went well</b></p><ul>")
		for i in strong:
			out.append(f"<li><b>{escape(i['dimension'])}</b> ({i['score']:.1f}/5): {escape(i['evidence'])}</li>")
		out.append("</ul>")
	if weak:
		out.append("<p><b>What to improve</b></p><ul>")
		for i in weak:
			out.append(f"<li><b>{escape(i['dimension'])}</b> ({i['score']:.1f}/5): {escape(i['evidence'])}</li>")
		out.append("</ul>")
	return "".join(out)


def build_tips(items: list[dict]) -> str:
	tips = [i["tip"] for i in sorted(items, key=lambda i: i["score"]) if i.get("tip") and i["measured"]][:5]
	if not tips:
		return "<p>No major improvements needed. Keep the current structure.</p>"
	return "<ul>" + "".join(f"<li>{escape(t)}</li>" for t in tips) + "</ul>"
