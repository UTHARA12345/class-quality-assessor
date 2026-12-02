"""Rich, actionable class insights: 5-minute pacing timeline, per-student participation,
benchmark comparison against labelled Excellent classes, and clickable key moments.

Computed deterministically from measured signals so every insight is grounded in real data.
"""

from __future__ import annotations

import re
from collections import Counter
from html import escape

from class_quality.pipeline.features import _mentions_name, _name_tokens, _words, norm_speaker
from class_quality.pipeline.transcript import Utterance, format_ts


def _student_breakdown(utts: list[Utterance], tf: dict) -> list[dict]:
	"""Per-student turns, word share, and how many times the tutor addressed them by name."""
	if tf.get("empty") or not tf.get("speakers_labelled", True):
		return []
	tutor = tf.get("tutor")
	students = tf.get("students") or []
	if not students:
		return []

	turns = Counter()
	words = Counter()
	for u in utts:
		spk = norm_speaker(u.speaker)
		if spk in students:
			turns[spk] += 1
			words[spk] += len(_words(u.text))

	named = Counter()
	for u in utts:
		if norm_speaker(u.speaker) != tutor:
			continue
		wset = {w.lower() for w in _words(u.text) if len(w) >= 3}
		for stu in students:
			if _mentions_name(wset, _name_tokens(stu)):
				named[stu] += 1

	total_stu_turns = max(1, sum(turns.values()))
	rows = []
	for stu in students:
		t = turns[stu]
		pct = round(t / total_stu_turns * 100.0, 1)
		status = "Active" if t >= 15 and pct >= 15 else "Quiet" if t < 8 or pct < 8 else "Moderate"
		rows.append(
			{
				"student": stu,
				"turns": t,
				"words": words[stu],
				"share_pct": pct,
				"named_by_tutor": named[stu],
				"status": status,
			}
		)
	return sorted(rows, key=lambda r: -r["turns"])


def _segment_timeline(utts: list[Utterance], tf: dict, duration_sec: float, bucket_min: int = 5) -> list[dict]:
	"""Break the class into 5-minute blocks showing tutor vs student activity and questions."""
	if tf.get("empty"):
		return []
	tutor = tf.get("tutor")
	span = max(duration_sec, utts[-1].end if utts else 0.0, 60.0)
	step = bucket_min * 60.0
	n_buckets = max(1, int((span + step - 1) // step))
	buckets = [
		{"start_sec": i * step, "tutor_words": 0, "student_words": 0, "student_turns": 0, "questions": 0}
		for i in range(min(n_buckets, 24))
	]
	for u in utts:
		idx = min(len(buckets) - 1, max(0, int(u.start // step)))
		b = buckets[idx]
		w = len(_words(u.text))
		if norm_speaker(u.speaker) == tutor:
			b["tutor_words"] += w
			if u.text.rstrip().endswith("?"):
				b["questions"] += 1
		else:
			b["student_words"] += w
			b["student_turns"] += 1

	out = []
	for b in buckets:
		tot = b["tutor_words"] + b["student_words"]
		if tot == 0:
			note = "Dead air / silent block"
		elif b["student_turns"] == 0 and b["tutor_words"] > 80:
			note = "Tutor monologue (no student turns)"
		elif b["student_turns"] >= 15:
			note = "High interaction"
		else:
			note = "Balanced"
		out.append(
			{
				"window": f"{format_ts(b['start_sec'])}-{format_ts(b['start_sec'] + step)}",
				"tutor_words": b["tutor_words"],
				"student_words": b["student_words"],
				"student_turns": b["student_turns"],
				"questions": b["questions"],
				"note": note,
			}
		)
	return out


def _key_moments(tf: dict, af: dict | None, vf: dict | None) -> list[dict]:
	"""Chronological highlights & flags with timestamps."""
	moments = []
	if not tf.get("empty"):
		ev = tf.get("evidence") or {}
		if ev.get("greeting"):
			g = ev["greeting"][0]
			moments.append({"sec": g["sec"], "ts": g["ts"], "kind": "Positive", "note": f'Opening greeting: "{g["text"][:100]}"'})
		elif tf.get("first_tutor_sec", 0) > 60:
			sec = tf["first_tutor_sec"]
			moments.append({"sec": sec, "ts": format_ts(sec), "kind": "Flag", "note": f"Late start: tutor first spoke at {format_ts(sec)}"})
		if ev.get("checkin"):
			c = ev["checkin"][0]
			moments.append({"sec": c["sec"], "ts": c["ts"], "kind": "Positive", "note": f'Rapport check-in: "{c["text"][:100]}"'})
		if ev.get("homework"):
			h = ev["homework"][0]
			moments.append({"sec": h["sec"], "ts": h["ts"], "kind": "Positive", "note": f'Homework / practice assigned: "{h["text"][:100]}"'})
		if ev.get("negative"):
			n = ev["negative"][0]
			moments.append({"sec": n["sec"], "ts": n["ts"], "kind": "Flag", "note": f'Corrective / tense phrase: "{n["text"][:100]}"'})
		if tf.get("long_gaps"):
			g = max(tf["long_gaps"], key=lambda x: x["gap_sec"])
			moments.append({"sec": g["start"], "ts": g["ts"], "kind": "Flag", "note": f"Longest silence gap: {g['gap_sec']:.0f}s of dead air"})
		if ev.get("closing"):
			cl = ev["closing"][-1]
			moments.append({"sec": cl["sec"], "ts": cl["ts"], "kind": "Positive", "note": f'Closing wrap-up: "{cl["text"][:100]}"'})
	if vf and vf.get("has_video"):
		vev = vf.get("evidence") or {}
		if vf.get("camera_off_pct", 0) >= 15 and vev.get("camera_off_ts"):
			ts = vev["camera_off_ts"][0]
			moments.append({"sec": _ts_to_sec(ts), "ts": ts, "kind": "Flag", "note": f"Camera off/blank ({vf['camera_off_pct']:.0f}% of sampled frames, e.g. {', '.join(vev['camera_off_ts'][:3])})"})
		if vf.get("bg_8x8_pct", 100) < 30 and vev.get("bg_miss_ts"):
			ts = vev["bg_miss_ts"][0]
			moments.append({"sec": _ts_to_sec(ts), "ts": ts, "kind": "Flag", "note": f"8x8 branded background missing (matched only {vf['bg_8x8_pct']:.0f}% of frames)"})
		if vf.get("avg_face_luma") and vf["avg_face_luma"] < 65 and vev.get("low_light_ts"):
			ts = vev["low_light_ts"][0]
			moments.append({"sec": _ts_to_sec(ts), "ts": ts, "kind": "Flag", "note": f"Dim face lighting (avg luma {vf['avg_face_luma']:.0f}/255)"})
	return sorted(moments, key=lambda m: m["sec"])


def _ts_to_sec(ts: str) -> float:
	parts = re.findall(r"\d+", ts or "")
	if len(parts) == 3:
		return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
	return 0.0


def build_insights(
	utts: list[Utterance],
	tf: dict,
	af: dict | None,
	vf: dict | None,
	items: list[dict],
	score: float,
	rating: str,
	duration_sec: float,
	benchmarks: dict | None = None,
) -> tuple[str, dict]:
	"""Return (rich_html, structured_dict) with coaching insights, student table, timeline, benchmark."""
	students = _student_breakdown(utts, tf)
	timeline = _segment_timeline(utts, tf, duration_sec)
	moments = _key_moments(tf, af, vf)

	# Key diagnostic takeaways (human-readable bullet points)
	takeaways = []
	if benchmarks and benchmarks.get("excellent_avg_score") is not None:
		gap = round(score - benchmarks["excellent_avg_score"], 1)
		if gap >= 0:
			takeaways.append(
				f"Matches or exceeds the Excellent reference benchmark ({score:.1f} vs {benchmarks['excellent_avg_score']:.1f} avg)."
			)
		else:
			takeaways.append(
				f"{abs(gap):.1f} points below the Excellent reference benchmark ({score:.1f} vs {benchmarks['excellent_avg_score']:.1f} avg)."
			)

	if students:
		quiet = [s for s in students if s["status"] == "Quiet"]
		uncalled = [s["student"] for s in students if s["named_by_tutor"] == 0]
		if quiet:
			names = ", ".join(f"{s['student']} ({s['turns']} turns)" for s in quiet[:4])
			takeaways.append(f"Quiet students who need more direct turns: {names}.")
		if uncalled:
			takeaways.append(f"Students never addressed by name in transcript: {', '.join(uncalled[:4])}.")
		if not quiet and not uncalled:
			takeaways.append(f"Balanced inclusion across all {len(students)} participating students.")

	monologues = [b["window"] for b in timeline if "monologue" in b["note"].lower()]
	if monologues:
		takeaways.append(f"Tutor monologue stretches (>80 tutor words, 0 student turns): {', '.join(monologues[:3])}.")

	if not tf.get("empty"):
		if tf.get("homework_mentions", 0) == 0:
			takeaways.append("No homework or follow-up practice detected — adding 1–2 puzzles at wrap-up is an easy win.")
		if not tf.get("checkin"):
			takeaways.append("Opening lacked a personal check-in ('how was your day?') before starting chess content.")

	if vf and vf.get("has_video"):
		if vf["screen_share_pct"] >= 85:
			takeaways.append(f"Heavy screen-share class ({vf['screen_share_pct']:.0f}% of frames) — webcam tile visibility matters.")
		if vf["bg_8x8_pct"] < 30:
			takeaways.append(f"8x8 branded background detected in only {vf['bg_8x8_pct']:.0f}% of frames (reference Excellent avg is ~70%).")

	# Render clean HTML for Frappe Desk Text Editor
	html = []
	if takeaways:
		html.append("<h4>Key Takeaways</h4><ul>")
		for t in takeaways:
			html.append(f"<li>{escape(t)}</li>")
		html.append("</ul>")

	if moments:
		html.append("<h4>Key Moments Timeline</h4><ul>")
		for m in moments:
			badge = "✓" if m["kind"] == "Positive" else "⚠"
			html.append(f"<li><b>[{escape(m['ts'])}]</b> {badge} {escape(m['note'])}</li>")
		html.append("</ul>")

	if students:
		html.append(
			"<h4>Per-Student Participation</h4>"
			'<table class="table table-bordered table-condensed">'
			"<thead><tr><th>Student</th><th>Turns</th><th>Words</th><th>Share</th><th>Called by Name</th><th>Status</th></tr></thead><tbody>"
		)
		for s in students:
			html.append(
				f"<tr><td>{escape(s['student'])}</td><td>{s['turns']}</td><td>{s['words']}</td>"
				f"<td>{s['share_pct']:.0f}%</td><td>{s['named_by_tutor']}</td><td>{escape(s['status'])}</td></tr>"
			)
		html.append("</tbody></table>")

	if timeline:
		html.append(
			"<h4>5-Minute Pacing &amp; Engagement</h4>"
			'<table class="table table-bordered table-condensed">'
			"<thead><tr><th>Window</th><th>Tutor Words</th><th>Student Words</th><th>Student Turns</th><th>Questions</th><th>Observation</th></tr></thead><tbody>"
		)
		for b in timeline:
			html.append(
				f"<tr><td>{escape(b['window'])}</td><td>{b['tutor_words']}</td><td>{b['student_words']}</td>"
				f"<td>{b['student_turns']}</td><td>{b['questions']}</td><td>{escape(b['note'])}</td></tr>"
			)
		html.append("</tbody></table>")

	structured = {
		"takeaways": takeaways,
		"key_moments": moments,
		"students": students,
		"pacing_timeline": timeline,
		"benchmarks": benchmarks or {},
	}
	return "".join(html), structured
