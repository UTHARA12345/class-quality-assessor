"""Evidence-linked improvement plan: what to fix, why (with timestamps), how, and the score it is worth."""

from __future__ import annotations

from html import escape

RATINGS = ["Poor", "Average", "Good", "Excellent"]
TARGET_SCORE = 4.0  # realistic target per dimension; 5.0 is not expected every class


def _fmt_names(names: list[str], n: int = 4) -> str:
	shown = ", ".join(names[:n])
	return shown + (f" and {len(names) - n} more" if len(names) > n else "")


def _score_rating(score: float, th: dict) -> str:
	if score < th["average_below"]:
		return "Average"
	return "Good" if score < th["good_below"] else "Excellent"


def _action(dim: str, item: dict, tf: dict, vf: dict | None, ins: dict) -> str:
	"""Specific, recording-based instruction for one weak dimension."""
	students = ins.get("students") or []
	quiet = [s["student"] for s in students if s["status"] == "Quiet"]
	uncalled = [s["student"] for s in students if s["named_by_tutor"] == 0]
	timeline = ins.get("pacing_timeline") or []
	monologues = [b["window"] for b in timeline if "monologue" in b["note"].lower()]

	if dim == "Opening & Rapport":
		bits = []
		if not tf.get("greeting"):
			bits.append("greet the children by name as they join")
		if not tf.get("checkin"):
			bits.append("ask one personal question (e.g. 'how was your day?') before any chess content")
		if tf.get("first_tutor_sec", 0) > 120:
			m, s = divmod(int(tf["first_tutor_sec"]), 60)
			bits.append(f"start earlier: the tutor first spoke at {m}m{s:02d}s")
		return "In the first 2 minutes " + "; ".join(bits or ["spend longer on warm-up conversation before teaching"]) + "."
	if dim == "Closing & Wrap-up":
		bits = []
		if not tf.get("closing_phrase"):
			bits.append("end with a clear goodbye and the next class topic")
		if not tf.get("wrapup_phrase"):
			bits.append("recap what was learned and ask 'any doubts?'")
		if not tf.get("homework_mentions"):
			bits.append("state the homework before leaving")
		return "In the last 3 minutes " + "; ".join(bits or ["close with a short recap"]) + "."
	if dim == "Individual Attention":
		target = uncalled or quiet
		who = f" Start with {_fmt_names(target)}." if target else ""
		return "Call each child by name and ask them a question of their own, rotating through the whole group." + who
	if dim == "Student Participation":
		extra = f" Long tutor-only stretches: {', '.join(monologues[:3])}." if monologues else ""
		return (
			f"The tutor spoke {tf.get('tutor_word_share', 0) * 100:.0f}% of the words. Ask a question, then wait for "
			"the child to explain the move before correcting." + extra
		)
	if dim == "Homework & Extra Material":
		return "Assign 2-3 specific puzzles or a practice task before the class ends, and share a topic video or link."
	if dim == "New-Joiner Inclusion":
		return "Give any new student a moment to introduce themselves and welcome them to the group."
	if dim == "Energy & Pleasant Tone":
		neg = (tf.get("evidence") or {}).get("negative") or []
		extra = f" Replace corrective phrasing such as \"{neg[0]['text'][:60]}\" (at {neg[0]['ts']}) with encouragement." if neg else ""
		return "Praise effort more often, vary your voice and smile to keep children engaged." + extra
	if dim == "Teaching Clarity & Pacing":
		gaps = tf.get("long_gaps") or []
		extra = ""
		if gaps:
			g = max(gaps, key=lambda x: x["gap_sec"])
			extra = f" The longest gap was {g['gap_sec']:.0f}s at {g['ts']}; tell children what is happening during pauses."
		return "Explain in short steps and check understanding often; avoid long unexplained pauses." + extra
	if dim == "Branded 8x8 Background":
		miss = ((vf or {}).get("evidence") or {}).get("bg_miss_ts") or []
		extra = f" Missing at {', '.join(miss[:3])}." if miss else ""
		return "Turn on the standard 8x8 virtual background before joining and keep it on for the whole class." + extra
	if dim == "Camera, Face & Lighting":
		ev = (vf or {}).get("evidence") or {}
		bits = []
		if (vf or {}).get("camera_off_pct", 0) >= 5 and ev.get("camera_off_ts"):
			bits.append(f"keep the camera on (it was off at {', '.join(ev['camera_off_ts'][:3])})")
		if ev.get("low_light_ts"):
			bits.append(f"put a light in front of you (dim at {', '.join(ev['low_light_ts'][:3])})")
		if not bits:
			bits.append("centre your face in the frame and keep it visible")
		return "Please " + "; ".join(bits) + "."
	return item.get("tip") or "Review this area against the rubric."


def build_improvement_plan(
	items: list[dict], tf: dict, vf: dict | None, ins: dict, score: float, rating: str, th: dict, cap_reason: str
) -> tuple[str, str, dict]:
	"""Return (plan_html, tips_html, structured). Ordered by how many score points each fix is worth."""
	measured = [i for i in items if i["measured"]]
	total_w = sum(i["weight"] for i in measured) or 1.0

	rows = []
	for i in measured:
		if i["score"] >= 3.75:
			continue
		gain = round(i["weight"] * max(0.0, TARGET_SCORE - i["score"]) / 5.0 / total_w * 100.0, 1)
		priority = "High" if (gain >= 4 or i["score"] < 1.5) else "Medium" if gain >= 2 else "Low"
		rows.append(
			{
				"dimension": i["dimension"],
				"priority": priority,
				"score": i["score"],
				"problem": i["evidence"],
				"timestamp": i["timestamp"],
				"action": _action(i["dimension"], i, tf, vf, ins),
				"gain": gain,
			}
		)
	rows.sort(key=lambda r: (-r["gain"], r["score"]))

	next_rating = RATINGS[RATINGS.index(rating) + 1] if rating != "Excellent" else None
	next_th = {"Average": th["poor_below"], "Good": th["average_below"], "Excellent": th["good_below"]}.get(next_rating)
	need = round(max(0.0, next_th - score), 1) if next_th is not None else 0.0
	top3 = round(sum(r["gain"] for r in rows[:3]), 1)

	headline = []
	if cap_reason:
		note = (
			f"The score alone ({score:.0f}/100) would have been {_score_rating(score, th)}."
			if score >= th["poor_below"]
			else f"The score ({score:.0f}/100) is also below the Poor threshold."
		)
		headline.append(f"<p><b>Rating held at Poor:</b> {escape(cap_reason)}. Fix this first. {note}</p>")
	if next_rating and rows:
		headline.append(
			f"<p>The next score threshold ({next_rating}) is {next_th:.1f}; the score gap is +{need:.1f}. "
			f"If the top three listed dimensions each reached 4/5, the calculated score would increase "
			f"by about {top3:.1f} points. This is a hypothetical rubric calculation, not a predicted improvement "
			f"or a guarantee of a higher rating. Any visual cap must also be resolved.</p>"
		)
	elif not next_rating:
		headline.append("<p>This class is already <b>Excellent</b>. Keep the habits listed under 'Keep doing'.</p>")

	html = ["".join(headline)]
	if rows:
		html.append(
			'<table class="table table-bordered table-condensed"><thead><tr>'
			"<th>Priority</th><th>Area</th><th>What was observed</th><th>When</th><th>What to do</th><th>Worth</th>"
			"</tr></thead><tbody>"
		)
		for r in rows:
			html.append(
				f"<tr><td><b>{r['priority']}</b></td><td>{escape(r['dimension'])} ({r['score']:.1f}/5)</td>"
				f"<td>{escape(r['problem'])}</td><td>{escape(r['timestamp'] or '-')}</td>"
				f"<td>{escape(r['action'])}</td><td>+{r['gain']:.1f}</td></tr>"
			)
		html.append("</tbody></table>")
	else:
		html.append("<p>No dimension fell below the improvement threshold.</p>")

	keep = [i for i in measured if i["score"] >= 3.75]
	keep.sort(key=lambda i: -i["score"] * i["weight"])
	if keep:
		html.append("<p><b>Keep doing</b></p><ul>")
		for i in keep[:4]:
			html.append(f"<li><b>{escape(i['dimension'])}</b> ({i['score']:.1f}/5): {escape(i['evidence'])}</li>")
		html.append("</ul>")
	skipped = [i["dimension"] for i in items if not i["measured"]]
	if skipped:
		html.append(f"<p><i>Not measured for this recording, so no advice given: {escape(', '.join(skipped))}.</i></p>")

	tips = ["<ol>"]
	for r in rows:
		tips.append(f"<li><b>[{r['priority']}] {escape(r['dimension'])}:</b> {escape(r['action'])}</li>")
	tips.append("</ol>")
	tips_html = "".join(tips) if rows else "<p>No improvements needed. Keep the current structure.</p>"

	structured = {
		"next_rating": next_rating,
		"points_needed": need,
		"top3_gain": top3,
		"cap_reason": cap_reason,
		"actions": rows,
		"keep_doing": [{"dimension": i["dimension"], "score": i["score"]} for i in keep[:4]],
	}
	return "".join(html), tips_html, structured
