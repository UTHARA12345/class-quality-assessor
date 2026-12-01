"""Rule-based scorers: one function per rubric dimension.

Each returns {"score": 0-5, "evidence": str, "timestamp": str, "measured": bool, "tip": str}.
Scorers only read the feature dicts, so results are reproducible and every number can be traced back.
"""

from __future__ import annotations


def clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
	return max(lo, min(hi, x))


def q(e: dict) -> str:
	return f'{e["ts"]} {e["speaker"]}: "{e["text"]}"'


def first_ts(items: list[dict]) -> str:
	return items[0]["ts"] if items else ""


def _res(score, evidence, timestamp="", measured=True, tip=""):
	return {
		"score": round(clip(score, 0, 5), 1),
		"evidence": evidence,
		"timestamp": timestamp,
		"measured": measured,
		"tip": tip,
	}


def _unmeasured(reason: str):
	return _res(2.5, f"Not measured: {reason} (excluded from the score).", measured=False)


def _need_speakers(tf: dict) -> bool:
	return tf.get("empty") or not tf.get("speakers_labelled", True)


# ------------------------------------------------------------------ transcript dimensions


def opening_rapport(tf, af, vf):
	if tf.get("empty"):
		return _unmeasured("no transcript")
	ev = tf["evidence"]
	score = 0.5
	parts = []
	if tf["greeting"]:
		score += 1.5
		parts.append(f"greeting {q(ev['greeting'][0])}")
	else:
		parts.append("no greeting from the tutor in the opening")
	if tf["checkin"]:
		score += 1.5
		parts.append(f"personal check-in {q(ev['checkin'][0])}")
	else:
		parts.append("no personal check-in (e.g. 'how was your day')")
	if tf["students_spoke_in_opening"] >= 2:
		score += 1.0
	elif tf["students_spoke_in_opening"] == 1:
		score += 0.5
	start = tf["first_tutor_sec"]
	if start > 120:
		score -= 1.0
		parts.append(f"tutor first spoke only at {int(start // 60)}m{int(start % 60):02d}s")
	elif start <= 45:
		score += 0.5
	tip = ""
	if score < 3.5:
		tip = "Open every class with a warm greeting by name and a quick personal question before any content."
	ts = first_ts(ev["greeting"]) or first_ts(ev["checkin"])
	return _res(score, "; ".join(parts), ts, tip=tip)


def closing_wrapup(tf, af, vf):
	if tf.get("empty"):
		return _unmeasured("no transcript")
	ev = tf["evidence"]
	score = 0.5
	parts = []
	ts = ""
	if tf["closing_phrase"]:
		score += 2.0
		parts.append(f"closing {q(ev['closing'][-1])}")
		ts = ev["closing"][-1]["ts"]
	else:
		parts.append("no clear goodbye / next-class statement near the end")
	if tf["wrapup_phrase"]:
		score += 1.5
		parts.append(f"wrap-up {q(ev['wrapup'][0])}")
		ts = ts or ev["wrapup"][0]["ts"]
	else:
		parts.append("no recap or 'any doubts?' check")
	if tf["homework_mentions"] >= 1:
		score += 1.0
	tip = ""
	if score < 3.5:
		tip = "End with a short recap of what was learned, ask for doubts, confirm homework and say goodbye."
	return _res(score, "; ".join(parts), ts, tip=tip)


def individual_attention(tf, af, vf):
	if _need_speakers(tf):
		return _unmeasured("transcript has no speaker labels (audio-only transcription)")
	n_students = max(1, tf["student_speaker_count"])
	coverage = clip(tf["students_named"] / n_students)
	calls_pm = tf["name_calls"] / max(1.0, tf["span_min"])
	reply = clip(tf["distinct_responders"] / n_students)
	score = 5 * (0.45 * coverage + 0.30 * clip(calls_pm / 0.8) + 0.25 * reply)
	ev = tf["evidence"]["name_calls"]
	text = (
		f"tutor addressed {tf['students_named']} of {n_students} students by name "
		f"({tf['name_calls']} times, {calls_pm:.1f}/min); {tf['distinct_responders']} students answered questions"
	)
	if ev:
		text += f"; e.g. {q(ev[0])}"
	tip = ""
	if score < 3.5:
		tip = "Call each child by name in turn and ask them individual questions so quieter students are included."
	return _res(score, text, first_ts(ev), tip=tip)


def student_participation(tf, af, vf):
	if _need_speakers(tf):
		return _unmeasured("transcript has no speaker labels (audio-only transcription)")
	share = tf["tutor_word_share"]
	balance = clip((0.97 - share) / 0.30)
	turns_pm = tf["student_turns"] / max(1.0, tf["span_min"])
	reply_rate = tf["questions_answered"] / tf["tutor_questions"] if tf["tutor_questions"] else 0.0
	score = 5 * (0.40 * balance + 0.35 * clip(turns_pm / 6.0) + 0.25 * clip(reply_rate))
	text = (
		f"tutor spoke {share * 100:.0f}% of words; students took {tf['student_turns']} turns "
		f"({turns_pm:.1f}/min); {tf['questions_answered']} of {tf['tutor_questions']} tutor questions got a reply"
	)
	tip = ""
	if score < 3.5:
		tip = "Talk less and ask more: pause after questions and let children explain their moves."
	return _res(score, text, first_ts(tf["evidence"]["questions"]), tip=tip)


def homework_material(tf, af, vf):
	if tf.get("empty"):
		return _unmeasured("no transcript")
	ev = tf["evidence"]
	hw, mat = tf["homework_mentions"], tf["material_mentions"]
	score = 0.5 + 2.0 * min(hw, 2) + 0.5 * min(mat, 2)
	if hw:
		text = f"homework/practice mentioned {hw} times, e.g. {q(ev['homework'][0])}"
		ts = ev["homework"][0]["ts"]
	else:
		text = "no homework or practice task was assigned"
		ts = ""
	if mat:
		text += f"; extra material mentioned {mat} times"
	tip = "" if hw else "Assign clear homework or puzzles and share topic-related videos at the end of each class."
	return _res(score, text, ts, tip=tip)


def new_joiner(tf, af, vf):
	if tf.get("empty"):
		return _unmeasured("no transcript")
	ev = tf["evidence"]["new_joiner"]
	if tf["new_joiner_mentions"]:
		return _res(4.5, f"new joiner welcomed / introduced: {q(ev[0])}", ev[0]["ts"])
	return _res(2.5, "no new joiner detected in the transcript (neutral score)", measured=False)


def energy_tone(tf, af, vf):
	if tf.get("empty") and not af:
		return _unmeasured("no transcript or audio")
	parts = []
	comps = []
	if not tf.get("empty"):
		praise_pm = tf["praise_per_min"]
		comps.append((0.40, clip(praise_pm / 1.2)))
		comps.append((0.15, clip(tf["exclamations_per_min"] / 0.4)))
		parts.append(
			f"{tf['praise_count']} praise phrases ({praise_pm:.1f}/min), "
			f"{tf['exclamations']} exclamations, {tf['negative_count']} corrective/negative phrases"
		)
	if af:
		pitch = af["pitch_std_semitones"]
		loud = af["loudness_std_db"]
		comps.append((0.25, clip((pitch - 2.5) / 3.0)))
		comps.append((0.20, clip((loud - 4.0) / 4.0)))
		parts.append(f"voice pitch variation {pitch:.1f} semitones, loudness variation {loud:.1f} dB")
	total_w = sum(w for w, _ in comps)
	score = 5 * sum(w * v for w, v in comps) / total_w if total_w else 2.5
	if not tf.get("empty"):
		score -= min(tf["negative_count"], 4) * 0.2
	ev = [] if tf.get("empty") else tf["evidence"]["praise"]
	text = "; ".join(parts)
	if ev:
		text += f"; e.g. {q(ev[0])}"
	tip = ""
	if score < 3.5:
		tip = "Use a more energetic, encouraging voice: praise effort often and vary tone to keep children engaged."
	return _res(score, text, first_ts(ev), tip=tip)


def clarity_pacing(tf, af, vf):
	if tf.get("empty"):
		return _unmeasured("no transcript")
	explain_pm = tf["explain_count"] / max(1.0, tf["span_min"])
	gap_pm = tf["long_gap_count"] / max(1.0, tf["span_min"])
	score = 5 * (0.5 * clip(explain_pm / 1.0) + 0.5 * (1 - clip(gap_pm / 0.6)))
	text = (
		f"{tf['explain_count']} step-by-step explanations ({explain_pm:.1f}/min); "
		f"{tf['long_gap_count']} silences of 10s or more between utterances"
	)
	gaps = tf["long_gaps"]
	ts = ""
	if gaps:
		g = max(gaps, key=lambda x: x["gap_sec"])
		text += f"; longest {g['gap_sec']:.0f}s at {g['ts']}"
		ts = g["ts"]
	elif tf["evidence"]["explanations"]:
		ts = tf["evidence"]["explanations"][0]["ts"]
	tip = ""
	if score < 3.5:
		tip = "Explain in short steps, check understanding often and avoid long unexplained pauses."
	return _res(score, text, ts, tip=tip)


# ------------------------------------------------------------------ video dimensions


def branded_background(tf, af, vf):
	if not vf or not vf.get("has_video") or vf["frames_sampled"] == 0:
		return _unmeasured("no video track")
	if vf["bg_8x8_mean_score"] == 0.0 and vf["face_visible_pct"] == 0:
		return _unmeasured("no tutor face found to locate the webcam tile")
	pct = vf["bg_8x8_pct"]
	score = 5 * clip(pct / 75.0)
	ev = vf["evidence"]
	text = f"8x8 branded dark background matched in {pct:.0f}% of sampled frames with the tutor visible"
	ts = ""
	if pct < 60 and ev["bg_miss_ts"]:
		text += f"; missing at {', '.join(ev['bg_miss_ts'][:3])}"
		ts = ev["bg_miss_ts"][0]
	elif ev["bg_ok_ts"]:
		ts = ev["bg_ok_ts"][0]
	tip = "" if score >= 3.5 else "Keep the standard 8x8 virtual background on for the whole class."
	return _res(score, text, ts, tip=tip)


def camera_face_lighting(tf, af, vf):
	if not vf or not vf.get("has_video") or vf["frames_sampled"] == 0:
		return _unmeasured("no video track")
	face = vf["face_visible_pct"]
	off = vf["camera_off_pct"]
	luma = vf["avg_face_luma"]
	score = 5 * (0.50 * clip(face / 85.0) + 0.30 * (1 - clip(off / 20.0)) + 0.20 * clip((luma - 50) / 40.0))
	ev = vf["evidence"]
	text = f"tutor face found in {face:.0f}% of sampled frames; camera off/blank in {off:.0f}%; average face brightness {luma:.0f}/255"
	ts = ""
	if off >= 5 and ev["camera_off_ts"]:
		text += f"; camera off at {', '.join(ev['camera_off_ts'][:3])}"
		ts = ev["camera_off_ts"][0]
	elif ev["low_light_ts"]:
		text += f"; dim lighting at {', '.join(ev['low_light_ts'][:3])}"
		ts = ev["low_light_ts"][0]
	elif ev["no_face_ts"]:
		ts = ev["no_face_ts"][0]
	tip = ""
	if score < 3.5:
		tip = "Keep the camera on, face centred and well lit (light in front, not behind)."
	return _res(score, text, ts, tip=tip)


SCORERS = {
	"Opening & Rapport": opening_rapport,
	"Closing & Wrap-up": closing_wrapup,
	"Individual Attention": individual_attention,
	"Student Participation": student_participation,
	"Homework & Extra Material": homework_material,
	"New-Joiner Inclusion": new_joiner,
	"Energy & Pleasant Tone": energy_tone,
	"Teaching Clarity & Pacing": clarity_pacing,
	"Branded 8x8 Background": branded_background,
	"Camera, Face & Lighting": camera_face_lighting,
}


def verdict_for(score: float) -> str:
	if score >= 3.75:
		return "Strength"
	if score < 2.25:
		return "Weakness"
	return "OK"


def score_dimensions(dimensions: list[dict], tf: dict, af: dict | None, vf: dict | None) -> list[dict]:
	"""dimensions: [{'dimension','weight'}] from Class Rubric Dimension (enabled only)."""
	out = []
	for d in dimensions:
		fn = SCORERS.get(d["dimension"])
		if not fn:
			continue
		r = fn(tf, af, vf)
		r["dimension"] = d["dimension"]
		r["weight"] = float(d["weight"])
		r["verdict"] = verdict_for(r["score"]) if r["measured"] else "OK"
		out.append(r)
	return out
