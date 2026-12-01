"""Optional LLM rubric refinement with strict structured JSON output and privacy gates.

Only runs when configured in Class Quality Settings AND allowed by the privacy gate:
- External providers (OpenAI / Anthropic / Google Gemini) require `allow_external_ai == 1`.
- Local OpenAI-compatible endpoints (e.g. Ollama) are allowed without `allow_external_ai`.
- Never sends raw video or audio; only sends redacted text features, transcript excerpts and rubric anchors.
- The LLM produces per-dimension scores (0-5) + quoted evidence + tips; final rating is still computed
  deterministically in `scoring.py`.
"""

from __future__ import annotations

import json
import re

import requests

from class_quality.pipeline.rubric import clip, verdict_for

JSON_BLOCK_RE = re.compile(r"\{.*\}", re.S)


def is_llm_active(settings) -> bool:
	provider = (settings.get("llm_provider") or "").strip()
	model = (settings.get("llm_model") or "").strip()
	if not provider or not model:
		return False
	if provider.startswith("Local"):
		return bool((settings.get("llm_base_url") or "").strip())
	# External provider requires explicit privacy opt-in + API key
	if not settings.get("allow_external_ai"):
		return False
	api_key = settings.get_password("api_key", raise_exception=False) if hasattr(settings, "get_password") else settings.get("api_key")
	return bool(api_key)


def _compact_transcript(transcript_text: str, max_chars: int = 24000) -> str:
	"""Keep opening, middle sample, and closing so long 60-min classes fit cleanly in context."""
	if len(transcript_text) <= max_chars:
		return transcript_text
	part = max_chars // 3
	mid_start = len(transcript_text) // 2 - part // 2
	return (
		transcript_text[:part]
		+ "\n\n... [middle excerpt] ...\n\n"
		+ transcript_text[mid_start : mid_start + part]
		+ "\n\n... [closing excerpt] ...\n\n"
		+ transcript_text[-part:]
	)


def _build_prompt(
	rubric_docs: list[dict],
	baseline_items: list[dict],
	tf: dict,
	af: dict | None,
	vf: dict | None,
	transcript_text: str,
	reference_examples: list[dict],
) -> tuple[str, str]:
	system = (
		"You are an objective online-class quality evaluator for 8x8 children's classes.\n"
		"Score each rubric dimension from 0.0 to 5.0 using ONLY the supplied features and transcript.\n"
		"Rules:\n"
		"1. Every observation must cite a specific quote, count, or timestamp (hh:mm:ss) from the input. "
		"Never invent timestamps or quotes.\n"
		"2. Do NOT choose an overall rating label; return only per-dimension scores, evidence, tips, and a concise summary.\n"
		"3. Return strictly valid JSON matching this schema:\n"
		'{"dimensions": [{"dimension": str, "score": float, "evidence": str, "timestamp": str, "tip": str}], '
		'"summary": str}'
	)

	rubric_spec = [
		{
			"dimension": r["dimension"],
			"channel": r.get("channel"),
			"description": r.get("description"),
			"low_0_1": r.get("anchor_low"),
			"mid_3": r.get("anchor_mid"),
			"high_5": r.get("anchor_high"),
		}
		for r in rubric_docs
	]

	compact_features = {
		"transcript": {k: v for k, v in (tf or {}).items() if k != "evidence"},
		"audio": {k: v for k, v in (af or {}).items() if k != "long_silences"} if af else None,
		"video": {k: v for k, v in (vf or {}).items() if k != "evidence"} if vf else None,
		"baseline_rule_scores": [
			{"dimension": i["dimension"], "score": i["score"], "measured": i["measured"], "evidence": i["evidence"]}
			for i in baseline_items
		],
	}

	user_payload = {
		"rubric": rubric_spec,
		"measured_features": compact_features,
		"reference_examples": reference_examples[:3],
		"transcript_excerpt": _compact_transcript(transcript_text),
	}
	return system, json.dumps(user_payload, ensure_ascii=False)


def _call_openai_compat(base_url: str, api_key: str | None, model: str, temp: float, system: str, user: str) -> str:
	url = base_url.rstrip("/") + "/chat/completions"
	headers = {"Content-Type": "application/json"}
	if api_key:
		headers["Authorization"] = f"Bearer {api_key}"
	body = {
		"model": model,
		"temperature": temp,
		"response_format": {"type": "json_object"},
		"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
	}
	resp = requests.post(url, headers=headers, json=body, timeout=90)
	resp.raise_for_status()
	return resp.json()["choices"][0]["message"]["content"]


def _call_anthropic(api_key: str, model: str, temp: float, system: str, user: str) -> str:
	resp = requests.post(
		"https://api.anthropic.com/v1/messages",
		headers={
			"x-api-key": api_key,
			"anthropic-version": "2023-06-01",
			"content-type": "application/json",
		},
		json={
			"model": model,
			"max_tokens": 2000,
			"temperature": temp,
			"system": system,
			"messages": [{"role": "user", "content": user}],
		},
		timeout=90,
	)
	resp.raise_for_status()
	return "".join(blk.get("text", "") for blk in resp.json().get("content", []) if blk.get("type") == "text")


def _call_gemini(api_key: str, model: str, temp: float, system: str, user: str) -> str:
	url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
	resp = requests.post(
		url,
		json={
			"systemInstruction": {"parts": [{"text": system}]},
			"contents": [{"role": "user", "parts": [{"text": user}]}],
			"generationConfig": {"temperature": temp, "responseMimeType": "application/json"},
		},
		timeout=90,
	)
	resp.raise_for_status()
	cands = resp.json().get("candidates") or []
	return cands[0]["content"]["parts"][0]["text"]


def _parse_json_response(raw: str) -> dict:
	raw = (raw or "").strip()
	try:
		return json.loads(raw)
	except json.JSONDecodeError:
		m = JSON_BLOCK_RE.search(raw)
		if not m:
			raise ValueError("LLM did not return valid JSON")
		return json.loads(m.group(0))


def refine_with_llm(
	settings,
	rubric_docs: list[dict],
	baseline_items: list[dict],
	tf: dict,
	af: dict | None,
	vf: dict | None,
	transcript_text: str,
	reference_examples: list[dict],
) -> tuple[list[dict], str | None]:
	"""Return (refined_items, optional_llm_summary). Falls back cleanly if disabled."""
	if not is_llm_active(settings):
		return baseline_items, None

	provider = settings.llm_provider.strip()
	model = settings.llm_model.strip()
	temp = float(settings.llm_temperature or 0.0)
	api_key = (
		settings.get_password("api_key", raise_exception=False)
		if hasattr(settings, "get_password")
		else settings.get("api_key")
	)

	system, user = _build_prompt(
		rubric_docs, baseline_items, tf, af, vf, transcript_text, reference_examples
	)

	if provider == "OpenAI":
		raw = _call_openai_compat(
			settings.llm_base_url or "https://api.openai.com/v1", api_key, model, temp, system, user
		)
	elif provider == "Anthropic":
		raw = _call_anthropic(api_key, model, temp, system, user)
	elif provider == "Google Gemini":
		raw = _call_gemini(api_key, model, temp, system, user)
	elif provider.startswith("Local"):
		raw = _call_openai_compat(settings.llm_base_url, api_key, model, temp, system, user)
	else:
		return baseline_items, None

	parsed = _parse_json_response(raw)
	by_dim = {
		str(d.get("dimension")): d
		for d in (parsed.get("dimensions") or [])
		if isinstance(d, dict) and d.get("dimension")
	}

	merged = []
	for item in baseline_items:
		updated = dict(item)
		llm_row = by_dim.get(item["dimension"])
		if llm_row and item["measured"]:
			try:
				llm_score = clip(float(llm_row["score"]), 0.0, 5.0)
				# Blend 60% LLM judgement + 40% deterministic signal so hallucinations can't swing wildly
				updated["score"] = round(0.6 * llm_score + 0.4 * item["score"], 1)
				updated["verdict"] = verdict_for(updated["score"])
			except (KeyError, TypeError, ValueError):
				pass
			if llm_row.get("evidence"):
				updated["evidence"] = str(llm_row["evidence"])[:500]
			if llm_row.get("timestamp"):
				updated["timestamp"] = str(llm_row["timestamp"])[:20]
			if llm_row.get("tip"):
				updated["tip"] = str(llm_row["tip"])[:300]
		merged.append(updated)

	summary = str(parsed.get("summary") or "").strip() or None
	return merged, summary
