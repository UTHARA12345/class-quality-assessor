"""Run the pipeline across all labelled reference recordings and print calibration metrics."""

from __future__ import annotations

import json

import frappe

from class_quality.pipeline.runner import run
from class_quality.pipeline.scoring import RATINGS


def run_all(include_demo: int = 1):
	"""Assess every Class Recording in the site and print score breakdown + confusion matrix."""
	recs = frappe.get_all(
		"Class Recording",
		fields=["name", "title", "human_label", "source_folder", "is_reference"],
		order_by="name asc",
	)
	rows = []
	for r in recs:
		if not r.is_reference and not frappe.utils.cint(include_demo):
			continue
		res = run(r.name, user="Administrator")
		doc = frappe.get_doc("Class Recording", r.name)
		feats = json.loads(doc.features_json or "{}")
		vf = feats.get("video") or {}
		rows.append(
			{
				"name": doc.name,
				"folder": doc.source_folder,
				"human": doc.human_label or "-",
				"pred": doc.predicted_rating,
				"score": doc.score,
				"match": doc.label_match or "-",
				"sec": doc.processing_seconds,
				"bg": vf.get("bg_8x8_pct"),
				"face": vf.get("face_visible_pct"),
				"camoff": vf.get("camera_off_pct"),
				"luma": vf.get("avg_face_luma"),
				"tags": doc.issue_tags or "",
				"dims": {a.dimension: a.score for a in doc.assessment},
			}
		)
		print(
			f"{doc.name} [{doc.source_folder:13s}] human={doc.human_label or '-':9s} "
			f"pred={doc.predicted_rating:9s} score={doc.score:5.1f} match={doc.label_match or '-':8s} "
			f"bg={vf.get('bg_8x8_pct', 0):5.1f}% face={vf.get('face_visible_pct', 0):5.1f}% "
			f"off={vf.get('camera_off_pct', 0):4.1f}% luma={vf.get('avg_face_luma', 0):5.1f} "
			f"({doc.processing_seconds}s) | {doc.issue_tags or '-'}"
		)

	ref_rows = [x for x in rows if x["human"] in RATINGS]
	if ref_rows:
		print("\n--- Mean score by human label ---")
		for lbl in reversed(RATINGS):
			sub = [x["score"] for x in ref_rows if x["human"] == lbl]
			if sub:
				print(f"  {lbl:10s}: mean={sum(sub)/len(sub):5.1f}  values={sub}")

		exact = sum(1 for x in ref_rows if x["match"] == "Exact")
		off1 = sum(1 for x in ref_rows if x["match"] == "Off by 1")
		off2 = sum(1 for x in ref_rows if x["match"] == "Off by 2+")
		mae = sum(abs(RATINGS.index(x["pred"]) - RATINGS.index(x["human"])) for x in ref_rows) / len(ref_rows)
		print(f"\nExact: {exact}/{len(ref_rows)} | Off by 1: {off1} | Off by 2+: {off2} | MAE (levels): {mae:.2f}")

		print("\n--- Confusion matrix (rows=Human, cols=Predicted) ---")
		print(f"{'':12s}" + "".join(f"{c:>10s}" for c in RATINGS))
		for h in RATINGS:
			counts = [sum(1 for x in ref_rows if x["human"] == h and x["pred"] == p) for p in RATINGS]
			print(f"{h:12s}" + "".join(f"{n:10d}" for n in counts))

	return rows
