"""Load labelled reference classes from a LOCAL folder (never committed to git).

Usage:
    bench --site classqa.localhost execute class_quality.seed.load --kwargs '{"folder": "/path/to/local-data"}'

Expected folder layout:
    <folder>/references.json  — local list of objects with keys:
        folder, code, tutor, batch, level, date, label, notes
    <folder>/<subfolder>/<files>.mp4 and optional .vtt

No real recording metadata, names, or media files are stored in this repository.
"""

from __future__ import annotations

import json
import os
import shutil

import frappe


def _load_references(folder: str) -> list[dict]:
	manifest = os.path.join(folder, "references.json")
	if not os.path.exists(manifest):
		raise FileNotFoundError(
			f"Expected local reference manifest at {manifest}. "
			"Keep sample labels and media outside git."
		)
	with open(manifest, encoding="utf-8") as f:
		return json.load(f)

def _find(folder_path: str, code: str, ext: str) -> str | None:
	for f in sorted(os.listdir(folder_path)):
		if f.startswith(code) and f.lower().endswith(ext):
			return os.path.join(folder_path, f)
	return None


def _attach(doc_name: str, field: str, src: str, dest_name: str) -> str:
	"""Copy src into the site's private files folder and attach it to the Class Recording."""
	private_dir = frappe.get_site_path("private", "files")
	os.makedirs(private_dir, exist_ok=True)
	dest = os.path.join(private_dir, dest_name)
	if not os.path.exists(dest):
		shutil.copyfile(src, dest)
	file_doc = frappe.get_doc(
		{
			"doctype": "File",
			"file_name": dest_name,
			"file_url": f"/private/files/{dest_name}",
			"attached_to_doctype": "Class Recording",
			"attached_to_name": doc_name,
			"attached_to_field": field,
			"is_private": 1,
		}
	)
	file_doc.flags.copy_from_existing_file = True
	file_doc.insert(ignore_permissions=True)
	return file_doc.file_url


def load(folder: str, include_demo: int = 1):
	"""Create Class Recording records (is_reference=1) from a local references.json manifest. Idempotent."""
	folder = os.path.expanduser(folder)
	created = []
	for ref in _load_references(folder):
		fol = ref["folder"]
		code = ref["code"]
		tutor = ref.get("tutor") or ""
		batch = ref.get("batch") or ""
		level = ref.get("level") or ""
		date = ref.get("date") or ""
		label = ref["label"]
		notes = ref.get("notes") or ""
		title = f"{code} {level} - {tutor} ({date})".strip()
		if frappe.db.exists("Class Recording", {"title": title}):
			continue
		fpath = os.path.join(folder, fol)
		mp4, vtt = _find(fpath, code, ".mp4"), _find(fpath, code, ".vtt")
		if not mp4:
			print(f"SKIP {title}: no mp4 found in {fpath}")
			continue
		doc = frappe.get_doc(
			{
				"doctype": "Class Recording",
				"title": title,
				"tutor": tutor,
				"batch": batch,
				"level": level,
				"class_date": date,
				"source_type": "Upload",
				"is_reference": 1,
				"human_label": label,
				"human_notes": notes,
				"source_folder": fol.replace("_", " "),
			}
		).insert(ignore_permissions=True)
		doc.video = _attach(doc.name, "video", mp4, f"{doc.name}_{code}.mp4")
		if vtt:
			doc.transcript_file = _attach(doc.name, "transcript_file", vtt, f"{doc.name}_{code}.vtt")
		doc.save(ignore_permissions=True)
		created.append(doc.name)
		print(f"loaded {doc.name}: {title} [{label}]")

	if frappe.utils.cint(include_demo):
		dpath = os.path.join(folder, "demo")
		title = "Demo english (unrated sanity check)"
		mp4 = os.path.join(dpath, "Demo english.mp4")
		vtt = os.path.join(dpath, "demo english transcript.vtt")
		if os.path.exists(mp4) and not frappe.db.exists("Class Recording", {"title": title}):
			doc = frappe.get_doc(
				{
					"doctype": "Class Recording",
					"title": title,
					"source_type": "Upload",
					"is_reference": 0,
					"source_folder": "demo",
				}
			).insert(ignore_permissions=True)
			doc.video = _attach(doc.name, "video", mp4, f"{doc.name}_demo_english.mp4")
			if os.path.exists(vtt):
				doc.transcript_file = _attach(doc.name, "transcript_file", vtt, f"{doc.name}_demo_english.vtt")
			doc.save(ignore_permissions=True)
			created.append(doc.name)
			print(f"loaded {doc.name}: {title}")

	frappe.db.commit()
	return created
