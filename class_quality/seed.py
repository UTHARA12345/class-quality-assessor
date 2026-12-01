"""Load the labelled reference classes from a LOCAL folder (never committed to git).

Usage:
    bench --site classqa.localhost execute class_quality.seed.load --kwargs '{"folder": "/home/me/classqa-data"}'

Expected folder layout: <folder>/<excellent|good|average|weak|quality_issue|demo>/<files>.mp4 and .vtt
Labels come from the reviewer feedback sheet (feedbacks.pdf). "Weak" and "Known quality issues" both map to Poor.
"""

from __future__ import annotations

import os
import shutil

import frappe

# (folder, match on video file name, tutor, batch, level, date, human label, reviewer notes)
REFERENCES = [
	("excellent", "B472", "Mayuri Savalkar", "B472", "Intermediate", "2026-08-24", "Excellent",
	 "Good rapport building, considers everyone in the class, asks questions individually, homework given."),
	("excellent", "B491", "Ayswarya Joseph", "B491", "Beginner", "2026-06-29", "Excellent",
	 "Good one-to-one interaction, background was there, asked questions by calling individually, "
	 "plays topic related videos and shares homework."),
	("good", "B435", "Aleena Ann Biby", "B435", "Intermediate", "2026-07-25", "Good",
	 "Good introduction, considers everyone in class, asks questions individually with everyone, should give homework."),
	("good", "B552", "Bleson Bastin", "B552", "Beginner", "2026-09-02", "Good",
	 "Good intro and introduction, fixed 8x8 background, homework given, needs more pleasant interaction."),
	("average", "B435", "Sumit Ranjan", "B435", "Intermediate", "2026-08-28", "Average",
	 "Background was there, one-to-one consideration, asks questions individually, needs more energetic and "
	 "pleasant communication, should give homework, should sit where there is light."),
	("average", "B516", "Reshma P M", "B516", "Beginner", "2026-09-03", "Average",
	 "Kept 8x8 background, considers each child in the beginning and during puzzles, homework given, "
	 "some clarity issues with the background."),
	("weak", "B482", "TSP Abhishek", "B482", "Intermediate", "2026-09-02", "Poor",
	 "Kept background, asks questions individually, goes directly to revision without rapport building, "
	 "no time for new joiners to introduce themselves, tutor camera sometimes turned off."),
	("weak", "B558", "Pranav Kumar", "B558", "Beginner", "2026-09-05", "Poor",
	 "Kept background, needs a better intro and conclusion, no time for new joiners to introduce themselves, "
	 "needs more energetic and pleasant interaction."),
	("quality_issue", "B392", "Pavan Babu", "B392", "Beginner", "2026-09-02", "Poor",
	 "Known quality issue: interaction was there but no background, needs happier interaction with kids, "
	 "informed about quality issues several times."),
	("quality_issue", "B441", "Yasar Abdullah", "B441", "Beginner", "2026-08-26", "Poor",
	 "Known quality issue: kept background but face cannot be seen, entered class without rapport building, "
	 "needs happier communication."),
]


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
	"""Create Class Recording records (is_reference=1) for the 10 labelled samples. Idempotent."""
	folder = os.path.expanduser(folder)
	created = []
	for fol, code, tutor, batch, level, date, label, notes in REFERENCES:
		title = f"{code} {level} - {tutor} ({date})"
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
