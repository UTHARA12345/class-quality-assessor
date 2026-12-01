import frappe
from frappe.tests.utils import FrappeTestCase


class TestClassQuality(FrappeTestCase):
	def setUp(self):
		self.settings = frappe.get_single("Class Quality Settings")
		self._orig_settings = {
			k: self.settings.get(k)
			for k in (
				"allow_external_ai",
				"allow_frames_external",
				"poor_below",
				"average_below",
				"good_below",
				"frame_interval_sec",
				"max_upload_mb",
				"long_silence_sec",
				"llm_temperature",
			)
		}

	def tearDown(self):
		s = frappe.get_single("Class Quality Settings")
		s.update(self._orig_settings)
		s.save(ignore_permissions=True)

	def test_rubric_seeded_and_weight_validated(self):
		dims = frappe.get_all("Class Rubric Dimension", fields=["name", "weight", "enabled"])
		self.assertEqual(len(dims), 10)
		self.assertTrue(all(d.enabled for d in dims))
		self.assertEqual(sum(d.weight for d in dims), 100)

		doc = frappe.get_doc("Class Rubric Dimension", "Opening & Rapport")
		doc.weight = 0
		self.assertRaises(frappe.ValidationError, doc.save)
		doc.weight = -2
		self.assertRaises(frappe.ValidationError, doc.save)

	def test_settings_thresholds_and_privacy_cascade(self):
		s = frappe.get_single("Class Quality Settings")
		s.poor_below = 70
		s.average_below = 65
		self.assertRaises(frappe.ValidationError, s.save)

		s.reload()
		s.good_below = 101
		self.assertRaises(frappe.ValidationError, s.save)

		s.reload()
		s.frame_interval_sec = 0
		self.assertRaises(frappe.ValidationError, s.save)

		s.reload()
		s.allow_external_ai = 1
		s.allow_frames_external = 1
		s.save()
		s.allow_external_ai = 0
		s.save()
		s.reload()
		self.assertEqual(s.allow_frames_external, 0)

	def test_recording_validations_and_label_match(self):
		# Link requires valid http(s) URL
		for bad_url in ("", "file:///etc/passwd", "javascript:alert(1)", "ftp://a/b.mp4", "http://"):
			doc = frappe.get_doc(
				{"doctype": "Class Recording", "title": "bad", "source_type": "Link", "video_url": bad_url}
			)
			self.assertRaises(frappe.ValidationError, doc.insert)

		# Reference requires human_label
		doc = frappe.get_doc(
			{"doctype": "Class Recording", "title": "ref", "source_type": "Upload", "is_reference": 1}
		)
		self.assertRaises(frappe.ValidationError, doc.insert)

		# label_match transitions
		rec = frappe.get_doc(
			{
				"doctype": "Class Recording",
				"title": "ref ok",
				"source_type": "Link",
				"video_url": "https://example.com/a.mp4",
				"is_reference": 1,
				"human_label": "Good",
				"predicted_rating": "Good",
			}
		).insert()
		self.assertEqual(rec.label_match, "Exact")
		rec.predicted_rating = "Excellent"
		rec.save()
		self.assertEqual(rec.label_match, "Off by 1")
		rec.predicted_rating = "Poor"
		rec.save()
		self.assertEqual(rec.label_match, "Off by 2+")

		# Score bounds and duplicate dimension guard
		rec.append("assessment", {"dimension": "Opening & Rapport", "score": 5.5, "verdict": "Strength"})
		self.assertRaises(frappe.ValidationError, rec.save)
		rec.assessment = []
		rec.append("assessment", {"dimension": "Opening & Rapport", "score": -0.1, "verdict": "Weakness"})
		self.assertRaises(frappe.ValidationError, rec.save)
		rec.assessment = []
		rec.append("assessment", {"dimension": "Opening & Rapport", "score": 4, "verdict": "Strength"})
		rec.append("assessment", {"dimension": "Opening & Rapport", "score": 3, "verdict": "OK"})
		self.assertRaises(frappe.ValidationError, rec.save)

		rec.delete()

	def test_recording_attachments_forced_private_and_immutable(self):
		rec = frappe.get_doc(
			{"doctype": "Class Recording", "title": "priv", "source_type": "Upload"}
		).insert()

		# Attempting to attach as public must be coerced to private on disk + DB
		fdoc = frappe.get_doc(
			{
				"doctype": "File",
				"file_name": "unit_priv_test.vtt",
				"attached_to_doctype": "Class Recording",
				"attached_to_name": rec.name,
				"attached_to_field": "transcript_file",
				"is_private": 0,
				"content": b"WEBVTT\n\n1\n00:00:01.000 --> 00:00:02.000\nT: hi\n",
			}
		).insert()
		self.assertEqual(fdoc.is_private, 1)
		self.assertTrue(fdoc.file_url.startswith("/private/files/"))

		# Flipping an attached recording file back to public must be rejected
		fdoc.is_private = 0
		self.assertRaises(frappe.ValidationError, fdoc.save)

		fdoc.reload()
		fdoc.delete()
		rec.delete()
