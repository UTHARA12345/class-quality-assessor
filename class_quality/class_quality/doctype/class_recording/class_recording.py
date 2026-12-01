from urllib.parse import urlparse

import frappe
from frappe import _
from frappe.model.document import Document

RATING_ORDER = ["Poor", "Average", "Good", "Excellent"]


class ClassRecording(Document):
	def validate(self):
		self.validate_source()
		self.validate_reference()
		self.validate_assessment_rows()
		self.set_label_match()

	def validate_source(self):
		if self.source_type == "Link":
			if not self.video_url:
				frappe.throw(_("Recording Link is required when Source is Link"))
			url = urlparse(self.video_url.strip())
			if url.scheme not in ("http", "https") or not url.netloc:
				frappe.throw(_("Recording Link must be a valid http(s) URL"))

	def validate_reference(self):
		if self.is_reference and not self.human_label:
			frappe.throw(_("Human Label is required for a reference sample"))

	def validate_assessment_rows(self):
		seen = set()
		for row in self.assessment:
			if row.score is None or not 0 <= row.score <= 5:
				frappe.throw(_("Row {0}: Score must be between 0 and 5").format(row.idx))
			if row.dimension in seen:
				frappe.throw(_("Row {0}: Dimension {1} is repeated").format(row.idx, row.dimension))
			seen.add(row.dimension)

	def set_label_match(self):
		if self.predicted_rating and self.human_label:
			diff = abs(RATING_ORDER.index(self.predicted_rating) - RATING_ORDER.index(self.human_label))
			self.label_match = "Exact" if diff == 0 else "Off by 1" if diff == 1 else "Off by 2+"
		else:
			self.label_match = ""

	def assert_ready(self):
		"""Raise unless a recording is attached / linked."""
		if self.source_type == "Upload" and not self.video:
			frappe.throw(_("Attach a recording first"))
		if self.source_type == "Link" and not self.video_url:
			frappe.throw(_("Enter a recording link first"))
