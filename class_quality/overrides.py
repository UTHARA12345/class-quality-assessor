import frappe
from frappe import _
from frappe.core.doctype.file.file import File

PROTECTED_DOCTYPE = "Class Recording"


class ClassQualityFile(File):
	"""Recordings contain identifiable children: files attached to a Class Recording are always private.

	The privacy flag has to be set before File.before_insert runs, because that method writes the blob to
	the public or private folder; a doc_events hook runs too late to change the location.
	"""

	def before_insert(self):
		if self.attached_to_doctype == PROTECTED_DOCTYPE:
			if self.file_url and not self.file_url.startswith("/private/files/"):
				frappe.throw(
					_("Files attached to a Class Recording must be private."),
					title=_("Public file not allowed"),
				)
			self.is_private = 1
		super().before_insert()

	def validate(self):
		if self.attached_to_doctype == PROTECTED_DOCTYPE and not self.is_folder and not self.is_private:
			frappe.throw(
				_("Files attached to a Class Recording cannot be made public."),
				title=_("Public file not allowed"),
			)
		super().validate()
