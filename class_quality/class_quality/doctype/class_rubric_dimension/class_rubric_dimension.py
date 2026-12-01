import frappe
from frappe import _
from frappe.model.document import Document


class ClassRubricDimension(Document):
	def validate(self):
		if not self.weight or self.weight <= 0:
			frappe.throw(_("Weight must be greater than 0"))
