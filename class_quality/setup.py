import frappe

from class_quality.pipeline.defaults import DEFAULT_RUBRIC



def after_install():
	ensure_roles()
	seed_rubric()


def ensure_roles():
	if not frappe.db.exists("Role", "Class Reviewer"):
		frappe.get_doc({"doctype": "Role", "role_name": "Class Reviewer", "desk_access": 1}).insert(
			ignore_permissions=True
		)


def seed_rubric():
	for row in DEFAULT_RUBRIC:
		if not frappe.db.exists("Class Rubric Dimension", row["dimension"]):
			frappe.get_doc({"doctype": "Class Rubric Dimension", "enabled": 1, **row}).insert(
				ignore_permissions=True
			)

