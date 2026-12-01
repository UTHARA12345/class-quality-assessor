import frappe
from frappe import _
from frappe.model.document import Document


class ClassQualitySettings(Document):
	def validate(self):
		if not (0 < self.poor_below < self.average_below < self.good_below <= 100):
			frappe.throw(_("Thresholds must satisfy 0 < Poor < Average < Good <= 100"))
		for field in ("frame_interval_sec", "max_upload_mb", "long_silence_sec"):
			if not self.get(field) or self.get(field) < 1:
				frappe.throw(_("{0} must be at least 1").format(self.meta.get_label(field)))
		if self.llm_temperature is not None and not 0 <= self.llm_temperature <= 2:
			frappe.throw(_("LLM Temperature must be between 0 and 2"))
		if self.allow_frames_external and not self.allow_external_ai:
			self.allow_frames_external = 0
