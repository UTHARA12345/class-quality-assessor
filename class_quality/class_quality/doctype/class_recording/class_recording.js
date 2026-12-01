frappe.ui.form.on("Class Recording", {
	refresh(frm) {
		if (!frm.is_new() && frm.doc.status !== "Processing") {
			const has_input =
				(frm.doc.source_type === "Upload" && frm.doc.video) ||
				(frm.doc.source_type === "Link" && frm.doc.video_url);
			if (has_input) {
				frm.add_custom_button(__("Assess Class"), () => {
					frappe.call({
						method: "class_quality.api.assess",
						args: { name: frm.doc.name },
						freeze: true,
						freeze_message: __("Queueing assessment..."),
					}).then(() => frm.reload_doc());
				}).addClass("btn-primary");
			}
		}

		if (frm.doc.predicted_rating) {
			const colors = {
				Excellent: "green",
				Good: "blue",
				Average: "orange",
				Poor: "red",
			};
			frm.dashboard.set_headline(
				`${__("AI Rating")}: <b>${frappe.utils.escape_html(frm.doc.predicted_rating)}</b>` +
					(frm.doc.score != null ? ` (${frm.doc.score}/100)` : ""),
				colors[frm.doc.predicted_rating] || "gray"
			);
		}

		// Force private file uploads (confidentiality rule for recordings with children)
		for (const field of ["video", "transcript_file"]) {
			const ctrl = frm.get_field(field);
			if (ctrl) ctrl.df.make_attachment_public = 0;
		}
	},

	onload(frm) {
		frappe.realtime.on("class_quality_progress", (data) => {
			if (!data || data.name !== frm.doc.name) return;
			frm.dashboard.show_progress(__("Assessment"), data.pct || 0, data.msg || "");
			if (data.done) frm.reload_doc();
		});
	},
});
