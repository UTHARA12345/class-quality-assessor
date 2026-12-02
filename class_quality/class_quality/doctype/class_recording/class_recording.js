const RATING_COLORS = { Excellent: "#2e9d5b", Good: "#2f7fd1", Average: "#e08a1e", Poor: "#d64545" };
const PRIORITY_COLORS = { High: "#d64545", Medium: "#e08a1e", Low: "#8a94a0" };

function esc(v) {
	return frappe.utils.escape_html(v == null ? "" : String(v));
}

function bar(row) {
	const pct = Math.max(0, Math.min(100, (row.score / 5) * 100));
	const color = row.score >= 3.75 ? "#2e9d5b" : row.score >= 2.25 ? "#e08a1e" : "#d64545";
	const chip = row.priority
		? `<span style="background:${PRIORITY_COLORS[row.priority]};color:#fff;border-radius:10px;padding:0 8px;font-size:11px;margin-left:6px">${esc(row.priority)}</span>`
		: "";
	return `<div style="display:flex;align-items:center;margin:5px 0;font-size:13px">
		<div style="width:230px">${esc(row.dimension)}${chip}</div>
		<div style="flex:1;background:#eef0f3;border-radius:4px;height:14px;position:relative">
			<div style="width:${pct}%;background:${color};height:14px;border-radius:4px"></div>
			<div style="position:absolute;left:75%;top:-2px;height:18px;border-left:2px dashed #555" title="Target 3.75"></div>
		</div>
		<div style="width:90px;text-align:right">${row.score.toFixed(1)} / 5 <span class="text-muted">(w ${esc(row.weight)})</span></div>
	</div>`;
}

function tile(label, value, sub) {
	return `<div style="flex:1;min-width:130px;border:1px solid #e3e6ea;border-radius:8px;padding:10px 12px;margin:4px">
		<div class="text-muted" style="font-size:12px">${esc(label)}</div>
		<div style="font-size:22px;font-weight:600">${value}</div>
		<div class="text-muted" style="font-size:11px">${esc(sub || "")}</div>
	</div>`;
}

function render_dashboard(frm, d) {
	const field = frm.get_field("dashboard_html");
	if (!field) return;
	if (!d) {
		field.$wrapper.html("");
		return;
	}
	const color = RATING_COLORS[d.rating] || "#666";
	const b = d.benchmarks || {};
	const st = d.stats || {};
	const pct = (v) => (v == null ? "-" : `${Math.round(v)}%`);
	const tags = (d.issue_tags || [])
		.map((t) => `<span class="indicator-pill red" style="margin:2px">${esc(t)}</span>`)
		.join("");

	let goal = "";
	if (d.cap_reason) {
		goal = `<div style="background:#fdecec;border-left:4px solid #d64545;padding:8px 12px;margin:8px 0"><b>Held at Poor:</b> ${esc(d.cap_reason)}</div>`;
	} else if (d.next_rating) {
		goal = `<div style="background:#eef5fd;border-left:4px solid #2f7fd1;padding:8px 12px;margin:8px 0">Score gap to <b>${esc(d.next_rating)}</b>: <b>+${esc(d.points_needed)}</b>. If the top three listed dimensions each reached 4/5, the calculated score would rise by about <b>+${esc(d.top3_gain)}</b> (a rubric calculation, not a guarantee of a higher rating).</div>`;
	}

	const compare = [
		["Excellent", b.excellent_avg_score],
		["Good", b.good_avg_score],
		["Average", b.average_avg_score],
		["Poor", b.poor_avg_score],
	]
		.filter((x) => x[1] != null)
		.map((x) => `${x[0]} ${x[1]}`)
		.join(" &nbsp;|&nbsp; ");

	field.$wrapper.html(`
		<div style="border:1px solid #e3e6ea;border-radius:10px;padding:14px;margin-bottom:8px">
			<div style="display:flex;align-items:center;flex-wrap:wrap">
				<div style="background:${color};color:#fff;border-radius:10px;padding:12px 22px;margin:4px">
					<div style="font-size:12px;opacity:.9">AI Rating</div>
					<div style="font-size:28px;font-weight:700">${esc(d.rating)}</div>
				</div>
				${tile("Score", `${Number(d.score).toFixed(1)}<span style="font-size:13px"> /100</span>`, d.human_label ? `Human label: ${d.human_label}` : "")}
				${tile("Confidence", pct(d.confidence), "How sure the system is")}
				${tile("Duration", `${d.duration_min || "-"} min`, "")}
				${tile("Tutor talk share", st.tutor_share == null ? "-" : pct(st.tutor_share * 100), `${st.students ?? "-"} students spoke`)}
				${tile("Face visible", pct(st.face_pct), `Camera off ${pct(st.camera_off_pct)}`)}
				${tile("8x8 background", pct(st.bg_pct), "of sampled frames")}
			</div>
			${goal}
			<div style="margin:6px 0">${tags}</div>
			<div style="font-weight:600;margin:10px 0 4px">Dimension scores <span class="text-muted" style="font-weight:400;font-size:12px">(dashed line = target 3.75; chips show fix priority)</span></div>
			${(d.dimensions || []).map(bar).join("")}
			${compare ? `<div class="text-muted" style="font-size:12px;margin-top:8px">Average score of labelled reference classes: ${compare}</div>` : ""}
		</div>`);
}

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
			const colors = { Excellent: "green", Good: "blue", Average: "orange", Poor: "red" };
			frm.dashboard.set_headline(
				`${__("AI Rating")}: <b>${frappe.utils.escape_html(frm.doc.predicted_rating)}</b>` +
					(frm.doc.score != null ? ` (${frm.doc.score}/100)` : ""),
				colors[frm.doc.predicted_rating] || "gray"
			);
		}

		if (!frm.is_new() && frm.doc.status === "Done") {
			frappe.call({
				method: "class_quality.api.recording_dashboard",
				args: { name: frm.doc.name },
			}).then((r) => render_dashboard(frm, r.message));
		} else {
			render_dashboard(frm, null);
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
