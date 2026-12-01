import frappe

DEFAULT_RUBRIC = [
	{
		"dimension": "Opening & Rapport",
		"channel": "Transcript",
		"weight": 12,
		"description": "Warm greeting, brief personal check-in (e.g. how was your day), smooth transition into the lesson.",
		"anchor_low": "Jumps straight into revision/topic with no greeting or warmth.",
		"anchor_mid": "Brief hello then quickly into content.",
		"anchor_high": "Greets kids warmly by name, chats briefly, builds comfort before teaching.",
	},
	{
		"dimension": "Closing & Wrap-up",
		"channel": "Transcript",
		"weight": 10,
		"description": "Proper conclusion: recaps key idea, checks doubts, confirms next class / homework, says goodbye.",
		"anchor_low": "Ends abruptly or stops mid-thought.",
		"anchor_mid": "Says bye / next class briefly without recap.",
		"anchor_high": "Clear wrap-up, checks questions, gives homework, warm farewell.",
	},
	{
		"dimension": "Individual Attention",
		"channel": "Transcript",
		"weight": 18,
		"description": "Calls each child individually by name, asks one-to-one questions, includes quiet students.",
		"anchor_low": "Talks at the class or only interacts with 1 vocal student.",
		"anchor_mid": "Calls on a few students but misses others.",
		"anchor_high": "Actively involves every student by name during teaching and puzzles.",
	},
	{
		"dimension": "Student Participation",
		"channel": "Transcript",
		"weight": 10,
		"description": "Balanced tutor-student talk ratio, frequent open/guided questions, kids given room to think and answer.",
		"anchor_low": "Tutor lectures continuously; students barely speak.",
		"anchor_mid": "Periodic yes/no checks.",
		"anchor_high": "Regular back-and-forth turns; children explain moves/reasoning.",
	},
	{
		"dimension": "Homework & Extra Material",
		"channel": "Transcript",
		"weight": 8,
		"description": "Assigns homework / practice exercises and optionally shares topic-related videos or puzzles.",
		"anchor_low": "No homework or follow-up practice mentioned.",
		"anchor_mid": "Vague mention of practising later.",
		"anchor_high": "Clear homework/puzzles assigned or topic videos shared.",
	},
	{
		"dimension": "New-Joiner Inclusion",
		"channel": "Transcript",
		"weight": 4,
		"description": "Gives any new joiners time for self-introduction and welcomes them.",
		"anchor_low": "New joiner present but ignored.",
		"anchor_mid": "Brief acknowledgement only; or N/A if no new joiner.",
		"anchor_high": "Welcomes new joiner and lets them introduce themselves.",
	},
	{
		"dimension": "Energy & Pleasant Tone",
		"channel": "Transcript + Audio",
		"weight": 14,
		"description": "Enthusiastic, encouraging, patient, age-appropriate tone that keeps children engaged.",
		"anchor_low": "Flat, rushed, impatient or monotone throughout.",
		"anchor_mid": "Polite and steady, occasionally flat.",
		"anchor_high": "Upbeat, warm, praises effort, keeps kids smiling and engaged.",
	},
	{
		"dimension": "Teaching Clarity & Pacing",
		"channel": "Transcript + Audio",
		"weight": 8,
		"description": "Clear explanations at the batch level, steady pacing without unexplained long silences.",
		"anchor_low": "Confusing explanations or long dead air.",
		"anchor_mid": "Generally understandable with some rough patches.",
		"anchor_high": "Crisp step-by-step explanations matched to student level.",
	},
	{
		"dimension": "Branded 8x8 Background",
		"channel": "Video",
		"weight": 6,
		"description": "Standard 8x8 virtual/physical background kept on cleanly without visual distortion.",
		"anchor_low": "No 8x8 background.",
		"anchor_mid": "Background present but glitchy / clarity issues.",
		"anchor_high": "Clean, stable 8x8 background throughout.",
	},
	{
		"dimension": "Camera, Face & Lighting",
		"channel": "Video",
		"weight": 10,
		"description": "Tutor camera stays on, face is clearly visible and well-lit.",
		"anchor_low": "Camera turned off during teaching or face not visible.",
		"anchor_mid": "Face partially visible or poor lighting.",
		"anchor_high": "Camera on continuously, face centred and clearly lit.",
	},
]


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

