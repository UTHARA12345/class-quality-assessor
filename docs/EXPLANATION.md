# Approach (under 300 words)

**Approach.** A Frappe app that scores a class on a 10-dimension rubric taken from the reviewers' own feedback sheet (rapport, closing, individual attention, participation, homework, new joiners, energy, clarity, 8x8 background, camera/face). Each dimension is scored 0-5 from measured features with a quote or count and a timestamp. The Poor/Average/Good/Excellent rating is computed in plain code from the weighted score, not chosen by an LLM. Normal software is better here: it is reproducible, explainable and cheap. An optional LLM (structured JSON output) can refine scores and wording, blended 60/40 with the rule-based score, behind a privacy switch.

**What it analyses.** Transcript (supplied `.vtt` or local Whisper), audio (pitch/loudness variation, long silences) and video (face detection, camera-off frames, brightness, 8x8 background). What the teacher says is not enough: two of the four Poor classes were Poor mainly for visual reasons.

**What worked.** On the 10 labelled classes: 7 exact, 3 off by one level, none off by two, mean error 0.30 levels. Rank order Excellent > Good > Average > Poor holds on average. A visual cap to Poor (camera off 20%+, face missing, no 8x8 background) fixed the two "known quality issue" classes.

**What failed.** My first background detector matched any dark backdrop, so a space-themed virtual background and a real room scored as branded; I fixed it by requiring logo-sized light blobs. Raw name-call counts correlated negatively with quality (weak tutors repeat names), so that signal needed damping. Thresholds were tuned on the same 10 samples; leave-one-out was weaker (about 5-6 of 10 exact), so treat accuracy as optimistic.

**Limits.** Ten samples, one subject (chess), one logo. Child speech makes Whisper noisy, and Whisper-only transcripts have no speaker labels, so per-student dimensions are dropped and confidence falls. Scores measure observable delivery, not learning outcomes, and can be unfair to quiet or low-bandwidth tutors. Recordings stay private and are processed locally.
