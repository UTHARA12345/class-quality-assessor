# Approach (under 300 words)

**Approach.** A Frappe app scoring each class on a 10-dimension rubric derived from the reviewers' feedback sheet (rapport, closing, individual attention, participation, homework, new joiners, energy, clarity, 8x8 background, camera/face). Each dimension is scored 0-5 from measured features with a quote or count and timestamp. Final Poor/Average/Good/Excellent ratings are computed in plain code from weighted scores, not picked by an LLM: deterministic code is reproducible, explainable, and cheap. An optional LLM (structured JSON) refines scores and wording, blended 60/40 behind a privacy switch.

**Signals.** Transcript (`.vtt` or local Whisper), audio (pitch/loudness variation, silences) and video (YuNet face detection, camera-off frames, brightness, 8x8 background). Transcripts alone miss visual failures: two of the four Poor classes failed mainly on camera/background.

**What worked.** Across the 10 labelled classes: 7/10 exact, 3 off by one level, 0 off by two+, MAE 0.30 levels. A visual cap to Poor (camera off >=20%, face missing, or 8x8 background absent) caught both "quality issue" classes.

**What failed.** My first dark-pixel background check matched a space virtual background; requiring connected light logo blobs fixed it. Raw name-call counts correlated negatively with quality (weak tutors repeat names). Thresholds were tuned on the 10 samples; leave-one-out dropped to 6/10 exact, so treat in-sample accuracy cautiously.

**Limits.** Only 10 chess samples and one logo style. Child speech causes ASR errors, and Whisper-only recordings lack speaker labels, dropping per-student dimensions and lowering confidence. Scores reflect observable delivery, not learning outcomes, and may penalise quiet or low-bandwidth tutors. Recordings stay private and run locally.
