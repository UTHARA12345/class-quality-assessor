# Approach (under 300 words)

**Approach and why**
I built a multimodal class quality engine that rates recordings as Poor, Average, Good, or Excellent with timestamped evidence and a prioritised improvement plan. One shared Python engine powers two interfaces: a hosted Streamlit app for instant testing, and a Frappe app in the repository (Frappe is an open-source Python business framework, the core of ERPNext, providing role permissions, private file storage, background queues, and ERP/LMS APIs).

Instead of letting a black-box LLM guess grades, I score ten dimensions from the reviewer feedback sheet (rapport, closing, individual attention, participation, homework, new joiners, energy, clarity, 8x8 background, camera/face) across three channels: transcript (.vtt or local faster-whisper), audio (pitch and loudness variation, silences), and video (YuNet face detection, camera-off frames, lighting, 8x8 background). Ratings are computed deterministically in code with a visual quality cap, making assessments reproducible, explainable, and private: recordings run locally with no external AI APIs. Optional LLM refinement exists behind a privacy switch and stays off by default.

**What worked and failed**
Across the 10 labelled samples: 7/10 exact matches, 3 off by one level, 0 off by two+ (MAE 0.30). Capping severe camera or background issues to Poor caught both quality-issue classes that transcripts missed. Two early approaches failed: a dark-pixel check misread a space backdrop as the 8x8 background (fixed by requiring connected light logo blobs), and raw name counts correlated negatively with quality because struggling tutors repeated names.

**Limitations**
Thresholds were tuned on 10 chess samples (leave-one-out drops to 6/10 exact). Without a speaker-labelled .vtt, Whisper cannot separate students, omitting per-student dimensions and lowering confidence. Child speech hurts transcription accuracy, heuristics measure observable delivery rather than learning, and long videos run slowly on free CPU hosting.
