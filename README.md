# Class Quality

Rates an online class recording as **Poor / Average / Good / Excellent** and explains the rating with timestamped
evidence. Built on the Frappe Framework (v15) for the Humaniti AI challenge. ERPNext is not required.

## Live Hosted App

- **URL:** https://uthara12345-class-quality-assessor-streamlit-app-1umllr.streamlit.app
- **How to test:**
  1. Open the link and confirm permission to process the recording on the host.
  2. Choose **Upload recording** (`.mp4`/`.mkv`/`.webm`/`.mov`/audio, up to 500 MB) or **Public recording link** (direct media URL or publicly shared Google Drive link).
  3. Optionally attach a speaker-labelled `.vtt` transcript (skips Whisper speech-to-text and enables per-student breakdown) and tutor/language hints.
  4. Click **Assess recording** to view the **Poor / Average / Good / Excellent** rating, weighted score, heuristic confidence, 10 dimension scores with timestamped evidence, **Class Insights**, **Action Plan & Checklist**, and JSON/transcript downloads.
- **Runtime & privacy on the hosted app:** Runs on Streamlit Community Cloud (CPU/int8, local `faster-whisper` small + YuNet face detection, no external LLM API). Temporary media files are deleted after processing; results stay only in your browser session (no database). Free-tier apps sleep after inactivity and wake on visit; only one assessment runs at a time, and long videos without a `.vtt` take several minutes on shared CPU.

## Two front ends, one engine

- **Streamlit app** (`streamlit_app.py`): the hosted prototype. Upload or public link, optional `.vtt`, no database, no login. Results live only in the browser session; media is processed in a temp directory and deleted.
- **Frappe app** (`class_quality/`): the business-app version with DocTypes, roles, permissions, queued jobs, an ERP-facing API and a per-recording dashboard.
- Both call the same framework-free function, `class_quality/pipeline/engine.py::assess_media`, so a recording gets the same rating in either.

Run the Streamlit app locally:

```bash
pip install -r requirements.txt && streamlit run streamlit_app.py
```

Optional access gate: set `APP_ACCESS_CODE` in `.streamlit/secrets.toml` (git-ignored) or in the Streamlit Cloud app secrets.
Limits: 500 MB per upload or link; one assessment at a time; the first run downloads the Whisper `small` model.

## How it works

1. **Input**: upload a recording or give a link (Google Drive share links work). An optional `.vtt` transcript skips speech-to-text.
2. **Transcript**: `.vtt` parser, or local `faster-whisper` when no transcript is supplied.
3. **Features** (plain Python, reproducible):
   - transcript: greeting/check-in, closing, homework, tutor vs student talk, names used, praise, silences
   - audio: loudness and pitch variation, long silences
   - video: YuNet face detection, camera-off frames, face brightness, 8x8 branded background (dark backdrop + logo blobs)
4. **Rubric**: 10 dimensions (`Class Rubric Dimension`), each scored 0-5 with a quote or count and a timestamp.
5. **Optional LLM** refinement with structured JSON output. Off unless configured. External providers need the explicit
   privacy switch; a local OpenAI-compatible endpoint (Ollama) does not. Scores are blended 60/40 with the rule-based score.
6. **Rating is computed in code**: weighted score 0-100, thresholds (Poor <55, Average <72, Good <80, else Excellent),
   and a visual cap to Poor when the camera is off in 20% or more of frames, the face is missing, or the 8x8 background is absent.

## How the Frappe App Works (Business-App Layer)

For reviewers unfamiliar with **Frappe**: Frappe is an open-source Python/MariaDB/Redis web framework (the foundation of ERPNext) built for business applications, ERP/LMS workflows, role-based access, and background job processing.

While the hosted **Streamlit** prototype gives zero-setup browser evaluation, the **Frappe app (`class_quality/`)** demonstrates how the exact same assessment engine runs inside a real operations platform:

![Frappe Class Recording Dashboard](docs/frappe-dashboard.png)

1. **Data Model (4 DocTypes)**
   - **Class Recording (`CQR-.#####`)**: stores recording source (private file upload or link), optional `.vtt` transcript, tutor/batch/date metadata, processing status/progress, rating, score, confidence, dashboard panel, Class Insights, Action Plan, Improvement Tips checklist, full transcript, and JSON feature trace.
   - **Class Assessment Item** (child table): per-dimension score (0–5), verdict, quote/count evidence, and timestamp.
   - **Class Rubric Dimension**: 10 editable rubric criteria (weights summing to 100, scoring anchors, enabled flag), automatically seeded on install.
   - **Class Quality Settings** (Single): rating thresholds (`55 / 72 / 80`), visual cap rules, Whisper model/compute settings, upload caps, and external AI privacy switches.
2. **End-to-End Assessment Flow in Frappe Desk**
   - A reviewer opens **Class Recording**, uploads a video or pastes a link, and clicks **Assess Class**.
   - `class_quality.api.assess` validates permissions and enqueues `class_quality.pipeline.runner.run` on the RQ **`long`** background worker queue (so multi-minute Whisper/OpenCV runs never block web requests).
   - The runner calls the shared framework-free `assess_media()` engine and streams live progress updates (`frappe.publish_realtime`) back to the form.
   - When complete, the form renders the **visual dashboard** (rating banner, KPI tiles, 10 color-coded dimension bars with `High`/`Medium`/`Low` fix-priority chips, visual-cap or score-gap callout, and reference benchmarks), followed by **What To Improve (Action Plan)**, **Improvement Tips**, **Class Insights**, and the **Dimension Scores** table.
3. **Privacy & Access Control**
   - `ClassQualityFile` overrides Frappe's core `File` DocType (`override_doctype_class` in `hooks.py`) so every attachment linked to a `Class Recording` is forced private (`is_private = 1`) before bytes hit disk and cannot be flipped public.
   - Role **Class Reviewer** can create/assess recordings and read rubric criteria, while only **System Manager** can modify settings or rubric weights.
4. **ERP / LMS Integration API**
   - `submit_recording`, `get_assessment`, `recording_dashboard`, and `tutor_summary` allow an external LMS or HR/Ops system to push recordings, fetch structured timestamped results, and aggregate tutor quality metrics automatically.

## Install

```bash
bench init classqa-bench --frappe-branch version-15 && cd classqa-bench
bench get-app <repo-url> && bench new-site classqa.localhost --admin-password admin
bench --site classqa.localhost install-app class_quality
bench start
```

Raise `max_file_size` in `site_config.json` for large recordings (default is small). Open `http://localhost:8000/app/class-recording`.

## Use

- Desk: New **Class Recording** -> attach file or paste link -> **Assess Class**. Progress is live. The form then shows a
  dashboard (rating, score, bars per dimension with fix priority), **What To Improve (Action Plan)** with timestamped problems
  and specific actions, an **Improvement Tips** checklist, and **Class Insights** (key moments, per-student table, pacing).
  The "Worth" column in the plan is a rubric calculation (dimension raised to 4/5), not a guarantee of a higher rating.
- API (for ERP/LMS): `class_quality.api.submit_recording`, `class_quality.api.get_assessment`, `class_quality.api.recording_dashboard`, `class_quality.api.tutor_summary`.
- Roles: `Class Reviewer` can create/edit recordings and read the rubric; only System Manager edits settings.

## Calibrate on labelled samples (kept local, never committed)

```bash
bench --site classqa.localhost execute class_quality.seed.load --kwargs '{"folder": "/path/to/classqa-data"}'
bench --site classqa.localhost execute class_quality.calibrate.run_all
```

## Tests

```bash
bench --site classqa.localhost run-tests --app class_quality
```

## Privacy

Recordings are children's data. Every file attached to a Class Recording is forced private and cannot be made public.
Transcription, audio and video analysis run locally. Only text features ever go to an LLM, and only if enabled.
`.gitignore` blocks media, transcripts and config files. Do not commit the sample recordings.

## Limits

Only 10 labelled samples. Tuned on chess classes. Speaker names come from the `.vtt`; Whisper-only transcripts have no
speaker labels, so per-student dimensions are excluded from the score and confidence drops. Child speech ASR is noisy.
The 8x8 background detector is a colour/blob heuristic for the current logo.
