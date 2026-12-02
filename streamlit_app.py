"""Session-scoped Streamlit frontend for the framework-free assessment engine."""

from __future__ import annotations

import gc
import hmac
import json
import shutil
import tempfile
import threading
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from class_quality.pipeline.defaults import DEFAULT_RUBRIC, DEFAULT_SETTINGS
from class_quality.pipeline.engine import assess_media
from class_quality.pipeline.media import download_recording

MAX_BYTES = 500 * 1024 * 1024
MEDIA_TYPES = ["mp4", "mkv", "webm", "mov", "m4a", "mp3", "wav", "ogg"]


@st.cache_resource(show_spinner=False)
def assessment_lock():
    """Share only the admission lock, never recordings, transcripts or results."""
    return threading.Lock()


def require_access():
    try:
        access_code = st.secrets.get("APP_ACCESS_CODE", "")
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        access_code = ""
    if not access_code:
        return
    if not isinstance(access_code, str):
        st.error("The app access setting is invalid. Contact the app owner.")
        st.stop()
    entered = st.text_input("App access code", type="password", key="app_access_code")
    if not hmac.compare_digest(entered.encode("utf-8"), access_code.encode("utf-8")):
        st.info("Enter the access code supplied by the app owner to continue.")
        st.stop()


def clear_session():
    generation = st.session_state.get("cq_generation", 0) + 1
    for key in list(st.session_state):
        if key.startswith("cq_"):
            del st.session_state[key]
    st.session_state["cq_generation"] = generation


def save_upload(upload, destination):
    """Copy in bounded chunks; do not duplicate an entire UploadedFile buffer."""
    if not upload.size or upload.size > MAX_BYTES:
        raise ValueError("Upload must be nonempty and no larger than 500 MB.")
    upload.seek(0)
    with destination.open("wb") as output:
        shutil.copyfileobj(upload, output, length=512 * 1024)
    return str(destination)


def show_results(result):
    st.header("Assessment results")
    rating, score, confidence = st.columns(3)
    rating.metric("Overall rating", result["rating"])
    score.metric("Weighted score", f"{result['score']:.1f} / 100")
    confidence.metric("Heuristic confidence", f"{result['confidence']:.0f}%")
    st.caption(
        f"Recording: {result['duration_sec'] / 60:.1f} minutes · "
        f"Processing: {result['seconds']} seconds · Language: {result.get('language') or 'unknown'}. "
        "Confidence is a heuristic, not a statistical probability of correctness."
    )
    if result.get("cap_reason"):
        st.warning(f"Visual rating cap: {result['cap_reason']}")
    if result.get("tags"):
        st.write("Review flags: " + "; ".join(result["tags"]))

    summary, dimensions, insights, actions, transcript = st.tabs(
        ["Summary", "Dimensions & evidence", "Insights", "Action plan", "Transcript & downloads"]
    )
    with summary:
        st.subheader("Why this rating?")
        # st.html sanitizes HTML; the engine also escapes recording-derived text.
        st.html(result["summary_html"])
        measured = sum(bool(item["measured"]) for item in result["items"])
        st.caption(
            f"{measured} of {len(result['items'])} rubric dimensions were measured. "
            "Unavailable dimensions are excluded and weights are renormalized. "
            "A severe visual issue can cap the rating even when the numeric score is higher."
        )
        with st.expander("Rating thresholds and method"):
            th = result["thresholds"]
            st.write(
                f"Poor: below {th['poor_below']:g}; Average: {th['poor_below']:g}–"
                f"{th['average_below']:g}; Good: {th['average_below']:g}–{th['good_below']:g}; "
                f"Excellent: {th['good_below']:g} and above (subject to visual cap)."
            )
            st.write(
                "This app uses deterministic rubric rules, local speech recognition and sampled "
                "video features. No LLM or external AI API is used. Review the evidence manually "
                "before using this assessment in any consequential decision."
            )
    with dimensions:
        st.subheader("Dimension scores")
        rows = []
        for item in result["items"]:
            st.write(item["dimension"])
            if item["measured"]:
                st.progress(
                    min(1.0, max(0.0, item["score"] / 5)),
                    text=f"{item['score']:.1f} / 5 · {item['verdict']} · weight {item['weight']:g}",
                )
            else:
                st.caption("Not measured — excluded from overall score")
            rows.append({
                "Dimension": item["dimension"],
                "Score / 5": str(item["score"]) if item["measured"] else "Not measured",
                "Evidence": item["evidence"],
                "Timestamp": item.get("timestamp") or "—",
            })
        st.subheader("Evidence to review")
        st.table(rows)
        st.caption("Timestamps are approximate positions in the recording, not independent verification.")
    with insights:
        st.subheader("Recording insights")
        st.warning(
            "Participation only describes speakers identifiable in the supplied transcript. "
            "It does not establish attendance, identify every student, or infer engagement for all students. "
            "Whisper transcripts have no reliable speaker labels."
        )
        st.html(result["insights_html"])
    with actions:
        st.subheader("Evidence-linked improvement plan")
        st.html(result["plan_html"])
        st.subheader("Your next-class checklist")
        plan_actions = (result.get("plan_data") or {}).get("actions") or []
        for index, action in enumerate(plan_actions):
            st.checkbox(
                f"[{action['priority']}] {action['dimension']}: {action['action']}",
                key=f"cq_action_{index}",
            )
        if not plan_actions:
            st.info("No measured dimension fell below the improvement threshold. Keep the strengths above.")
        st.caption("Checklist selections stay in this browser session; they do not alter the assessment.")
    with transcript:
        st.subheader("Download your results")
        st.caption("Downloads may contain names and sensitive transcript text. Store and share them responsibly.")
        st.download_button(
            "Download complete assessment JSON",
            data=json.dumps(result, ensure_ascii=False, indent=2),
            file_name="class-quality-assessment.json",
            mime="application/json",
            key="cq_download_json",
        )
        st.download_button(
            "Download transcript",
            data=result["transcript_text"],
            file_name="class-transcript.txt",
            mime="text/plain; charset=utf-8",
            key="cq_download_transcript",
        )
        st.text_area("Transcript returned by the engine", result["transcript_text"], height=400,
                     disabled=True, key="cq_transcript_preview")


def main():
    st.set_page_config(page_title="Class Quality Assessor", page_icon=None, layout="wide")
    st.title("Class Quality Assessor")
    st.write("Assess a class recording with evidence-linked rubric scores and practical coaching actions.")
    require_access()

    st.info(
        "Processing can take several minutes on free shared hosting, especially for long recordings. "
        "Supplying a VTT transcript skips speech recognition and finishes in under a minute. "
        "Only one assessment can run at a time."
    )
    with st.expander("Privacy, permissions and limitations", expanded=True):
        st.write(
            "Uploads and linked recordings are processed on this app's hosting server, not solely in your "
            "browser. Temporary disk copies and working files are removed after processing, including errors. "
            "Uploaded files, results and transcript remain in your Streamlit session until cleared or the session expires; "
            "they are not stored in a database or globally cached. A host crash can interrupt normal cleanup. "
            "Do not submit confidential recordings unless this hosting environment is approved for them."
        )
        st.write(
            "You must have permission from the recording owner and appropriate consent for every person "
            "recorded, especially children. A public link may already expose the recording to others. "
            "Only direct public media links or publicly shared Google Drive files are supported. "
            "The app does not bypass sign-in or sharing restrictions."
        )
        st.write(
            "No LLM or external AI API is used. Whisper does not provide speaker labels; use a speaker-labelled "
            "VTT for tutor/student participation analysis. The engine cannot infer engagement or attention "
            "for all students, verify attendance, or reliably identify people from video. This is a heuristic "
            "coaching aid, not an objective teaching evaluation."
        )
    st.button("Clear inputs and results", on_click=clear_session)
    consent = st.checkbox(
        "I have permission and the necessary consent to process this recording and transcript on this hosting service.",
        key="cq_consent",
    )
    if not consent:
        st.info("Confirm permission before uploading or entering a recording link.")
        st.stop()

    generation = st.session_state.get("cq_generation", 0)
    source = st.radio("Recording source", ["Upload recording", "Public recording link"], horizontal=True,
                      key="cq_source")
    upload = None
    url = ""
    if source == "Upload recording":
        upload = st.file_uploader("Recording (up to 500 MB)", type=MEDIA_TYPES,
                                  key=f"cq_media_{generation}")
    else:
        url = st.text_input("Public recording URL", placeholder="https://…", key="cq_url").strip()
        st.caption("Linked downloads are also limited to 500 MB; webpages and private network URLs are not supported.")
    vtt = st.file_uploader("Optional WebVTT transcript (.vtt)", type=["vtt"], key=f"cq_vtt_{generation}")
    tutor = st.text_input("Tutor name / speaker label (optional)", key="cq_tutor",
                          help="Use the tutor's label exactly as it appears in a speaker-labelled VTT.").strip()
    language = st.text_input("Speech language code (optional)", placeholder="e.g. en, hi, ta; blank for automatic",
                             key="cq_language").strip().lower()
    whisper_choice = st.selectbox(
        "Speech recognition model (used only when no VTT is supplied)",
        options=["base", "tiny", "small"],
        index=0,
        format_func=lambda m: {
            "base": "base — recommended for cloud hosting (low RAM, faster)",
            "tiny": "tiny — fastest, lowest memory (for long recordings)",
            "small": "small — highest accuracy (high memory; may crash on 1 GB cloud hosts)",
        }[m],
        key="cq_whisper_model",
    )
    st.caption("The supplied VTT is used instead of Whisper. Language and model affect speech recognition only.")
    if st.button("Assess recording", type="primary"):
        if (source == "Upload recording" and upload is None) or (source != "Upload recording" and not url):
            st.error("Choose a recording or enter a public media link first.")
        elif language and (not language.isascii() or not language.isalpha() or len(language) not in (2, 3)):
            st.error("Use a two- or three-letter speech language code, or leave it blank for automatic detection.")
        else:
            lock = assessment_lock()
            if not lock.acquire(blocking=False):
                st.warning("Another assessment is running on this server. Please try again when it finishes.")
            else:
                st.session_state.pop("cq_result", None)
                for key in list(st.session_state):
                    if key.startswith("cq_action_") or key == "cq_transcript_preview":
                        del st.session_state[key]
                progress = st.progress(0, text="Preparing recording…")
                stage = "preparation"
                try:
                    with tempfile.TemporaryDirectory(prefix="class-quality-") as workdir:
                        directory = Path(workdir)
                        if upload is not None:
                            extension = Path(upload.name).suffix.lower()
                            media_path = save_upload(upload, directory / f"recording{extension}")
                        else:
                            stage = "download"
                            progress.progress(5, text="Downloading public recording…")
                            media_path = str(download_recording(url, workdir, max_bytes=MAX_BYTES))
                        vtt_path = save_upload(vtt, directory / "transcript.vtt") if vtt is not None else None
                        stage = "assessment"

                        def update(percent, message):
                            progress.progress(min(100, max(0, int(percent))), text=message)

                        run_settings = DEFAULT_SETTINGS.copy()
                        run_settings["whisper_model"] = whisper_choice
                        run_settings["cache_whisper_model"] = False
                        result = assess_media(
                            media_path,
                            settings=run_settings,
                            rubric=[dimension.copy() for dimension in DEFAULT_RUBRIC],
                            vtt_path=vtt_path,
                            tutor=tutor or None,
                            language=language or None,
                            progress=update,
                        )
                    st.session_state["cq_result"] = result
                    progress.progress(100, text="Assessment complete; temporary media files removed.")
                except Exception:
                    # Exception text may contain signed URLs, paths, or other private source details.
                    if stage == "download":
                        st.error(
                            "The recording could not be downloaded. Check that the link is public, points to "
                            "a media file, and is no larger than 500 MB. Try uploading the file instead."
                        )
                    elif stage == "preparation":
                        st.error("The upload could not be prepared. Use a nonempty media/VTT file under 500 MB and retry.")
                    else:
                        st.error(
                            "The recording could not be assessed. Check that it is readable and contains speech "
                            "or supply a valid VTT. Verify the language code if supplied. If it still fails, "
                            "the host may lack memory or access to the speech model; try a shorter clip or a VTT."
                        )
                    progress.empty()
                finally:
                    gc.collect()
                    lock.release()

    if "cq_result" in st.session_state:
        show_results(st.session_state["cq_result"])


if __name__ == "__main__":
    main()
