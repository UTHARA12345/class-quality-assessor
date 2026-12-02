import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from class_quality.pipeline import features as F
from class_quality.pipeline import llm as L
from class_quality.pipeline import media as M
from class_quality.pipeline import rubric as R
from class_quality.pipeline import scoring as S
from class_quality.pipeline import transcript as T

VTT = """WEBVTT

1
00:00:05.000 --> 00:00:07.000
Teacher Ann: Hello Ravi, how was your day?

2
00:00:08.000 --> 00:00:09.500
Ravi: Good, thank you.

3
00:01:00.000 --> 00:01:03.000
Teacher Ann: Great move! Ravi, what is the next move?

4
00:01:04.000 --> 00:01:05.000
Meera: I know.

5
01:02:03.456 --> 01:02:05.000
Teacher Ann: Bye, see you next class. Do your homework.
"""

TH = {"poor_below": 45.0, "average_below": 65.0, "good_below": 82.0}


def _item(dim, score, weight=10.0, measured=True):
	return {"dimension": dim, "score": score, "weight": weight, "measured": measured, "verdict": "OK", "evidence": "", "tip": ""}


class TestTranscript(unittest.TestCase):
	def test_parse_vtt_speakers_and_hour_timestamps(self):
		u = T.parse_vtt(VTT)
		self.assertEqual(len(u), 5)
		self.assertEqual(u[0].speaker, "Teacher Ann")
		self.assertEqual(u[0].text, "Hello Ravi, how was your day?")
		self.assertAlmostEqual(u[4].start, 3723.456, places=2)
		self.assertEqual(T.format_ts(3723.456), "01:02:03")

	def test_cue_without_speaker_label_is_unknown(self):
		u = T.parse_vtt("WEBVTT\n\n1\n00:00:01.000 --> 00:00:02.000\nJust some words\n")
		self.assertEqual(u[0].speaker, "Unknown")
		self.assertEqual(u[0].text, "Just some words")

	def test_garbage_and_empty_vtt_yield_no_cues(self):
		self.assertEqual(T.parse_vtt(""), [])
		self.assertEqual(T.parse_vtt("hello world, not a vtt"), [])


class TestFeatures(unittest.TestCase):
	def setUp(self):
		self.u = T.parse_vtt(VTT)

	def test_tutor_identified_by_hint_and_heuristic(self):
		self.assertEqual(F.identify_tutor(self.u, "Ann"), "Teacher Ann")
		self.assertEqual(F.identify_tutor(self.u, None), "Teacher Ann")

	def test_transcript_features_detect_rapport_homework_and_name_calls(self):
		tf = F.transcript_features(self.u, "Ann", 3730)
		self.assertTrue(tf["greeting"])
		self.assertTrue(tf["checkin"])
		self.assertTrue(tf["closing_phrase"])
		self.assertGreaterEqual(tf["homework_mentions"], 1)
		self.assertEqual(tf["students_named"], 0)  # students need >=2 turns to count; Ravi has 1
		self.assertTrue(tf["speakers_labelled"])

	def test_single_speaker_transcript_is_not_labelled(self):
		utts = [T.Utterance(1, 2, "Speaker", "hello there children"), T.Utterance(5, 6, "Speaker", "next move please")]
		tf = F.transcript_features(utts, None, 60)
		self.assertFalse(tf["speakers_labelled"])

	def test_empty_transcript(self):
		self.assertTrue(F.transcript_features([], None, 60)["empty"])

	def test_audio_features_flag_long_silence_in_the_middle(self):
		sr = 16000
		rng = np.random.default_rng(1)
		speech = (rng.standard_normal(sr * 40) * 0.1).astype(np.float32)
		silence = np.zeros(sr * 15, dtype=np.float32)
		audio = np.concatenate([speech, silence, speech])
		af = F.audio_features(audio, sr, long_silence_sec=10)
		self.assertEqual(af["long_silence_count"], 1)
		self.assertGreaterEqual(af["long_silences"][0]["sec"], 14)


class TestScoring(unittest.TestCase):
	def test_weighted_score_excludes_unmeasured_and_renormalises(self):
		items = [_item("a", 5.0, 10), _item("b", 0.0, 10), _item("c", 2.5, 80, measured=False)]
		self.assertEqual(S.weighted_score(items), 50.0)

	def test_weighted_score_all_unmeasured_is_zero(self):
		self.assertEqual(S.weighted_score([_item("a", 5, 10, measured=False)]), 0.0)

	def test_rating_boundaries_are_inclusive_on_the_upper_band(self):
		self.assertEqual(S.rating_for(44.9, TH), "Poor")
		self.assertEqual(S.rating_for(45.0, TH), "Average")
		self.assertEqual(S.rating_for(64.9, TH), "Average")
		self.assertEqual(S.rating_for(65.0, TH), "Good")
		self.assertEqual(S.rating_for(81.9, TH), "Good")
		self.assertEqual(S.rating_for(82.0, TH), "Excellent")

	def _vf(self, **kw):
		base = {"has_video": True, "frames_sampled": 100, "camera_off_pct": 0.0, "face_on_camera_pct": 100.0, "non_share_frames": 30, "bg_8x8_pct": 80.0}
		base.update(kw)
		return base

	def test_visual_cap_applies_when_camera_mostly_off(self):
		r, why = S.apply_visual_cap("Excellent", self._vf(camera_off_pct=40.0), True, 80.0)
		self.assertEqual(r, "Poor")
		self.assertIn("camera off", why)

	def test_visual_cap_applies_when_face_or_background_missing(self):
		r1, _ = S.apply_visual_cap("Good", self._vf(face_on_camera_pct=30.0), True, 80.0)
		r2, why2 = S.apply_visual_cap("Good", self._vf(bg_8x8_pct=10.0), True, 80.0)
		self.assertEqual(r1, "Poor")
		self.assertEqual(r2, "Poor")
		self.assertIn("8x8", why2)

	def test_visual_cap_never_raises_a_rating_and_can_be_disabled(self):
		self.assertEqual(S.apply_visual_cap("Poor", self._vf(camera_off_pct=90.0), True, 80.0)[0], "Poor")
		self.assertEqual(S.apply_visual_cap("Excellent", self._vf(camera_off_pct=90.0), False, 80.0)[0], "Excellent")

	def test_visual_cap_ignored_for_very_few_frames_or_no_video(self):
		self.assertEqual(S.apply_visual_cap("Excellent", self._vf(frames_sampled=5, camera_off_pct=90.0), True, 80.0)[0], "Excellent")
		self.assertEqual(S.apply_visual_cap("Excellent", None, True, 80.0)[0], "Excellent")

	def test_confidence_drops_near_a_boundary_and_with_missing_inputs(self):
		tf = {"empty": False, "speakers_labelled": True}
		vf = {"has_video": True, "frames_sampled": 100}
		far = S.confidence(55.0, TH, tf, vf, [_item("a", 3)], False, 1.0)
		near = S.confidence(64.0, TH, tf, vf, [_item("a", 3)], False, 1.0)
		blind = S.confidence(55.0, TH, tf, None, [_item("a", 3, measured=False)], True, 0.3)
		self.assertGreater(far, near)
		self.assertGreater(far, blind)

	def test_summary_escapes_html_in_evidence(self):
		items = [dict(_item("Opening & Rapport", 5), verdict="Strength", evidence='said "<script>x</script>"')]
		html = S.build_summary("Good", 70.0, items, "", {"empty": True})
		self.assertNotIn("<script>", html)


class TestRubric(unittest.TestCase):
	def test_unlabelled_transcript_does_not_score_per_student_dimensions(self):
		tf = {"empty": False, "speakers_labelled": False}
		self.assertFalse(R.individual_attention(tf, None, None)["measured"])
		self.assertFalse(R.student_participation(tf, None, None)["measured"])

	def test_missing_video_marks_visual_dimensions_unmeasured(self):
		self.assertFalse(R.branded_background({}, None, None)["measured"])
		self.assertFalse(R.camera_face_lighting({}, None, {"has_video": False, "frames_sampled": 0})["measured"])

	def test_homework_is_the_difference_between_low_and_high(self):
		base = {"empty": False, "homework_mentions": 0, "material_mentions": 0, "evidence": {"homework": []}}
		with_hw = dict(base, homework_mentions=2, evidence={"homework": [{"ts": "00:50:00", "speaker": "T", "text": "do homework"}]})
		self.assertLess(R.homework_material(base, None, None)["score"], 1.5)
		self.assertGreaterEqual(R.homework_material(with_hw, None, None)["score"], 4.0)
		self.assertEqual(R.homework_material(with_hw, None, None)["timestamp"], "00:50:00")

	def test_scores_are_always_within_zero_to_five(self):
		tf = F.transcript_features(T.parse_vtt(VTT), "Ann", 3730)
		vf = {"has_video": True, "frames_sampled": 50, "face_visible_pct": 500.0, "camera_off_pct": -20.0, "avg_face_luma": 999,
			"bg_8x8_pct": 900.0, "bg_8x8_mean_score": 1.0, "evidence": {"camera_off_ts": [], "low_light_ts": [], "no_face_ts": [], "bg_miss_ts": [], "bg_ok_ts": []}}
		dims = [{"dimension": k, "weight": 10} for k in R.SCORERS]
		for r in R.score_dimensions(dims, tf, None, vf):
			self.assertGreaterEqual(r["score"], 0.0)
			self.assertLessEqual(r["score"], 5.0)


class TestMedia(unittest.TestCase):
	def setUp(self):
		resolver = mock.patch.object(
			M.socket, "getaddrinfo", return_value=[(None, None, None, None, ("93.184.216.34", 443))]
		)
		resolver.start()
		self.addCleanup(resolver.stop)

	def test_drive_share_links_are_rewritten_to_direct_download(self):
		url = M._normalize_download_url("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUv/view?usp=sharing")
		self.assertIn("download?id=1AbCdEfGhIjKlMnOpQrStUv", url)
		self.assertEqual(M._normalize_download_url("https://example.com/a.mp4"), "https://example.com/a.mp4")
		for host in ("drive.google.com.evil.test", "evil-drive.google.com", "docs.google.com.evil.test"):
			url = f"https://{host}/file/d/1AbCdEfGhIjKlMnOpQrStUv/view"
			self.assertEqual(M._normalize_download_url(url), url)

	def test_download_blocks_non_public_destinations_before_request(self):
		urls = (
			"file:///etc/passwd", "ftp://example.com/video.mp4",
			"https://user:pass@drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUv/view",
			"http://127.0.0.1/v", "http://10.0.0.1/v", "http://169.254.169.254/v",
			"http://192.0.2.1/v", "http://100.64.0.1/v", "http://224.0.0.1/v",
			"http://[::1]/v", "http://[fc00::1]/v", "http://[fe80::1]/v",
			"http://[ff02::1]/v", "http://[::ffff:127.0.0.1]/v",
		)
		with tempfile.TemporaryDirectory() as d, mock.patch.object(M.requests, "get") as get:
			for url in urls:
				with self.subTest(url=url), self.assertRaises(ValueError):
					M.download_recording(url, d, 10_000)
			get.assert_not_called()
			self.assertEqual(os.listdir(d), [])

	def test_download_blocks_mixed_public_private_dns_answers(self):
		answers = [(None, None, None, None, (ip, 443)) for ip in ("93.184.216.34", "::1")]
		with tempfile.TemporaryDirectory() as d, mock.patch.object(M.socket, "getaddrinfo", return_value=answers):
			with mock.patch.object(M.requests, "get") as get:
				with self.assertRaises(ValueError):
					M.download_recording("https://x.test/v", d, 10_000)
				get.assert_not_called()

	def test_download_validates_redirects_before_following(self):
		for destination in ("http://127.0.0.1/v", "//[::1]/v", "file:///etc/passwd", "https://user:pass@x.test/v"):
			redirect = self._resp(status=302)
			redirect.headers["Location"] = destination
			with self.subTest(destination=destination), tempfile.TemporaryDirectory() as d:
				with mock.patch.object(M.requests, "get", return_value=redirect) as get:
					with self.assertRaises(ValueError):
						M.download_recording("https://x.test/v", d, 10_000)
					self.assertEqual(get.call_count, 1)
					redirect.close.assert_called_once()

	def test_download_follows_public_relative_redirect_and_closes_responses(self):
		redirect = self._resp(status=302)
		redirect.headers["Location"] = "/v.mp4"
		media = self._resp(chunks=(b"media bytes",))
		with tempfile.TemporaryDirectory() as d, mock.patch.object(M.requests, "get", side_effect=[redirect, media]) as get:
			path = M.download_recording("https://x.test/start", d, 10_000)
			self.assertEqual(path.read_bytes(), b"media bytes")
			self.assertEqual(get.call_args_list[1].args[0], "https://x.test/v.mp4")
			self.assertTrue(all(call.kwargs["allow_redirects"] is False for call in get.call_args_list))
		redirect.close.assert_called_once()
		media.close.assert_called_once()

	def test_download_bounds_redirect_cycles(self):
		redirect = self._resp(status=302)
		redirect.headers["Location"] = "/v"
		with tempfile.TemporaryDirectory() as d, mock.patch.object(M.requests, "get", return_value=redirect) as get:
			with self.assertRaisesRegex(ValueError, "redirected"):
				M.download_recording("https://x.test/v", d, 10_000)
			self.assertEqual(get.call_count, M.MAX_REDIRECTS + 1)
			self.assertEqual(redirect.close.call_count, get.call_count)

	def test_probe_rejects_missing_empty_and_non_media_files(self):
		with tempfile.TemporaryDirectory() as d:
			with self.assertRaises(ValueError):
				M.probe_media(os.path.join(d, "nope.mp4"))
			empty = os.path.join(d, "empty.mp4")
			open(empty, "wb").close()
			with self.assertRaises(ValueError):
				M.probe_media(empty)
			fake = os.path.join(d, "fake.mp4")
			with open(fake, "wb") as f:
				f.write(b"this is plain text, not a video" * 20)
			with self.assertRaises(ValueError):
				M.probe_media(fake)

	def _resp(self, status=200, ctype="video/mp4", chunks=(b"abc",), clen=None):
		r = mock.Mock()
		r.status_code = status
		r.headers = {"Content-Type": ctype}
		if clen is not None:
			r.headers["Content-Length"] = str(clen)
		r.url = "https://x.test/v.mp4"
		r.iter_content = lambda chunk_size: iter(chunks)
		return r

	def test_download_rejects_html_pages_http_errors_and_oversize(self):
		with tempfile.TemporaryDirectory() as d:
			with mock.patch.object(M.requests, "get", return_value=self._resp(ctype="text/html; charset=utf-8")):
				with self.assertRaisesRegex(ValueError, "HTML"):
					M.download_recording("https://x.test/v", d, 10_000)
			with mock.patch.object(M.requests, "get", return_value=self._resp(status=404)):
				with self.assertRaisesRegex(ValueError, "404"):
					M.download_recording("https://x.test/v", d, 10_000)
			with mock.patch.object(M.requests, "get", return_value=self._resp(clen=999_999_999)):
				with self.assertRaisesRegex(ValueError, "maximum"):
					M.download_recording("https://x.test/v", d, 10_000)
			with mock.patch.object(M.requests, "get", return_value=self._resp(chunks=(b"x" * 600, b"y" * 600))):
				with self.assertRaisesRegex(ValueError, "maximum"):
					M.download_recording("https://x.test/v", d, 1000)
			self.assertEqual(os.listdir(d), [])  # partial files are removed

	def test_download_rejects_html_served_with_media_content_type(self):
		with tempfile.TemporaryDirectory() as d:
			with mock.patch.object(M.requests, "get", return_value=self._resp(chunks=(b"<!DOCTYPE html><html>",))):
				with self.assertRaisesRegex(ValueError, "HTML"):
					M.download_recording("https://x.test/v", d, 10_000)


class _Settings(dict):
	def get_password(self, key, raise_exception=True):
		return self.get(key)

	def __getattr__(self, k):
		return self.get(k)


class TestLLMPrivacyGate(unittest.TestCase):
	def test_external_provider_needs_privacy_opt_in_and_key(self):
		s = _Settings(llm_provider="OpenAI", llm_model="m", api_key="k", allow_external_ai=0)
		self.assertFalse(L.is_llm_active(s))
		s["allow_external_ai"] = 1
		self.assertTrue(L.is_llm_active(s))
		s["api_key"] = ""
		self.assertFalse(L.is_llm_active(s))

	def test_local_provider_needs_base_url_but_not_external_opt_in(self):
		s = _Settings(llm_provider="Local (Ollama / OpenAI-compatible)", llm_model="m", allow_external_ai=0)
		self.assertFalse(L.is_llm_active(s))
		s["llm_base_url"] = "http://127.0.0.1:11434/v1"
		self.assertTrue(L.is_llm_active(s))

	def test_unconfigured_llm_returns_baseline_untouched(self):
		items = [_item("a", 3.0)]
		out, summary = L.refine_with_llm(_Settings(), [], items, {}, None, None, "", [])
		self.assertEqual(out, items)
		self.assertIsNone(summary)

	def test_llm_scores_are_blended_clamped_and_evidence_replaced(self):
		s = _Settings(llm_provider="OpenAI", llm_model="m", api_key="k", allow_external_ai=1, llm_temperature=0)
		items = [_item("Opening & Rapport", 2.0), _item("Closing & Wrap-up", 4.0)]
		reply = '{"dimensions": [{"dimension": "Opening & Rapport", "score": 99, "evidence": "00:00:05 warm hello", "timestamp": "00:00:05", "tip": "t"}], "summary": "ok"}'
		with mock.patch.object(L, "_call_openai_compat", return_value=reply):
			out, summary = L.refine_with_llm(s, [{"dimension": "Opening & Rapport"}], items, {}, None, None, "x", [])
		self.assertEqual(out[0]["score"], round(0.6 * 5.0 + 0.4 * 2.0, 1))  # LLM score clamped to 5 then blended
		self.assertEqual(out[0]["evidence"], "00:00:05 warm hello")
		self.assertEqual(out[1]["score"], 4.0)  # dimension the LLM skipped keeps its deterministic score
		self.assertEqual(summary, "ok")

	def test_invalid_llm_json_raises_so_runner_can_fall_back(self):
		s = _Settings(llm_provider="OpenAI", llm_model="m", api_key="k", allow_external_ai=1)
		with mock.patch.object(L, "_call_openai_compat", return_value="sorry, no json"):
			with self.assertRaises(ValueError):
				L.refine_with_llm(s, [], [_item("a", 3)], {}, None, None, "x", [])


class TestInsights(unittest.TestCase):
	def _build(self, vtt=VTT, duration=3730, benchmarks=None):
		from class_quality.pipeline import insights as I

		utts = T.parse_vtt(vtt)
		tf = F.transcript_features(utts, "Ann", duration)
		return I.build_insights(utts, tf, None, None, [], 70.0, "Good", duration, benchmarks), tf

	def test_students_are_classified_and_html_is_escaped(self):
		lines = ["WEBVTT", ""]
		n = 1
		for i in range(20):
			lines += [str(n), f"00:00:{i:02d}.000 --> 00:00:{i:02d}.500", "Ann: Ravi, what next <b>?", ""]
			n += 1
			lines += [str(n), f"00:01:{i:02d}.000 --> 00:01:{i:02d}.500", "Ravi: I think e4", ""]
			n += 1
		lines += [str(n), "00:02:00.000 --> 00:02:01.000", "Meera: hi", "", str(n + 1), "00:02:05.000 --> 00:02:06.000", "Meera: ok", ""]
		(html, data), _ = self._build("\n".join(lines), duration=200)
		by = {s["student"]: s for s in data["students"]}
		self.assertEqual(by["Ravi"]["status"], "Active")
		self.assertEqual(by["Meera"]["status"], "Quiet")
		self.assertGreaterEqual(by["Ravi"]["named_by_tutor"], 20)
		self.assertNotIn("<b>?", html)

	def test_benchmark_gap_is_reported_both_ways(self):
		(_, below), _ = self._build(benchmarks={"excellent_avg_score": 85.0})
		(_, above), _ = self._build(benchmarks={"excellent_avg_score": 60.0})
		self.assertIn("below the Excellent", below["takeaways"][0])
		self.assertIn("exceeds", above["takeaways"][0])

	def test_timeline_flags_dead_air_and_key_moments_are_chronological(self):
		(_, data), _ = self._build()
		self.assertTrue(any(b["note"].startswith("Dead air") for b in data["pacing_timeline"]))
		secs = [m["sec"] for m in data["key_moments"]]
		self.assertEqual(secs, sorted(secs))

	def test_empty_transcript_yields_no_sections(self):
		from class_quality.pipeline import insights as I

		html, data = I.build_insights([], {"empty": True}, None, None, [], 0.0, "Poor", 0.0, None)
		self.assertEqual(data["students"], [])
		self.assertEqual(data["pacing_timeline"], [])


class TestImprovementPlan(unittest.TestCase):
	TH = {"poor_below": 55.0, "average_below": 72.0, "good_below": 80.0}

	def _plan(self, items, tf=None, vf=None, ins=None, score=60.0, rating="Average", cap=""):
		from class_quality.pipeline import improvement as P

		return P.build_improvement_plan(items, tf or {"empty": False}, vf, ins or {}, score, rating, self.TH, cap)

	def _i(self, dim, score, weight=10.0, measured=True, evidence="ev", ts="00:01:00"):
		return dict(_item(dim, score, weight, measured), dimension=dim, evidence=evidence, timestamp=ts)

	def test_actions_ordered_by_score_gain_and_strong_dimensions_excluded(self):
		items = [self._i("Homework & Extra Material", 0.5, 8), self._i("Opening & Rapport", 3.0, 12), self._i("Energy & Pleasant Tone", 4.5, 14)]
		_, _, data = self._plan(items)
		dims = [a["dimension"] for a in data["actions"]]
		self.assertEqual(dims[0], "Homework & Extra Material")
		self.assertNotIn("Energy & Pleasant Tone", dims)
		self.assertEqual([k["dimension"] for k in data["keep_doing"]], ["Energy & Pleasant Tone"])
		gains = [a["gain"] for a in data["actions"]]
		self.assertEqual(gains, sorted(gains, reverse=True))

	def test_points_needed_reaches_next_threshold_and_excellent_has_none(self):
		_, _, data = self._plan([self._i("Opening & Rapport", 2.0)], score=60.0, rating="Average")
		self.assertEqual(data["next_rating"], "Good")
		self.assertEqual(data["points_needed"], 12.0)
		_, _, top = self._plan([self._i("Opening & Rapport", 5.0)], score=90.0, rating="Excellent")
		self.assertIsNone(top["next_rating"])
		self.assertEqual(top["points_needed"], 0.0)

	def test_unmeasured_dimensions_get_no_advice_and_are_disclosed(self):
		items = [self._i("Individual Attention", 2.5, measured=False), self._i("Opening & Rapport", 1.0)]
		html, _, data = self._plan(items)
		self.assertEqual([a["dimension"] for a in data["actions"]], ["Opening & Rapport"])
		self.assertIn("Not measured", html)

	def test_cap_reason_is_stated_first(self):
		html, _, data = self._plan([self._i("Branded 8x8 Background", 0.5)], score=68.0, rating="Poor", cap="8x8 background detected in only 10% of sampled frames")
		self.assertTrue(html.startswith("<p><b>Rating held at Poor"))
		self.assertEqual(data["cap_reason"], "8x8 background detected in only 10% of sampled frames")

	def test_actions_use_recording_specific_names_and_times(self):
		ins = {"students": [{"student": "Jesh", "status": "Quiet", "named_by_tutor": 0}]}
		vf = {"camera_off_pct": 24.0, "evidence": {"camera_off_ts": ["00:01:26"], "low_light_ts": [], "bg_miss_ts": []}}
		items = [self._i("Individual Attention", 1.0, 18), self._i("Camera, Face & Lighting", 1.0, 10)]
		_, tips, data = self._plan(items, vf=vf, ins=ins)
		text = " ".join(a["action"] for a in data["actions"])
		self.assertIn("Jesh", text)
		self.assertIn("00:01:26", text)
		self.assertIn("<ol>", tips)

	def test_evidence_is_html_escaped(self):
		html, tips, _ = self._plan([self._i("Opening & Rapport", 1.0, evidence="<script>x</script>")])
		self.assertNotIn("<script>", html)

	def test_nothing_to_improve_message(self):
		_, tips, data = self._plan([self._i("Opening & Rapport", 4.8)], score=85.0, rating="Excellent")
		self.assertEqual(data["actions"], [])
		self.assertIn("No improvements needed", tips)

	def test_cap_headline_says_what_rating_the_score_alone_would_give(self):
		html, _, _ = self._plan([self._i("Branded 8x8 Background", 0.5)], score=68.6, rating="Poor", cap="camera off")
		self.assertIn("would have been Average", html)
		html2, _, _ = self._plan([self._i("Branded 8x8 Background", 0.5)], score=50.0, rating="Poor", cap="camera off")
		self.assertIn("also below the Poor threshold", html2)
