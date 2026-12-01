"""Video frame analysis: camera-on detection, YuNet face detection, face lighting, 8x8 branded background."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from class_quality.pipeline.transcript import format_ts

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "yunet.onnx"


def _make_detector(w: int, h: int, score_thr: float = 0.55):
	if not MODEL_PATH.exists():
		return None
	return cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (w, h), score_thr, 0.3, 5000)


def _resize_for_detect(img: np.ndarray, target_w: int = 960) -> tuple[np.ndarray, float]:
	h, w = img.shape[:2]
	if w <= target_w:
		return img, 1.0
	scale = target_w / float(w)
	resized = cv2.resize(img, (target_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)
	return resized, scale


def _is_screen_share(img: np.ndarray) -> bool:
	"""Detect screen-share frames (browser/chessboard): light UI chrome or sharp grid lines."""
	small = cv2.resize(img, (320, 180))
	gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
	bright_ratio = float((gray > 200).mean())
	gx = np.abs(np.diff(gray.astype(np.int16), axis=1))
	gy = np.abs(np.diff(gray.astype(np.int16), axis=0))
	sharp_lines = float(((gx > 40).mean(axis=0) > 0.25).sum() + ((gy > 40).mean(axis=1) > 0.25).sum())
	return bright_ratio > 0.22 or sharp_lines >= 6


def _is_camera_off(img: np.ndarray) -> bool:
	"""Detect blank / avatar-only / dark camera-off frames (very low pixel variance & edge energy)."""
	small = cv2.resize(img, (160, 90))
	gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
	std = float(gray.std())
	edges = cv2.Canny(gray, 40, 120)
	edge_density = float((edges > 0).mean())
	return std < 18.0 or (std < 32.0 and edge_density < 0.015)


def _bg_score_patch(patch: np.ndarray, face_box: tuple[int, int, int, int] | None = None) -> float:
	"""Score how well a webcam tile matches the 8x8 branded virtual background.

	The 8x8 virtual background across recordings appears as either deep navy-purple or flat near-black
	(depending on compression/webcam exposure), with crisp light-grey/white logo strokes in the upper
	backdrop and very low spatial texture (flat backdrop, unlike a real room).
	"""
	if patch.size == 0 or patch.shape[0] < 30 or patch.shape[1] < 40:
		return 0.0

	h, w = patch.shape[:2]
	mask = np.ones((h, w), dtype=bool)
	if face_box is not None:
		fx, fy, fw, fh = face_box
		# Mask out person's head & torso region below face
		x0, x1 = max(0, int(fx - 0.35 * fw)), min(w, int(fx + 1.35 * fw))
		y0, y1 = max(0, int(fy - 0.15 * fh)), min(h, int(fy + 2.2 * fh))
		mask[y0:y1, x0:x1] = False

	if mask.mean() < 0.12:
		return 0.0

	hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
	S, V = hsv[:, :, 1], hsv[:, :, 2]

	dark_ratio = float((V <= 70)[mask].mean())
	# Light monochrome logo strokes: require connected blobs >= 0.15% of tile (rejects tiny star/noise specks)
	logo_mask = ((S <= 85) & (V >= 135) & mask).astype(np.uint8)
	n_cc, _, stats, _ = cv2.connectedComponentsWithStats(logo_mask, 8)
	min_area = max(25, int(0.0015 * h * w))
	big_area = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc) if stats[i, cv2.CC_STAT_AREA] >= min_area)
	blob_ratio = float(big_area) / float(max(1, int(mask.sum())))

	if dark_ratio >= 0.50 and 0.008 <= blob_ratio <= 0.45:
		return round(min(1.0, dark_ratio + 0.25), 3)
	return round(min(0.35, dark_ratio * 0.4), 3)


def _detect_faces_with_pip(img: np.ndarray, detector) -> list[dict]:
	"""Run YuNet on full frame plus top-right / bottom-right PiP regions used during screen shares."""
	if detector is None:
		return []

	det_img, scale = _resize_for_detect(img, 960)
	dh, dw = det_img.shape[:2]
	detector.setInputSize((dw, dh))
	_, faces = detector.detect(det_img)

	found = []
	gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	fh, fw = gray_full.shape[:2]

	def _collect(raw_faces, ox: int, oy: int, inv_scale: float, source: str):
		if raw_faces is None:
			return
		for row in raw_faces:
			x, y, w, h, conf = (
				int(row[0] * inv_scale) + ox,
				int(row[1] * inv_scale) + oy,
				int(row[2] * inv_scale),
				int(row[3] * inv_scale),
				float(row[-1]),
			)
			x0, y0 = max(0, x), max(0, y)
			x1, y1 = min(fw, x + w), min(fh, y + h)
			if x1 - x0 < 18 or y1 - y0 < 18:
				continue
			patch = gray_full[y0:y1, x0:x1]
			found.append(
				{
					"box": (x0, y0, x1 - x0, y1 - y0),
					"area_pct": round(((x1 - x0) * (y1 - y0)) / float(fw * fh) * 100.0, 2),
					"luma": round(float(patch.mean()), 1),
					"conf": round(conf, 2),
					"source": source,
				}
			)

	_collect(faces, 0, 0, 1.0 / scale, "full")

	if not found and fw >= 640 and fh >= 360:
		for name, (y0, y1, x0, x1) in (
			("pip_tr", (0, fh // 2, int(fw * 0.65), fw)),
			("pip_br", (fh // 2, fh, int(fw * 0.65), fw)),
		):
			crop = img[y0:y1, x0:x1]
			ch, cw = crop.shape[:2]
			detector.setInputSize((cw, ch))
			_, cfaces = detector.detect(crop)
			_collect(cfaces, x0, y0, 1.0, name)
			if found:
				break
	return found


def video_features(frames: list[tuple[float, np.ndarray]]) -> dict:
	"""Compute face visibility, lighting, camera-off and 8x8 background statistics across sampled frames."""
	if not frames:
		return {
			"frames_sampled": 0,
			"has_video": False,
			"face_visible_pct": 0.0,
			"face_on_camera_pct": 0.0,
			"camera_off_pct": 0.0,
			"screen_share_pct": 0.0,
			"bg_8x8_pct": 0.0,
			"avg_face_luma": 0.0,
			"evidence": {},
		}

	sample_img = frames[0][1]
	det_img, _ = _resize_for_detect(sample_img, 960)
	detector = _make_detector(det_img.shape[1], det_img.shape[0])

	n = len(frames)
	fh, fw = sample_img.shape[:2]
	face_frames = 0
	cam_off_frames = 0
	share_frames = 0
	non_share_frames = 0
	bg_scores = []
	bg_match_frames = 0
	face_lumas = []
	face_areas = []
	cam_off_ts = []
	no_face_ts = []
	bg_ok_ts = []
	bg_miss_ts = []
	low_light_ts = []

	for ts, img in frames:
		ts_str = format_ts(ts)
		cam_off = _is_camera_off(img)
		share = False if cam_off else _is_screen_share(img)
		faces = [] if cam_off else _detect_faces_with_pip(img, detector)

		if cam_off:
			cam_off_frames += 1
			if len(cam_off_ts) < 6:
				cam_off_ts.append(ts_str)
		if share:
			share_frames += 1
		else:
			non_share_frames += 1

		if faces:
			face_frames += 1
			top = max(faces, key=lambda d: d["area_pct"])
			face_lumas.append(top["luma"])
			face_areas.append(top["area_pct"])
			if top["luma"] < 70 and len(low_light_ts) < 4:
				low_light_ts.append(ts_str)

			# Evaluate background around the webcam tile (full frame if not screen-share, else PiP tile around face)
			fx, fy, fbw, fbh = top["box"]
			if not share and top["area_pct"] >= 1.0:
				bg_score = _bg_score_patch(img, (fx, fy, fbw, fbh))
			else:
				# Webcam PiP box (~3.8x face width, ~2.8x face height centred on face)
				ih, iw = img.shape[:2]
				px0 = max(0, int(fx - 1.4 * fbw))
				px1 = min(iw, int(fx + 2.4 * fbw))
				py0 = max(0, int(fy - 0.8 * fbh))
				py1 = min(ih, int(fy + 1.8 * fbh))
				tile = img[py0:py1, px0:px1]
				bg_score = _bg_score_patch(tile, (fx - px0, fy - py0, fbw, fbh))

			bg_scores.append(bg_score)
			if bg_score >= 0.50:
				bg_match_frames += 1
				if len(bg_ok_ts) < 4:
					bg_ok_ts.append(ts_str)
			elif len(bg_miss_ts) < 4:
				bg_miss_ts.append(ts_str)
		elif not share and len(no_face_ts) < 6:
			no_face_ts.append(ts_str)

	face_visible_pct = round(face_frames / float(n) * 100.0, 1)
	cam_frames = max(1, non_share_frames)
	face_on_cam_pct = (
		round(min(100.0, face_frames / float(cam_frames) * 100.0), 1)
		if non_share_frames >= 3
		else face_visible_pct
	)
	bg_pct = round(bg_match_frames / float(len(bg_scores)) * 100.0, 1) if bg_scores else 0.0

	return {
		"has_video": True,
		"frames_sampled": n,
		"non_share_frames": non_share_frames,
		"face_visible_pct": face_visible_pct,
		"face_on_camera_pct": face_on_cam_pct,
		"camera_off_pct": round(cam_off_frames / float(n) * 100.0, 1),
		"screen_share_pct": round(share_frames / float(n) * 100.0, 1),
		"bg_8x8_pct": bg_pct,
		"bg_8x8_mean_score": round(float(np.mean(bg_scores)), 3) if bg_scores else 0.0,
		"avg_face_luma": round(float(np.mean(face_lumas)), 1) if face_lumas else 0.0,
		"avg_face_area_pct": round(float(np.mean(face_areas)), 2) if face_areas else 0.0,
		"low_light_frames": len(low_light_ts),
		"evidence": {
			"camera_off_ts": cam_off_ts,
			"no_face_ts": no_face_ts,
			"bg_ok_ts": bg_ok_ts,
			"bg_miss_ts": bg_miss_ts,
			"low_light_ts": low_light_ts,
		},
	}
