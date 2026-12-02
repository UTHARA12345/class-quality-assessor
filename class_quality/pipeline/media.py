"""Media probing, downloading, audio extraction and frame sampling using PyAV (no ffmpeg binary required)."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import tempfile
from contextlib import closing
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlparse

import av
import numpy as np
import requests

DRIVE_HOSTS = frozenset({"drive.google.com", "docs.google.com"})
MAX_REDIRECTS = 5
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

DRIVE_ID_PATTERNS = [
	re.compile(r"/file/d/([A-Za-z0-9_-]{20,})"),
	re.compile(r"[?&]id=([A-Za-z0-9_-]{20,})"),
]


def _normalize_download_url(url: str) -> str:
	url = url.strip()
	parsed = urlparse(url)
	if parsed.scheme not in ("http", "https"):
		raise ValueError("Recording URL must use http or https.")
	if parsed.username is not None or parsed.password is not None:
		raise ValueError("Recording URL must not contain embedded credentials.")
	# Exact host match only: substring checks would also rewrite e.g. drive.google.com.evil.test
	if (parsed.hostname or "").lower() in DRIVE_HOSTS:
		for pat in DRIVE_ID_PATTERNS:
			m = pat.search(url)
			if m:
				return f"https://drive.usercontent.google.com/download?id={m.group(1)}&export=download&confirm=t"
		qs = parse_qs(parsed.query)
		if "id" in qs and qs["id"]:
			return f"https://drive.usercontent.google.com/download?id={qs['id'][0]}&export=download&confirm=t"
	return url


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
	if isinstance(ip, ipaddress.IPv6Address):
		# Refuse transition/tunnelling addresses, which can route to an embedded IPv4 destination.
		if ip.ipv4_mapped is not None or ip.sixtofour is not None or ip.teredo is not None:
			return False
		if ip in ipaddress.ip_network("64:ff9b::/96"):
			return False
	return ip.is_global and not any((ip.is_private, ip.is_reserved, ip.is_loopback, ip.is_link_local, ip.is_multicast, ip.is_unspecified))


def _validate_public_url(url: str) -> None:
	"""Raise ValueError unless url is http(s), credential-free and every address its host resolves to is public."""
	parsed = urlparse(url)
	if parsed.scheme not in ("http", "https"):
		raise ValueError("Recording URL must use http or https.")
	host = parsed.hostname
	if not host:
		raise ValueError("Recording URL has no host.")
	if parsed.username is not None or parsed.password is not None:
		raise ValueError("Recording URL must not contain embedded credentials.")
	port = parsed.port or (443 if parsed.scheme == "https" else 80)

	try:
		addrs = {ipaddress.ip_address(host.split("%", 1)[0])}
	except ValueError:
		try:
			infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
		except socket.gaierror as e:
			raise ValueError(f"Could not resolve recording host '{host}'.") from e
		addrs = {ipaddress.ip_address(info[4][0].split("%", 1)[0]) for info in infos}
	if not addrs or not all(_is_public_ip(a) for a in addrs):
		raise ValueError("Recording URL points to a non-public network address.")


def _open_recording(url: str):
	"""GET url following redirects manually so every destination is validated before it is requested."""
	for _ in range(MAX_REDIRECTS + 1):
		_validate_public_url(url)
		resp = requests.get(url, stream=True, timeout=(15, 120), allow_redirects=False)
		if resp.status_code not in _REDIRECT_STATUSES:
			return resp
		with closing(resp):
			location = resp.headers.get("Location")
			if not location:
				raise ValueError(f"Recording URL returned HTTP {resp.status_code} without a redirect target.")
			url = urljoin(url, location)
	raise ValueError(f"Recording URL redirected more than {MAX_REDIRECTS} times.")


def download_recording(url: str, dest_dir: str, max_bytes: int) -> Path:
	"""Stream a remote video/audio URL into dest_dir, enforcing size limit and basic content checks.

	Only public http(s) hosts are fetched (see _validate_public_url); redirects are re-validated hop by hop.
	Residual risk: validation resolves DNS separately from the connection, so a hostile DNS server could
	still rebind between check and connect (the resolved address is not pinned).
	"""
	target_url = _normalize_download_url(url)
	with closing(_open_recording(target_url)) as resp:
		return _save_response(resp, dest_dir, max_bytes)


def _save_response(resp, dest_dir: str, max_bytes: int) -> Path:
	if resp.status_code >= 400:
		raise ValueError(f"Recording URL returned HTTP {resp.status_code}")

	ctype = (resp.headers.get("Content-Type") or "").lower()
	if "text/html" in ctype:
		raise ValueError(
			"Recording URL returned an HTML page instead of a media file (check sharing permissions)."
		)

	clen = resp.headers.get("Content-Length")
	if clen and clen.isdigit() and int(clen) > max_bytes:
		raise ValueError(f"Recording exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).")

	ext = Path(urlparse(resp.url).path).suffix.lower()
	if ext not in {".mp4", ".mkv", ".webm", ".mov", ".m4a", ".mp3", ".wav", ".ogg"}:
		ext = ".mp4"
	out = Path(dest_dir) / f"downloaded{ext}"

	total = 0
	with open(out, "wb") as f:
		for chunk in resp.iter_content(chunk_size=1024 * 512):
			if not chunk:
				continue
			total += len(chunk)
			if total > max_bytes:
				out.unlink(missing_ok=True)
				raise ValueError(
					f"Recording exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)."
				)
			f.write(chunk)

	if total == 0:
		out.unlink(missing_ok=True)
		raise ValueError("Downloaded file is empty.")

	# Catch Drive HTML interstitials served without text/html header
	with open(out, "rb") as f:
		head = f.read(256).lstrip().lower()
	if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
		out.unlink(missing_ok=True)
		raise ValueError("Link resolved to an HTML page rather than a media file.")

	return out


def probe_media(path: str) -> dict:
	"""Return container duration (sec), video/audio stream metadata. Raises ValueError on invalid media."""
	if not os.path.exists(path) or os.path.getsize(path) == 0:
		raise ValueError("Recording file is missing or empty.")
	try:
		container = av.open(path)
	except Exception as exc:
		raise ValueError(f"File is not a readable audio/video recording: {exc}") from exc

	try:
		duration = float(container.duration) / av.time_base if container.duration else 0.0
		vstream = container.streams.video[0] if container.streams.video else None
		astream = container.streams.audio[0] if container.streams.audio else None
		if not vstream and not astream:
			raise ValueError("File contains neither video nor audio streams.")
		if not duration and vstream and vstream.duration and vstream.time_base:
			duration = float(vstream.duration * vstream.time_base)
		if not duration and astream and astream.duration and astream.time_base:
			duration = float(astream.duration * astream.time_base)
		return {
			"duration_sec": round(duration, 2),
			"has_video": vstream is not None,
			"has_audio": astream is not None,
			"width": vstream.width if vstream else 0,
			"height": vstream.height if vstream else 0,
			"audio_rate": astream.rate if astream else 0,
		}
	finally:
		container.close()


def extract_mono_audio(path: str, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
	"""Decode audio stream to float32 mono array in [-1, 1] at sample_rate Hz."""
	container = av.open(path)
	try:
		if not container.streams.audio:
			raise ValueError("Recording has no audio track.")
		resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=sample_rate)
		buf = bytearray()
		for frame in container.decode(audio=0):
			for out_frame in resampler.resample(frame):
				arr = out_frame.to_ndarray()
				if arr.ndim == 2:
					arr = arr[0]
				buf.extend(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
		for out_frame in resampler.resample(None):
			arr = out_frame.to_ndarray()
			if arr.ndim == 2:
				arr = arr[0]
			buf.extend(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
	finally:
		container.close()

	if not buf:
		raise ValueError("Audio track decoded zero samples.")
	return np.frombuffer(buf, dtype=np.float32), sample_rate


def iter_video_frames(path: str, interval_sec: int = 30, max_frames: int = 120):
	"""Yield seek-sampled BGR frames one at a time (keeps memory bounded to a single frame)."""
	meta = probe_media(path)
	if not meta["has_video"]:
		return

	duration = meta["duration_sec"]
	interval = max(1, int(interval_sec))
	if duration <= 0:
		timestamps = [0.0]
	else:
		# Start slightly after 0 so we don't grab a black opening frame
		start = min(5.0, duration * 0.1)
		step = max(float(interval), duration / max_frames)
		timestamps = []
		t = start
		while t < duration - 1.0 and len(timestamps) < max_frames:
			timestamps.append(round(t, 2))
			t += step
		if not timestamps:
			timestamps = [0.0]

	container = av.open(path)
	try:
		vstream = container.streams.video[0]
		vstream.thread_type = "AUTO"
		for ts in timestamps:
			try:
				container.seek(int(ts * av.time_base), backward=True, any_frame=False)
				for frame in container.decode(video=0):
					img = frame.to_ndarray(format="bgr24")
					actual_ts = float(frame.pts * frame.time_base) if frame.pts is not None else ts
					yield (max(0.0, actual_ts), img)
					break
			except Exception:
				continue
	finally:
		container.close()


def sample_video_frames(path: str, interval_sec: int = 30, max_frames: int = 120) -> list[tuple[float, np.ndarray]]:
	"""Seek-sample BGR frames every interval_sec seconds (capped at max_frames)."""
	return list(iter_video_frames(path, interval_sec=interval_sec, max_frames=max_frames))


def create_temp_dir() -> tempfile.TemporaryDirectory:
	return tempfile.TemporaryDirectory(prefix="classqa_")
