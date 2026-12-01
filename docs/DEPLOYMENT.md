# Deployment & Hosting Guide

## Option 1: Small VPS with `frappe_docker` (Recommended)
Gives full control over RAM (8 GB), disk, `max_file_size`, and local Whisper/OpenCV processing without external video upload.

1. Provision a 4 vCPU / 8 GB RAM Ubuntu VPS with Docker + Compose + domain (HTTPS via Traefik/Let's Encrypt).
2. Build an image from `frappe/erpnext` (or `frappe/frappe` v15) installing `class_quality` via `apps.json`.
3. Set `max_file_size: 2147483648` in `site_config.json` and `client_max_body_size 2048M;` in nginx/proxy.
4. Ensure the `long` RQ worker queue is running (`bench worker --queue long`) with timeout >= 3600s.
5. Create a dedicated evaluator login with role **Class Reviewer** (never Administrator, never Guest).

## Option 2: Frappe Cloud
1. Push `/home/uthara/classqa-bench/apps/class_quality` to a GitHub repository.
2. Add the app to a Frappe v15 bench on Frappe Cloud and install on a site.
3. Verify worker memory limits (Whisper `small` int8 needs ~1–1.5 GB RAM; switch to `tiny` or `base` in `Class Quality Settings` if memory-constrained).

## Option 3: Temporary Public Tunnel (Demo/Testing Only)
Keep this WSL bench running (`classqa-db` + `classqa-bench` on `127.0.0.1:8010`) and expose via Cloudflare Tunnel (`cloudflared tunnel --url http://127.0.0.1:8010`). Only suitable while the host PC stays awake.

## Security Checklist Before Sharing Link
- [ ] Evaluator account has only role `Class Reviewer` (cannot read API keys or delete recordings).
- [ ] `Allow sending data to external AI services` is OFF unless the organiser explicitly approved the provider.
- [ ] No `.mp4`, `.vtt`, `.wav`, or API keys in git history (`git log --stat`).
- [ ] All `Class Recording` attachments live under `sites/<site>/private/files/`.
