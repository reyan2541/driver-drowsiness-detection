"""
Deploy to Hugging Face Spaces (public URL, always online).

Usage:
  1. Create account: https://huggingface.co/join
  2. Create token: https://huggingface.co/settings/tokens (write access)
  3. Run:
       set HF_TOKEN=your_token_here
       python scripts/deploy_hf.py --username YOUR_HF_USERNAME

Or login first:
       pip install huggingface_hub
       python -c "from huggingface_hub import login; login()"
       python scripts/deploy_hf.py --username YOUR_HF_USERNAME
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _get_token() -> str | None:
    """HF token from env or saved login."""
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return None


def _require_auth(token: str | None) -> str:
    if not token:
        print(
            "\nERROR: Not logged in to Hugging Face.\n\n"
            "Option A — set token for this PowerShell session:\n"
            '  $env:HF_TOKEN = "hf_xxxxxxxx"\n'
            "  python scripts/deploy_hf.py --username anathe2541\n\n"
            "Option B — login once (saves token on this PC):\n"
            "  python -c \"from huggingface_hub import login; login()\"\n"
            "  python scripts/deploy_hf.py --username anathe2541\n\n"
            "Create a WRITE token at: https://huggingface.co/settings/tokens\n"
        )
        sys.exit(1)
    return token


def deploy(username: str, space_name: str = "driver-drowsiness-detection"):
    from huggingface_hub import HfApi, create_repo

    token = _require_auth(_get_token())
    repo_id = f"{username}/{space_name}"
    api = HfApi(token=token)

    try:
        user = api.whoami()
        print(f"Logged in as: {user.get('name', user)}")
    except Exception as exc:
        print(f"\nERROR: Token invalid or expired ({exc}).")
        print("Create a new WRITE token: https://huggingface.co/settings/tokens")
        sys.exit(1)

    print(f"Creating/updating Space: {repo_id}")
    create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True, token=token)

    # Files to upload (exclude large data folders)
    ignore_patterns = [
        "data/raw/**",
        "data/processed/**",
        "data/cropped/**",
        "**/__pycache__/**",
        "**/.git/**",
        "assets/playback_*.wav",
    ]

    print("Uploading project files (model + alert audio included)...")
    api.upload_folder(
        folder_path=str(ROOT),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=ignore_patterns,
        token=token,
    )

    url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"\nDeployed! Public app URL:\n  {url}")
    print("First build may take 5–10 minutes.")
    return url


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", required=True, help="Your Hugging Face username")
    parser.add_argument("--space-name", default="driver-drowsiness-detection")
    args = parser.parse_args()
    deploy(args.username, args.space_name)
