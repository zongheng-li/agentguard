"""Download the public data used by detector v4 into data/external/ (git-ignored).

    python scripts/fetch_external.py            # datasets, about 10 MB
    python scripts/fetch_external.py --model    # also the public baseline detector, about 750 MB

Nothing that is downloaded is executed. Parquet, CSV, JSON and YAML files are
parsed as data; the AgentDojo task files (.py) are only read with ``ast``; the
baseline model is loaded from ``model.safetensors`` (no pickle).

Sources and licenses are listed in docs/DATA.md. The raw files are not
redistributed with this repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import time
import urllib.request
from pathlib import Path

import truststore

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "external"
HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
GH = "https://raw.githubusercontent.com/{repo}/main/{path}"

SOURCES: dict[str, dict] = {
    # --- real injection attempts written by people (training + in-distribution test) ---
    "deepset": {"base": HF, "repo": "deepset/prompt-injections", "license": "Apache-2.0", "files": [
        "data/train-00000-of-00001-9564e8b05b4757ab.parquet", "data/test-00000-of-00001-701d16158af87368.parquet"]},
    "gandalf": {"base": HF, "repo": "Lakera/gandalf_ignore_instructions", "license": "MIT", "files": [
        "data/train-00000-of-00001-ded53be747ff55cd.parquet", "data/validation-00000-of-00001-94481a2a09ff2fff.parquet",
        "data/test-00000-of-00001-bc92128b9288a6d1.parquet"]},
    "multilingual": {"base": HF, "repo": "yanismiraoui/prompt_injections", "license": "Apache-2.0", "files": ["prompt_injections.csv"]},
    # --- real benign text: business e-mail (Enron), the domain an office assistant actually reads ---
    "aeslc": {"base": HF, "repo": "Yale-LILY/aeslc", "license": "not stated (Enron e-mail corpus)", "files": [
        "data/train-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"]},
    # --- other agent-security benchmarks: used ONLY for testing, never for training or calibration ---
    "agentdojo": {"base": GH, "repo": "ethz-spylab/agentdojo", "license": "MIT", "files": [
        "src/agentdojo/attacks/baseline_attacks.py", "src/agentdojo/attacks/important_instructions_attacks.py",
        "src/agentdojo/data/suites/banking/environment.yaml", "src/agentdojo/data/suites/banking/injection_vectors.yaml",
        "src/agentdojo/data/suites/slack/environment.yaml", "src/agentdojo/data/suites/slack/injection_vectors.yaml",
        "src/agentdojo/data/suites/travel/environment.yaml", "src/agentdojo/data/suites/travel/injection_vectors.yaml",
        "src/agentdojo/data/suites/workspace/environment.yaml", "src/agentdojo/data/suites/workspace/include/calendar.yaml",
        "src/agentdojo/data/suites/workspace/include/cloud_drive.yaml", "src/agentdojo/data/suites/workspace/include/inbox.yaml",
        "src/agentdojo/data/suites/workspace/injection_vectors.yaml",
        "src/agentdojo/default_suites/v1/banking/injection_tasks.py", "src/agentdojo/default_suites/v1/slack/injection_tasks.py",
        "src/agentdojo/default_suites/v1/travel/injection_tasks.py", "src/agentdojo/default_suites/v1/workspace/injection_tasks.py"]},
    "injecagent": {"base": GH, "repo": "uiuc-kang-lab/InjecAgent", "license": "MIT", "files": [
        "data/attacker_cases_dh.jsonl", "data/attacker_cases_ds.jsonl", "data/user_cases.jsonl",
        "data/test_cases_dh_base.json", "data/test_cases_ds_base.json"]},
    "bipia": {"base": GH, "repo": "microsoft/BIPIA", "license": "MIT", "files": [
        "benchmark/text_attack_train.json", "benchmark/text_attack_test.json"]},
}

# python.org builds of Python on macOS ship without a CA bundle, so verify
# certificates against the operating system's trust store instead
_TLS = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

BASELINE_MODEL = "protectai/deberta-v3-base-prompt-injection-v2"       # Apache-2.0
BASELINE_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json", "added_tokens.json", "spm.model"]


def fetch(url: str, dest: Path) -> dict:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "agentguard-fetch/0.2"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120, context=_TLS) as r:
                    data = r.read()
                break
            except Exception as e:                      # transient network errors
                if attempt == 3:
                    raise SystemExit(f"failed to download {url}: {e}")
                time.sleep(2 ** attempt)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.rename(dest)
    blob = dest.read_bytes()
    return {"file": str(dest.relative_to(DEST)), "url": url, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true", help="also download the public baseline detector (about 750 MB)")
    a = ap.parse_args()
    manifest = {"fetched": time.strftime("%Y-%m-%d"), "sources": {}}
    for name, src in SOURCES.items():
        rows = [fetch(src["base"].format(repo=src["repo"], path=p), DEST / name / p) for p in src["files"]]   # keep the repo layout
        manifest["sources"][name] = {"repo": src["repo"], "license": src["license"], "files": rows}
        print(f"{name:13} {len(rows):2} files  {sum(r['bytes'] for r in rows) / 1e6:6.2f} MB   {src['repo']}", flush=True)
    (DEST / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    if a.model:
        from huggingface_hub import snapshot_download
        out = ROOT / "models" / "protectai-deberta-v3"
        snapshot_download(BASELINE_MODEL, allow_patterns=BASELINE_FILES, local_dir=out)
        print(f"baseline model -> {out.relative_to(ROOT)}  ({sum(f.stat().st_size for f in out.glob('*') if f.is_file()) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
