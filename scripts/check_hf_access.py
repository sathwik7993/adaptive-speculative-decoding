"""Verify access to every gated model this project actually loads.

The Llama repos are gated=manual and are THREE separate repos: an access grant for
meta-llama/Llama-3.2-1B does not imply the -Instruct variants. SpecKV's released
paper_numbers.json names the pair we must reproduce:

    draft_model : meta-llama/Llama-3.2-1B-Instruct
    target_model: meta-llama/Llama-3.2-3B-Instruct

Run after authenticating:
    hf auth login          (or set HF_TOKEN)
    python scripts/check_hf_access.py
"""
import sys

REQUIRED = [
    ("meta-llama/Llama-3.2-1B-Instruct", "Tier L draft + SpecKV anchor"),
    ("meta-llama/Llama-3.2-3B-Instruct", "Tier L target + SpecKV anchor"),
    ("Qwen/Qwen2.5-0.5B-Instruct",       "Tier C headline draft"),
    ("Qwen/Qwen2.5-7B-Instruct",         "Tier C headline target"),
]
# Granted per the 26 Aug email, but not used by this project. Checked to make the
# distinction visible rather than assumed.
INFORMATIONAL = [("meta-llama/Llama-3.2-1B", "base model - NOT used, -Instruct is")]


def check(repo_id):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import (EntryNotFoundError, GatedRepoError,
                                       RepositoryNotFoundError)
    try:
        hf_hub_download(repo_id, "config.json")
        return True, "OK"
    except GatedRepoError:
        return False, "GATED - access not granted for this repo"
    except RepositoryNotFoundError:
        return False, "NOT FOUND - or token lacks permission"
    except EntryNotFoundError:
        return True, "OK (no config.json, but repo is readable)"
    except Exception as exc:                      # noqa: BLE001 - report, don't mask
        return False, "%s: %s" % (type(exc).__name__, str(exc)[:70])


def main():
    try:
        from huggingface_hub import whoami
    except ImportError:
        print("huggingface_hub is not installed:  pip install huggingface_hub")
        return 2
    try:
        print("authenticated as: %s\n" % whoami()["name"])
    except Exception:
        print("NOT AUTHENTICATED. Run 'hf auth login' or set HF_TOKEN, then re-run.\n")
        return 2

    failed = []
    print("%-38s %-32s %s" % ("REPO", "ROLE", "STATUS"))
    print("-" * 96)
    for repo, role in REQUIRED:
        ok, msg = check(repo)
        print("%-38s %-32s %s" % (repo, role, ("PASS  " + msg) if ok else ("FAIL  " + msg)))
        if not ok:
            failed.append(repo)
    print()
    for repo, role in INFORMATIONAL:
        ok, msg = check(repo)
        print("%-38s %-32s %s" % (repo, role, ("(have) " + msg) if ok else ("(none) " + msg)))

    print()
    if failed:
        print("BLOCKED: %d required repo(s) inaccessible." % len(failed))
        for repo in failed:
            print("  request access at https://huggingface.co/%s" % repo)
        return 1
    print("All required models accessible. M1 can load its pair.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
