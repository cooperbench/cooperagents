"""Versioned worker prompt for the prompted Coop-official baseline."""

import hashlib
import re
from typing import Literal

PromptedBaseline = Literal["none", "coop-gitshare-selfcoord-v1"]
COOP_GITSHARE_SELFCOORD_V1 = "coop-gitshare-selfcoord-v1"

SELF_COORD_V1 = """
As you work, watch for repeated actions or errors that are not making
progress. Reassess and change your approach. Look for overlapping edits
and dependencies between your feature and @@TEAMMATE@@'s. When needed,
adjust your work to keep the changes and shared interfaces compatible.

Before submitting, review @@TEAMMATE@@'s latest available Git snapshot.
Check whether both sets of changes would merge cleanly from the original
commit @@BASE@@. If you find a conflict, adjust your own changes and check
again. Do not overwrite, discard, or copy their work into your submission.

Git snapshots omit untracked files and may be stale or missing. If you
cannot verify that the changes merge cleanly, treat the result as unknown.
Do your best to reduce potential conflicts and complete your own work;
do not wait indefinitely for your teammate.
"""
SELF_COORD_V1_SHA256 = hashlib.sha256(SELF_COORD_V1.encode("utf-8")).hexdigest()


def render_selfcoord_v1(*, teammate: str, base: str) -> str:
    if not isinstance(teammate, str) or re.fullmatch(r"agent[0-9]+", teammate) is None:
        raise ValueError("Invalid teammate ID for the self-coordination prompt")
    if not isinstance(base, str) or re.fullmatch(r"[0-9a-f]{40}", base) is None:
        raise ValueError("Invalid original commit for the self-coordination prompt")
    assert "@@TEAMMATE@@" in SELF_COORD_V1 and "@@BASE@@" in SELF_COORD_V1
    assert "@@" not in SELF_COORD_V1.replace("@@TEAMMATE@@", "").replace("@@BASE@@", "")
    rendered = SELF_COORD_V1.replace("@@TEAMMATE@@", teammate).replace("@@BASE@@", base)
    assert "@@" not in rendered
    return rendered
