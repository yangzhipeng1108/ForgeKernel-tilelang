"""Frozen run configuration: a digest to bind jobs to, and the resume-by-output rule (InferRSI I4)

A run must measure exactly the configuration it says it did. InferRSI freezes the *resolved*
configuration (values *and* where each came from) into ``experiment.json`` and gives it a digest;
every job references that digest, and a resume goes through the output directory the run returned --
never by re-preparing over that path. This module is the pure core:

* :func:`freeze_config` -- canonicalise the resolved config (+ its sources) and hash it.
* :func:`resume_decision` -- given what is on disk (a digest, or nothing) and the digest the caller
  expects, decide resume / refuse / prepare-fresh. Mismatch is a refusal, not a silent new run.

Pure: the caller does the file I/O and passes what it read.
"""

from __future__ import annotations

import hashlib
import json


def config_digest(resolved: dict, sources: dict | None = None) -> str:
    """A stable sha256 of ``{resolved, sources}`` -- sorted keys, no whitespace, UTF-8.

    The ``sources`` map (config-key -> where the value came from: cli / file / builtin) is part of
    the digest so two runs with the same values but different provenance are *different* treatments.
    """
    payload = {"resolved": resolved, "sources": sources or {}}
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def freeze_config(resolved: dict, sources: dict | None = None) -> dict:
    """The frozen record: ``{resolved, sources, digest}``. Write it next to the run and have each
    job carry the ``digest`` so a job cannot be silently retargeted."""
    return {"resolved": resolved, "sources": sources or {},
            "digest": config_digest(resolved, sources)}


# Resume decisions.
RESUME = "resume"            # the output dir holds this exact frozen config -> continue it
REFUSE = "refuse"            # the output dir holds a DIFFERENT config -> refuse, do not overwrite
PREPARE = "prepare"          # empty/new output dir -> prepare fresh


def resume_decision(*, found_digest: str | None, expected_digest: str) -> str:
    """Decide what to do with an output directory given the frozen digest found vs expected.

    - nothing found (``None`` / empty) -> ``PREPARE`` (fresh run into this directory).
    - same digest -> ``RESUME`` (continue the run; never re-prepare over it).
    - different digest -> ``REFUSE`` (this directory belongs to another configuration; do not
      overwrite, do not blend two experiments into one path).
    """
    if not found_digest:
        return PREPARE
    if found_digest == expected_digest:
        return RESUME
    return REFUSE


def resume_reason(decision: str, *, found_digest: str | None = None,
                  expected_digest: str = "") -> str:
    if decision == RESUME:
        return f"resuming frozen run (digest {expected_digest[:12]})"
    if decision == REFUSE:
        return (f"refusing to write here: directory holds digest {str(found_digest)[:12]} but this "
                f"run expects {expected_digest[:12]}; use a fresh --output, never re-prepare over it")
    return "preparing a fresh run into an empty output directory"
