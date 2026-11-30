"""Parse GPU job stdout (correctness + perf) emitted by the frozen FA test suite.

The kernel test scripts print:
  correctness: "  PASS|FAIL|ERROR  <case>" per case, then "all N cases PASS" or "N/M FAILED".
  perf:        a final `=== JSON ===` line with json.dumps({"correctness":{...,"pass"},
               "performance":{"bwd_median_ms","bwd_mfu_pct",...}}).
"""

from __future__ import annotations

import json
import re

_CASE_RE = re.compile(r"^\s+(PASS|FAIL|ERROR)\s+(.+)$")
_ALL_PASS_RE = re.compile(r"all (\d+) cases PASS")
_FAILED_RE = re.compile(r"(\d+)/(\d+) FAILED")


def parse_correctness(stdout: str) -> dict:
    cases = [{"status": m.group(1), "name": m.group(2).strip()}
             for m in (_CASE_RE.match(ln) for ln in stdout.splitlines()) if m]
    all_pass = _ALL_PASS_RE.search(stdout)
    failed = _FAILED_RE.search(stdout)
    if failed:
        fails = int(failed.group(1))
        passed = False
    elif all_pass:
        fails = 0
        passed = True
    else:
        # fall back to per-case tally when no summary line is present
        fails = sum(1 for c in cases if c["status"] in ("FAIL", "ERROR"))
        passed = bool(cases) and fails == 0
    return {"passed": passed, "fails": fails, "cases": cases}


def parse_perf(stdout: str) -> dict:
    """Extract the combined `=== JSON ===` block (single-line json.dumps)."""
    empty = {"passed": None, "bwd_median_ms": None, "bwd_mfu_pct": None,
             "dq": None, "dk": None, "dv": None}
    marker = stdout.rfind("=== JSON ===")
    region = stdout[marker:] if marker != -1 else stdout
    obj = _first_json_with_key(region, "performance") or _first_json_with_key(stdout, "performance")
    if obj is None:
        return empty
    corr = obj.get("correctness", {})
    perf = obj.get("performance", {})
    return {
        "passed": corr.get("pass"),
        "bwd_median_ms": perf.get("bwd_median_ms"),
        "bwd_mfu_pct": perf.get("bwd_mfu_pct"),
        "dq": corr.get("dq"),
        "dk": corr.get("dk"),
        "dv": corr.get("dv"),
    }


# Build / compile failure signatures a job prints when the kernel never ran. A separate signal
# from a numerical failure (`FAIL`) or a slow run: the three call for different next moves.
_BUILD_FAIL_RE = re.compile(
    r"\b(?:error:|fatal error:|SyntaxError|CompilationError|nvcc|nvrtc|undefined reference|"
    r"cannot find|No such file|Traceback \(most recent call last\))", re.IGNORECASE)


def feedback_triplet(stdout: str) -> dict:
    """The three separate feedback signals one job returns (AscendGYM A4).

    ``{"build_ok": bool|None, "correct": bool|None, "perf_measured": bool|None}`` -- distinct
    because a build failure, a numerical failure and a slow-but-correct run each call for a
    different next move, and collapsing them into one PASS/FAIL loses that.

    - ``build_ok``: the job produced a result block. False when there is none **and** the log
      carries a compiler/import/traceback signature (it never got to run). None when ambiguous.
    - ``correct``: the correctness parse passed (None when there is no verdict at all).
    - ``perf_measured``: a timing number was present; False if it ran but produced no timing;
      None when it did not run / ambiguous.

    A classification over the same stdout the other parsers read; an ambiguous log stays None on
    its axis rather than being guessed True or False.
    """
    corr = parse_correctness(stdout)
    perf = parse_perf(stdout)
    has_result_block = ("=== JSON ===" in stdout) or bool(corr["cases"]) \
        or perf["bwd_median_ms"] is not None
    if has_result_block:
        build_ok: bool | None = True
    elif _BUILD_FAIL_RE.search(stdout):
        build_ok = False
    else:
        build_ok = None
    # ``parse_correctness`` defaults ``passed`` to False when nothing is found; distinguish "no
    # verdict at all" (None) from a real failure by whether it saw any case or summary line.
    has_correctness_evidence = bool(corr["cases"]) or ("cases PASS" in stdout) or ("FAILED" in stdout)
    if has_correctness_evidence:
        correct: bool | None = bool(corr["passed"])
    else:
        correct = None
    if perf["bwd_median_ms"] is not None:
        perf_measured: bool | None = True
    elif has_result_block:
        perf_measured = False   # ran, produced a result block, but no timing => unmeasured
    else:
        perf_measured = None
    return {"build_ok": build_ok, "correct": correct, "perf_measured": perf_measured}


def _first_json_with_key(text: str, key: str) -> dict | None:
    """Scan for a top-level JSON object containing `key` (handles one-line dumps)."""
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:end + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict) and key in obj:
                        return obj
                    break
    return None
