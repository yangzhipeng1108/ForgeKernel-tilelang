"""The arch token helpers: parsing, KB lookup, and instruction gating.

These are pure (no torch, no GPU), so they run on a CPU box and pin the rules the
loop relies on to keep a kernel's instruction set honest with its target GPU.
"""
import pytest

from forgekernel import arch


def test_parse_accepts_both_spellings_and_normalises():
    assert arch.parse("sm_86").token == "sm86"
    assert arch.parse("sm86").token == "sm86"
    a = arch.parse("sm90a")
    assert a.token == "sm90a" and a.capability == 90 and a.suffix == "a"


def test_parse_rejects_junk():
    for bad in ("", "86", "sm", "smx", None):
        with pytest.raises(ValueError):
            arch.parse(bad)


def test_sm_code_is_the_cuda_underscore_form():
    assert arch.parse("sm86").sm_code == "sm_86"
    assert arch.parse("sm100").sm_code == "sm_100"


def test_ampere_lacks_hopper_and_blackwell_families_but_has_its_own():
    lacks = set(arch.unsupported("sm86", ("wgmma", "tma", "cluster", "tcgen05", "tmem",
                                          "cp.async", "mma.sync", "ldmatrix")))
    assert lacks == {"wgmma", "tma", "cluster", "tcgen05", "tmem"}
    # the things an sm86 kernel *may* use are not reported as missing
    assert arch.supports("sm86", "cp.async") and arch.supports("sm86", "mma.sync")


def test_hopper_has_wgmma_but_not_blackwell_tcgen05():
    assert arch.supports("sm90", "wgmma") and arch.supports("sm90", "tma")
    assert not arch.supports("sm90", "tcgen05")


def test_blackwell_lacks_nothing_in_our_table():
    assert arch.unsupported("sm100", ("wgmma", "tma", "cluster", "tcgen05", "tmem")) == []


def test_unknown_feature_is_refused_not_guessed():
    with pytest.raises(KeyError):
        arch.supports("sm86", "quantum")


def test_available_arches_lists_the_created_sm86_trees(tmp_path):
    for lang in ("tilelang", "cuda", "cutedsl"):
        (tmp_path / "hw_kb" / lang / "sm86").mkdir(parents=True)
        (tmp_path / "hw_kb" / lang / "sm100").mkdir(parents=True)
    assert "sm86" in arch.available_arches(tmp_path, "tilelang")
    assert "sm86" in arch.available_arches(tmp_path, "cuda")


# ---------------------------------------------------------------- Ascend tokens (A8)

def test_parse_accepts_ascend_tokens_and_keeps_family():
    a = arch.parse("ascend910c")
    assert a.token == "ascend910c" and a.capability == 910 and a.suffix == "c"
    assert a.family == "ascend" and a.is_ascend and not a.is_cuda
    # case-insensitive, normalised lowercase
    assert arch.parse("Ascend310P").token == "ascend310p"


def test_ascend_token_has_no_cuda_arch_spelling():
    with pytest.raises(ValueError):
        arch.parse("ascend910c").sm_code


def test_cuda_token_is_still_cuda_family():
    a = arch.parse("sm90a")
    assert a.family == "cuda" and a.is_cuda and a.sm_code == "sm_90a"


def test_supports_raises_for_non_cuda_family():
    # "does an NPU ship wgmma" is a category error, not False
    with pytest.raises(ValueError):
        arch.supports("ascend910c", "wgmma")


def test_unsupported_is_empty_for_ascend():
    # CUDA instruction families do not apply, so nothing is "lacking" (caller omits the note)
    assert arch.unsupported("ascend910c", ("wgmma", "tma", "tcgen05")) == []


def test_unsupported_unchanged_for_cuda():
    assert arch.unsupported("sm86", ("wgmma", "tcgen05")) == ["wgmma", "tcgen05"]
    assert arch.unsupported("sm100", ("wgmma", "tcgen05")) == []


def test_available_arches_lists_ascend_tree(tmp_path):
    (tmp_path / "hw_kb" / "tilelang" / "ascend910c").mkdir(parents=True)
    (tmp_path / "hw_kb" / "tilelang" / "sm120").mkdir(parents=True)
    got = arch.available_arches(tmp_path, "tilelang")
    assert "ascend910c" in got and "sm120" in got


def test_kb_dir_resolves_ascend_token(tmp_path):
    d = arch.kb_dir(tmp_path, "tilelang", "ascend910c")
    assert d == tmp_path / "hw_kb" / "tilelang" / "ascend910c"