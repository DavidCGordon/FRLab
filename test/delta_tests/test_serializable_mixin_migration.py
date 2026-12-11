"""Delta: files written before the `Serializable` mixin still load.

Migration guarded: each class used to serialize itself; the `Serializable`
mixin (FRLab/JSON_Serialization.py) replaced that. `pre_mixin_cmpr.json` was
written by the old code. The intended behavior of serialization is specified
in spec_tests/test_serialization.py; this file only checks that the move to
the mixin left a file written before it readable.

Delete this file, and `pre_mixin_cmpr.json`, once the change is on main.
"""
import json
from pathlib import Path

from FRLab.JSON_Serialization import generate_JSON, parse_JSON

from FRLab.FeedbackFunctions import CMPR


def test_files_written_before_the_mixin_still_load():
    """The fixture was written by the per-class serialization this replaced.
    Class names are still stored as module.QualifiedName, so it loads, and every
    entry re-saves identically -- except that the CMPR entry no longer carries
    `blocks`, which has since become a cached property (derived from fn_list,
    so it is not written). The recomputed value matches the one stored."""
    stored = json.loads(Path(__file__).with_name("pre_mixin_cmpr.json").read_text(encoding="utf-8"))
    (C,) = parse_JSON(stored)
    assert isinstance(C, CMPR)
    assert C.size == 12

    resaved = generate_JSON(C)
    assert resaved["objects"][:-1] == stored["objects"][:-1]
    old_entry, new_entry = stored["objects"][-1]["data"], resaved["objects"][-1]["data"]
    assert {k: v for k, v in old_entry.items() if k != "blocks"} == new_entry

    # drop the attribute the old file set, so the cached property recomputes it
    del C.__dict__["blocks"]
    assert C.blocks == old_entry["blocks"]
