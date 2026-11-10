import pytest

from droneacharya.index import dronerfb_dir as DIR


def test_drone_slice_names_parse_into_unit_recording_and_slice():
    p = DIR.parse("D1_IN_S2_slice_47.mat")
    assert (p["unit"], p["model"], p["env"], p["setting"], p["slice"], p["recording"]) == ("D1", "D", "IN", "S2", 47, "D1_IN_S2")
    p = DIR.parse("F3_OUT_slice_40.mat")
    assert (p["setting"], p["recording"]) == (None, "F3_OUT")


def test_background_is_one_recording_without_a_unit():
    p = DIR.parse("background_slice_24.mat")
    assert p["unit"] is None and p["model"] is None and p["recording"] == "background"


def test_names_outside_the_grammar_are_rejected():
    for bad in ("B1_IN_S0_slice_1.mat", "A4_IN_S0_slice_1.mat", "A1_MID_slice_3.mat", "A1_IN_S0.mat"):
        with pytest.raises(ValueError):
            DIR.parse(bad)


def test_volumes_are_in_split_archive_order():
    assert DIR.VOLUMES[0].endswith(".z01") and DIR.VOLUMES[30].endswith(".z31") and DIR.VOLUMES[-1].endswith(".zip")
    assert set(DIR.MODELS) == {"A", "C", "D", "E", "F", "G"}
