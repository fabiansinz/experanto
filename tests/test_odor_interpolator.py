import json

import numpy as np
import pytest
import yaml

from experanto.health import health_check
from experanto.interpolators import Interpolator, OdorInterpolator

ODORS = {
    "7762": {"smiles": "CCCCCC(=O)OCC", "name": "ethyl hexanoate"},
    "264": {"smiles": "CCCC(=O)O", "name": "butyric acid"},
    "90474509": {"smiles": "CCCCCCCC(=O)OCC(CO)O", "name": "solvent", "solvent": True},
}
PRESENTATIONS = [
    {
        "start": 10.0,
        "end": 12.0,
        "components": [{"odor": "90474509", "concentration": 100.0}],
        "trial_type": "blank",
        "iti": 18.0,
    },
    {
        "start": 40.0,
        "end": 42.0,
        "components": [
            {"odor": "264", "concentration": 0.5},
            {"odor": "7762", "concentration": 0.25},
        ],
        "trial_type": "engagement",
        "iti": 18.0,
    },
    {
        "start": 70.0,
        "end": 72.0,
        "components": [{"odor": "7762", "concentration": 0.5}],
        "trial_type": "engagement",
        "iti": 18.0,
    },
]


def write_odor_folder(folder, odors=ODORS, presentations=PRESENTATIONS, **meta):
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"modality": "odor", "start_time": 0.0, "end_time": 100.0, **meta}
    (folder / "meta.yml").write_text(yaml.safe_dump(meta))
    (folder / "odors.json").write_text(json.dumps(odors))
    (folder / "presentations.json").write_text(json.dumps(presentations))
    return folder


@pytest.fixture
def odor_folder(tmp_path):
    return write_odor_folder(tmp_path / "odor")


def test_factory_returns_odor_interpolator(odor_folder):
    interp = Interpolator.create(str(odor_folder))
    assert type(interp) is OdorInterpolator
    assert interp.odor_ids == ["7762", "264", "90474509"]
    assert interp.n_components == 2
    assert interp.n_signals == 1
    assert interp.presentations[1]["trial_type"] == "engagement"
    assert interp.odors["90474509"]["solvent"] is True


def test_presentation_index_half_open_and_unsorted(odor_folder):
    interp = OdorInterpolator(str(odor_folder))
    times = np.array([41.0, 10.0, 9.999, 12.0, 11.999, 0.0, 71.0, 99.0])
    np.testing.assert_array_equal(
        interp.presentation_index(times), [1, 0, -1, -1, 0, -1, 2, -1]
    )


def test_index_encoding_with_mask_and_concentration(odor_folder):
    interp = OdorInterpolator(
        str(odor_folder), include_mask=True, include_concentration=True
    )
    out = interp.interpolate(np.array([5.0, 11.0, 41.0, 71.0]))
    assert out.shape == (4, 2, 3) and out.dtype == np.float32
    # between presentations: empty slots
    np.testing.assert_array_equal(out[0], [[0, -1, 0], [0, -1, 0]])
    # solvent, one component, second slot empty
    np.testing.assert_array_equal(out[1], [[1, 2, 100], [0, -1, 0]])
    # mixture, in the order of presentations.json
    np.testing.assert_array_equal(out[2], [[1, 1, 0.5], [1, 0, 0.25]])
    np.testing.assert_array_equal(out[3], [[1, 0, 0.5], [0, -1, 0]])


def test_invalid_times_are_dropped(odor_folder):
    interp = OdorInterpolator(str(odor_folder))
    out, valid = interp.interpolate(np.array([-1.0, 41.0, 100.5]), return_valid=True)
    np.testing.assert_array_equal(valid, [1])  # indices of the valid times
    assert out.shape == (1, 2, 1)


def test_max_components_from_meta(tmp_path):
    folder = write_odor_folder(tmp_path / "odor", max_components=4)
    interp = OdorInterpolator(str(folder))
    assert interp.n_components == 4
    out = interp.interpolate(np.array([41.0]))
    np.testing.assert_array_equal(out[0, :, 0], [1, 0, -1, -1])


def test_max_components_smaller_than_a_mixture_raises(tmp_path):
    folder = write_odor_folder(tmp_path / "odor", max_components=1)
    with pytest.raises(ValueError, match="max_components=1"):
        OdorInterpolator(str(folder))


def test_empty_presentations(tmp_path):
    folder = write_odor_folder(tmp_path / "odor", presentations=[], max_components=2)
    interp = OdorInterpolator(str(folder), include_mask=True)
    out = interp.interpolate(np.array([1.0, 2.0]))
    np.testing.assert_array_equal(out, [[[0, -1], [0, -1]]] * 2)


def test_other_file_names(tmp_path):
    folder = write_odor_folder(tmp_path / "odor")
    meta = yaml.safe_load((folder / "meta.yml").read_text())
    meta.update(odors="lib.json", presentations="trials.json")
    (folder / "meta.yml").write_text(yaml.safe_dump(meta))
    (folder / "odors.json").rename(folder / "lib.json")
    (folder / "presentations.json").rename(folder / "trials.json")
    assert OdorInterpolator(str(folder)).n_components == 2


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda p: p[1].update(start=11.0), "starts before presentation 0 ends"),
        (lambda p: p[2].update(end=70.0), "does not end after it starts"),
        (lambda p: p[0]["components"].append({"odor": "1"}), "presentation 0 needs"),
        (lambda p: p[2]["components"][0].update(odor="999"), "'999'"),
        (lambda p: p[0].update(start="soon"), "presentation 0 needs"),
        (lambda p: p[0].update(start=float("nan")), "finite"),
        (
            lambda p: p[1]["components"][0].update(concentration=None),
            "presentation 1 needs",
        ),
    ],
)
def test_bad_presentations_raise(tmp_path, change, match):
    presentations = json.loads(json.dumps(PRESENTATIONS))
    change(presentations)
    folder = write_odor_folder(tmp_path / "odor", presentations=presentations)
    with pytest.raises(ValueError, match=match):
        OdorInterpolator(str(folder))


def test_unknown_encoding_raises(odor_folder):
    with pytest.raises(ValueError, match="encoding"):
        OdorInterpolator(str(odor_folder), encoding="graph")


def test_health_check_passes(odor_folder):
    assert health_check(odor_folder) == []


def test_health_check_reports_problems(tmp_path):
    presentations = json.loads(json.dumps(PRESENTATIONS))
    presentations[0]["iti"] = 30.0  # gap to the next presentation is 28 s
    presentations[2]["components"][0]["concentration"] = 0.0
    folder = write_odor_folder(tmp_path / "odor", presentations=presentations)
    problems = health_check(folder)
    assert len(problems) == 2
    assert any(
        "shorter than their iti" in p and "28.000 s < 30.0 s" in p for p in problems
    )
    assert any("not positive" in p for p in problems)


def test_maccs_encoding(odor_folder):
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys

    interp = OdorInterpolator(
        str(odor_folder), encoding="maccs", include_concentration=True
    )
    assert interp.n_signals == 168
    out = interp.interpolate(np.array([5.0, 41.0]))
    assert out.shape == (2, 2, 168)
    assert not out[0].any()
    expected = np.array(list(MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles("CCCC(=O)O"))))
    np.testing.assert_array_equal(out[1, 0, :167], expected)
    assert out[1, 1, 167] == 0.25


def test_maccs_rejects_unparsable_smiles(tmp_path):
    pytest.importorskip("rdkit")
    odors = {**ODORS, "264": {"smiles": "not a smiles"}}
    folder = write_odor_folder(tmp_path / "odor", odors=odors)
    with pytest.raises(ValueError, match="'264'"):
        OdorInterpolator(str(folder), encoding="maccs")
    assert any("cannot parse" in p for p in health_check(folder))


def test_health_check_reports_unreadable_iti(tmp_path):
    presentations = json.loads(json.dumps(PRESENTATIONS))
    presentations[0]["iti"] = "long"
    folder = write_odor_folder(tmp_path / "odor", presentations=presentations)
    (problem,) = health_check(folder)
    assert "not a number" in problem and "presentation 0" in problem


def test_health_check_reports_non_string_smiles(tmp_path):
    pytest.importorskip("rdkit")
    odors = {**ODORS, "264": {"smiles": 123}}
    folder = write_odor_folder(tmp_path / "odor", odors=odors)
    assert any("'264'" in p for p in health_check(folder))


def test_health_check_reports_old_odor_trials_folders(tmp_path):
    """Folders of odor-model's old format also declare modality odor. They
    cannot be loaded as odor folders, and the health check says so."""
    old = tmp_path / "odor_trials"
    old.mkdir()
    (old / "meta.yml").write_text(yaml.safe_dump({"modality": "odor"}))
    (problem,) = health_check(tmp_path)
    assert "odor_trials" in problem and "cannot be loaded" in problem


def test_intervals_match_fields_and_predicate(odor_folder):
    interp = OdorInterpolator(str(odor_folder))
    np.testing.assert_array_equal(
        interp.intervals(), [[10.0, 12.0], [40.0, 42.0], [70.0, 72.0]]
    )
    np.testing.assert_array_equal(
        interp.intervals(trial_type="engagement"), [[40.0, 42.0], [70.0, 72.0]]
    )
    has_264 = lambda p: any(c["odor"] == "264" for c in p["components"])  # noqa: E731
    np.testing.assert_array_equal(interp.intervals(match=has_264), [[40.0, 42.0]])
    np.testing.assert_array_equal(
        interp.intervals(match=lambda p: not has_264(p), trial_type="engagement"),
        [[70.0, 72.0]],
    )
    empty = interp.intervals(trial_type="passive")
    assert empty.shape == (0, 2) and empty.dtype == np.float64


def test_intervals_keep_touching_presentations_separate(tmp_path):
    presentations = [
        {"start": 1.0, "end": 2.0, "components": [{"odor": "264", "concentration": 1}]},
        {"start": 2.0, "end": 3.0, "components": [{"odor": "264", "concentration": 1}]},
    ]
    folder = write_odor_folder(tmp_path / "odor", presentations=presentations)
    np.testing.assert_array_equal(
        OdorInterpolator(str(folder)).intervals(), [[1.0, 2.0], [2.0, 3.0]]
    )


def test_intervals_field_absent_from_all_presentations_is_missing(tmp_path):
    from experanto.intervals import MissingIntervals

    interp = OdorInterpolator(str(write_odor_folder(tmp_path / "odor")))
    with pytest.raises(MissingIntervals, match="trial_typ"):
        interp.intervals(trial_typ="engagement")


def test_intervals_of_a_session_without_presentations_are_empty(tmp_path):
    folder = write_odor_folder(tmp_path / "empty", presentations=[])
    interp = OdorInterpolator(str(folder))
    assert interp.intervals().shape == (0, 2)
    rows = interp.intervals(trial_type="engagement", match=lambda p: True)
    assert rows.shape == (0, 2) and rows.dtype == np.float64


def test_intervals_reject_a_non_dict_fields_or_non_callable_match(odor_folder):
    interp = OdorInterpolator(str(odor_folder))
    with pytest.raises(TypeError, match="Fields must be a mapping"):
        interp.intervals("engagement")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="function of one presentation"):
        interp.intervals(match="engagement")


def test_intervals_take_fields_as_dict_and_keywords(tmp_path):
    presentations = json.loads(json.dumps(PRESENTATIONS))
    for p, flag in zip(presentations, [True, True, False], strict=True):
        p["match"] = flag
        p["missing"] = 0
    interp = OdorInterpolator(
        str(write_odor_folder(tmp_path / "odor", presentations=presentations))
    )
    np.testing.assert_array_equal(
        interp.intervals({"match": True, "missing": 0}, trial_type="engagement"),
        [[40.0, 42.0]],
    )
    from types import MappingProxyType

    np.testing.assert_array_equal(
        interp.intervals(MappingProxyType({"match": False})), [[70.0, 72.0]]
    )
    with pytest.raises(ValueError, match="both in the dict and as keywords"):
        interp.intervals({"trial_type": "blank"}, trial_type="blank")


def test_interval_filter_on_odor_device(odor_folder):
    from types import SimpleNamespace

    from experanto.sampling import Interval

    experiment = SimpleNamespace(
        devices={"odor": OdorInterpolator(str(odor_folder))},
        modalities=["odor"],
        root_folder=odor_folder.parent,
    )
    rows = Interval("odor", trial_type="engagement").intervals(experiment)
    np.testing.assert_array_equal(rows, [[40.0, 42.0], [70.0, 72.0]])
    with pytest.warns(UserWarning, match="no presentation has the field 'pin'"):
        missing = Interval("odor", pin=3, missing="empty").intervals(experiment)
    assert missing.shape == (0, 2)


@pytest.mark.parametrize("start, end", [(-1.0, 2.0), (99.0, 101.0)])
def test_presentation_outside_the_recording_raises(tmp_path, start, end):
    presentations = [
        {
            "start": start,
            "end": end,
            "components": [{"odor": "264", "concentration": 1}],
        }
    ]
    folder = write_odor_folder(tmp_path / "odor", presentations=presentations)
    with pytest.raises(ValueError, match="outside the recording"):
        OdorInterpolator(str(folder))
