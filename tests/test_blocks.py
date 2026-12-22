import copy
import numpy as np
import pytest
from streamid.blocks import review

a, b, c = np.eye(256)[:3]


def rows(start, n, name, v, slot=0):
    return [
        dict(
            round_id=i,
            first=0,
            stop=1,
            start=i * 2000,
            end=i * 2000 + 2000,
            speaker=name,
            proposed=name,
            change="asr" if i == start else "none",
            epoch=0,
            slot=slot,
            overlap=0.0,
            complete=True,
            solo=0.98,
            blocked=None,
            vp_state="support",
            read_only=False,
            overloaded=False,
            gap=0.8,
            sample=dict(a=i * 2000 + 100, b=i * 2000 + 1900, vec=v.tolist()),
        )
        for i in range(start, start + n)
    ]


def test_leave_whole_block_out():
    data = rows(1, 4, "A", a) + rows(5, 4, "B", b, 1) + rows(9, 13, "A", b, 1)
    before = copy.deepcopy(data)
    report = review(data)
    assert data == before
    assert len(report["actions"]) == 1
    edit = report["actions"][0]
    assert edit["op"] == "REASSIGN" and edit["target"] == "B"
    assert edit["old_score"] == 0 and len(edit["units"]) == 13
    assert not review(data[4:])["actions"]


def test_split_and_no_registered_fabrication():
    data = rows(0, 4, "A", a) + rows(4, 8, "A", b)
    edit = review(data)["actions"][0]
    assert edit["op"] == "SPLIT" and edit["target"].startswith("@review")
    assert not review(data, registered=["A"])["actions"]
    assert not review(data[4:])["actions"]


def test_block_stops_at_change_or_overlap():
    data = rows(0, 4, "A", a) + rows(4, 8, "A", b)
    data[8]["change"] = "asr"
    assert not review(data)["actions"]
    data[8].update(change="none", overlap=0.55)
    assert not review(data)["actions"]


def test_fragments_and_simultaneous_veto():
    data = rows(0, 3, "A", a) + rows(3, 3, "B", a) + rows(6, 3, "C", a)
    for i in (1, 4, 7):
        data[i]["change"] = "asr"
    assert review(data)["aliases"] == {"B": "A", "C": "A"}
    assert not review(data, registered=["A", "B", "C"])["aliases"]
    data[-1]["slot"] = 1
    assert "C" not in review(data, conflicts=[(0, 0, 1)])["aliases"]


def test_no_transitive_alias():
    v = a * 0.8 + b * 0.6
    w = a * 0.28 + b * 0.96
    data = rows(0, 3, "A", a) + rows(3, 3, "B", v) + rows(6, 3, "C", w)
    for i in (1, 4, 7):
        data[i]["change"] = "asr"
    assert len(review(data)["aliases"]) == 1


def test_fail_closed():
    data = rows(1, 8, "A", b)
    with pytest.raises(ValueError):
        review(data + data)
    for r in data:
        r["sample"] = None
    assert not review(data)["actions"]


def test_minutes_paired_and_stale():
    from streamid.blocks import project
    from streamid.state_replay import paired

    data = rows(1, 4, "A", a) + rows(5, 4, "B", b, 1) + rows(9, 13, "A", b, 1)
    report = review(data)
    labels = project(data, report)
    assert all(r["speaker"] == "B" for r in labels[8:])
    assert all(r["speaker"] == "A" for r in data[8:])
    ref = copy.deepcopy(labels)
    ref[-1]["speaker"] = "A"
    result = paired(data, labels, ref)
    assert (result["fix"], result["brk"], result["net"]) == (12, 1, 11)
    data[-1]["speaker"] = "C"
    with pytest.raises(ValueError):
        project(data, report)
