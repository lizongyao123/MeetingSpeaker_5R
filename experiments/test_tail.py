import unittest
from tail_ablation import decide, report


def sample(**fields):
    row = dict(meeting="m1", unit="1", gold="B", online="A", stock="A",
               proposal="B", vp="undecided", only_vp_block=True, frame_pass=True,
               stable=True, overlap_risk=False, online_anchor_valid=False)
    row.update(fields)
    return row


class TestReplay(unittest.TestCase):
    def test_unlock(self):
        self.assertEqual(decide(sample())["both"], "B")
        for delta in (dict(stable=False), dict(overlap_risk=True), dict(frame_pass=False)):
            out = decide(sample(**delta))
            self.assertEqual(out["both"], "A")
            self.assertEqual(out["unlock_all"], "B")

    def test_no_gold_leak(self):
        self.assertEqual(decide(sample()), decide(sample(gold="A", online_error="ok")))

    def test_no_blanket_veto(self):
        row = sample(stock="B", vp="online", only_vp_block=False)
        self.assertEqual(decide(row)["protect"], "B")
        row["online_anchor_valid"] = True
        self.assertEqual(decide(row)["protect"], "A")

    def test_migration(self):
        rows = [sample(), sample(meeting="m2", stock="B", gold="A", vp="online",
                                 only_vp_block=False, online_anchor_valid=True),
                sample(unit="2", stock="C", vp="missing", only_vp_block=False,
                       online_error="near", stock_error="far")]
        result = report(rows, 100)
        self.assertEqual(result["comparisons"]["stock->both"]["net"], 2)
        self.assertEqual(result["migration"]["near->far"], 1)
        self.assertEqual(result["comparisons"]["online->stock"]["wrong_to_wrong"], 1)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            report([sample(), sample()])

    def test_reject_bad_scope(self):
        with self.assertRaises(ValueError):
            report([sample(stock="B")])
