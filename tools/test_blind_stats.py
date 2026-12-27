import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blind_stats as bs


def panel(key="p", series="a", page="a1", delta=1):
    return dict(key=key, series=series, page=page, precise=3, candidate=3+delta)


def report(rows):
    return bs.analyze(rows)["as_scored"]["all"]


class BlindTests(unittest.TestCase):
    def test_ties(self):
        r = report([panel(delta=0)])
        self.assertIsNone(r["overall"]["win_given_decision"])
        self.assertFalse(r["score_rule_only"])
        self.assertEqual(r["flip_series"]["p_win"], 1)
        b = r["page_bootstrap_within_series_p025_p975"]
        self.assertEqual(b["no_decision_fraction"], 1)
        self.assertIsNone(b["win_given_decision"])
        self.assertEqual(b["net_per_panel"], [0, 0])

    def test_partial_undefined_resamples(self):
        b = report([panel(), panel("t", page="a2", delta=0)])["page_bootstrap_within_series_p025_p975"]
        self.assertEqual((b["draws"], b["no_decision_draws"]), (4, 1))
        self.assertEqual(b["win_given_decision"], [1, 1])
        self.assertEqual(b["net_per_panel"], [0, 1])

    def test_unseen_series_and_cluster_size(self):
        rows = [panel(str(i)) for i in range(20)] + [panel("b", "b", "b1")]
        r = bs.analyze(rows, seen=["a"])["as_scored"]
        self.assertEqual(r["all"]["flip_pages_if_independent"]["orientations"], 4)
        self.assertEqual(r["all"]["flip_series"]["p_win"], 0.25)
        self.assertEqual(r["all"]["flip_series"]["p_two_sided"], 0.5)
        self.assertEqual(r["unseen_only"]["flip_series"]["p_win"], 0.5)
        self.assertEqual(r["unseen_only"]["overall"]["n"], 1)
        self.assertIsNone(bs.analyze(rows, seen=["a", "b"])["as_scored"]["unseen_only"])
        self.assertNotIn("unseen_only", bs.analyze(rows)["as_scored"])
        with self.assertRaises(ValueError):
            bs.analyze(rows, seen=["c"])

    def test_exact_gate_and_each_series(self):
        rows = [panel(str(i), delta=d) for i, d in enumerate([1, 1, 1, -1, -1, 0])]
        self.assertTrue(report(rows)["score_rule_only"])
        self.assertFalse(report(rows + [panel("b", "b", "b1", 0)])["score_rule_only"])
        self.assertFalse(report(rows + [panel("x", delta=-1)])["score_rule_only"])

    def test_return_preserves_denominator_and_input(self):
        rows = [panel(), panel("b", "b", "b1", -1)]
        out = bs.analyze(rows, return_to_precise=["b"])
        self.assertEqual(out["as_scored"]["all"]["overall"]["losses"], 1)
        y = out["fixed_policy"]["all"]
        self.assertEqual([y["overall"][k] for k in ("n", "wins", "ties", "losses")], [2, 1, 1, 0])
        self.assertFalse(y["score_rule_only"])
        self.assertEqual(rows[1]["candidate"], 2)
        for bad in [["b", "b"], ["missing"], "b", [None]]:
            with self.assertRaises(ValueError):
                bs.analyze(rows, return_to_precise=bad)

    def test_invalid_or_incomplete(self):
        for bad in [None, [], [panel(), panel()], [panel(), panel("b", "b")],
                    [dict(panel(), key="")], [dict(panel(), page=None)],
                    *[[dict(panel(), candidate=v)] for v in [7, -1, None, False, 2.5, "6"]]]:
            with self.assertRaises(ValueError):
                bs.analyze(bad)
        for plan in [[panel(), panel("extra")], [panel(page="a2")], [panel(), panel()]]:
            with self.assertRaises(ValueError):
                bs.analyze([panel()], plan=plan)
        self.assertTrue(bs.analyze([panel()], plan=[panel(delta=-1)])["plan_checked"])

    def test_brute_force_tails(self):
        values = [3, -1, 2, 0, -2]
        out = bs.flip([dict(net=x) for x in values])
        null = [sum(a*b for a, b in zip(values, signs)) for signs in itertools.product([-1, 1], repeat=5)]
        self.assertEqual(out["p_win"], sum(t >= sum(values) for t in null)/32)
        self.assertEqual(out["p_two_sided"], sum(abs(t) >= abs(sum(values)) for t in null)/32)
        self.assertEqual(out["orientations"], 16)

    def test_brute_force_intervals(self):
        strata = [[(2, 0, 1), (2, 0, 1), (0, 2, 0)], [(0, 1, 2), (0, 1, 0)]]
        b = bs.page_bootstrap([[dict(wins=w, ties=t, losses=l) for w, t, l in g] for g in strata])
        draws = [tuple(map(sum, zip(*(a+c)))) for a in itertools.product(strata[0], repeat=3)
                 for c in itertools.product(strata[1], repeat=2)]
        self.assertEqual(b["draws"], 108)
        self.assertEqual(b["no_decision_draws"], 1)
        rates = sorted(w/(w+l) for w, t, l in draws if w+l)
        self.assertEqual(b["win_given_decision"], [rates[2], rates[-3]])
        net = sorted((w-l)/(w+t+l) for w, t, l in draws)
        self.assertEqual(b["net_per_panel"], [net[2], net[-3]])

    def test_synthetic_fifty(self):
        rows = [panel(f"{s}-{i}-{j}", s, s+str(i), ((i+j) % 3)-1)
                for s in ("a", "b") for i in range(5) for j in range(5)]
        r = report(rows)
        self.assertEqual(r["page_bootstrap_within_series_p025_p975"]["draws"], 5**10)
        self.assertEqual(r, report(rows[::-1]))

    def test_reject_ambiguous_json(self):
        for raw in [b'{"x":0,"x":1}', b'[NaN]', b'{"a":Infinity}']:
            with self.assertRaises(ValueError):
                bs.decode(raw)


if __name__ == "__main__":
    unittest.main()
