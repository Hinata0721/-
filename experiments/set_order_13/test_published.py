"""All 12/13 and 12/14 inputs and outcomes below are synthetic, never from a real race."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import published as p
from model import TEXT


def encode(data):
    return json.dumps(data, ensure_ascii=False).encode()


class Published(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for d in ("raw/B", "snapshots/live_log", "proof/2026-12-13"):
            (self.root / d).mkdir(parents=True)
        self.day = "2026-12-13"
        self.card = self.root / "raw/B/b261213.lzh"
        self.card.write_bytes(b"test only")
        self.log = self.root / "snapshots/live_log/2026-12-13.jsonl"
        self.ev = self.root / "proof"
        self.ref = "a1b2c3d4"
        self.detail = self.ev / self.day / (self.ref + ".json")
        self.r = dict(day=self.day, jcd=7, rno=2, grade="一般", model="main",
                      state="bet", version="2.2", engine="mix", engine13="mix13",
                      wx={"wind": 4}, at="2026-12-13T08:48:00+09:00", deadline="09:00",
                      combos=TEXT[:13].tolist(), skip_kind=None, skip_reason=None, pick=False)
        self.line = {k: self.r[k] for k in ("at", "grade", "model", "state", "deadline",
                                           "skip_kind", "skip_reason", "pick")}
        self.line["tickets"] = [{"combo": t, "tier": u} for t, u in zip(self.r["combos"], p.TIERS)]
        self.receipt = dict(ref=self.ref, worker_run="123", worker_job="456",
                            worker_status="success", worker_ref=self.ref,
                            pushed_at="2026-12-12T23:53:00Z", verified_at="2026-12-12T23:55:00Z")
        self.meta = dict(day=self.day, source_ref="a" * 40, complete_from_midnight=True,
                         coverage_through="2026-12-13T09:10:00+09:00", releases=[self.receipt])
        self.book = {"schema": 1, "days": [self.meta]}
        self.race = dict(date=self.day, jcd=7, rno=2, deadline="09:00", title="一般")
        self.boats = [dict(self.race, lane=i, toban=3000 + i, cls="B1", nat_win=5.4,
                           nat_2=35., loc_win=5., loc_2=30., motor_2=32., boat_2=31.,
                           age=33, weight=54) for i in range(1, 7)]
        self.program = ([self.race], self.boats)
        for target in ("published.parse_b", "archive.parse_b"):
            parser = patch(target, return_value=self.program)
            parser.start()
            self.addCleanup(parser.stop)
        self.sync()

    def sync(self):
        self.log.write_bytes(encode(self.r))
        raw = encode({"7-2": self.line})
        self.detail.write_bytes(raw)
        self.receipt["detail_sha256"] = p.digest(raw)

    def freeze(self):
        result = p.freeze(self.book, self.ev, self.root)
        p.validate(result)
        return result

    def excluded(self, why):
        day = self.freeze()["days"][0]
        self.assertEqual(day["forecasts"], [])
        self.assertEqual(day["coverage"], {why: 1})

    def test_cli_freeze_without_settlements_and_rollover(self):
        f = self.root / "manifest.json"
        f.write_bytes(encode(self.book))
        stream = io.TextIOWrapper(io.BytesIO())
        err = io.StringIO()
        real = p.freeze
        with patch.object(sys, "argv", ["published.py", "freeze", str(f), "--evidence", str(self.ev)]), \
                patch.object(p, "freeze", side_effect=lambda m, e: real(m, e, self.root)), \
                patch.object(p, "parse_k", side_effect=AssertionError), redirect_stdout(stream), redirect_stderr(err):
            p.main()
        raw = stream.buffer.getvalue()
        self.assertIn(p.digest(raw), err.getvalue())
        r = p.loads(raw)["days"][0]["forecasts"][0]
        self.assertEqual(r["key"], [self.day, 7, 2])
        self.assertEqual(len(set(r["new"])), 13)
        self.assertEqual(r["wind"], 4)
        self.assertFalse((self.root / "raw/K").exists())

    def test_multiple_days_same_venue_and_race(self):
        second = "2026-12-14"
        card = self.root / "raw/B/b261214.lzh"
        card.write_bytes(b"fixture 2")
        (self.root / "snapshots/live_log/2026-12-14.jsonl").write_bytes(
            self.log.read_bytes().replace(self.day.encode(), second.encode()))
        evidence = self.ev / second / "ffddeeaa.json"
        evidence.parent.mkdir()
        evidence.write_bytes(self.detail.read_bytes().replace(self.day.encode(), second.encode()))
        extra = dict(self.receipt, ref="ffddeeaa", worker_ref="ffddeeaa", worker_run="124",
                     worker_job="457", pushed_at="2026-12-14T08:51:00+09:00",
                     verified_at="2026-12-14T08:53:00+09:00", detail_sha256=p.digest(evidence.read_bytes()))
        self.book["days"].insert(0, dict(self.meta, day=second, releases=[extra],
                                        coverage_through="2026-12-14T09:10:00+09:00"))
        def parse(path):
            day = second if path == str(card) else self.day
            return [dict(self.race, date=day)], [dict(b, date=day) for b in self.boats]
        with patch("published.parse_b", side_effect=parse), patch("archive.parse_b", side_effect=parse):
            records = self.freeze()["days"]
        self.assertEqual([r["forecasts"][0]["key"] for r in records],
                         [[self.day, 7, 2], [second, 7, 2]])

    def test_worker_and_day_mismatch(self):
        for change in (dict(worker_status="failure"), dict(worker_ref="11111111")):
            self.meta["releases"] = [dict(self.receipt, **change)]
            with self.assertRaises(ValueError):
                self.freeze()
        self.meta["releases"] = [self.receipt]
        self.line["day"] = "2026-12-14"
        self.sync()
        with self.assertRaises(ValueError):
            self.freeze()

    def test_date_and_timezone_boundaries(self):
        self.receipt["verified_at"] = "2026-12-12T23:55:00.0000001Z"
        self.excluded("not_verified_by_cutoff")
        for stamp in ("2026-12-12T08:54:00+09:00", "2026-12-13T08:54:00",
                      "2026-12-12T23:52:59.9999999Z"):
            self.receipt["verified_at"] = stamp
            with self.assertRaises(ValueError):
                self.freeze()
        self.receipt["verified_at"] = "2026-12-13T08:55:00+09:00"
        self.r["day"] = "2026-12-14"
        self.sync()
        with self.assertRaises(ValueError):
            self.freeze()

    def test_late_or_skipped_not_same_as_ambiguous_or_superseded(self):
        latest = dict(self.receipt, ref="bbccddee", worker_ref="bbccddee", worker_job="654", worker_run="321",
                      pushed_at="2026-12-13T08:54:00+09:00", verified_at=None)
        self.meta["releases"].append(latest)
        for status in ("unknown", "mismatch", "failure"):
            latest["worker_status"] = status
            self.excluded("ambiguous_release")
        latest["worker_status"] = "skipped"
        self.assertEqual(self.freeze()["days"][0]["forecasts"][0]["ref"], self.ref)
        latest["worker_status"] = "success"
        latest["verified_at"] = "2026-12-13T08:55:01+09:00"
        self.assertEqual(self.freeze()["days"][0]["forecasts"][0]["ref"], self.ref)
        self.receipt["verified_at"] = "2026-12-13T08:53:30+09:00"
        latest["verified_at"] = "2026-12-13T08:54:55+09:00"
        self.excluded("no_published_detail")
        bad = encode({"7-2": dict(self.line, at="2026-12-13T08:51:00+09:00")})
        (self.detail.parent / "bbccddee.json").write_bytes(bad)
        latest["detail_sha256"] = p.digest(bad)
        self.excluded("no_exact_timely_log")

    def test_duplicate_day_log_and_release(self):
        for seq, item in [(self.book["days"], self.meta), (self.meta["releases"], self.receipt)]:
            seq.append(item)
            with self.assertRaises(ValueError):
                self.freeze()
            seq.pop()
        self.log.write_bytes(encode(self.r) + b"\n" + encode(dict(self.r, at="2026-12-12T23:48:00Z")))
        with self.assertRaises(ValueError):
            self.freeze()
        with self.assertRaises(ValueError):
            p.loads('{"7-2":1,"7-2":2}')

    def test_state_engine_grade_weather_and_tier(self):
        orig = deepcopy(self.r)
        for change, reason in [({"engine13": None}, "invalid_engine_or_tickets"),
                               ({"engine": "lgb"}, "invalid_engine_or_tickets"),
                               ({"version": "2.1"}, "invalid_engine_or_tickets"),
                               ({"model": "noex"}, "preliminary"),
                               ({"grade": "G1"}, "not_ordinary_or_unknown"),
                               ({"wx": {"wind": 5}}, "wind_over_4"),
                               ({"wx": {"wind": True}}, "missing_wind"),
                               ({"state": "skip"}, "detail_mismatch")]:
            self.r = dict(orig, **change)
            self.sync()
            self.excluded(reason)
        self.r = orig
        self.line["tickets"][-1]["tier"] = "抑え"
        self.sync()
        self.excluded("ticket_or_tier_mismatch")
        self.detail.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.freeze()

    def test_partial_coverage_is_not_a_skip(self):
        self.meta["coverage_through"] = "2026-12-13T08:54:59+09:00"
        self.receipt["verified_at"] = "2026-12-13T08:54:00+09:00"
        self.excluded("cutoff_not_covered")
        self.meta["complete_from_midnight"] = False
        with self.assertRaises(ValueError):
            self.freeze()

    def test_only_frozen_keys_are_scored(self):
        self.line["state"] = self.r["state"] = "skip"
        self.sync()
        raw = encode(self.freeze())
        sha = p.digest(raw)
        self.assertEqual(p.score(raw, sha, self.root)["paired"]["unsettled"], 1)
        path = self.root / "raw/K/k261213.lzh"
        path.parent.mkdir()
        path.write_bytes(b"synthetic")
        race = dict(self.race, tri=TEXT[0], tri_pay=900)
        with patch.object(p, "parse_k", return_value=([race, dict(race, rno=3)], self.boats)) as reader:
            result = p.score(raw, sha, self.root)["paired"]
            reader.assert_called_once_with(str(path))
            self.assertEqual(result["skip"]["all"]["base"]["yen"], 900)
            self.assertEqual(result["bet"]["all"]["n"], 0)
            self.assertEqual(result["forecasts"], 1)
        with patch.object(p, "parse_k", return_value=([race, race], self.boats)):
            with self.assertRaises(ValueError):
                p.score(raw, sha, self.root)

    def test_digest_and_duplicate_frozen_keys_before_settlement(self):
        v = self.freeze()
        raw = encode(v)
        v["days"][0]["forecasts"] *= 2
        dup = encode(v)
        with patch.object(p, "parse_k", side_effect=AssertionError):
            for bad, pin in [(raw + b" ", p.digest(raw)), (dup, p.digest(dup))]:
                with self.assertRaises(ValueError):
                    p.score(bad, pin, self.root)


if __name__ == "__main__":
    unittest.main()
