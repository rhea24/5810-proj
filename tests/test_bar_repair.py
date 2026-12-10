"""The bar-length check (omr/music/bar_check.py) and the bar repair (omr/music/bar_repair.py)."""
from fractions import Fraction

from omr.music.bar_check import check_bars, check_metre, check_range, summary
from omr.music.bar_repair import metre_at_end, posteriors_by_token, repair_bars, repair_part, vet_time_signatures


def notes(names, value):
    return [f"note-{p}_{value}" for p in names.split()]


def test_check_bars_statuses():
    toks = ["clef-G2", "timeSignature-3/4", "note-D5_quarter", "barline"]
    toks += ["note-G4_half", "note-A4_quarter", "barline"]
    toks += ["note-B4_half", "barline"]
    toks += ["rest-whole", "barline"]
    toks += ["multirest-4", "barline"]
    toks += ["note-C5_half.", "note-D5_quarter", "barline"]
    toks += ["note-G4_half", "barline-final"]
    st = [b.status for b in check_bars(toks)]
    assert st == ["pickup", "ok", "short", "whole_rest", "multirest", "long", "closing"]
    s = summary(check_bars(toks))
    assert s["failing"] == 2 and s["checked"] == 6


def test_tuplets_count_at_their_ratio():
    toks = ["timeSignature-2/4", "tuplet-start-3"] + notes("C5 D5 E5", "eighth") + ["tuplet-end", "note-F5_quarter", "barline"]
    b = check_bars(toks)[0]
    assert b.length == Fraction(2) and b.status == "ok"


def test_first_bar_is_a_pickup_only_at_a_piece_start():
    toks = ["timeSignature-3/4", "note-D5_quarter", "barline", "note-G4_half.", "barline"]
    assert check_bars(toks)[0].status == "pickup"
    assert check_bars(toks[1:], (3, 4))[0].status == "short"


def test_metre_hint_and_metre_at_end():
    toks = notes("C5 D5", "quarter") + ["barline"]
    assert check_bars(toks)[0].status == "no_metre"
    assert check_bars(toks, (2, 4))[0].status == "ok"
    assert metre_at_end(toks + ["timeSignature-6/8"], (2, 4)) == (6, 8)


def test_unmarked_triplets_inferred():
    toks = ["timeSignature-C/", "note-B5_half_fermata"] + notes("F#5 G5 A5 G5 F#5 E5", "eighth") + ["barline"]
    new, src, rep = repair_bars(toks, steps=("metre", "split", "tuplets", "values"))
    assert rep["counts"]["triplets"] == 1
    assert new.count("tuplet-start-3") == 2 and new.count("tuplet-end") == 2
    assert rep["after"]["failing"] == 0


def test_triplet_groups_start_on_their_span():
    toks = ["timeSignature-2/4", "note-C5_eighth"] + notes("D5 E5 F5", "eighth") + ["note-G5_quarter", "barline"]
    new, _, rep = repair_bars(toks, steps=("tuplets",))
    assert "tuplet-start-3" not in new and rep["counts"]["none"] == 1


def test_value_repair_uses_the_reader_distribution():
    toks = ["clef-G2", "note-G6_quarter", "note-B5_quarter", "note-G6_quarter", "barline", "note-C6_whole", "barline"]
    post = {2: {"quarter": 0.6, "half": 0.39, "eighth": 0.01}, 1: {"quarter": 0.99, "half": 0.01}}
    new, _, rep = repair_bars(toks, posterior=lambda i: post.get(i), metre=(4, 4), steps=("metre", "split", "tuplets", "values"))
    assert new[2] == "note-B5_half" and new[1] == "note-G6_quarter"
    assert rep["counts"]["values"] == 1


def test_value_repair_respects_tau():
    toks = ["clef-G2", "note-G6_quarter", "note-B5_quarter", "note-G6_quarter", "barline", "note-C6_whole", "barline"]
    post = {2: {"quarter": 0.9999, "half": 0.0001}}
    new, _, rep = repair_bars(toks, posterior=lambda i: post.get(i), tau=5.0, metre=(4, 4))
    assert new == toks and rep["counts"]["none"] == 1


def test_missed_barline_split_and_no_merge_by_default():
    toks = ["timeSignature-2/2"] + notes("C5 D5 E5 F5", "half") + ["barline"]
    toks += ["note-C5_half", "barline", "note-D5_half", "barline"]
    new, _, rep = repair_bars(toks, steps=("metre", "split", "tuplets", "values"))
    assert rep["counts"]["split"] == 1 and rep["counts"]["merge"] == 0
    assert new[:6] == ["timeSignature-2/2", "note-C5_half", "note-D5_half", "barline", "note-E5_half", "note-F5_half"]


def test_misread_time_signature_dropped():
    toks = ["timeSignature-4/4"] + (notes("C5 D5 E5 F5", "quarter") + ["barline"]) * 2
    toks += ["timeSignature-2/4"] + (notes("C5 D5 E5 F5", "quarter") + ["barline"]) * 3
    drop, rep = vet_time_signatures(toks)
    assert drop == [11] and rep[0]["kept"] is False
    new, _, r = repair_bars(toks)
    assert "timeSignature-2/4" not in new and r["after"]["failing"] == 0


def test_real_metre_change_after_double_barline_kept():
    toks = ["timeSignature-4/4"] + notes("C5 D5 E5 F5", "quarter") + ["barline-double", "timeSignature-3/4"]
    toks += (notes("C5 D5 E5", "quarter") + ["barline"]) * 2
    drop, _ = vet_time_signatures(toks)
    assert drop == []


def test_repair_part_maps_back_to_staves():
    s1 = ["clef-G2", "timeSignature-2/4"] + notes("C5 D5 E5", "eighth") + ["note-F5_quarter", "barline"]
    s2 = ["clef-G2"] + notes("G5 A5 B5", "eighth") + ["note-C6_quarter", "barline"]
    out, rep = repair_part([s1, s2])
    t1 = [t for t, _ in out[0]]
    t2 = [t for t, _ in out[1]]
    assert t1.count("tuplet-start-3") == 1 and t2.count("tuplet-start-3") == 1
    assert [i for _, i in out[1] if i is not None] == list(range(len(s2)))


def test_posteriors_by_token_follow_x():
    toks = ["clef-G2", "note-C5_quarter", "tie", "note-C5_quarter"]
    xs = [10, 50, 50, 90]
    vps = [[50, {"quarter": 0.9}], [90, {"quarter": 0.8}]]
    assert posteriors_by_token(toks, xs, vps) == [None, {"quarter": 0.9}, None, {"quarter": 0.8}]


def test_range_and_metre_checks():
    assert check_range(["note-D3_quarter", "note-G3_quarter", "chord-B2"], "Violin") == [(0, "note-D3_quarter"), (2, "chord-B2")]
    assert check_range(["note-D3_quarter"], "Piano") == []
    toks = ["timeSignature-3/4"] + (notes("C5 D5 E5 F5", "quarter") + ["barline"]) * 5
    m = check_metre(check_bars(toks))
    assert m and m[0]["most_common_length"] == "4"


def test_excerpts_joined_by_a_time_signature():
    a = ["clef-G2", "timeSignature-3/4"] + notes("C5 D5 E5", "quarter") + ["barline", "note-F5_quarter"]
    b = ["clef-G2", "timeSignature-2/4", "note-G5_quarter", "barline"] + notes("A5 B5", "quarter") + ["barline"]
    st = [x.status for x in check_bars(a + b)]
    assert st == ["ok", "closing", "pickup", "ok"]


def test_joint_prefers_triplets_when_the_reader_is_sure_of_its_values():
    toks = ["timeSignature-2/4"] + notes("C5 D5 E5", "eighth") + ["note-F5_quarter", "barline", "note-C5_half", "barline"]
    post = {i: {"eighth": 0.999, "sixteenth": 0.001} for i in (1, 2, 3)}
    post[4] = {"quarter": 0.999, "eighth": 0.001}
    new, _, rep = repair_bars(toks, posterior=lambda i: post.get(i))
    assert rep["counts"]["joint"] == 1 and new.count("tuplet-start-3") == 1 and "note-F5_quarter" in new


def test_joint_prefers_a_cheap_value_change_to_triplets():
    toks = ["timeSignature-2/4"] + notes("C5 D5 E5", "eighth") + ["note-F5_quarter", "barline", "note-C5_half", "barline"]
    post = {4: {"quarter": 0.55, "eighth": 0.45}}
    new, _, rep = repair_bars(toks, posterior=lambda i: post.get(i), triplet_cost=1.0, value_margin=0.0)
    assert "tuplet-start-3" not in new and "note-F5_eighth" in new
    new, _, rep = repair_bars(toks, posterior=lambda i: post.get(i), triplet_cost=1.0)
    assert "tuplet-start-3" in new and "note-F5_quarter" in new


def test_value_margin_drops_an_ambiguous_change():
    toks = ["clef-G2", "note-C5_quarter", "note-D5_quarter", "note-E5_quarter", "barline", "note-C5_whole", "barline"]
    post = {1: {"quarter": 0.6, "half": 0.4}, 2: {"quarter": 0.6, "half": 0.4}}
    new, _, rep = repair_bars(toks, posterior=lambda i: post.get(i), metre=(4, 4), value_margin=1.0)
    assert new == toks
    new, _, rep = repair_bars(toks, posterior=lambda i: post.get(i), metre=(4, 4), value_margin=0.0)
    assert new != toks


def test_repair_default_on_for_part_sheets_only(monkeypatch):
    from omr.music.bar_repair import bar_repair_on
    monkeypatch.delenv("OMR_BAR_REPAIR", raising=False)
    assert bar_repair_on(part_sheet=True) and not bar_repair_on(part_sheet=False)
    monkeypatch.setenv("OMR_BAR_REPAIR", "0")
    assert not bar_repair_on(part_sheet=True)
    monkeypatch.setenv("OMR_BAR_REPAIR", "1")
    assert bar_repair_on(part_sheet=False)
