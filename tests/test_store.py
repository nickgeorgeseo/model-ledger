from __future__ import annotations

import hashlib
import json

from ledger.store import GENESIS, ChainWriter, read_records, seal, unseal, verify_file, verify_lines


def _write(path, n=5):
    with ChainWriter(path) as w:
        for i in range(n):
            w.append({"i": i, "text": f"answer {i} — ünïcode ✓", "nested": {"b": 1, "a": [1.5, None]}})
    return path


def test_chain_builds_and_verifies(tmp_path):
    p = _write(tmp_path / "r.jsonl")
    rep = verify_file(p)
    assert rep.ok, rep.errors
    assert rep.records == 5
    recs = read_records(p)
    assert recs[0]["prev_record_sha256"] == GENESIS
    for a, b in zip(recs, recs[1:], strict=False):
        assert b["prev_record_sha256"] == a["record_sha256"]
    assert rep.final_hash == recs[-1]["record_sha256"]


def test_line_format_is_verifiable_without_reserialization(tmp_path):
    line, h, _ = seal({"z": 1, "a": "x"}, GENESIS)
    body, claimed = unseal(line)
    assert claimed == h == hashlib.sha256(body.encode()).hexdigest()
    assert json.loads(line)["record_sha256"] == h
    assert line.endswith(f',"record_sha256":"{h}"}}')


def _lines(p):
    return p.read_text(encoding="utf-8").splitlines()


def test_detects_edited_text(tmp_path):
    lines = _lines(_write(tmp_path / "r.jsonl"))
    lines[2] = lines[2].replace("answer 2", "answer two")
    rep = verify_lines(lines)
    assert not rep.ok and any("altered" in e for e in rep.errors)


def test_detects_deleted_inserted_and_reordered_records(tmp_path):
    lines = _lines(_write(tmp_path / "r.jsonl"))
    assert not verify_lines(lines[:2] + lines[3:]).ok  # deletion
    assert not verify_lines(lines[:3] + [lines[1]] + lines[3:]).ok  # insertion (duplicate)
    swapped = lines[:]
    swapped[1], swapped[2] = swapped[2], swapped[1]
    assert not verify_lines(swapped).ok  # reorder


def test_detects_rehashed_record_breaking_the_chain(tmp_path):
    """An attacker who edits a record and recomputes its hash still breaks the next link."""
    lines = _lines(_write(tmp_path / "r.jsonl"))
    body, _ = unseal(lines[1])
    obj = json.loads(body)
    obj["text"] = "forged"
    prev = obj.pop("prev_record_sha256")
    lines[1], _, _ = seal(obj, prev)
    rep = verify_lines(lines)
    assert not rep.ok and any("chain broken" in e for e in rep.errors)


def test_resume_continues_chain_and_recovers_partial_line(tmp_path):
    p = _write(tmp_path / "r.jsonl", n=3)
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"partial": tr')  # simulated crash mid-write
    w = ChainWriter(p)
    assert len(w.records) == 3
    assert w.recovered_fragments and (tmp_path / w.recovered_fragments[0]).read_text() == '{"partial": tr'
    w.append({"i": 3})
    w.close()
    rep = verify_file(p)
    assert rep.ok and rep.records == 4


def test_refuses_to_append_to_tampered_chain(tmp_path):
    p = _write(tmp_path / "r.jsonl", n=3)
    lines = _lines(p)
    lines[0] = lines[0].replace("answer 0", "answer X")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        ChainWriter(p)
        raise AssertionError("should refuse")
    except RuntimeError as e:
        assert "broken chain" in str(e)
