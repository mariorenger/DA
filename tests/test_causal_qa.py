"""Checks of the text answer layer and the flagged convention engine on gold specifications (needs the CLadder file in the HF cache)."""
import pytest

c4 = pytest.importorskip("hgcd.cladder4")


@pytest.fixture(scope="module")
def pool():
    try:
        full = c4.load("full_v1.5_default.csv")
    except Exception:                                   # noqa: BLE001
        pytest.skip("CLadder not available")
    _, p = c4.make_sets(full, "report", None)
    return full, p


def test_verdict_fixed_by_engine_and_modes(pool):
    from hgcd.causal_qa import answer_question
    from hgcd.engine5 import answer5
    full, p = pool
    n = ok = conv = 0
    for r in p.sample(400, random_state=0).itertuples():
        j = c4.demo_json4(r, full)
        out = answer_question(r.prompt, lambda q, j=j: j)
        a, m = answer5(j)
        if a is None:
            assert out["mode"] == "abstain"
            continue
        n += 1
        assert out["answer"] == a and out["mode"] == m           # the text answer carries exactly the engine verdict and its mode
        assert out["text"].rstrip().endswith(f"Answer: {a}.")
        conv += m == "convention"
        ok += a == r.label
    assert n > 300 and ok / n > 0.95 and conv > 0


def test_keeps_verdict():
    from hgcd.causal_qa import keeps_verdict
    assert keeps_verdict("... so the answer is yes", "yes") and not keeps_verdict("... Answer: no", "yes")
