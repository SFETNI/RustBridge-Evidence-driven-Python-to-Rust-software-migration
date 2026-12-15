"""`check-model --decide-at`: users who act on a probability care about their own limit, not about the predicted class."""
import json

import numpy as np
import pytest

pytest.importorskip("sklearn")
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from rustbridge_ml import model_check as mc, replay
from rustbridge_ml.cli import main

X = np.array([[1.0], [3.0]])


def leaf(share=199, classes=("no", "yes")):
    """One leaf: every row gets probability `share` in 1,000 for the second class."""
    return DecisionTreeClassifier().fit(np.zeros((1000, 1)), np.repeat(classes, [1000 - share, share]))


def says(p):
    return lambda Z: (None, np.tile([1 - p, p], (len(Z), 1)))


def check(model, p, limit, positive=None, **more):
    return mc.check_model(model, says(p), X, decide_at=limit, positive=positive, **more)


def test_a_crossed_limit_is_found_although_class_and_tolerance_agree():
    assert mc.check_model(leaf(), says(0.201), X)["all_passed"]
    r = check(leaf(), 0.201, 0.2)
    assert not r["all_passed"] and r["decision"] == {"class": "yes", "limit": 0.2, "changed": {"sample": 2, "random": 1000, "targeted": 0}, "on_the_limit": 0}
    assert r["examples"][0]["decision"] == {"class": "yes", "expected": 0.199, "replacement": 0.201}
    text = mc.to_text(r)
    assert "Your decision (probability of 'yes' at or above 0.2) changed for 1002 rows" in text and "probability of 'yes': 0.199 and 0.201" in text


@pytest.mark.parametrize("p,limit,right", [(0.198, 0.2, True), (0.199, 0.2, True), (0.2, 0.2, False), (0.201, 0.25, True), (0.195, 0.199, False)])
def test_at_or_above_the_limit(p, limit, right):
    assert check(leaf(), p, limit)["all_passed"] == right


def test_rows_on_the_limit_are_a_warning_not_a_change():
    for p in (0.2 - 1e-8, 0.2, float(np.float32(0.2))):
        r = check(leaf(200), p, 0.2)
        assert r["all_passed"] and r["decision"]["on_the_limit"] == 1002
        assert "1002 compared rows lie exactly on your limit" in mc.to_text(r)
    assert not check(leaf(200), 0.195, 0.2)["all_passed"]  # on the limit for one version, clearly below it for the other


def test_the_class_can_be_chosen():
    assert check(leaf(801), 0.799, 0.2, "no")["decision"]["changed"]["sample"] == 2
    assert check(leaf(801), 0.799, 0.2, "yes")["all_passed"]
    numbers = leaf(classes=(0, 1))
    assert check(numbers, 0.201, 0.2)["decision"]["class"] == 1 and check(numbers, 0.201, 0.2, "1")["decision"]["class"] == 1


def test_what_cannot_be_checked_is_refused():
    three = DecisionTreeClassifier(random_state=0).fit([[1.0], [2.0], [3.0]], ["a", "b", "c"])
    with pytest.raises(ValueError, match="more than two classes.*a, b, c"):
        mc.check_model(three, lambda Z: (None, three.predict_proba(Z)), X, decide_at=0.2)
    assert mc.check_model(three, lambda Z: (None, three.predict_proba(Z)), X, decide_at=0.2, positive="b")["all_passed"]
    with pytest.raises(ValueError, match="no class 'maybe'"):
        check(leaf(), 0.2, 0.2, "maybe")
    for limit in (0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="between 0 and 1"):
            check(leaf(), 0.2, limit)
    with pytest.raises(ValueError, match="probabilities"):
        mc.check_model(leaf(), lambda Z: (["no"] * len(Z), None), X, decide_at=0.2)
    with pytest.raises(ValueError, match="--decide-at"):
        mc.check_model(leaf(), says(0.2), X, positive="yes")


def test_a_replacement_that_fails_on_some_rows_is_still_reported():
    def port(Z):
        if (Z > 2).any():
            raise RuntimeError("too large")
        return None, np.tile([0.799, 0.201], (len(Z), 1))

    r = mc.check_model(leaf(), port, X, decide_at=0.2)
    assert r["groups"]["sample"]["changed"] == 2 and r["decision"]["changed"]["sample"] == 1


def test_the_command_saves_the_limit_and_replay_uses_it(tmp_path, capsys):
    joblib.dump(leaf(), tmp_path / "m.joblib")
    np.save(tmp_path / "rows.npy", X)
    for name, p in (("bad", 0.201), ("good", 0.1995)):
        (tmp_path / f"{name}_limit_port.py").write_text(f"import numpy as np\ndef predict_proba(X):\n    return np.tile([1 - {p}, {p}], (len(X), 1))\n", encoding="utf-8")
    call = ["check-model", str(tmp_path / "m.joblib"), "--data", str(tmp_path / "rows.npy"), "--replacement"]
    path, bad, good = tmp_path / "f.json", str(tmp_path / "bad_limit_port.py"), str(tmp_path / "good_limit_port.py")
    assert main([*call, bad]) == 0
    assert main([*call, bad, "--decide-at", "0.2", "--positive-class", "yes", "--save-failures", str(path)]) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["decision"] == {"class": "yes", "limit": 0.2}
    capsys.readouterr()
    assert main(["replay", str(path), "--replacement", bad]) == 1
    assert "probability of 'yes': 0.199 and 0.201" in capsys.readouterr().out
    assert main(["replay", str(path), "--replacement", good, "--model", str(tmp_path / "m.joblib")]) == 0
    with pytest.raises(ValueError, match="probabilities"):
        replay.replay(path, lambda Z: (["no"] * len(Z), None))


def test_the_search_starts_from_rows_near_the_limit():
    rng = np.random.default_rng(0)
    data = rng.integers(0, 200, (600, 4)).astype(float)
    model = RandomForestClassifier(25, random_state=0).fit(data, (data[:, 0] + data[:, 1] + rng.normal(0, 60, 600) > 260).astype(int))

    def float32_limits(Z):  # `<` instead of `<=` in every tree
        return None, model.predict_proba(np.nextafter(Z.astype(np.float32), np.float32(np.inf)))

    plain, aimed = mc.check_model(model, float32_limits, data), mc.check_model(model, float32_limits, data, decide_at=0.3)
    assert plain["groups"]["targeted"]["rows"] == aimed["groups"]["targeted"]["rows"]
    assert aimed["decision"]["changed"]["targeted"] > 0 and "decision" in next(e for e in aimed["examples"] if e["group"] == "targeted")
