"""The registered analysis on synthetic runs with a known best phase."""
import numpy as np
import pytest

from reframe.steer.analysis import CAN8, CONDITIONS, LABEL, MAIN, budgets, confirmation, grasps, index, mixed, offsets, relabel, second_policy, sensitivity, summary
from reframe.steer.phases import PHASES

BEST = dict(can_success=1, can_fast=1, can_precise=2, square_success=0, square_fast=0)
REPS, N = (1, 2, 3, 4, 5), 400


def record(ckpt, objective, method, seed, rate, rng, online=False):
    y = (np.arange(N) < rate * N).astype(float)
    y = rng.permutation(y)
    ev = dict(steps=[0] * N, objective=y.tolist(), success=y.tolist(), length=[150] * N, final_phase=[0] * N, goal_dist=[0.01] * N, path=[1.0] * N)
    tr = dict(steps=[100, 200], objective=[rate, rate], success=[1, 1], length=[100, 100], final_phase=[3, 3]) if online else {}
    return dict(ckpt=ckpt, objective=objective, method=method, seed=seed, eval=ev, eval_phase=[[10, 10, 5, 5]] * N, kl=[1, 1, 1, 1], train=tr, budget=200, source_episodes=1200, updates=0 if method == "frozen" else 1)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    main, scores, online = [], {}, []
    for (c, o) in CONDITIONS:
        l = LABEL[c, o]
        scores[l] = {}
        for r in REPS:
            if o == "success":
                main.append(record(c, o, "frozen", r, 0.4, rng))
            gain = np.where(np.arange(4) == BEST[l], 0.3, 0.0) + 0.01 * r
            main += [record(c, o, p, r, 0.4 + g, rng) for p, g in zip(PHASES, gain)] + [record(c, o, "everywhere", r, 0.6, rng)]
            wrong = np.roll(gain, 1)
            scores[l][str(r)] = dict(steering=dict(score=gain.tolist()), main=dict(share=wrong.tolist()), time=[.25] * 4, response=gain.tolist(), failure=wrong.tolist(), divergence=wrong.tolist())
            if (c, o) in MAIN:
                online += [record(c, o, m, r, 0.8, rng, True) for m in ("selected", "everywhere")]
    return main, scores, online


def test_primary_analyses_recover_the_known_effect(data):
    S = summary(*data)
    P = S["prediction"]
    assert P["rules"]["score"]["advantage"]["mean"] == pytest.approx(0.3, abs=0.01) and P["rules"]["score"]["best"] == 1
    assert P["rules"]["share"]["advantage"]["mean"] == pytest.approx(-0.1, abs=0.01)
    assert P["rules"]["hindsight"]["advantage"]["mean"] == pytest.approx(0.3, abs=0.01)
    assert P["rules"]["share"]["score_minus"]["mean"] == pytest.approx(0.3, abs=0.01) and P["rules"]["score"]["score_minus"]["mean"] == 0
    assert P["picks"]["score"]["can_precise"] == ["transport"] * 5
    assert P["any_phase_gain"]["mean"] == pytest.approx(0.075 + 0.03, abs=0.01)
    assert S["trials"]["score"]["mean"] > S["trials"]["100"]["mean"] - 0.03 and S["trials"]["100"]["mean"] > S["trials"]["5"]["mean"]
    assert S["additivity"]["can_success"]["sum"]["mean"] == pytest.approx(0.42, abs=0.02) and S["additivity"]["can_success"]["everywhere"]["mean"] == pytest.approx(0.2, abs=0.01)
    assert S["cells"]["can_success"]["selected"]["decisions_success"]["place"]["mean"] == 5
    d = S["against"]["can_success"]["everywhere"]
    assert d["mean"] == pytest.approx(0.13, abs=0.01) and d["wins"] == 5 and d["p"] == pytest.approx(2 / 32)
    assert S["online"]["can_success"]["improvement"]["everywhere"]["mean"] == pytest.approx(0.2, abs=0.01)


def test_frozen_episodes_are_judged_under_every_objective():
    r = dict(ckpt="can_dppo_e5000", eval=dict(success=[1, 1, 1, 0], length=[150, 250, 150, 300], goal_dist=[0.01, 0.02, 0.1, 0.0]))
    assert relabel(r, "success").tolist() == [1, 1, 1, 0]
    assert relabel(r, "fast").tolist() == [1, 0, 1, 0]
    assert relabel(r, "precise").tolist() == [1, 1, 0, 0]


def test_follow_up_compares_composed_actors_on_new_replicates(data):
    _, scores, _ = data
    rng, reps = np.random.default_rng(2), (6, 7, 8, 9, 10, 11)
    scores = {l: {str(r): scores[l]["1"] for r in reps} for l in scores}
    runs = [record(c, "success", "frozen", r, 0.4, rng) for c in {c for c, _ in CONDITIONS} for r in reps]
    for (c, o) in CONDITIONS:             # only the selected phase was trained as long as the actor for all phases
        runs += [record(c, o, m, r, x, rng) for r in reps for m, x in ((f"{PHASES[BEST[LABEL[c, o]]]}_x4", 0.5), ("everywhere_x4", 0.45))]
    extra = dict(confirm={LABEL[k]: dict(composed={str(r): [1] * 13 + [0] * 7 for r in reps}) for k in CONDITIONS})
    d = confirmation(runs, extra, scores)
    assert d["replicates"] == list(reps) and d["picks"]["can_precise"] == ["transport"] * 6
    assert {m: round(c["mean"], 6) for m, c in d["overall"].items()} == dict(composed_everywhere=0.2, composed_selected=0.15, selected_everywhere=0.05, composed_frozen=0.25)
    assert d["overall"]["composed_selected"]["p"] == 2 / 64 and d["against"]["square_fast"]["composed_everywhere"]["wins"] == 6


def test_update_budgets_are_compared_at_equal_totals(data):
    main, scores, _ = data
    rng = np.random.default_rng(3)
    more = [record(c, o, m, r, x, rng) for c, o in MAIN for r in REPS
            for m, x in (("everywhere_quarter", 0.3), ("everywhere_x4", 0.8), (f"{PHASES[BEST[LABEL[c, o]]]}_x4", 0.7), ("dsrl_style", 0.5), ("dsrl_style_x4", 0.6))]
    more += [record(c, o, f"{p}_x4", r, 0.4, rng) for c, o in MAIN for r in REPS for p in PHASES if p != PHASES[BEST[LABEL[c, o]]]]
    ones = lambda k: {str(r): [1] * k + [0] * (10 - k) for r in REPS}
    extra = dict(mixed={LABEL[k]: dict(selected_quarter=ones(4), composed=ones(9)) for k in MAIN})       # composed_quarter is missing
    picks = {LABEL[k]: [PHASES[BEST[LABEL[k]]]] * 5 for k in CONDITIONS}
    d = budgets(index(main + more), extra, picks, REPS)["square_success"]
    rate = {m: {n: round(v["mean"], 2) for n, v in x.items()} for m, x in d["rate"].items()}
    assert rate["everywhere"] == {"2500": 0.3, "10000": 0.6, "40000": 0.8} and rate["composed"] == {"40000": 0.9} and rate["dsrl_style"] == {"10000": 0.5, "40000": 0.6}
    assert d["minus_everywhere"]["selected"]["40000"]["mean"] == pytest.approx(-0.1) and d["minus_everywhere"]["selected"]["2500"]["mean"] == pytest.approx(0.1)
    assert d["more"]["everywhere"]["mean"] == pytest.approx(0.2) and "composed" not in d["more"] and d["advantage"]["mean"] == pytest.approx(0.3)


def test_robustness_analyses(data):
    main, scores, _ = data
    rng = np.random.default_rng(1)
    S = summary(*data)
    ones = lambda rate, n: {str(r): (np.arange(n) < rate * n).astype(int).tolist() for r in REPS}
    extra = dict(offset={"can_success": {m: {"0.01": ones(x, 100)} for m, x in dict(frozen=0.3, everywhere=0.4, grasp=0.5).items()}},
                 mixed={"can_success": dict(composed=ones(0.7, 200))})
    d = offsets(index(main), extra, S["prediction"]["picks"]["score"], REPS)["can_success"]
    assert d["episodes"] == 100 and d["gain"]["selected"]["0.01"]["mean"] == pytest.approx(0.2)
    assert d["selected_minus_everywhere"]["0.01"]["mean"] == pytest.approx(0.1)
    assert mixed(index(main), extra, S["cells"], REPS)["can_success"]["composed"]["minus"]["everywhere"]["mean"] == pytest.approx(0.1)
    alt = {l: {r: dict(d, first_episodes={"100": dict(steering=np.roll(d["steering"]["score"], int(r) == 1).tolist())}, rule={}) for r, d in v.items()} for l, v in scores.items()}
    assert sensitivity(alt, CONDITIONS, REPS)["mean"]["first_episodes"]["100"] == pytest.approx(0.8)
    more = [record(CAN8, "success", "frozen", r, 0.7, rng) for r in REPS]
    more += [record(CAN8, "precise", m, r, x, rng) for r in REPS for m, x in dict(everywhere=0.8, reach=0.7, grasp=0.9, transport=0.7, place=0.7).items()]
    d = second_policy(index(more), {"can8_precise": scores["can_fast"]}, REPS)
    assert d["against"]["everywhere"]["mean"] == pytest.approx(0.1) and d["prediction"]["rules"]["score"]["advantage"]["mean"] == pytest.approx(0.2)


def test_closing_points():
    point = lambda x, z: [[x, 0.0, z]] * 9 + [None]
    fifth = dict(centre=[0.01, 0.02, 0.03, 0.04, 0.05], success=[0.9, 0.7, 0.5, 0.3, 0.1], lifted=[1, 1, 0.8, 0.6, 0.5])
    one = dict(source=dict(height=fifth, along=fifth), methods={m: dict(point=point(x, z), lifted=[1] * 9 + [0], success=[1] * 10)
                                                               for m, x, z in (("frozen", 0.03, 0.04), ("everywhere", 0.05, 0.02), ("grasp", 0.06, 0.01))})
    d = grasps(dict(can={str(r): one for r in REPS}, square={str(r): one for r in REPS}), dict(can_success=["grasp"] * 5, square_success=["grasp"] * 5), REPS)
    c, s = d["can_success"]["methods"], d["square_success"]["methods"]
    assert c["frozen"]["mean"]["mean"] == pytest.approx(0.04) and c["selected"]["mean"]["mean"] == pytest.approx(0.01)
    assert s["frozen"]["mean"]["mean"] == pytest.approx(0.03) and s["selected"]["closed"]["mean"] == pytest.approx(0.9)
    assert [round(x["mean"], 2) for x in d["can_success"]["source"]["success"]] == fifth["success"]
