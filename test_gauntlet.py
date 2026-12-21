import math
import gauntlet

def test_rating_even_score_one_anchor():
    elo, se = gauntlet.rating({2000: [1.0, 0.0] * 50})
    assert abs(elo - 2000) < 1e-6
    assert abs(se - 34.74) < 0.01

def test_rating_two_anchors_averages():
    elo, se = gauntlet.rating({1800: [1.0, 0.0] * 50, 2200: [1.0, 0.0] * 50})
    assert abs(elo - 2000) < 1e-6
    assert abs(se - 24.57) < 0.01

def test_rating_clamps_sweeps():
    elo, se = gauntlet.rating({2000: [1.0] * 10})
    assert math.isfinite(elo) and math.isfinite(se)
    assert abs(elo - gauntlet._perf(1.0, 2000)) < 1e-6

def test_shortfall_counts_missing_games():
    assert gauntlet.shortfall({1800: 10, 2000: 7}, [1800, 2000, 2200], 10) == 13
    assert gauntlet.shortfall({1800: 10}, [1800], 10) == 0

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
