"""Tests for zerostylo v0.3.0 features: TrackB_SL (173d), typography stats, and relative-contrast spikes."""

import numpy as np

import zerostylo


def test_ai_distill_sl_173d_shape_and_finite():
    names = zerostylo.ai_distill_sl_feature_names()
    assert len(names) == 173
    assert len(set(names)) == 173

    texts = [
        (
            "Vendar pa je treba poudariti, da je takšen pristop zgolj delno uspešen. "
            "Čeprav se na prvi pogled zdi, da rešuje osnovni problem, v praksi pogosto odpove, "
            "saj ne upošteva širšega družbenega konteksta. Sicer pa so raziskave pokazale, "
            "da je pri analizah nujno ohraniti kritično distanco in preveriti vse vire. "
            "Zato ostaja vprašanje odprto tudi za prihodnje študije, ki naj bi pojasnile razlike. "
            "Pri tem pač ne gre zanemariti vpliva vsakdanjega jezika na strokovno izražanje."
        ),
        "",
    ]
    mat = zerostylo.extract_ai_distill_sl_batch(texts)
    assert mat.shape == (2, 173)
    assert mat.dtype == np.float32
    assert np.all(np.isfinite(mat))
    assert float(np.sum(np.abs(mat[0]))) > 0.0
    assert float(np.sum(np.abs(mat[1]))) == 0.0


def test_typography_stats_batch():
    names = zerostylo.typography_stat_names()
    assert len(names) == 8
    idx = {n: i for i, n in enumerate(names)}

    sloppy = "predlagal,da clovek v drzavi tezko caka ,ker je vse slabo!! zakaj??"
    clean = "Predlagal je, da človek v državi težko čaka, ker je vse jasno. Zakaj?"
    urls = "Cena je 3,5 EUR ob 12:30. Vir: https://example.com/a,b?c=1."

    mat = zerostylo.extract_typography_stats_batch([sloppy, clean, urls, ""])
    assert mat.shape == (4, 8)
    assert mat.dtype == np.float32
    assert np.all(np.isfinite(mat))

    # Sloppy text triggers missing space, space before punct, multi-punct, and caron drop
    assert mat[0, idx["missing_space_after_punct_rate"]] > 0.2
    assert mat[0, idx["space_before_punct_rate"]] > 0.1
    assert mat[0, idx["multi_punct_rate"]] > 0.0
    assert mat[0, idx["sl_diacritic_drop_rate"]] > 0.9

    # Clean text has zero spacing/caron errors and 100% sentence caps
    assert mat[1, idx["missing_space_after_punct_rate"]] == 0.0
    assert mat[1, idx["space_before_punct_rate"]] == 0.0
    assert mat[1, idx["multi_punct_rate"]] == 0.0
    assert mat[1, idx["cap_sent_start_rate"]] == 1.0
    assert mat[1, idx["sl_diacritic_drop_rate"]] == 0.0

    # Decimals/times/URLs are ignored
    assert mat[2, idx["missing_space_after_punct_rate"]] == 0.0
    assert mat[2, idx["space_before_punct_rate"]] == 0.0


def test_flag_relative_contrast_spikes():
    # Window 2 spikes sharply above doc median (0.045) while staying below hard_threshold (0.70)
    res = zerostylo.flag_relative_contrast_spikes([0.03, 0.04, 0.32, 0.05])
    assert np.isclose(res["doc_median"], 0.045)
    assert res["spike_indices"] == [2]
    assert bool(res["flags"][2]) is True
    assert not any(res["flags"][[0, 1, 3]])

    # Fewer than min_windows disables flagging
    short = zerostylo.flag_relative_contrast_spikes([0.02, 0.40])
    assert short["spike_indices"] == []

    # Already above hard_threshold is NOT a relative-contrast warning
    hard = zerostylo.flag_relative_contrast_spikes([0.02, 0.03, 0.85, 0.04])
    assert hard["spike_indices"] == []

    # Flat human baseline produces zero spikes
    flat = zerostylo.flag_relative_contrast_spikes([0.04, 0.06, 0.08, 0.05, 0.07])
    assert flat["spike_indices"] == []
