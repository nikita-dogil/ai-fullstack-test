from app.services.sentiment import LexiconSentiment

s = LexiconSentiment()


def test_positive_news_scores_positive():
    r = s.analyze("Газпром резко увеличил прибыль и установил рекорд")
    assert r.score > 0.3
    assert r.label in {"positive", "very_positive"}
    assert r.matched_terms  # explainable


def test_negative_news_scores_negative():
    r = s.analyze("Авария на комбинате привела к утечке и крупным убыткам")
    assert r.score < -0.3
    assert r.label in {"negative", "very_negative"}


def test_neutral_text_is_neutral():
    r = s.analyze("Компания провела ежегодное собрание акционеров в офисе")
    assert r.label == "neutral"
    assert -0.1 <= r.score <= 0.1


def test_negation_flips_polarity():
    positive = s.analyze("прибыль выросла")
    negated = s.analyze("прибыль не выросла")
    assert negated.score < positive.score


def test_intensifier_amplifies_magnitude():
    base = s.analyze("акции упали")
    strong = s.analyze("акции резко упали")
    assert abs(strong.score) >= abs(base.score)


def test_score_is_bounded():
    text = "рост прибыль успех рекорд " * 50
    r = s.analyze(text)
    assert -1.0 <= r.score <= 1.0


def test_postfix_negation():
    """'роста нет' must read non-positive, unlike the bare 'рост'."""
    assert s.analyze("рост продаж").score > 0
    assert s.analyze("роста нет").score < 0


def test_reducing_a_bad_metric_is_positive():
    """Reducing a 'bad' metric is good news ('убыток сократился')."""
    assert s.analyze("чистый убыток сократился").score > 0
    assert s.analyze("долг компании снизился").score > 0


def test_growing_a_bad_metric_is_negative():
    assert s.analyze("убыток вырос").score < 0
    assert s.analyze("штраф увеличился").score < 0


def test_falling_good_metric_is_negative():
    """A flat sum scored 'прибыль упала' ~0; composition makes it negative."""
    assert s.analyze("прибыль упала").score < 0
    assert s.analyze("выручка резко снизилась").score < 0


def test_didnt_fall_is_positive():
    assert s.analyze("прибыль не упала").score > 0


def test_out_of_lexicon_collapse_is_caught():
    assert s.analyze("котировки рухнули после новостей о банкротстве").score < -0.3


def test_genitive_change_noun_composition():
    """'рост убытков' / 'снижение прибыли' compose by the metric after the noun."""
    assert s.analyze("рост убытков ускорился").score < 0
    assert s.analyze("снижение прибыли разочаровало инвесторов").score < 0


def test_negation_does_not_jump_over_content_word():
    """'не исключены проблемы' — "не" binds to "исключены", not "проблемы",
    so the phrase must stay negative (problems are likely), not flip positive."""
    assert s.analyze("Не исключены проблемы с поставками").score < 0


def test_adjacent_negation_still_flips():
    """Guard the fix didn't disable legitimate negation reach."""
    assert s.analyze("прибыль не выросла").score < 0
    assert s.analyze("без убытков").score > 0
    assert s.analyze("резко упали акции").score < -0.3  # intensifier still reaches


def test_legal_regulatory_vocabulary_is_negative():
    """Expanded lexicon must cover forensic/legal news (Часть 1: экономбезопасность)."""
    assert s.analyze("Топ-менеджера арестовали по делу о хищении").score < -0.3
    assert s.analyze("Суд вынес приговор по делу о взятке").score < -0.3
    assert s.analyze("Роскомнадзор оштрафовал оператора за утечку").score < -0.3


def test_new_metric_composition():
    """New metrics compose with direction like the seed ones."""
    assert s.analyze("маржа компании выросла").score > 0
    assert s.analyze("издержки резко выросли").score < 0
    assert s.analyze("себестоимость снизилась").score > 0


def test_multi_metric_clause_binds_correctly():
    """Each verb must bind to its own subject, not the nearest metric token."""
    r = s.analyze("Долг компании снизился, прибыль выросла")
    assert r.score > 0.3  # both clauses are good news
    assert any("долг" in t for t in r.matched_terms)
    assert any("прибыль" in t for t in r.matched_terms)
