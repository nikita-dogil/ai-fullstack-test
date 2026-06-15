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
