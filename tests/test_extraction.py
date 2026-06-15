from app.services.extraction import RuleExtractor

e = RuleExtractor()


def test_extracts_company():
    a = e.extract("Газпром увеличил экспорт газа")
    assert a.company == "Газпром"


def test_extracts_location():
    a = e.extract("Авария на комбинате в Норильске")
    assert a.location == "Норильск"


def test_extracts_industry_oil_and_gas():
    a = e.extract("Добыча нефти и газа выросла, новая скважина дала баррели")
    assert a.industry == "Нефть и газ"


def test_extracts_industry_finance():
    a = e.extract("Банк снизил ставку по ипотеке, выросли вклады и кредиты")
    assert a.industry == "Финансы и банки"


def test_multiword_alias():
    a = e.extract("Норильский никель отчитался о прибыли")
    assert a.company == "Норникель"


def test_unknown_company_is_none():
    a = e.extract("Локальная пекарня открылась на углу")
    assert a.company is None
