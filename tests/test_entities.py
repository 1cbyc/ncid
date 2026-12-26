from ncid.entities import extract_entities


def test_extract_nigerian_commerce_entities() -> None:
    text = "Abeg drop your aza for OPay, I want two cartons of 10kg rice delivered to Lekki Phase 1 for 18k on order 4812."
    ents = extract_entities(text)
    assert any(a["amount_ngn"] == 18000 for a in ents["amounts"])
    assert any(q["value"] == 2 and "carton" in q["unit"] for q in ents["quantities"])
    assert "Lekki Phase 1" in ents["locations"]
    assert "OPay" in ents["payment_channels"]
    assert "aza" in ents["payment_channels"]
    assert "order 4812" in ents["order_refs"]
    assert "10kg" in ents["variants"]


def test_extract_naira_symbol_and_abbreviations() -> None:
    ents = extract_entities("Can I pay ₦25,000 via POS at VI for size 42?")
    assert ents["amounts"][0]["amount_ngn"] == 25000
    assert "VI" in ents["locations"]
    assert "POS" in ents["payment_channels"]
    assert "size 42" in ents["variants"]
