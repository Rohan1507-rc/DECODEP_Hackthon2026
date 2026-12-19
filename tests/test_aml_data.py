"""Regression tests for data validation and pattern label integrity."""

import pandas as pd
import pytest

from aml import aml_data


def _valid_raw_row(**overrides):
    row = {
        "Timestamp": "2022/09/01 00:06",
        "From Bank": "0012",
        "Account": "800737690",
        "To Bank": "0020",
        "Account.1": "80011F990",
        "Amount Received": 100.25,
        "Receiving Currency": "Euro",
        "Amount Paid": 100.25,
        "Payment Currency": "Euro",
        "Payment Format": "ACH",
        "Is Laundering": 1,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_missing_source_account_raises():
    with pytest.raises(ValueError, match="Account"):
        aml_data.load_aml_frame(_valid_raw_row(Account=None))


def test_missing_destination_account_raises():
    with pytest.raises(ValueError, match="Account.1"):
        aml_data.load_aml_frame(_valid_raw_row(**{"Account.1": "  "}))


def test_missing_timestamp_raises():
    with pytest.raises(ValueError, match="Timestamp"):
        aml_data.load_aml_frame(_valid_raw_row(Timestamp="not-a-timestamp"))


def test_missing_amount_raises():
    with pytest.raises(ValueError, match="Amount Paid"):
        aml_data.load_aml_frame(_valid_raw_row(**{"Amount Paid": None}))


def test_negative_or_invalid_amount_raises():
    with pytest.raises(ValueError, match="Amount Paid"):
        aml_data.load_aml_frame(_valid_raw_row(**{"Amount Paid": -5.0}))
    with pytest.raises(ValueError, match="Amount Received"):
        aml_data.load_aml_frame(_valid_raw_row(**{"Amount Received": "abc"}))


def test_missing_currency_raises():
    with pytest.raises(ValueError, match="Payment Currency"):
        aml_data.load_aml_frame(_valid_raw_row(**{"Payment Currency": None}))
    with pytest.raises(ValueError, match="Receiving Currency"):
        aml_data.load_aml_frame(_valid_raw_row(**{"Receiving Currency": ""}))


def test_invalid_bank_identifier_raises():
    with pytest.raises(ValueError, match="bank identifier"):
        aml_data.load_aml_frame(_valid_raw_row(**{"From Bank": "12$bad"}))


def test_repeated_legitimate_transactions_are_preserved():
    r1 = _valid_raw_row(**{"Is Laundering": 0})
    r2 = _valid_raw_row(**{"Is Laundering": 0})
    df = aml_data.load_aml_frame(pd.concat([r1, r2], ignore_index=True))
    assert len(df) == 2


def test_duplicate_and_conflicting_pattern_annotations(tmp_path):
    text = (
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT: example\n"
        "2022/09/01 00:06,0012,800737690,0020,80011F990,100.255,Euro,100.255,Euro,ACH,1\n"
        "2022/09/01 00:06,0012,800737690,0020,80011F990,100.255,Euro,100.255,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - FAN-OUT\n"
        "BEGIN LAUNDERING ATTEMPT - CYCLE: example\n"
        "2022/09/01 00:06,0012,800737690,0020,80011F990,100.255,Euro,100.255,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - CYCLE\n"
    )
    pf = tmp_path / "patterns.txt"
    pf.write_text(text, encoding="utf-8")
    pats = aml_data.load_patterns(pf)
    df = aml_data.load_aml_frame(
        _valid_raw_row(**{"Amount Paid": 100.255, "Amount Received": 100.255})
    )
    out = aml_data.attach_patterns(df, pats)
    # Exact 3-decimal precision matches without mutating financial amount
    assert out.loc[0, "amount"] == 100.255
    # Conflicting distinct labels are preserved rather than silently dropped
    assert out.loc[0, "pattern"] == "cycle|fan_out"
    assert bool(out.loc[0, "pattern_conflict"]) is True


def test_pattern_precision_mismatch_does_not_falsely_collide(tmp_path):
    text = (
        "BEGIN LAUNDERING ATTEMPT - FAN-IN: example\n"
        "2022/09/01 00:06,0012,800737690,0020,80011F990,100.254,Euro,100.254,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - FAN-IN\n"
    )
    pf = tmp_path / "patterns.txt"
    pf.write_text(text, encoding="utf-8")
    pats = aml_data.load_patterns(pf)
    df = aml_data.load_aml_frame(
        _valid_raw_row(**{"Amount Paid": 100.25, "Amount Received": 100.25})
    )
    out = aml_data.attach_patterns(df, pats)
    assert out.loc[0, "pattern"] == ""
    assert bool(out.loc[0, "pattern_conflict"]) is False


def test_duplicate_identical_pattern_annotation_is_not_conflict(tmp_path):
    text = (
        "BEGIN LAUNDERING ATTEMPT - FAN-IN: example\n"
        "2022/09/01 00:06,0012,800737690,0020,80011F990,100.25,Euro,100.25,Euro,ACH,1\n"
        "2022/09/01 00:06,0012,800737690,0020,80011F990,100.25,Euro,100.25,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - FAN-IN\n"
    )
    pf = tmp_path / "patterns.txt"
    pf.write_text(text, encoding="utf-8")
    pats = aml_data.load_patterns(pf)
    df = aml_data.load_aml_frame(_valid_raw_row())
    out = aml_data.attach_patterns(df, pats)
    assert out.loc[0, "pattern"] == "fan_in"
    assert bool(out.loc[0, "pattern_conflict"]) is False


def test_amount_match_key_normalises_negative_zero():
    assert aml_data._amount_match_key(-0.0) == "0"
    assert aml_data._amount_match_key("0.00") == "0"


def test_attach_patterns_rejects_existing_pattern_column(tmp_path):
    pats = pd.DataFrame(columns=[
        "ts", "from_account", "to_account", "amount",
        "payment_currency", "amount_key", "pattern",
    ])
    df = aml_data.load_aml_frame(_valid_raw_row(Pattern="fan_in"))
    with pytest.raises(ValueError, match="already exists"):
        aml_data.attach_patterns(df, pats)
