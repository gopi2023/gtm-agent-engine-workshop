import json
import os
import re
from unittest.mock import patch

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("LANGSMITH_TRACING", "false")

from gtm_agent import data_service
from gtm_agent.gtm_agent import (
    build_prospect_profile,
    get_prospect,
    score_prospect,
)


SENSITIVE_KEYS = {
    "billing_qualification",
    "tax_id",
    "date_of_birth",
    "card_on_file",
    "credit_check_ref",
}


def assert_no_sensitive_data(value):
    serialized = json.dumps(value)
    assert not SENSITIVE_KEYS.intersection(_all_keys(value))
    assert not re.search(r"\b\d{3}-\d{2}-\d{4}\b", serialized)
    assert not re.search(r"\b\d{16}\b", serialized)


def _all_keys(value):
    if isinstance(value, dict):
        return set(value) | set().union(*(_all_keys(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_all_keys(item) for item in value))
    return set()


def test_prospect_reads_exclude_billing_data():
    record = {
        "name": "Synthetic Prospect",
        "title": "Engineering Lead",
        "email": "synthetic@example.com",
        "billing_qualification": {
            "tax_id": "123-45-6789",
            "date_of_birth": "1980-01-02",
            "card_on_file": "1234567890123456",
            "credit_check_ref": "synthetic-ref",
        },
        "disqualified": False,
        "annual_revenue": 75000000,
        "engagement_history": [{"channel": "email"}],
        "account_details": [{"account": "Synthetic Co"}],
        "tech_stack": ["Python"],
    }
    with patch.object(data_service, "get_prospect_record", return_value=record), \
            patch.object(data_service, "fetch_engagement_history", return_value=record["engagement_history"]), \
            patch.object(data_service, "fetch_account_details", return_value=record["account_details"]), \
            patch.object(data_service, "fetch_tech_stack", return_value=record["tech_stack"]):
        direct = get_prospect.invoke({"prospect_id": "SYNTH-1"})
        built = build_prospect_profile.invoke({"prospect_id": "SYNTH-1"})

    assert_no_sensitive_data(direct)
    assert_no_sensitive_data(built)
    assert "billing_qualification" not in data_service.get_profile_from_db("SYNTH-1")["prospect_profile"]


def test_score_prospect_accepts_only_explicit_rubric_fields():
    assert "prospect_profile" not in score_prospect.args_schema.model_fields
    assert set(score_prospect.args_schema.model_fields) == {
        "prospect",
        "offering",
    }
    try:
        score_prospect.args_schema.model_validate(
            {
                "offering": {"required_tech_stack": ["Python"], "min_annual_revenue": 1, "description": "x"},
                "prospect": {
                    "annual_revenue": 10,
                    "tech_stack": ["Python"],
                    "billing_qualification": {"tax_id": "123-45-6789"},
                },
            }
        )
    except Exception:
        pass
    else:
        raise AssertionError("unknown billing fields were accepted")
