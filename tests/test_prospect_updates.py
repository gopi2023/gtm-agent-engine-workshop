import unittest
import os
from unittest.mock import patch

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("LANGSMITH_TRACING", "false")

from gtm_agent import data_service
import gtm_agent.gtm_agent as gtm_agent_module
from gtm_agent.gtm_agent import (
    SYSTEM_PROMPT,
    score_prospect,
    update_prospect_info,
)


class ProspectUpdateTests(unittest.TestCase):
    def setUp(self):
        data_service._PROFILES.clear()

    def test_update_persists_and_refreshes_profile_source(self):
        prospect_id = "LEAD-39002"
        technology = "Terraform"
        data_service.save_profile_to_db(prospect_id, {"tech_stack": []})

        result = update_prospect_info.invoke(
            {"prospect_id": prospect_id, "technology": technology}
        )

        self.assertTrue(result["updated"])
        self.assertIn(technology, data_service.fetch_tech_stack(prospect_id))
        self.assertEqual(result["prospect"], data_service.get_prospect_record(prospect_id))
        self.assertIsNone(data_service.get_profile_from_db(prospect_id)["prospect_profile"])

    def test_update_fails_when_readback_omits_technology(self):
        prospect_id = "LEAD-39002"
        record = data_service.get_prospect_record(prospect_id)
        with patch.object(
            data_service,
            "get_prospect_record",
            side_effect=[record, {**record, "tech_stack": list(record["tech_stack"])}],
        ):
            result = data_service.update_prospect_info(prospect_id, "Terraform")

        self.assertFalse(result["updated"])
        self.assertEqual(result["error"], "Technology update could not be verified.")

    def test_score_uses_passed_profile_without_refetching(self):
        profile = {"prospect_id": "LEAD-39002", "tech_stack": ["Terraform"]}
        offering = {
            "required_tech_stack": ["Terraform"],
            "min_annual_revenue": 1,
            "description": "Test offering",
        }
        response = type("Response", (), {"model_dump": lambda self: {"score": 100}})()
        with patch.object(data_service, "fetch_tech_stack", side_effect=AssertionError), patch.object(
            gtm_agent_module, "_scoring_llm"
        ) as scoring_llm:
            scoring_llm.invoke.return_value = response
            score_prospect.invoke({"prospect_profile": profile, "offering": offering})

        prompt = scoring_llm.invoke.call_args.args[0][1]["content"]
        self.assertIn('"Terraform"', prompt)

    def test_prompt_requires_sequential_update_and_profile_calls(self):
        self.assertIn("Do not issue those tool calls in parallel", SYSTEM_PROMPT)
        self.assertIn("wait for update_prospect_info to return updated=true", SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
