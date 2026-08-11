from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from related_works_agent.export import render_matrix_csv
from related_works_agent.project import initialize_project
from related_works_agent.ranking import (
    LLMRankingConfig,
    parse_ranking_response,
    resolve_llm_config,
    run_ranking,
)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class FakeLLMClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        user_message = messages[1]["content"]
        payload_text = user_message.split("Paper metadata JSON:\n", 1)[1].split("\n\nReturn JSON", 1)[0]
        payload = json.loads(payload_text)
        title = payload["title"]
        if title == "Highly Relevant Paper":
            return json.dumps(
                {
                    "relevance_score": 92,
                    "relevance_label": "high",
                    "decision": "include",
                    "confidence": 88,
                    "relevance_reason": "Directly studies market regime switching.",
                    "matched_aspects": ["market regimes", "switching"],
                    "missing_information": [],
                }
            )
        if title == "Maybe Relevant Paper":
            return (
                "```json\n"
                "{"
                "\"relevance_score\": 61,"
                "\"relevance_label\": \"medium\","
                "\"decision\": \"maybe\","
                "\"confidence\": 57,"
                "\"relevance_reason\": \"Mentions regime classification but application fit is unclear.\","
                "\"matched_aspects\": [\"regime classification\"],"
                "\"missing_information\": [\"empirical setting\"]"
                "}\n"
                "```"
            )
        return json.dumps(
            {
                "relevance_score": 8,
                "relevance_label": "irrelevant",
                "decision": "exclude",
                "confidence": 80,
                "relevance_reason": "Not about market regimes.",
                "matched_aspects": [],
                "missing_information": [],
            }
        )


class FailingLLMClient:
    def create_chat_completion(self, **_kwargs: object) -> str:
        raise RuntimeError("provider unavailable")


class Step6RankingTests(unittest.TestCase):
    def test_llm_config_uses_cli_env_project_defaults_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = Path(tmp) / "configured"
            initialize_project(str(project_root))
            (project_root / "project.yaml").write_text(
                "topic: \"Configured\"\n"
                "slug: \"configured\"\n"
                "llm:\n"
                "  provider: deepseek\n"
                "  model: deepseek-chat\n"
                "  base_url: https://api.deepseek.com/v1\n"
                "  api_key_env: DEEPSEEK_API_KEY\n"
                "  temperature: 0.2\n"
                "  max_tokens: 900\n",
                encoding="utf-8",
            )

            from_project = resolve_llm_config(
                project=str(project_root),
                environ={"DEEPSEEK_API_KEY": "project-key"},
            )
            self.assertEqual(from_project.provider, "deepseek")
            self.assertEqual(from_project.model, "deepseek-chat")
            self.assertEqual(from_project.base_url, "https://api.deepseek.com/v1")
            self.assertEqual(from_project.api_key, "project-key")
            self.assertEqual(from_project.api_key_source, "env:DEEPSEEK_API_KEY")
            self.assertEqual(from_project.temperature, 0.2)
            self.assertEqual(from_project.max_tokens, 900)

            from_env = resolve_llm_config(
                project=str(project_root),
                environ={
                    "LLM_MODEL": "env-model",
                    "LLM_BASE_URL": "https://env.example/v1",
                    "LLM_API_KEY_ENV": "ENV_KEY",
                    "ENV_KEY": "env-key",
                },
            )
            self.assertEqual(from_env.model, "env-model")
            self.assertEqual(from_env.base_url, "https://env.example/v1")
            self.assertEqual(from_env.api_key, "env-key")

            from_cli = resolve_llm_config(
                project=str(project_root),
                model="cli-model",
                base_url="https://cli.example/v1",
                api_key="cli-key",
                temperature=0,
                max_tokens=500,
                environ={
                    "LLM_MODEL": "env-model",
                    "LLM_BASE_URL": "https://env.example/v1",
                    "LLM_API_KEY": "env-key",
                },
            )
            self.assertEqual(from_cli.model, "cli-model")
            self.assertEqual(from_cli.base_url, "https://cli.example/v1")
            self.assertEqual(from_cli.api_key, "cli-key")
            self.assertEqual(from_cli.api_key_source, "cli")

    def test_parse_ranking_response_strips_markdown_and_normalizes_fields(self) -> None:
        parsed = parse_ranking_response(
            "```json\n"
            "{\"relevance_score\": 120, \"relevance_label\": \"very high\", "
            "\"decision\": \"yes\", \"confidence\": 82, "
            "\"relevance_reason\": \" Strong fit. \", "
            "\"matched_aspects\": \"regime switching\", "
            "\"missing_information\": null}"
            "\n```"
        )

        self.assertEqual(parsed["relevance_score"], 100)
        self.assertEqual(parsed["relevance_label"], "high")
        self.assertEqual(parsed["decision"], "include")
        self.assertEqual(parsed["confidence"], 82)
        self.assertEqual(parsed["matched_aspects"], ["regime switching"])
        self.assertEqual(parsed["missing_information"], [])

    def test_run_ranking_writes_csv_jsonl_manifest_and_updates_enriched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_csv = root / "enriched" / "related_works_enriched.csv"
            output_csv = root / "exports" / "relevance_ranking.csv"
            write_csv(
                input_csv,
                ["title", "abstract", "doi", "year", "authors", "publisher"],
                [
                    {
                        "title": "Maybe Relevant Paper",
                        "abstract": "A regime classifier with uncertain finance setting.",
                        "doi": "10.1/maybe",
                        "year": "2024",
                        "authors": "Author B",
                        "publisher": "Journal B",
                    },
                    {
                        "title": "Highly Relevant Paper",
                        "abstract": "Direct market regime switching model for financial markets.",
                        "doi": "10.1/high",
                        "year": "2025",
                        "authors": "Author A",
                        "publisher": "Journal A",
                    },
                    {
                        "title": "Irrelevant Paper",
                        "abstract": "Unrelated biology paper.",
                        "doi": "10.1/no",
                        "year": "2022",
                        "authors": "Author C",
                        "publisher": "Journal C",
                    },
                ],
            )
            client = FakeLLMClient()
            config = LLMRankingConfig(
                provider="test",
                model="fake-ranker",
                base_url="https://llm.example/v1",
                api_key="test-key",
                api_key_env="TEST_LLM_KEY",
                api_key_source="cli",
            )

            with redirect_stdout(io.StringIO()):
                result = run_ranking(
                    input_file=input_csv,
                    output_file=output_csv,
                    query_text="market regime switch in financial time series",
                    llm_config=config,
                    update_enriched=True,
                    project="ranking demo",
                    run_timestamp="20260724-010101",
                    client=client,
                )

            self.assertEqual(result.processed_rows, 3)
            self.assertEqual(result.failed_rows, 0)
            self.assertEqual(len(client.calls), 3)

            ranked_rows = read_csv(output_csv)
            self.assertEqual([row["title"] for row in ranked_rows], ["Highly Relevant Paper", "Maybe Relevant Paper", "Irrelevant Paper"])
            self.assertEqual([row["relevance_rank"] for row in ranked_rows], ["1", "2", "3"])
            self.assertEqual(ranked_rows[0]["relevance_score"], "92")
            self.assertEqual(ranked_rows[0]["ranking_model"], "fake-ranker")
            self.assertEqual(ranked_rows[1]["missing_information"], "empirical setting")

            updated_rows = read_csv(input_csv)
            self.assertEqual([row["title"] for row in updated_rows], ["Maybe Relevant Paper", "Highly Relevant Paper", "Irrelevant Paper"])
            self.assertEqual([row["relevance_rank"] for row in updated_rows], ["2", "1", "3"])

            jsonl_records = read_jsonl(root / "exports" / "llm_rank_run_20260724-010101.jsonl")
            self.assertEqual(len(jsonl_records), 3)
            self.assertEqual(jsonl_records[0]["input"]["title"], "Maybe Relevant Paper")
            self.assertNotIn("test-key", json.dumps(jsonl_records, ensure_ascii=False))

            manifest = json.loads((root / "exports" / "rank_run_20260724-010101.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["step"], "Step 6")
            self.assertEqual(manifest["mode"], "llm")
            self.assertEqual(manifest["processed_rows"], 3)
            self.assertEqual(manifest["label_counts"], {"high": 1, "irrelevant": 1, "medium": 1})
            self.assertEqual(manifest["decision_counts"], {"exclude": 1, "include": 1, "maybe": 1})
            self.assertTrue(manifest["llm"]["api_key_present"])
            self.assertNotIn("test-key", json.dumps(manifest, ensure_ascii=False))

    def test_llm_failures_are_recorded_without_aborting_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_csv = root / "enriched.csv"
            output_csv = root / "ranking.csv"
            write_csv(
                input_csv,
                ["title", "abstract"],
                [{"title": "Broken", "abstract": "Needs ranking"}],
            )

            with redirect_stdout(io.StringIO()):
                result = run_ranking(
                    input_file=input_csv,
                    output_file=output_csv,
                    query_text="market regime switch",
                    llm_config=LLMRankingConfig(model="fake", api_key="key"),
                    client=FailingLLMClient(),
                    run_timestamp="20260724-020202",
                )

            self.assertEqual(result.failed_rows, 1)
            rows = read_csv(output_csv)
            self.assertEqual(rows[0]["relevance_score"], "0")
            self.assertEqual(rows[0]["relevance_label"], "irrelevant")
            self.assertEqual(rows[0]["decision"], "exclude")
            self.assertIn("LLM ranking failed", rows[0]["relevance_reason"])

    def test_dry_run_does_not_call_llm_or_write_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_csv = root / "enriched.csv"
            output_csv = root / "ranking.csv"
            write_csv(input_csv, ["title", "abstract"], [{"title": "Paper", "abstract": "Abstract"}])
            client = FakeLLMClient()
            buffer = io.StringIO()

            with redirect_stdout(buffer):
                result = run_ranking(
                    input_file=input_csv,
                    output_file=output_csv,
                    query_text="market regime switch",
                    llm_config=LLMRankingConfig(model="fake"),
                    client=client,
                    dry_run=True,
                    run_timestamp="20260724-030303",
                )

            self.assertTrue(result.dry_run)
            self.assertEqual(client.calls, [])
            self.assertFalse(output_csv.exists())
            self.assertFalse((root / "llm_rank_run_20260724-030303.jsonl").exists())
            self.assertIn("Dry run", buffer.getvalue())

    def test_matrix_export_uses_llm_relevance_fields(self) -> None:
        content = render_matrix_csv(
            [
                {
                    "title": "Ranked Paper",
                    "relevance_rank": "1",
                    "relevance_score": "92",
                    "relevance_label": "high",
                    "decision": "include",
                    "confidence": "88",
                    "matched_aspects": "market regimes",
                    "missing_information": "",
                    "relevance_reason": "Direct fit.",
                }
            ]
        )

        header = content.splitlines()[0].split(",")
        self.assertIn("decision", header)
        self.assertIn("confidence", header)
        self.assertIn("matched_aspects", header)
        self.assertIn("missing_information", header)
        self.assertIn("relevance_reason", header)
        self.assertNotIn("matched_terms", header)
        self.assertNotIn("matched_phrases", header)
        self.assertIn("include", content)


if __name__ == "__main__":
    unittest.main()
