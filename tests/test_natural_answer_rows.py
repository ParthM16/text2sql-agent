import ast
import os
import re
import unittest
from unittest.mock import MagicMock, patch

from src.agent.nodes import AgentNodes
from src.agent.workflow import TextToSQLAgent


def _extract_rows_block(prompt: str) -> str:
    marker = "The database returned the following JSON rows:\n"
    start = prompt.index(marker) + len(marker)
    # Strip leading indentation on the single-line list repr
    rest = prompt[start:]
    line = rest.splitlines()[0].strip()
    return line


def _make_agent(exec_side_effect):
    db = MagicMock()
    db.mode = "sqlserver"
    db.get_knowledge_structured.return_value = {
        "tables": {
            "transactions": {
                "description": "",
                "primary_keys": [],
                "foreign_keys": [],
                "columns": {"id": {"type": "int", "description": "", "is_pk": False, "is_fk": False}},
            }
        },
        "relationships": [],
    }
    db.get_table_catalog.return_value = "Table: transactions"
    db.get_pruned_schema_string.return_value = "Table: transactions\n  Columns: [id (int)]"
    db.execute_query.side_effect = exec_side_effect

    vs = MagicMock()
    vs.few_shot_index.ntotal = 1
    vs.retrieve_few_shots.return_value = []
    vs.match_attribute.return_value = None

    captured = {}

    def fake_generate(prompt: str):
        captured["prompt"] = prompt
        return "fake answer", {"prompt_tokens": 10, "response_tokens": 5, "total_tokens": 15}

    with patch("src.agent.nodes.AgentNodes.__init__", return_value=None):
        agent = TextToSQLAgent(db_helper=db, vector_store=vs, llm_provider="gemini-3.5-flash-lite")

    nodes = MagicMock()
    nodes.model_name = "gemini-3.5-flash-lite"
    nodes.table_selection.return_value = ("transactions", {})
    nodes.sql_generation.return_value = ("SELECT id FROM transactions", {})
    nodes.sql_correction.return_value = ("SELECT id FROM transactions", {})
    # Bind the real natural_answer implementation with fake _generate
    real_nodes = AgentNodes.__new__(AgentNodes)
    real_nodes._generate = fake_generate
    nodes.natural_answer = real_nodes.natural_answer
    agent.nodes = nodes
    return agent, captured


class TestNaturalAnswerRows(unittest.TestCase):
    def setUp(self):
        self.env_patch = patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key-for-test"}, clear=False)
        self.env_patch.start()
        self.persist_patch = patch("src.agent.workflow.PersistentMetrics.append_query")
        self.persist_patch.start()
        self.thread_patch = patch("src.agent.workflow.threading.Thread")
        self.thread_patch.start()

    def tearDown(self):
        self.thread_patch.stop()
        self.persist_patch.stop()
        self.env_patch.stop()

    def test_12_rows_all_in_order(self):
        rows = [{"month": i, "label": f"M{i:02d}", "val": i * 100} for i in range(1, 13)]
        agent, captured = _make_agent([(rows, None)])
        ans, logs, cfg, df = agent.run("list 12 months")
        self.assertEqual(ans, "fake answer")
        prompt = captured["prompt"]
        parsed = ast.literal_eval(_extract_rows_block(prompt))
        self.assertEqual(parsed, rows)
        self.assertIn("12 of 12 rows (this is the full result)", prompt)
        self.assertNotIn("PARTIAL RESULT RULES", prompt)

    def test_38_rows_all_in_order(self):
        rows = [{"customer_id": i, "name": f"Customer_{i:02d}", "val": i * 10} for i in range(1, 39)]
        agent, captured = _make_agent([(rows, None)])
        ans, logs, cfg, df = agent.run("list 38 customers")
        self.assertEqual(ans, "fake answer")
        prompt = captured["prompt"]
        parsed = ast.literal_eval(_extract_rows_block(prompt))
        self.assertEqual(parsed, rows)
        self.assertIn("38 of 38 rows (this is the full result)", prompt)
        self.assertNotIn("PARTIAL RESULT RULES", prompt)

    def test_200_rows_first_50_only(self):
        rows = [{"row_id": i, "val": i} for i in range(1, 201)]
        agent, captured = _make_agent([(rows, None)])
        ans, logs, cfg, df = agent.run("list 200 items")
        self.assertEqual(ans, "fake answer")
        prompt = captured["prompt"]
        parsed = ast.literal_eval(_extract_rows_block(prompt))
        self.assertEqual(parsed, rows[:50])
        self.assertIn("showing the first 50 of 200 rows", prompt)
        self.assertIn("Never say that missing items have no data.", prompt)
        self.assertIn("Never work out totals, averages, highest, or lowest from the partial rows.", prompt)

    def test_50_very_long_rows_whole_row_truncation(self):
        rows = [{"row_id": i, "payload": "x" * 500} for i in range(1, 51)]
        agent, captured = _make_agent([(rows, None)])
        ans, logs, cfg, df = agent.run("list 50 long records")
        self.assertEqual(ans, "fake answer")
        prompt = captured["prompt"]
        raw_block = _extract_rows_block(prompt)
        self.assertLessEqual(len(raw_block), 15000)
        parsed = ast.literal_eval(raw_block)
        self.assertGreater(len(parsed), 0)
        self.assertLess(len(parsed), 50)
        self.assertEqual(parsed, rows[: len(parsed)])
        m = re.search(r"showing the first (\d+) of (\d+) rows", prompt)
        self.assertIsNotNone(m)
        self.assertEqual(int(m.group(1)), len(parsed))
        self.assertEqual(int(m.group(2)), 50)
        self.assertIn("Never say that missing items have no data.", prompt)
        self.assertIn("Never work out totals, averages, highest, or lowest from the partial rows.", prompt)

    def test_12_rows_after_one_corrected_sql_error_no_crash(self):
        rows = [{"month": i, "val": i * 50} for i in range(1, 13)]
        agent, captured = _make_agent([
            (None, "Invalid column name 'bad_col'."),
            (rows, None),
        ])
        ans, logs, cfg, df = agent.run("list 12 months")
        self.assertEqual(ans, "fake answer")
        agent.nodes.sql_correction.assert_called_once()
        prompt = captured["prompt"]
        parsed = ast.literal_eval(_extract_rows_block(prompt))
        self.assertEqual(parsed, rows)
        self.assertIn("12 of 12 rows (this is the full result)", prompt)


if __name__ == "__main__":
    unittest.main()
