"""Check that the benchmark labels literal evidence before model inference."""
import unittest

from evaluate_workspace_rag import checked_evidence, validate_questions
from workspace_rag_holdout import DOCUMENTS, QUESTIONS


class WorkspaceRagRubricTests(unittest.TestCase):
    def test_holdout_references_match_the_frozen_documents(self):
        validate_questions(DOCUMENTS, QUESTIONS)
        for case in QUESTIONS:
            for path, quotes in case['evidence'].items():
                for quote in quotes:
                    with self.subTest(case=case['id'], path=path, quote=quote):
                        self.assertIn(quote, DOCUMENTS[path])

    def test_unanswerable_questions_are_excluded_from_evidence_recall(self):
        self.assertEqual(checked_evidence({'answerable': False, 'evidence': {}}, []), ({}, None))

    def test_a_literal_in_the_wrong_file_does_not_count_as_evidence(self):
        case = {'evidence': {'current.md': ['Ночная проверка запрещена.']}}
        rows = [{'path': 'old.md', 'content': 'Ночная проверка запрещена.'}]
        self.assertEqual(checked_evidence(case, rows), ({'current.md | Ночная проверка запрещена.': False}, False))

    def test_answerable_questions_require_reference_evidence(self):
        with self.assertRaises(ValueError):
            validate_questions({}, [{'id': 'missing-reference', 'evidence': {}}])
