"""A matching quote must put the event in the named branch."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'api'))
from branch_evidence import branch_evidence_issue, requested_branches


SOURCE = ('Перед развилкой пилот выбирает маршрут.\n'
          'Первый исход: пилот отключает маяк.\n'
          'Второй исход: пилот чинит антенну.')


class BranchEvidenceTests(unittest.TestCase):
    def test_selected_quote_can_use_its_heading_from_the_same_fragment(self):
        claim = 'Во втором исходе пилот чинит антенну.'
        self.assertIsNone(branch_evidence_issue(claim, 'чинит антенну', [SOURCE]))
        self.assertEqual(branch_evidence_issue(claim, 'чинит антенну', ['пилот чинит антенну.'])['reason'],
                         'missing_branch_quote')

    def test_a_shared_preamble_and_another_branch_cannot_prove_the_missing_branch(self):
        partial = SOURCE.rsplit('\n', 1)[0]
        result = branch_evidence_issue('Во второй концовке пилот выбирает маршрут.', partial, [partial])
        self.assertEqual(result, {'branch': 2, 'reason': 'missing_branch_quote'})

    def test_the_presence_of_both_labels_does_not_authorize_swapping_events(self):
        result = branch_evidence_issue('Во второй концовке пилот отключает маяк.', SOURCE, [SOURCE])
        self.assertEqual(result, {'branch': 2, 'reason': 'event_not_in_branch'})
        result = branch_evidence_issue('Во второй концовке пилот отключает маяк.',
                                       'Второй исход: пилот чинит антенну.', [SOURCE])
        self.assertEqual(result, {'branch': 2, 'reason': 'event_not_in_branch'})

    def test_an_auditor_predicate_from_the_other_branch_does_not_count(self):
        issue = branch_evidence_issue('Во второй концовке пилот чинит антенну.', SOURCE, [SOURCE],
                                      predicate='пилот отключает маяк')
        self.assertEqual(issue, {'branch': 2, 'reason': 'event_not_in_branch'})

    def test_an_inline_branch_label_only_applies_to_its_own_sentence(self):
        source = 'В первой концовке пилот чинит маяк. У механика новая карта.'
        self.assertIsNone(branch_evidence_issue(
            'В первой концовке пилот чинит маяк.', 'пилот чинит маяк', [source]))
        for claim, quote in (
            ('Во второй концовке пилот чинит маяк.', 'пилот чинит маяк'),
            ('В первой концовке у механика новая карта.', 'у механика новая карта'),
        ):
            with self.subTest(claim=claim):
                self.assertEqual(branch_evidence_issue(claim, quote, [source], predicate=quote)['reason'],
                                 'missing_branch_quote')

    def test_inline_mention_cannot_override_a_heading_or_combine_branches(self):
        claim = 'В первой концовке пилот чинит маяк.'
        for source in (
            'Второй исход:\nВ первой концовке пилот чинит маяк.',
            'В первой концовке пилот чинит маяк, а во второй концовке спускается в тоннель.',
        ):
            with self.subTest(source=source):
                self.assertEqual(branch_evidence_issue(claim, 'чинит маяк', [source])['reason'],
                                 'missing_branch_quote')

    def test_both_requested_branches_are_recognized(self):
        self.assertEqual(requested_branches('Что происходит в первой концовке и во второй?'), (1, 2))
        self.assertEqual(requested_branches('Опиши первую и вторую концовки.'), (1, 2))
        self.assertEqual(requested_branches('Опиши обе концовки.'), (1, 2))
