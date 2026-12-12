"""Coverage and literal anchors for compound workspace questions."""

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'api'))
from answer_requirements import question_coverage, question_parts, timeline_evidence_issue, timelines
from evidence_grammar import ambiguous_timing_issue, ambiguous_timing_quotes, quoted_document_issue
from evidence_quantities import distance_evidence_issue, distance_limits


QUESTION = 'Через сколько лет и после какого события происходит действие в заметке? Кратко.'
SOURCE = 'После 3 мировой войны изменились границы.\n\nИстория происходит через 400 лет спустя войны.'


def claim(text, ids=('story',)):
    return SimpleNamespace(text=text, status='SUPPORTED', relevant_to_question=True, source_chunk_ids=ids)


class AnswerRequirementsTests(unittest.TestCase):
    def test_timeline_preserves_ordinal_and_one_literal_span(self):
        source = {'chunk_id': 'story', 'text': SOURCE}
        parts = question_parts(QUESTION)
        self.assertEqual([part.id for part in parts], ['duration', 'event'])
        reading, = timelines([source], 'после')
        self.assertEqual((reading.duration, reading.event), ('400 лет', '3 мировой войны'))
        self.assertIn(reading.quote, SOURCE)
        for answer, complete in (
            ('Действие через 400 лет после Третьей мировой войны.', True),
            ('Действие через 400 лет после Второй мировой войны.', False),
            ('Действие через 400 лет после войны.', False),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(question_coverage(QUESTION, [claim(answer)], [source])['complete'], complete)
        unbound = claim('Действие через 400 лет после Третьей мировой войны.', ids=('other',))
        self.assertFalse(question_coverage(QUESTION, [unbound], [source])['complete'])
        self.assertIsNone(timeline_evidence_issue(QUESTION, unbound.text, SOURCE))
        self.assertEqual(timeline_evidence_issue(QUESTION,
            unbound.text.replace('Третьей', 'Второй'), SOURCE), 'timeline_relation_not_in_quote')

    def test_a_bare_reference_cannot_bridge_rivals_documents_or_conditions(self):
        duration = 'История происходит через 400 лет спустя войны.'
        for sources in (
            [{'chunk_id': 'a', 'text': 'После Второй мировой войны закрыли порт.\n' + SOURCE}],
            [{'chunk_id': 'a', 'text': 'После Третьей мировой войны изменились границы.'},
             {'chunk_id': 'b', 'text': duration}],
            [{'chunk_id': 'a', 'text': SOURCE.replace(duration, 'Если изменятся границы, ' + duration.lower())}],
        ):
            self.assertEqual(timelines(sources, 'после'), ())

    def test_two_explicit_pairs_respect_direction_units_and_row_boundaries(self):
        text = 'Предел бега для 5 км — $\\le 17:00$, для 10 км — ≤ 38:00.'
        limits = distance_limits(text)
        self.assertEqual([(i.meters, i.relation, i.seconds) for i in limits],
                         [(5000, '<=', 1020), (10000, '<=', 2280)])
        self.assertNotEqual(limits, distance_limits(text.replace('≤ 38:00', '≥ 38:00')))
        self.assertEqual(distance_limits('5 км бег —\n10 км бег — ≤ 38:00.'), limits[1:])
        query = 'Какое предельное время для бега на 5 и 10 км? Укажи оба значения и их смысл.'
        coverage = question_coverage(query, [claim(text)], [])
        self.assertEqual(len(coverage['parts']), 3)
        self.assertTrue(coverage['complete'])

    def test_audit_cannot_approve_numbers_from_an_unrelated_literal_span(self):
        text = 'Предел бега для 5 км — ≤ 17:00, для 10 км — ≤ 38:00.'
        quote = '5 км бег — ≤ 17:00\n10 км бег — ≤ 38:00'
        swapped = '5 км бег — ≤ 38:00\n10 км бег — ≤ 17:00'
        self.assertIsNone(distance_evidence_issue(text, quote, quote, ''))
        self.assertEqual(distance_evidence_issue(text, quote, '5 км бег — ≤ 17:00', ''),
                         'numeric_relation_not_in_audit_span')
        self.assertEqual(distance_evidence_issue(text, swapped, swapped, ''), 'numeric_relation_not_in_quote')

    def test_a_named_topic_remains_separate_from_the_ending_label(self):
        question = ('Что герой делает с ножом в первой концовке и где оказывается во второй? '
                    'Что во второй концовке с семьёй? Кратко.')
        first = claim('В первой концовке герой выбрасывает нож.')
        second = claim('Во второй концовке герой оказывается дома.')
        result = question_coverage(question, [first, second], [])
        self.assertEqual([part['id'] for part in result['parts'] if not part['covered']], ['branch_2_семь'])
        restored = claim('В исходе №2 в заметке сказано «оказывается дома, где его семья жива».')
        self.assertTrue(question_coverage(question, [first, restored], [])['complete'])

    def test_direct_quotation_must_come_from_the_specific_citation(self):
        quote = 'Проверь слова самостоятельно. При возможности проведи опыт.'
        sources = [{'chunk_id': 'notes', 'text': quote, 'metadata': {'source': 'Заметки/Советы.md'}}]
        claim = 'В заметке «Советы.md» сказано «Проверь слова самостоятельно».'
        self.assertIsNone(quoted_document_issue(claim, quote, sources))
        self.assertEqual(quoted_document_issue(claim, 'При возможности проведи опыт.', sources),
                         'direct_quote_not_in_citation')

    def test_contradictory_timing_is_not_a_definite_instruction(self):
        question = 'Что сказано о том, когда начинать задачу?'
        literal = 'Не начинай сейчас, но не откладывай задачу. Если не сделаешь сейчас, потеряешь время.'
        # A plain “не начинай сейчас” differs from the direct timing adverb “не сейчас”.
        sources = [{'chunk_id': 'note', 'text': '1. Начинай не сейчас, не откладывай задачу.\n'}]
        self.assertTrue(ambiguous_timing_quotes(question, sources))
        self.assertEqual(ambiguous_timing_issue('В заметке сказано начать прямо сейчас.', question, sources),
                         'ambiguous_start_time')
        self.assertIsNone(ambiguous_timing_issue(
            'В заметке сказано «Начинай не сейчас, не откладывай задачу».', question, sources))
        self.assertFalse(ambiguous_timing_quotes(question, [{'chunk_id': 'note', 'text': literal}]))

    def test_timing_recovery_resubmits_only_a_literal_relevant_passage(self):
        from answer_review import _recheck_timing_companion

        question = 'Что сказано о проверке данных и о том, когда начинать задачу?'
        timing = 'Начинай не сейчас, не откладывай задачу'
        advice = 'Сравни показания разных приборов'
        sources = [{'chunk_id': 'note', 'text': f'{advice}.\n{timing}.'}]
        row = {'guard_rejection': 'example_scope_strengthening', 'source_chunk_ids': ['note'],
               'evidence_quote': advice, 'comparison': {'relevant_to_question': True, 'source_predicate': advice}}
        details = {}
        with patch('answer_review._statements', return_value={'0': {}}), patch('answer_review._audit_claims') as audit:
            recovered = _recheck_timing_companion(None, question, 'note', timing, [row], sources, None, details)
            audit.assert_called_once()
            self.assertEqual(recovered.evidence_quote, advice)
            self.assertEqual(recovered.source_chunk_ids, ['note'])
            self.assertTrue(details['timing_companion_recovery']['adopted'])
        with patch('answer_review._statements', return_value={'0': {}}), patch('answer_review._audit_claims') as audit:
            outside_quote = {**row, 'evidence_quote': timing}
            self.assertIsNone(_recheck_timing_companion(
                None, question, 'note', timing, [outside_quote], sources, None, {}))
            audit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
