"""Portable name-choice policy checks, without numpy/ONNX or private data."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'api'))
from file_name_matching import (osa_distance, match_names, decide, NameCandidate,
                                normalize, spelling_similarity)


class NamePolicyTests(unittest.TestCase):
    def test_edits_include_adjacent_transposition(self):
        for left, right, expected in [('abcd', 'abdc', 1), ('abc', 'abc', 0),
                                       ('', 'test', 4), ('test', '', 4), ('cat', 'cart', 1)]:
            self.assertEqual(osa_distance(left, right), expected)
            self.assertEqual(osa_distance(right, left), expected)

    def test_normalization_and_word_order(self):
        self.assertEqual(normalize('ОТЧЁТ — отдел'), 'отчет отдел')
        self.assertEqual(normalize('ОТЧЁТ___отдел'), 'отчет отдел')
        self.assertEqual(spelling_similarity('регламент командировок', 'командировок регламент'), 1)

    def test_single_high_spelling_match_is_selected(self):
        result = match_names('Регламнет командировок.md', ['Регламент командировок.md', 'План.md'])
        self.assertEqual(result.status, 'selected')
        self.assertEqual(result.candidates[0].path, 'Регламент командировок.md')

    def test_multiword_title_fragment_requires_uniqueness(self):
        paths = ['Инструкция настройки принтера.md', 'Политика паролей.md']
        self.assertEqual(match_names('инструкция настройки', paths).status, 'selected')
        paths.append('Инструкция настройки сервиса.md')
        self.assertEqual(match_names('инструкция настройки', paths).status, 'ambiguous')
        self.assertEqual(match_names('инструкция', paths).status, 'missing')

    def test_two_high_matches_always_ask_even_with_clear_first(self):
        choice = decide([NameCandidate('a', .99), NameCandidate('b', .81)], .8, .88, 'lexical')
        self.assertEqual(choice.status, 'ambiguous')
        self.assertEqual(len(choice.candidates), 2)

    def test_close_runner_up_and_medium_match_need_confirmation(self):
        choice = decide([NameCandidate('a', .86), NameCandidate('b', .81)], .82, .86, 'semantic')
        self.assertEqual(choice.status, 'ambiguous')
        self.assertEqual(len(choice.candidates), 2)
        choice = decide([NameCandidate('a', .85), NameCandidate('b', .2)], .8, .88, 'lexical')
        self.assertEqual(choice.status, 'ambiguous')

    def test_low_argmax_is_not_a_match_even_with_one_candidate(self):
        self.assertEqual(match_names('Рецепты марсианской выпечки', ['Политика паролей.md']).status, 'missing')
        self.assertEqual(decide([NameCandidate('only', .79)], .8, .88, 'lexical').status, 'missing')

    def test_numbers_extensions_and_parent_paths_are_not_corrected(self):
        for label, paths in [('Отчет 2026.md', ['Отчет 2025.md']),
                             ('Регламент командировок.pdf', ['Регламент командировок.md']),
                             ('Другой/Регламнет командировок.md', ['Архив/Регламент командировок.md'])]:
            self.assertEqual(match_names(label, paths).status, 'missing')
        self.assertEqual(match_names('Архив/Регламнет командировок.md',
            ['Архив/Регламент командировок.md']).status, 'selected')

    def test_semantic_choice_is_bounded_and_requires_margin(self):
        paths = ['Регламент командировок.md', 'Политика паролей.md']
        for values, expected in [([.91, .5], 'selected'), ([.91, .83], 'ambiguous'),
                                 ([.83, .2], 'ambiguous'), ([.81, .1], 'missing')]:
            result = match_names('правила служебных поездок', paths, lambda text, names: values)
            self.assertEqual(result.status, expected)

    def test_semantic_cannot_override_literal_extension_or_number(self):
        def forbidden(*args):
            self.fail('No semantic relaxation of a literal filename')
        result = match_names('Инструкция кактусов.md', ['Политика паролей.md'], forbidden)
        self.assertEqual(result.status, 'missing')
        self.assertEqual(match_names('Отчет 2026', ['Отчет 2025.md'], forbidden).status, 'missing')

    def test_incomplete_semantic_list_is_not_truncated_to_a_winner(self):
        calls = []
        paths = [f'тема {chr(0x410+i)}.md' for i in range(129)]
        result = match_names('совсем другое описание', paths, lambda *args: calls.append(args))
        self.assertTrue(result.limited)
        self.assertEqual(calls, [])

    def test_invalid_transport_scores_do_not_select(self):
        for values in ([float('nan')], [float('inf')], ['.99'], []):
            result = match_names('совсем другое описание', ['Политика паролей.md'], lambda *args: values)
            self.assertEqual(result.status, 'missing')

    def test_no_traversal_or_absolute_paths(self):
        for label in ('../Политика.md', '/Политика.md', 'C:/Политика.md'):
            self.assertEqual(match_names(label, ['Политика.md']).status, 'missing')


if __name__ == '__main__':
    unittest.main()
