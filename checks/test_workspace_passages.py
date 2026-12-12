"""Portable checks for literal passages and independent search channels."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'api'))
from workspace_context import file_passages
from workspace_retrieval import fuse_passages, workspace_passages


class WorkspacePassageTests(unittest.TestCase):
    def test_branch_followup_fills_only_missing_ranges_in_an_already_matched_document(self):
        from workspace_retrieval import supplement_branches

        first = 'Первый исход: пилот отключает маяк.\n'
        second = 'Второй исход: пилот чинит антенну.'
        story = first + 'Вступление.\n' * 40 + second + '\nПервый исход: другой замысел.'
        base = [{'path': 'История.md', 'content': first, 'source_range': [0, len(first)],
                 'coverage': {}, 'found_by': ['workspace_lexical']}]
        question = 'Что пилот делает в первой концовке и во второй концовке?'
        selections = supplement_branches(question, base, lambda path: story, len(first) + len(second))
        self.assertEqual([row['content'] for row in selections], [first, second])
        start, stop = selections[-1]['source_range']
        self.assertEqual(story[start:stop], second)
        self.assertEqual(supplement_branches(question, base, lambda path: story, len(first)), base)
    def test_following_condition_survives_the_old_window_boundary(self):
        fact = 'Порог проекта — 27 кг; для ночной смены порог не применяется.'
        source = 'x' * 221 + ' ' + fact + '\n' + 'фон ' * 300
        rows = file_passages('Какой порог проекта?', 'protocol.md', source, 240)
        self.assertIn(fact, rows[0]['content'])
        start, end = rows[0]['source_range']
        self.assertEqual(source[start:end], rows[0]['content'])
        self.assertLessEqual(end - start, 240)

    def test_agreement_is_bound_to_overlap_and_distinct_files_get_space(self):
        def passage(path, start, content, channel):
            return {'path':path, 'source_range':[start, start + len(content)], 'content':content,
                    'coverage':{}, 'found_by':[channel]}

        first = passage('A.md', 0, 'Код допуска — OLD.', 'workspace_lexical')
        distant = passage('A.md', 320, 'Код допуска — TEST.', 'workspace_semantic')
        updated = passage('B.md', 0, 'Действующий код — NEW.', 'workspace_lexical')
        graph = passage('A.md', 0, 'Код допуска — OLD.', 'semantic_graph')
        selected = fuse_passages([first, updated], [distant], [graph], max_characters=80, limit=3)
        self.assertEqual([row['path'] for row in selected], ['A.md', 'B.md', 'A.md'])
        self.assertEqual(selected[0]['found_by'], ['workspace_lexical', 'semantic_graph'])
        self.assertEqual(selected[-1]['found_by'], ['workspace_semantic'])

    def test_unmatched_embedding_text_cannot_supply_a_stale_quote(self):
        rows = file_passages('Какой код?', 'source.md', 'Код проекта — NEW.', 45,
                             preferred_text='Код проекта — OLD.', anchor_only=True)
        self.assertEqual(rows, [])

    def test_indexed_passage_uses_its_own_offset_for_repeated_text(self):
        anchor = 'Открытие допускается в дневную смену.'
        content = f'{anchor}\n' + 'фон\n' * 300 + f'{anchor}\nТолько с пропуском.'
        start = content.rindex(anchor)
        rows = workspace_passages('Когда допускается открытие?', [{'path': 'policy.md',
            'passages': [(2, start, start + len(anchor))]}], [], [], lambda _: content, max_characters=360)

        left, right = rows[0]['source_range']
        self.assertEqual(left, start)
        self.assertEqual(rows[0]['content'], content[left:right])
        self.assertIn('Только с пропуском.', rows[0]['content'])

    def test_strong_lexical_passage_survives_boosted_neighbour_from_same_file(self):
        intro = 'Герой долго искал семью на снегу.'
        row_text = 'В руинах мини-пазл предлагает искать записки и фотографии.'
        story = f'{intro}\n' + 'фон ' * 500 + f'\n{row_text}'
        start = story.index(row_text)
        files = {'story.md': story, **{f'other-{i}.md': 'История семьи.' for i in range(5)}}
        ranked = [{'path': 'story.md', 'passages': [(4, start, len(story)), (2, 0, len(intro))]},
                  *({'path': path} for path in files if path != 'story.md')]
        semantic = [{'path': 'story.md', 'content': intro}]

        rows = workspace_passages('Что искать в руинах мини-пазла?', ranked, semantic, [],
                                  files.__getitem__, max_characters=360)

        self.assertIn(row_text, rows[0]['content'])
        self.assertEqual(rows[0]['found_by'], ['workspace_lexical'])
        self.assertLessEqual(sum(len(row['content']) for row in rows), 360)

    def test_lexical_anchor_does_not_replace_another_selected_file(self):
        direct = {'path': 'A.md', 'content': 'Резерв отключён.', 'source_range': [0, 16],
                  'coverage': {}, 'found_by': ['workspace_lexical']}
        other = {'path': 'B.md', 'content': 'Резерв включён.', 'source_range': [0, 15],
                 'coverage': {}, 'found_by': ['workspace_lexical']}
        selected = fuse_passages([direct, other], [{**other, 'found_by': ['workspace_semantic']}], [],
                                 max_characters=30, limit=1, lexical_anchor=1)
        self.assertEqual([row['path'] for row in selected], ['B.md'])


if __name__ == '__main__':
    unittest.main()
