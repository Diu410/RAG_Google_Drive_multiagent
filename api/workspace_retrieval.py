"""Rank fusion without comparing lexical counts with embedding distances."""
from __future__ import annotations


def fuse_files(lexical: list[dict], semantic: list[dict], limit: int = 3) -> list[dict]:
    candidates = {}
    for channel, rows in (('lexical', lexical), ('semantic', semantic)):
        seen = set()
        for row in rows:
            path = row['path']
            if path in seen:
                continue
            seen.add(path)
            rank = len(seen)
            candidate = candidates.setdefault(path, {**row, 'score': 0.0, 'found_by': [], '_ranks': {}})
            candidate['score'] += 1 / (60 + rank)
            candidate['_ranks'][channel] = rank
            methods = row.get('found_by') or [f'workspace_{channel}']
            candidate['found_by'] = list(dict.fromkeys(candidate['found_by'] + methods))
            if channel == 'semantic':
                candidate['preferred_text'] = row['content']
    ranked = sorted(candidates.values(), key=lambda item: (
        -item['score'], min(item['_ranks'].values()), item['_ranks'].get('semantic', float('inf')), item['path']))
    return [{key: value for key, value in item.items() if key != '_ranks'} for item in ranked[:limit]]


def fuse_passages(lexical, semantic, graph, *, max_characters, limit=6, lexical_anchor=None, trace=None):
    """Fuse overlapping literal spans and give distinct files first use of the budget."""
    candidates = {}
    reserved = None
    for channel, rows in (('lexical', lexical), ('semantic', semantic), ('graph', graph)):
        for rank, row in enumerate(rows, start=1):
            path = row['path']
            start, end = row['source_range']
            if trace is not None:
                trace.setdefault('channels', []).append({'channel': channel, 'rank': rank, 'path': path,
                                                          'range': [start, end], 'found_by': row['found_by']})
            if start >= end:
                continue
            path_candidates = candidates.setdefault(path, [])
            matching = next((candidate for candidate in path_candidates
                if 2 * max(0, min(end, candidate['source_range'][1]) - max(start, candidate['source_range'][0]))
                >= min(end - start, len(candidate['content']))), None)
            if matching is None:
                matching = {**row, 'found_by': [], 'ranks': {}}
                path_candidates.append(matching)
            elif start <= matching['source_range'][0] and end >= matching['source_range'][1]:
                matching.update({key: row[key] for key in ('content', 'source_range', 'coverage', 'chunk_id')
                                 if key in row})
            matching['ranks'].setdefault(channel, rank)
            if channel == 'lexical' and rank == lexical_anchor:
                reserved = matching
            matching['found_by'] = list(dict.fromkeys([*matching['found_by'], *row['found_by']]))
            for key in ('graph_path', 'graph_anchor'):
                if row.get(key):
                    matching[key] = row[key]

    ranked = [candidate for group in candidates.values() for candidate in group]
    for candidate in ranked:
        candidate['score'] = sum(1 / (60 + rank) for rank in candidate['ranks'].values())
    ranked.sort(key=lambda candidate: (-candidate['score'], min(candidate['ranks'].values()),
                                       candidate['path'].casefold(), candidate['source_range'][0]))
    distinct, repeats, seen = [], [], set()
    for candidate in ranked:
        path = candidate['path']
        (repeats if path in seen else distinct).append(candidate)
        seen.add(path)
    selected, remaining = [], max_characters
    for candidate in distinct + repeats:
        if len(selected) >= limit:
            break
        size = len(candidate['content'])
        if 0 < size <= remaining:
            selected.append(candidate)
            remaining -= size
    # A strong direct excerpt can reclaim its own file's slot from an
    # overlapping-channel neighbour without pushing out other selected files.
    if reserved is not None and all(row is not reserved for row in selected):
        for index, row in enumerate(selected):
            if (row['path'] == reserved['path'] and 'graph' not in row['ranks']
                    and len(reserved['content']) <= remaining + len(row['content'])):
                selected[index] = reserved
                break
    if trace is not None:
        admitted = {id(row) for row in selected}
        trace['fusion'] = [{'path': row['path'], 'range': row['source_range'], 'ranks': row['ranks'],
                            'reason': 'selected' if id(row) in admitted else 'rank_or_budget'} for row in ranked]
    return [{key: value for key, value in row.items() if key != 'ranks'} for row in selected]


def workspace_passages(question, lexical, semantic, graph, read, *, max_characters, trace=None):
    """Select passages across three bounded channels from the same literal text."""
    from pathlib import Path
    from workspace_context import _terms, file_passages

    width = max(1, min(1600, max_characters // 3))
    anchors = {}
    lexical_rows = []
    for row in lexical[:12]:
        path = row['path']
        content = read(path)
        postings = row.get('passages', [])
        if postings:
            for _, start, end in postings:
                if 0 <= start < end <= len(content):
                    lexical_rows.extend(file_passages(question, path, content, width,
                        preferred_text=content[start:end], preferred_start=start, anchor_only=True,
                        found_by='workspace_lexical'))
        else:
            lexical_rows.extend(file_passages(question, path, content, width, found_by='workspace_lexical'))

    def anchored(rows, channel):
        for row in rows:
            path, anchor = row['path'], row['content']
            key = path, anchor
            if key not in anchors:
                anchors[key] = file_passages(question, path, read(path), width,
                                             preferred_text=anchor, anchor_only=True)
            for passage in anchors[key]:
                # Graph chunk IDs identify edges, while the returned evidence
                # has its own literal range and current file revision.
                yield {**passage, 'found_by': [channel],
                       **{name: row[name] for name in ('graph_path', 'graph_anchor') if name in row}}

    wanted = _terms(question)
    lexical_anchor = next((rank for rank, row in enumerate(lexical_rows, start=1)
        if len((wanted - _terms(Path(row['path']).name)) & _terms(row['content'])) >= 2), None)
    selected = fuse_passages(lexical_rows, anchored(semantic, 'workspace_semantic'),
                             anchored(graph, 'semantic_graph'), max_characters=max_characters,
                             lexical_anchor=lexical_anchor if semantic or graph else None, trace=trace)
    return supplement_branches(question, selected, read, max_characters)


def supplement_branches(question, selected, read, budget):
    """Use spare room for the missing numbered outcomes of an already matched story."""
    from branch_evidence import literal_branch_ranges, requested_branches
    from workspace_context import _safe_ranges

    requested = set(requested_branches(question))
    remaining = budget - sum(len(row['content']) for row in selected)
    if len(requested) < 2 or remaining <= 0:
        return selected
    candidates = []
    for path in dict.fromkeys(row['path'] for row in selected):
        rows = [row for row in selected if row['path'] == path]
        ranges = [tuple(row['source_range']) for row in rows]
        content = read(path)
        series = []
        for section in literal_branch_ranges(content):
            if not series or section[0] <= series[-1][-1][0] or section[1] - series[-1][-1][2] > 1600:
                series.append([])
            series[-1].append(section)
        for group in series:
            sections = [section for section in group if section[0] in requested]
            if ({number for number, _, _ in sections} == requested
                    and any(left <= start < right for _, start, _ in sections for left, right in ranges)):
                candidates.append((rows[0], content, ranges, sections))
    if len(candidates) != 1:
        return selected
    first, content, ranges, sections = candidates[0]
    missing = sorted(sections, key=lambda section: any(left <= section[1] < right for left, right in ranges))
    additions = []
    for _, start, end in missing:
        if not (0 < end - start <= min(remaining, 1600)) or any(left <= start and end <= right for left, right in ranges):
            continue
        if _safe_ranges(content, [(start, end)]) != [(start, end)]:
            continue
        additions.append({**first, 'content': content[start:end], 'source_range': [start, end],
                          'found_by': ['workspace_branch'], 'score': 0.0,
                          'chunk_id': f'workspace:{first["path"]}:{start}:{end}',
                          'coverage': {**first['coverage'], 'selection': 'numbered_branch'}})
        for key in ('graph_path', 'graph_anchor'):
            additions[-1].pop(key, None)
        remaining -= end - start
        if len(additions) == 2:
            break
    return [*selected, *additions]
