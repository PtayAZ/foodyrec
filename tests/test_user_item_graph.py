"""Graph fixtures are in-memory and never become research interactions."""
import unittest
import hashlib
import json
from pathlib import Path
import tempfile

from foodyrec.graph.user_item import build_graph, audit_graph, propagate
from foodyrec.data.locked import load_locked


def rows(edges):
    return [{'user_id': u, 'item_id': i} for u, i in edges]


class UserItemGraph(unittest.TestCase):
    def test_graph_loader_does_not_require_feature_or_test_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            content = '{"user_id": 0, "item_id": 0}\n'
            (folder / 'train.jsonl').write_text(content, encoding='utf-8')
            manifest = {'artifact_sha256': {'train.jsonl': hashlib.sha256((folder / 'train.jsonl').read_bytes()).hexdigest(),
                                           'metadata_text.jsonl': 'must-not-read', 'test.jsonl': 'must-not-read'}}
            (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            _, _, _, tables = load_locked(12, 'static', ['train.jsonl'], folder)
            self.assertEqual(tables['train.jsonl'], [{'user_id': 0, 'item_id': 0}])
            self.assertFalse((folder / 'metadata_text.jsonl').exists())

    def test_disjoint_node_ids_and_symmetric_normalization(self):
        a = build_graph(rows([(0, 0), (1, 0), (1, 1)]), 2, 2)
        result = audit_graph(a, 2, 2)
        self.assertEqual(result['nodes'], 4)
        self.assertEqual(result['train_edges'], 3)
        self.assertEqual(result['directed_adjacency_entries'], 6)
        self.assertNotIn(0, a[0])
        self.assertAlmostEqual(a[0][2], 2**-.5)

    def test_three_hops_reaches_unseen_item_by_other_user(self):
        a = build_graph(rows([(0, 0), (1, 0), (1, 1)]), 2, 2)
        self.assertAlmostEqual(propagate(a, 0)[3], .25)
        self.assertNotIn(3, a[0])

    def test_disconnected_components_are_reported(self):
        a = build_graph(rows([(0, 0), (1, 1)]), 2, 2)
        self.assertEqual(audit_graph(a, 2, 2)['component_sizes'], [2, 2])

    def test_invalid_train_edges_fail(self):
        for edges in [[(0, 0), (0, 0)], [(0, 2)], [(0, 0)]]:
            with self.assertRaises(ValueError):
                build_graph(rows(edges), 2, 2)

    def test_non_bipartite_graph_fails_audit(self):
        with self.assertRaisesRegex(ValueError, 'Non-bipartite'):
            audit_graph([{1: 1}, {0: 1}, {3: 1}, {2: 1}], 2, 2)


if __name__ == '__main__':
    unittest.main()
