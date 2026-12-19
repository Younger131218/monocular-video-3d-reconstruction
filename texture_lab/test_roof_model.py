import tempfile
import unittest
from pathlib import Path

import numpy as np

from roof_model import refine, run
from surfaces import cross_z, edge_counts


class RoofModelTests(unittest.TestCase):
    def test_profile_cannot_run_on_unrelated_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'Model'
            source.mkdir()
            obj = source / 'roof.obj'
            obj.write_bytes(b'# another scene')
            out = Path(tmp) / 'result'
            with self.assertRaisesRegex(ValueError, 'specific'):
                run(source, out)
            self.assertFalse(out.exists())
            self.assertEqual(obj.read_bytes(), b'# another scene')

    def test_subdivision_shares_edges_and_preserves_winding(self):
        corners = np.array([[0., 0.], [.1, 0.], [.1, .1], [0., .1]])
        faces = np.array([[0, 1, 2], [2, 3, 0]])
        points, triangles, rim = refine(corners, faces)
        np.testing.assert_array_equal(points[:rim], corners)
        self.assertGreater(len(triangles), len(faces))
        edges, _, counts = edge_counts(triangles, len(points))
        self.assertEqual(len(edges), 4)
        self.assertEqual(counts.max(), 2)
        a, b, c = points[triangles].transpose(1, 0, 2)
        areas = cross_z(b-a, c-a)/2
        self.assertTrue((areas > 0).all())
        self.assertAlmostEqual(areas.sum(), .01)


if __name__ == '__main__':
    unittest.main()
