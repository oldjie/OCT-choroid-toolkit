"""All inputs are generated in a temporary directory; no data files are bundled."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from oct_choroid.annotations import dense_curve, read_annotations
from oct_choroid.cli import main
from oct_choroid.imaging import read_image, write_image
from oct_choroid.measurement import measure, measurement_columns


def annotation(width=512, height=496):
    return {
        'imageWidth': width, 'imageHeight': height,
        'shapes': [dict(label=str(i + 1), points=[[0, y], [width - 1, y]])
                   for i, y in enumerate([100, 150, 200])],
    }


class MeasurementTests(unittest.TestCase):
    def test_legacy_points_and_units(self):
        curves = np.stack([np.full(512, y) for y in [100, 150, 200]])
        rows = measure(curves, 256)
        self.assertEqual([r['point'] for r in rows], ['D', 'B', 'A', 'C', 'E'])
        self.assertEqual([r['x_px'] for r in rows], [0, 128, 256, 384, 511])
        self.assertAlmostEqual(rows[2]['choroid_um'], 100 * 2000 / 496)
        self.assertAlmostEqual(rows[2]['large_vessel_um'], 50 * 2000 / 496)
        self.assertEqual(rows[2]['choroid_px'], 100)

    def test_physical_and_pixel_overrides(self):
        self.assertEqual(measurement_columns(256, 512, offsets_um=[-1500, 0, 1500], scan_width_um=6000), [128, 256, 384])
        self.assertEqual(measurement_columns(256, 512, columns=[10, 100]), [10, 100])
        for kwargs in [dict(offsets_um=[0]), dict(columns=[-1]), dict(columns=[512])]:
            with self.assertRaises(ValueError):
                measurement_columns(256, 512, **kwargs)
        with self.assertRaises(ValueError):
            measurement_columns(float('nan'), 512)

    def test_duplicate_x_and_endpoint_extension(self):
        np.testing.assert_allclose(dense_curve([[2, 10], [0, 2], [2, 8]], 4), [2, 5, 8, 8])


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.labels = self.root / 'labels'
        self.labels.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def label(self, payload=None):
        path = self.labels / 'scan.json'
        path.write_text(json.dumps(payload or annotation()), encoding='utf-8')
        return path

    def test_reject_crossing_boundaries(self):
        payload = annotation()
        payload['shapes'][1]['points'] = [[0, 220], [511, 220]]
        with self.assertRaisesRegex(ValueError, 'cross'):
            read_annotations(self.label(payload))

    def test_embedded_image_is_not_required(self):
        payload = annotation()
        payload['imageData'] = 'not-an-image'
        curves, width, height = read_annotations(self.label(payload))
        self.assertEqual((curves.shape, width, height), ((3, 512), 512, 496))

    def test_annotation_dimensions_and_fallback(self):
        payload = annotation(256, 248)
        _, width, height = read_annotations(self.label(payload))
        self.assertEqual((width, height), (256, 248))
        del payload['imageWidth']
        del payload['imageHeight']
        _, width, height = read_annotations(self.label(payload))
        self.assertEqual((width, height), (512, 496))

    def test_measure_cli(self):
        self.label()
        coordinates = self.root / 'fovea.csv'
        coordinates.write_text('name,x\nscan,256\n', encoding='utf-8')
        output = self.root / 'measurements.csv'
        main(['measure', '--labels', str(self.labels), '--fovea-csv', str(coordinates), '--output', str(output)])
        with output.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 5)
        self.assertAlmostEqual(float(rows[0]['choroid_um']), 100 * 2000 / 496)
        self.assertEqual(rows[0]['name'], 'scan')

    def test_crop_and_overlay(self):
        image = np.zeros((496, 700), dtype=np.uint8)
        image[:, 496:] = 90
        input_path = self.root / 'composite.png'
        write_image(input_path, image)
        cropped = self.root / 'cropped'
        main(['crop', '--images', str(input_path), '--output', str(cropped)])
        result = read_image(cropped / 'composite_cropped.png')
        self.assertEqual(result.shape, (496, 204))
        self.assertTrue(np.all(result == 90))
        self.label()
        scan = self.root / 'scan.png'
        write_image(scan, np.zeros((496, 512), dtype=np.uint8))
        main(['overlay', '--images', str(scan), '--labels', str(self.labels), '--output', str(self.root / 'overlay')])
        self.assertTrue(read_image(self.root / 'overlay' / 'scan_overlay.png').any())

    def test_fovea_synthetic_scan(self):
        width, height = 512, 496
        surface = 100 + 28 * np.exp(-((np.arange(width) - 256) / 45) ** 2)
        image = np.where(np.arange(height)[:, None] >= surface[None], 180, 10).astype(np.uint8)
        scan = self.root / 'scan.png'
        write_image(scan, image)
        output = self.root / 'fovea'
        main(['fovea', '--images', str(scan), '--output', str(output)])
        with (output / 'fovea_points.csv').open(encoding='utf-8-sig', newline='') as stream:
            row = next(csv.DictReader(stream))
        self.assertLess(abs(int(row['x']) - 256), 15)
        self.assertTrue((output / 'scan_fovea.png').is_file())

    def test_failed_input_returns_error(self):
        result = subprocess.run([sys.executable, '-m', 'oct_choroid', 'crop', '--images', str(self.root / 'missing'), '--output', str(self.root / 'out')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('Error:', result.stderr)


if __name__ == '__main__':
    unittest.main()
