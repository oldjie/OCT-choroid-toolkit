import argparse
import csv
from pathlib import Path
import numpy as np
from .annotations import read_annotations
from .imaging import image_files, read_image, write_image, write_csv, overlay
from .measurement import measure

def numbers(value):
    try:
        result = [float(x) for x in value.split(',')]
        if not result or not np.isfinite(result).all():
            raise ValueError()
        return result
    except ValueError:
        raise argparse.ArgumentTypeError('Use comma-separated finite numbers')

def run(args):
    if args.command == 'crop':
        for path in image_files(args.images):
            image = read_image(path, grayscale=False)
            if not 0 < args.split_column < image.shape[1]:
                raise ValueError('Split column must lie inside the image')
            write_image(Path(args.output) / f'{path.stem}_cropped.png', image[:, args.split_column:])
    elif args.command == 'overlay':
        for path in image_files(args.images):
            image = read_image(path)
            curves, width, height = read_annotations(Path(args.labels) / (path.stem + '.json'))
            if (width, height) != (image.shape[1], image.shape[0]):
                raise ValueError('Image and annotation dimensions must match')
            write_image(Path(args.output) / f'{path.stem}_overlay.png', overlay(image, curves))
    elif args.command == 'fovea':
        from .fovea import locate
        rows = []
        for path in image_files(args.images):
            x, y, preview = locate(read_image(path), tuple(args.search_range))
            rows.append(dict(name=path.stem, x=x, y=y))
            write_image(Path(args.output) / f'{path.stem}_fovea.png', preview)
        write_csv(Path(args.output) / 'fovea_points.csv', rows)
    elif args.command == 'measure':
        with Path(args.fovea_csv).open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not {'name', 'x'}.issubset(reader.fieldnames or []):
                raise ValueError('Fovea CSV requires name and x columns')
            rows = []
            for row in reader:
                name = row['name']
                if not name or '/' in name or chr(92) in name or name in ('.', '..'):
                    raise ValueError('CSV name must be a file stem without directory components')
                curves, width, height = read_annotations(Path(args.labels) / (name + '.json'), (args.width, args.height))
                measured = measure(curves, float(row['x']), height, args.scan_height_um,
                                   args.columns, args.offsets_um, args.scan_width_um)
                rows.extend(dict(name=name, **result) for result in measured)
        write_csv(args.output, rows)
    elif args.command == 'infer':
        import torch
        from .inference import load_models, predict
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        models = load_models(args.models, device)
        for path in image_files(args.images):
            image = read_image(path)
            curves = predict(models, image, device, args.min_gap_px)
            write_image(Path(args.output) / f'{path.stem}_overlay.png', overlay(image, curves))
            rows = [dict(x_px=x, bm_y_px=float(curves[0, x]), mid_y_px=float(curves[1, x]),
                         csi_y_px=float(curves[2, x]), choroid_px=float(curves[2, x] - curves[0, x]),
                         large_vessel_px=float(curves[2, x] - curves[1, x])) for x in range(image.shape[1])]
            write_csv(Path(args.output) / f'{path.stem}_curves.csv', rows)
    elif args.command == 'train':
        from .training import train
        train(args)

def main(argv=None):
    parser = argparse.ArgumentParser(prog='oct-choroid', description='Local OCT image and annotation tools')
    commands = parser.add_subparsers(dest='command', required=True)
    for name, help_text in [('crop', 'Extract the right-hand B-scan'), ('overlay', 'Draw Labelme boundary annotations'),
                            ('fovea', 'Locate the fovea with the legacy image heuristic'),
                            ('measure', 'Measure annotated choroidal boundaries'),
                            ('infer', 'Predict boundaries using your own checkpoints'), ('train', 'Train experimental U-Net models')]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument('--output', required=True, help='Output directory, or CSV path for measure')
        if name != 'measure':
            sub.add_argument('--images', required=True, help='Image file or directory')
        if name in ('overlay', 'measure', 'train'):
            sub.add_argument('--labels', required=True, help='Directory of matching Labelme JSON files')
        if name == 'crop':
            sub.add_argument('--split-column', type=int, default=496)
        if name == 'fovea':
            sub.add_argument('--search-range', type=float, nargs=2, default=(0.43, 0.57), metavar=('LEFT', 'RIGHT'))
        if name == 'measure':
            sub.add_argument('--fovea-csv', required=True)
            sub.add_argument('--width', type=int, default=512, help='Fallback width when JSON dimensions are absent')
            sub.add_argument('--height', type=int, default=496, help='Fallback height when JSON dimensions are absent')
            sub.add_argument('--scan-height-um', type=float, default=2000.0)
            sub.add_argument('--scan-width-um', type=float)
            group = sub.add_mutually_exclusive_group()
            group.add_argument('--columns', type=numbers, help='Absolute x pixel columns, comma-separated')
            group.add_argument('--offsets-um', type=numbers, help='Signed offsets from fovea; use --offsets-um=-3000,0,3000')
        if name in ('infer', 'train'):
            sub.add_argument('--device', help='PyTorch device; default: CUDA when available, otherwise CPU')
        if name == 'infer':
            sub.add_argument('--models', nargs='+', required=True)
            sub.add_argument('--min-gap-px', type=float, default=4.0)
        if name == 'train':
            sub.add_argument('--folds', type=int, default=5)
            sub.add_argument('--epochs', type=int, default=60)
            sub.add_argument('--batch-size', type=int, default=4)
            sub.add_argument('--learning-rate', type=float, default=0.001)
            sub.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    try:
        run(args)
    except ModuleNotFoundError as exc:
        if exc.name in ('torch', 'sklearn', 'tqdm'):
            parser.exit(2, 'Optional ML dependencies are missing. Install: pip install ".[ml]"\n')
        raise
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'Error: {exc}\n')
