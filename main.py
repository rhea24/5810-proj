"""Rule-based baseline.

    python main.py --iteration 0 single --image staff.png --output out.mid [--gt-semantic staff.semantic]
    python main.py --iteration 0 batch --primus-dir data/primus --num-samples 1000
"""

import argparse
import os
import sys
import time
from pathlib import Path

from src.pipeline import run_pipeline
from src.evaluate import evaluate_single, parse_semantic_encoding, compute_ser


def process_single(args):
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)

    print(f"Processing: {args.image}")
    print(f"Iteration: {args.iteration}")

    result = run_pipeline(
        args.image, args.output,
        iteration=args.iteration,
        tempo=args.tempo,
    )

    print(f"  Staves detected: {result['num_staves']}")
    print(f"  Symbols found: {result['num_symbols']}")
    print(f"  Notes output: {result['num_notes']}")
    print(f"  Clef: {result['clef']}")
    print(f"  MIDI written to: {result['midi_path']}")

    if args.gt_semantic or args.gt_midi:
        pred_notes = [
            {'pitch': n['midi_note'], 'duration': n['duration']}
            for n in result['notes']
        ]
        metrics = evaluate_single(
            pred_notes,
            gt_midi_path=args.gt_midi,
            gt_semantic_path=args.gt_semantic,
        )
        print("\n  Evaluation:")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"    {k}: {v:.1f}%")
            else:
                print(f"    {k}: {v}")

    return result


def batch_evaluate(args):
    primus_dir = Path(args.primus_dir)
    if not primus_dir.exists():
        print(f"Error: PrIMuS directory not found: {primus_dir}")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    incipit_dirs = []
    package_dirs = sorted([
        d for d in primus_dir.iterdir()
        if d.is_dir() and d.name.startswith('package_')
    ])
    if package_dirs:
        for pkg in package_dirs:
            incipit_dirs.extend(sorted([
                d for d in pkg.iterdir()
                if d.is_dir() and not d.name.startswith('.')
            ]))
    else:
        incipit_dirs = sorted([
            d for d in primus_dir.iterdir()
            if d.is_dir() and not d.name.startswith('.')
        ])

    if args.split_file:
        import json
        with open(args.split_file) as f:
            wanted = json.load(f)[args.split]
        by_name = {d.name: d for d in incipit_dirs}
        incipit_dirs = [by_name[n] for n in wanted if n in by_name]
    if args.num_samples > 0:
        incipit_dirs = incipit_dirs[:args.num_samples]

    print(f"Evaluating {len(incipit_dirs)} incipits with Iteration {args.iteration}")
    print("=" * 60)

    all_metrics = []
    errors = 0
    start_time = time.time()

    for idx, inc_dir in enumerate(incipit_dirs):
        name = inc_dir.name
        png_path = inc_dir / f"{name}.png"
        semantic_path = inc_dir / f"{name}.semantic"

        if not png_path.exists():
            pngs = list(inc_dir.glob("*.png"))
            if pngs:
                png_path = pngs[0]
            else:
                errors += 1
                continue

        if not semantic_path.exists():
            semantics = list(inc_dir.glob("*.semantic"))
            if semantics:
                semantic_path = semantics[0]
            else:
                errors += 1
                continue

        midi_out = output_dir / f"{name}.mid"

        try:
            result = run_pipeline(
                str(png_path), str(midi_out),
                iteration=args.iteration,
            )

            pred_notes = [
                {'pitch': n['midi_note'], 'duration': n['duration']}
                for n in result['notes']
            ]

            metrics = evaluate_single(
                pred_notes,
                gt_semantic_path=str(semantic_path),
            )

            with open(semantic_path, 'r') as f:
                gt_symbols = parse_semantic_encoding(f.read())
            pred_symbols = _notes_to_symbols(result['notes'])
            metrics['SER'] = compute_ser(pred_symbols, gt_symbols) * 100

            all_metrics.append(metrics)

        except Exception as e:
            errors += 1
            if args.verbose:
                print(f"  Error on {name}: {e}")

        if (idx + 1) % 50 == 0 or idx == len(incipit_dirs) - 1:
            elapsed = time.time() - start_time
            print(f"  [{idx+1}/{len(incipit_dirs)}] "
                  f"({elapsed:.1f}s, {errors} errors)")

    if all_metrics:
        avg = {}
        for key in ['PA', 'RA', 'NLA', 'SER']:
            values = [m[key] for m in all_metrics if key in m]
            if values:
                avg[key] = sum(values) / len(values)

        print("\n" + "=" * 60)
        print(f"RESULTS — Iteration {args.iteration}")
        print(f"  Samples evaluated: {len(all_metrics)}")
        print(f"  Errors: {errors}")
        print(f"  Pitch Accuracy (PA):      {avg.get('PA', 0):.1f}%")
        print(f"  Rhythm Accuracy (RA):     {avg.get('RA', 0):.1f}%")
        print(f"  Note-Level Accuracy (NLA): {avg.get('NLA', 0):.1f}%")
        print(f"  Symbol Error Rate (SER):  {avg.get('SER', 0):.1f}%")

        results_file = output_dir / f"results_iter{args.iteration}.json"
        with open(results_file, 'w') as f:
            json.dump({
                'iteration': args.iteration,
                'num_samples': len(all_metrics),
                'num_errors': errors,
                'averages': avg,
                'per_sample': all_metrics,
            }, f, indent=2)
        print(f"\n  Detailed results saved to: {results_file}")
    else:
        print("No samples successfully evaluated.")


def _notes_to_symbols(notes):
    midi_to_note_name = {}
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    for midi_num in range(128):
        octave = (midi_num // 12) - 1
        name = note_names[midi_num % 12]
        midi_to_note_name[midi_num] = f"{name}{octave}"

    dur_names = {
        4.0: 'whole', 2.0: 'half', 1.0: 'quarter',
        0.5: 'eighth', 0.25: 'sixteenth',
        6.0: 'whole.', 3.0: 'half.', 1.5: 'quarter.',
        0.75: 'eighth.',
    }

    symbols = []
    for n in notes:
        pitch = midi_to_note_name.get(n.get('midi_note', 60), 'C4')
        dur = dur_names.get(n.get('duration', 1.0), 'quarter')
        symbols.append(f"note-{pitch}_{dur}")
    return symbols


def main():
    parser = argparse.ArgumentParser(description='OMR Pipeline')
    parser.add_argument('--iteration', type=int, default=0,
                        help='Pipeline iteration to use (0=baseline, 1, ...)')
    parser.add_argument('--tempo', type=int, default=120,
                        help='MIDI tempo in BPM')
    parser.add_argument('--verbose', action='store_true')

    sub = parser.add_subparsers(dest='mode')

    single = sub.add_parser('single', help='Process a single image')
    single.add_argument('--image', required=True, help='Input image path')
    single.add_argument('--output', required=True, help='Output MIDI path')
    single.add_argument('--gt-semantic', help='Ground truth semantic file')
    single.add_argument('--gt-midi', help='Ground truth MIDI file')

    batch = sub.add_parser('batch', help='Batch evaluate on PrIMuS')
    batch.add_argument('--primus-dir', required=True, help='PrIMuS dataset directory')
    batch.add_argument('--output-dir', default='output/eval',
                       help='Directory for evaluation outputs')
    batch.add_argument('--split-file', default='',
                       help='data/primus_split.json: evaluate the ids of --split, in that order (held-out benchmark)')
    batch.add_argument('--split', default='test')
    batch.add_argument('--num-samples', type=int, default=100,
                       help='Number of samples to evaluate (0=all)')

    args = parser.parse_args()

    if args.mode == 'single':
        process_single(args)
    elif args.mode == 'batch':
        batch_evaluate(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
