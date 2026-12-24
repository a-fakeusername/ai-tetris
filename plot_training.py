"""Overlay evaluation curves: python plot_training.py logs/ppo logs/a2c logs/dqn."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, default=Path('logs/comparison.png'))
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for run in args.runs:
        records = [json.loads(line) for line in (run / 'evaluation.jsonl').read_text().splitlines() if line]
        for axis, key, title in zip(axes, ('mean_lines', 'mean_pieces', 'mean_reward'),
                                    ('Lines cleared', 'Pieces survived', 'Episode return')):
            points = [row for row in records if key in row]
            axis.plot([row['timesteps'] for row in points], [row[key] for row in points],
                      marker='.', label=run.name)
            axis.set(xlabel='Training decisions', ylabel=title)
            axis.grid(alpha=.3)
            axis.legend()
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(args.output)


if __name__ == '__main__':
    main()
