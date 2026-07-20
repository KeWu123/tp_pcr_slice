from argparse import ArgumentParser
from pathlib import Path

import h5py


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--source_root", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--labeled_cases", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.source_root)
    train_cases = root.joinpath("train.list").read_text(encoding="utf-8").splitlines()
    samples = []
    labeled_samples = 0
    unlabeled_samples = 0

    for case_index, case_name in enumerate(train_cases):
        with h5py.File(root / "data" / f"{case_name}.h5", "r") as handle:
            labels = handle["label"]
            for slice_index in range(labels.shape[0]):
                if case_index < args.labeled_cases and labels[slice_index].sum() <= 0:
                    continue
                samples.append(f"{case_name}_slice{slice_index:03d}")
                if case_index < args.labeled_cases:
                    labeled_samples += 1
                else:
                    unlabeled_samples += 1

    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(samples) + "\n", encoding="utf-8")
    print(
        f"wrote {output_file} total={len(samples)} "
        f"labeled={labeled_samples} unlabeled={unlabeled_samples}"
    )


if __name__ == "__main__":
    main()
