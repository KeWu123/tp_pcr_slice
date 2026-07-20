from argparse import ArgumentParser
from pathlib import Path

import h5py


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--source_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--min_label_area", type=int, default=1)
    return parser.parse_args()


def copy_text_file(src: Path, dst: Path):
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def write_slice(path: Path, image, label):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("image", data=image, compression="gzip")
        handle.create_dataset("label", data=label, compression="gzip")


def copy_volume_files(src: Path, dst: Path):
    (dst / "data").mkdir(parents=True, exist_ok=True)
    for volume in (src / "data").glob("Case*.h5"):
        out = dst / "data" / volume.name
        if not out.exists():
            with h5py.File(volume, "r") as src_handle, h5py.File(out, "w") as dst_handle:
                dst_handle.create_dataset("image", data=src_handle["image"][:], compression="gzip")
                dst_handle.create_dataset("label", data=src_handle["label"][:], compression="gzip")


def main():
    args = parse_args()
    src = Path(args.source_root)
    dst = Path(args.output_root)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "data" / "slices").mkdir(parents=True, exist_ok=True)

    for name in ["train.list", "val.list", "test.list"]:
        copy_text_file(src / name, dst / name)
    copy_volume_files(src, dst)

    train_cases = [line.strip() for line in (src / "train.list").read_text(encoding="utf-8").splitlines() if line.strip()]
    train_slices = []
    per_case = []

    for case in train_cases:
        volume_path = src / "data" / f"{case}.h5"
        with h5py.File(volume_path, "r") as handle:
            image = handle["image"][:]
            label = handle["label"][:]

        kept = 0
        foreground = 0
        for z in range(label.shape[0]):
            area = int(label[z].sum())
            if area > 0:
                foreground += 1
            if area < args.min_label_area:
                continue

            slice_name = f"{case}_slice{z:03d}"
            train_slices.append(slice_name)
            kept += 1
            out_slice = dst / "data" / "slices" / f"{slice_name}.h5"
            if not out_slice.exists():
                write_slice(out_slice, image[z], label[z])

        per_case.append((case, label.shape[0], foreground, kept))

    (dst / "train_slices.list").write_text("\n".join(train_slices) + "\n", encoding="utf-8")

    with (dst / "conversion_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"source_root={src}\n")
        handle.write(f"min_label_area={args.min_label_area}\n")
        handle.write(f"train_cases={len(train_cases)}\n")
        handle.write(f"train_slices={len(train_slices)}\n")
        handle.write("case,total_slices,foreground_slices,kept_slices\n")
        for row in per_case:
            handle.write(",".join(str(item) for item in row) + "\n")

    print(f"wrote {dst}")
    print(f"train_cases={len(train_cases)} train_slices={len(train_slices)} min_label_area={args.min_label_area}")


if __name__ == "__main__":
    main()
