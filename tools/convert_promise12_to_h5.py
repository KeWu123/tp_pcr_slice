from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk


RAW_ROOT = Path(r"E:\Desktop\SEMI-SEG\data\PROMISE12\extracted\training_data")
OUT_ROOT = Path(r"E:\Desktop\SEMI-SEG\data\PROMISE12_h5")
MIN_TRAIN_LABEL_AREA = 1000
SSL4MIS_COMPATIBLE_TRAIN_ORDER = [
    "Case01",
    "Case28",
    "Case07",
    "Case15",
    "Case00",
    "Case02",
    "Case13",
    "Case19",
    "Case03",
    "Case04",
    "Case16",
    "Case17",
    "Case05",
    "Case06",
    "Case14",
    "Case34",
    "Case08",
    "Case10",
    "Case20",
    "Case35",
    "Case41",
    "Case09",
    "Case11",
    "Case12",
    "Case18",
    "Case21",
    "Case22",
    "Case23",
    "Case24",
    "Case25",
    "Case26",
    "Case27",
    "Case29",
    "Case30",
    "Case31",
    "Case32",
    "Case33",
    "Case36",
    "Case37",
    "Case38",
    "Case39",
    "Case40",
]


def normalize_volume(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    foreground = image[image > 0]
    if foreground.size == 0:
        foreground = image.reshape(-1)
    mean = float(foreground.mean())
    std = float(foreground.std())
    if std < 1e-6:
        std = 1.0
    return ((image - mean) / std).astype(np.float32)


def read_case(case_id: int):
    case = f"Case{case_id:02d}"
    image_path = RAW_ROOT / f"{case}.mhd"
    label_path = RAW_ROOT / f"{case}_segmentation.mhd"
    image = sitk.GetArrayFromImage(sitk.ReadImage(str(image_path)))
    label = sitk.GetArrayFromImage(sitk.ReadImage(str(label_path)))
    image = normalize_volume(image)
    label = (label > 0).astype(np.uint8)
    return case, image, label


def write_h5(path: Path, image: np.ndarray, label: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("image", data=image, compression="gzip")
        handle.create_dataset("label", data=label, compression="gzip")


def main():
    if not RAW_ROOT.exists():
        raise FileNotFoundError(f"Missing raw PROMISE12 folder: {RAW_ROOT}")

    slices_dir = OUT_ROOT / "data" / "slices"
    volumes_dir = OUT_ROOT / "data"
    slices_dir.mkdir(parents=True, exist_ok=True)
    volumes_dir.mkdir(parents=True, exist_ok=True)

    train_cases = SSL4MIS_COMPATIBLE_TRAIN_ORDER
    val_cases = [f"Case{i:02d}" for i in range(42, 46)]
    test_cases = [f"Case{i:02d}" for i in range(46, 50)]

    train_slices = []
    train_list = []
    val_list = []
    test_list = []
    summary = []
    foreground_train_slices = 0

    for case in train_cases + val_cases + test_cases:
        case_id = int(case.replace("Case", ""))
        case, image, label = read_case(case_id)
        write_h5(volumes_dir / f"{case}.h5", image, label)
        summary.append((case, image.shape, int(label.sum())))

        if case in train_cases:
            train_list.append(case)
            for z in range(image.shape[0]):
                if label[z].sum() <= MIN_TRAIN_LABEL_AREA:
                    continue
                slice_name = f"{case}_slice{z:03d}"
                train_slices.append(slice_name)
                foreground_train_slices += 1
                write_h5(slices_dir / f"{slice_name}.h5", image[z], label[z])
        elif case in val_cases:
            val_list.append(case)
        else:
            test_list.append(case)

    (OUT_ROOT / "train_slices.list").write_text("\n".join(train_slices) + "\n", encoding="utf-8")
    (OUT_ROOT / "train.list").write_text("\n".join(train_list) + "\n", encoding="utf-8")
    (OUT_ROOT / "val.list").write_text("\n".join(val_list) + "\n", encoding="utf-8")
    (OUT_ROOT / "test.list").write_text("\n".join(test_list) + "\n", encoding="utf-8")

    with (OUT_ROOT / "conversion_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"source={RAW_ROOT}\n")
        handle.write(f"train_cases={train_list}\n")
        handle.write(f"val_cases={val_list}\n")
        handle.write(f"test_cases={test_list}\n")
        handle.write(f"train_slices={len(train_slices)}\n")
        handle.write(f"foreground_train_slices={foreground_train_slices}\n")
        handle.write(f"min_train_label_area={MIN_TRAIN_LABEL_AREA}\n")
        handle.write("train_order=SSL4MIS-compatible cumulative slice counts\n")
        handle.write("train_slices.list contains only slices whose prostate mask area is above this threshold.\n")
        for case, shape, label_sum in summary:
            handle.write(f"{case}: shape={shape}, label_voxels={label_sum}\n")

    print(f"wrote {OUT_ROOT}")
    print(f"train cases={len(train_list)} val cases={len(val_list)} test cases={len(test_list)}")
    print(f"train slices={len(train_slices)}")


if __name__ == "__main__":
    main()
