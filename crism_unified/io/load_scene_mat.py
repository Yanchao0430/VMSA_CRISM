from pathlib import Path
import numpy as np
import scipy.io as sio

def load_scene_cube(data_path: str, gt_path: str, data_key: str = "data", gt_key: str = "gt"):
    md = sio.loadmat(data_path)
    mg = sio.loadmat(gt_path)
    if data_key not in md:
        keys = [k for k in md.keys() if not k.startswith("__")]
        raise KeyError(f"{data_path} missing key '{data_key}', available={keys}")
    if gt_key not in mg:
        keys = [k for k in mg.keys() if not k.startswith("__")]
        raise KeyError(f"{gt_path} missing key '{gt_key}', available={keys}")
    data = np.array(md[data_key]).squeeze().astype(np.float32)
    gt = np.array(mg[gt_key]).squeeze().astype(np.int32)
    return data, gt

def iter_usable_scenes(manifest_obj, exclude_scenes=None):
    exclude_scenes = set(exclude_scenes or [])
    for item in manifest_obj["usable_scenes"]:
        sid = item["scene_id"]
        if sid in exclude_scenes:
            continue
        yield sid, item["data_path"], item["gt_path"], item.get("info_path")
