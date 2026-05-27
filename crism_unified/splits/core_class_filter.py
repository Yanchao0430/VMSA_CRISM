from collections import defaultdict
import numpy as np

def compute_global_label_support(scene_records):
    # scene_records: list of dict with raw_labels (1D np array)
    count = defaultdict(int)
    scenes = defaultdict(set)
    for rec in scene_records:
        sid = rec["scene_id"]
        raw = rec["raw_labels"]
        uniq, cnt = np.unique(raw, return_counts=True)
        for u, c in zip(uniq.tolist(), cnt.tolist()):
            if u < 0:
                continue
            count[int(u)] += int(c)
            scenes[int(u)].add(sid)
    out = []
    for lab in sorted(count.keys()):
        out.append({
            "raw_label": int(lab),
            "count": int(count[lab]),
            "n_scenes": int(len(scenes[lab])),
        })
    return out

def select_core_labels(label_support, min_pixels=2000, min_scenes=4, exclude_raw_labels=None):
    exclude_raw_labels = set(exclude_raw_labels or [])
    keep = []
    for item in label_support:
        lab = item["raw_label"]
        if lab in exclude_raw_labels:
            continue
        if item["count"] >= min_pixels and item["n_scenes"] >= min_scenes:
            keep.append(int(lab))
    return sorted(keep)
