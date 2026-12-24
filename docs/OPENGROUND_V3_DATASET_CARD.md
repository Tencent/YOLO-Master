---
license: cc-by-4.0
task_categories:
  - object-detection
  - zero-shot-object-detection
language:
  - en
tags:
  - open-vocabulary-detection
  - yolo
  - webdataset
  - soft-labels
  - hierarchical-ontology
---

# OpenGround-v3

**OpenGround-v3** is a large-scale, sharded, **two-tier soft-weighted** open-vocabulary object detection dataset designed for real-time open-world detectors (**`YOLOOP` / `YOLO-Master-Loop`**).

> **Zero-Shot Evaluation Purity**: Constructed strictly from OpenImages / Objects365 / GoldG / V3Det / EgoObjects open-world training sources and OpenImages-mined visual phrases (`raw_florence2`). **Zero** annotations or directed vocabulary lists from `COCO`, `LVIS`, `PACO`, or `RefCOCO/+/g` validation/test sets are used.

---

## Key Dataset Statistics

| Property | Value |
|---|---|
| Total images | **2,920,520** |
| Sequential `.tar` shards (`2,048 imgs/shard`) | **1,427 shards** (`0` missing, **678.8 GiB** total) |
| Images with 6-column two-tier soft labels | **2,325,644** (`79.6%`) |
| Legacy pure human-GT 5-column images | **594,876** (`20.4%`, default weight `1.0`) |
| Total bounding boxes | **48,492,182** |
| Human GT boxes (`weight = 1.0`) | **21,658,138** |
| Teacher-verified & WBF-refined pseudo-boxes (`weight ∈ [0.70, 0.85]`) | **7,603,251** (mean `0.8435`) |
| Recovered dropped pseudo-boxes (`weight ∈ [0.20, 0.45]`) | **10,544,936** (mean `0.4404`) |
| Ontology vocabulary (`super_ontology_50k.json`) | **50,000 categories** (`18,126` base + `31,874` mined) |
| Hierarchical DAG (`super_ontology_50k_dag.json`) | **30,634** parent→child edges (`0` self-loops) |
| Precomputed text prototypes (`super_ontology_50k_mclip2s4_768d.pt`) | `(50000, 768)` unit-norm `float32` (`MobileCLIP2-S4`) |

> **Important Transparency Note**: Positive bounding-box annotations in the current shards are indexed within the `18,126` base ontology (`[0, 18125]`). The `31,874` expanded `Super50K` categories (`[18126, 49999]`) serve as the **dynamic hierarchical negative vocabulary + DAG** for contrastive open-vocabulary training and `HierarchicalOntologyMask` ancestor/descendant shielding.

---

## Repository Layout

```text
OpenGround-v3/
├── README.md                              # Dataset Card (this file)
├── manifest.jsonl                         # Shard index (1,427 shards, box/soft counts)
├── stats.json                             # Two-tier soft-label backfill summary
├── super_ontology_50k.json                # 50,000-category ontology metadata
├── super_ontology_50k_dag.json            # 30,634 parent->child DAG edges
├── super_ontology_50k_mclip2s4_768d.pt    # (50000, 768) MobileCLIP2-S4 unit-norm prototypes
└── shards/
    ├── openground_v3_00000.tar
    ├── ...
    └── openground_v3_01426.tar
```

Each `.tar` shard stores per-sample triplets:
- `<key>.jpg` (or original image extension)
- `<key>.txt` — either **6-column** `cls cx cy w h soft_weight` or **5-column** `cls cx cy w h` (`weight = 1.0`)
- `<key>.json` — lightweight provenance metadata (`{"src": ..., "soft": true/false}`)

---

## Two-Tier Soft-Label Backfill

Hard-thresholding pseudo-labels in Stage-C purification (`OpenGround-v2`) dropped **58.1%** (`10.54M`) of Stage-B pseudo-boxes, hurting long-tail rare-class recall. **OpenGround-v3** recovers all Stage-B candidates using greedy 1-to-1 GT deduplication (`gt_dedup_iou=0.70`) and continuous confidence weights:
1. **Human GT**: `weight = 1.0000` (100% preserved).
2. **Teacher-verified pseudo-boxes** (matched against non-GT `v2` boxes at `IoU >= 0.45`): use `v2` WBF-refined coordinates with `weight ∈ [0.70, 0.85]`.
3. **Unverified Stage-B pseudo-boxes** (previously dropped): recovered with conservative `weight ∈ [0.20, 0.45]` scaled by Stage-B semantic match score.

---

## Quickstart (`YOLO-Master-Loop` / `YOLOOP`)

```bash
python scripts/train_loop_probe.py \
  --shard-manifest /path/to/OpenGround-v3/manifest.jsonl \
  --text-prototypes /path/to/OpenGround-v3/super_ontology_50k_mclip2s4_768d.pt \
  --ontology-dag /path/to/OpenGround-v3/super_ontology_50k_dag.json \
  --use-soft-label-weights \
  ...
```

Cold-start over all **2.92M images** takes **~1.77s** (no `os.stat()` loops or `labels.cache` rebuilds).
