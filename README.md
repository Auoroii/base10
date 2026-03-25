# MLKD for Speech Emotion Recognition (Noisy Conditions)

This repository reproduces the MLKD method from "Multi-Level Knowledge Distillation for Speech Emotion Recognition in Noisy Conditions" using PyTorch + HuggingFace Transformers.

## Environment
- Python >= 3.10
- Dependencies in `requirements.txt`

## Label Mapping
We keep four classes and merge `exc` into `hap`:
- `0 = ang`
- `1 = neu`
- `2 = sad`
- `3 = hap` (includes `exc`)

## Data: IEMOCAP Metadata
Assume you already have `IEMOCAP_full_release` with the official structure.

Build metadata CSV:
```bash
python tools/build_iemocap_metadata.py \
  --iemocap_root E:/IEMOCAP_full_release \
  --output_csv data/metadata.csv
```

The CSV columns are:
`path,label_str,label_id,speaker_id,session_id,utt_id`

## Data: RAVDESS Metadata (4-class mapping)
Build metadata CSV from RAVDESS filenames:
```bash
python tools/build_ravdess_metadata.py \
  --ravdess_root E:/RAVDESS \
  --output_csv data/ravdess_metadata.csv
```

Default label mapping:
- `05 -> ang`
- `01/02 -> neu` (`02` calm merged into neutral)
- `04 -> sad`
- `03 -> hap`

## Noise Data
Prepare `noise_root/` with long noise wavs:
`babble, f16, factory, hf, volvo` etc. Filenames should include these keywords.

Example:
```
E:/noise_root/babble_1.wav
E:/noise_root/factory_2.wav
```

## Training: Single Fold (LOSO)
Teacher (clean):
```bash
python train_teacher.py \
  --metadata_csv data/metadata.csv \
  --fold_speaker Ses01F \
  --output_dir exp/fold_Ses01F/teacher
```

Student (MLKD, noisy):
```bash
python train_student_mlkd.py \
  --metadata_csv data/metadata.csv \
  --fold_speaker Ses01F \
  --teacher_ckpt exp/fold_Ses01F/teacher/best_teacher.pt \
  --output_dir exp/fold_Ses01F/student \
  --max-epochs 60 \
  --scheduler cosine \
  --warmup-epochs 5 \
  --warmup-start-lr 5e-6 \
  --lr 5e-5 \
  --min-lr 5e-6 \
  --early-stop-patience 12 \
  --monitor full_mean_UA \
  --full-val-every 5 \
  --grad-clip 1.0 \
  --loss-schedule staged \
  --save-best-full \
  --save-best-proxy
```

RAVDESS training (stratified 8:1:1 split):
```bash
python train_teacher.py \
  --config configs/ravdess.yaml \
  --output_dir exp_ravdess/teacher

python train_student_mlkd.py \
  --config configs/ravdess.yaml \
  --teacher_ckpt exp_ravdess/teacher/best_teacher.pt \
  --output_dir exp_ravdess/student

# Evaluate on the deterministic 10% test split from configs/ravdess.yaml
python evaluate.py \
  --config configs/ravdess.yaml \
  --model_type student \
  --checkpoint exp_ravdess/student/best_full.pt \
  --all_conditions
```

Resume examples:
```bash
python train_student_mlkd.py ... --resume last
python train_student_mlkd.py ... --resume best_full
python train_student_mlkd.py ... --resume best_proxy
python train_student_mlkd.py ... --resume exp/fold_Ses01F/student/last.pt
```

## Evaluation
Clean:
```bash
python evaluate.py \
  --metadata_csv data/metadata.csv \
  --fold_speaker Ses01F \
  --model_type student \
  --checkpoint exp/fold_Ses01F/student/best_full.pt
```

Noisy:
```bash
python evaluate.py \
  --metadata_csv data/metadata.csv \
  --fold_speaker Ses01F \
  --model_type student \
  --checkpoint exp/fold_Ses01F/student/best_full.pt \
  --noise_type babble \
  --snr_db 10
```

UA (Unweighted Accuracy) is computed as mean per-class recall from the confusion matrix.

## Full 10-Speaker LOSO
```bash
python run_loso.py --config configs/default.yaml
```

Outputs:
- `exp/loso_results.csv` (all folds, all conditions)
- `exp/loso_summary.csv` (mean UA per noise type and SNR)

## Checkpoints
- Teacher: `best_teacher.pt`
- Student: `last.pt`, `best_proxy.pt`, `best_full.pt` (`best_student.pt` kept for compatibility)

Each checkpoint stores `model_state` and `model_config` for reproducibility.
