# Distilling video alignment into one forward pass

On the frozen 23-video experiment the robust update from coplanarity-weighted tracks recovered 0.0370 px versus stock HomoGAN. It requires full-resolution tracking at inference. This experiment asks whether single-pass features can learn that correction from unlabeled video pairs.

Both teacher and student start from the same released fine-tuned HomoGAN weights and use its saved basis. The fixed teacher tracks Shi–Tomasi corners with Lucas–Kanade and fits the robust coplanarity-weighted correction. The student sees the original two images, and uses a Huber loss on the difference between its field and the teacher field, sampled on a 24-pixel grid. AdamW updates the image feature extractor and the motion regressor with frozen normalization statistics. The student needs a single forward pass at inference.

The official Train_List contains 800,000 entries, 442,051 distinct ordered pairs and 218 videos. The official Val_List reuses those same 218 video IDs. We hash-partition videos into 196 for training and 22 for a teacher-agreement diagnostic. None appear in the 33 labeled videos. At each of six epochs we draw 64 pairs per training video without replacement until its pool is exhausted. Equal video weight avoids dominance by long clips and the 75,264 training presentations give 18,816 AdamW steps at batch four. This is a new distillation experiment. The released HomoGAN fine-tuning recipe used its own unsupervised losses, batch eight and ten epochs with decay; we reuse its initial learning rate of 4e-6.

Selection uses the lowest category-macro six-point error on 300 pairs from ten labeled development videos among six epoch checkpoints. Report the selected single-pass model and identically executed frozen model on all 2,586 pairs of the other 23 videos, alongside the previously reported tracking teacher. These 23 videos have been evaluated for earlier methods. No student checkpoint or hyperparameter is selected with their annotations. The 22 training-domain validation videos measure teacher agreement only. For a successful student, replicate the full training with further seeds and test external transfer before a generalization claim.

```bash
# After fetching the pinned HomoGAN checkpoint, videos and labels with fetch_ca.sh
unzip -oq data/CA-Unsupervised.zip '*/Data/Train/*.mp4' -d data/ca
curl -fLsS --retry 4 https://raw.githubusercontent.com/JirongZhang/DeepHomography/3e811b7d06f84de34eae056baaf90ca886ae3908/Data/Train_List.txt -o artifacts/upstream/ca_train_list.txt
p=.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
"$p" scripts/registration/ca_distill.py --smoke --output outputs/distill-smoke --stop-after-step 1
"$p" scripts/registration/ca_distill.py --smoke --output outputs/distill-smoke
"$p" scripts/registration/ca_distill.py --output outputs/distill-v1
```

The run writes its video assignments, configuration, code revision, curves and per-pair validation/test outputs. The epoch checkpoints preserve all model weights. latest.pt retains optimizer state and the deterministic next minibatch offset. Resume with the same checkout, configuration and output path.

On Edge-04 the standalone checkout is `~/ycy/auto-research/ca-distill-v1`, code revision `7cf4fe054689fe6dafafc6984ae5f158c1fbe0a7`. The smoke run intentionally stopped immediately after its first optimizer step, restored the optimizer and finished both smoke epochs from that checkpoint. It used only development labels to check evaluation. The complete job runs under the persistent service below. The run log is `outputs/train.log`, with curves and epoch checkpoints under `outputs/distill-v1/`.

```bash
systemd-run --user --unit=autoresearch-ca-distill-v1 --collect \
  --working-directory="$PWD" --setenv=OPENBLAS_NUM_THREADS=1 --setenv=OMP_NUM_THREADS=3 \
  --setenv=PYTHONUNBUFFERED=1 -p "StandardOutput=append:$PWD/outputs/train.log" \
  -p StandardError=inherit -p Restart=on-failure -p RestartSec=60 \
  "$PWD/.venv/bin/python" scripts/registration/ca_distill.py --output outputs/distill-v1
```

### Checkpoint before the modern-baseline investigation

The complete six-epoch configuration started on Edge-04. The first epoch completed at 3,136 updates, with development error changing from 0.33936 to 0.32787 px and training-domain validation teacher EPE from 0.17441 to 0.14635 px. The job was interrupted to evaluate modern releases. The latest recoverable checkpoint records step 4,224; the log also contains telemetry through 4,272 before termination. The optimizer, epoch and within-epoch offset reside in `outputs/distill-v1/latest.pt` (SHA-256 `5e62b010c876e1018e132088d0814ce6cf8933c0102314fe69583ca5518580a0`). The first epoch `best.pt` is `eaa220876d2a57eac7335526f4b12c1b3e02c603179acebd129f3a07d9fde1b2`. The files under `results/distill_epoch1/` preserve measured training curves, split configuration and development scores. The six-epoch protocol remains incomplete.
