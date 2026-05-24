#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/workspace/Disssertation_v2}"
INFOGCN_DIR="${ROOT}/baselines/infogcn"
ZIP_PATH="${INFOGCN_DIR}/data/nturgbd_skeletons_s001_to_s017.zip"
RAW_DIR="${INFOGCN_DIR}/data/nturgbd_raw/nturgb+d_skeletons"
EPOCHS="${EPOCHS:-110}"
BATCH_SIZE="${BATCH_SIZE:-128}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-128}"
NUM_WORKER="${NUM_WORKER:-4}"
PYTHON="${PYTHON:-/venv/main/bin/python}"

cd "${INFOGCN_DIR}"

"${PYTHON}" -m pip install --upgrade pip
"${PYTHON}" -m pip install scikit-learn h5py tensorboardX einops matplotlib scipy

if [ ! -d "${RAW_DIR}" ]; then
  mkdir -p "${INFOGCN_DIR}/data/nturgbd_raw"
  unzip -q "${ZIP_PATH}" -d "${INFOGCN_DIR}/data/nturgbd_raw"
fi

if [ ! -f "${INFOGCN_DIR}/data/ntu/NTU60_CS_aligned.npz" ]; then
  cd "${INFOGCN_DIR}/data/ntu"
  "${PYTHON}" get_raw_skes_data.py
  "${PYTHON}" get_raw_denoised_data.py
  "${PYTHON}" seq_transformation.py
fi

cd "${INFOGCN_DIR}"
mkdir -p results logs

"${PYTHON}" main.py \
  --half=True \
  --batch_size="${BATCH_SIZE}" \
  --test_batch_size="${TEST_BATCH_SIZE}" \
  --step 90 100 \
  --num_epoch="${EPOCHS}" \
  --n_heads=3 \
  --num_worker="${NUM_WORKER}" \
  --k=1 \
  --dataset=ntu \
  --num_class=60 \
  --lambda_1=1e-4 \
  --lambda_2=1e-1 \
  --z_prior_gain=3 \
  --use_vel=False \
  --datacase=NTU60_CS \
  --weight_decay=0.0005 \
  --num_person=2 \
  --num_point=25 \
  --graph=graph.ntu_rgb_d.Graph \
  --feeder=feeders.feeder_ntu.Feeder
