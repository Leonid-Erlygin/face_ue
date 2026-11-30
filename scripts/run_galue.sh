docker run \
  -d \
  --shm-size=16g \
  --memory=160g \
  --cpus=40 \
  --user "${UID}:${UID}" \
  --name "${USER}_$(basename "$(dirname "$PWD")")_galue" \
  --env HYDRA_FULL_ERROR=1 \
  --env MLFLOW_TRACKING_URI="$(cat "/home/${USER}/face_ue/configs/mlflow_uri.yaml")" \
  --rm \
  --init \
  -v "$(dirname "$PWD"):/app" \
  --gpus '"device=2"' \
  -w /app \
  "${USER}_$(basename "$(dirname "$PWD")")" \
  python3 experiments/evirisk_full_suite.py --supplementary full --out /app/outputs/evirisk_v14_1_full