#!/usr/bin/env bash
#SBATCH --job-name=cir-relations
#SBATCH --partition=rtx6000-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=detector-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the private run directory}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
python_bin="${CIR_PYTHON:-/apps/compilers/anaconda3-2025-12-2/bin/python}"
echo '4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05  val2017.zip' | sha256sum --check --status
unzip -nq val2017.zip 'val2017/*.jpg'
test "$(find val2017 -name '*.jpg' | wc -l)" -eq 5000
# Prefer the CUDA libraries bundled with this interpreter on the lab cluster.
cudnn_lib=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"] + "/nvidia/cudnn/lib")')
if [[ -d "$cudnn_lib" ]]; then
    export LD_LIBRARY_PATH="$cudnn_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
"$python_bin" -u - --images val2017 --weights fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth --output detections.jsonl --device cuda --batch-size 4 <<'PYTHON'
import runpy
import sys
import torch
import torchvision

print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(), flush=True)
# The lab image can contain incompatible cuDNN component libraries. A CUDA
# convolution without cuDNN remains available in that environment.
try:
    layer = torch.nn.Conv2d(3, 16, 3, stride=2, device="cuda")
    with torch.inference_mode():
        layer(torch.zeros((4, 3, 800, 960), device="cuda"))
    torch.cuda.synchronize()
except RuntimeError as error:
    if "SUBLIBRARY_VERSION_MISMATCH" not in str(error):
        raise
    torch.backends.cudnn.enabled = False
print("cuDNN enabled:", torch.backends.cudnn.enabled, flush=True)
sys.argv[0] = "relation_detect.py"
runpy.run_path("relation_detect.py", run_name="__main__")
PYTHON
