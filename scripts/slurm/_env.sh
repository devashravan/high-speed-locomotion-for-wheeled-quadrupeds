# Sourced by the Slurm job scripts: activate the project's Python env.
# DHAV_ENV = a venv folder (has bin/activate) or a conda env name (default "dhav").
DHAV_ENV="${DHAV_ENV:-dhav}"
if [ -f "${DHAV_ENV}/bin/activate" ]; then
  source "${DHAV_ENV}/bin/activate"
elif [ -f "${HOME}/venvs/${DHAV_ENV}/bin/activate" ]; then
  source "${HOME}/venvs/${DHAV_ENV}/bin/activate"
elif [ -f /opt/miniforge/etc/profile.d/conda.sh ]; then
  source /opt/miniforge/etc/profile.d/conda.sh
  conda activate "${DHAV_ENV}"
elif command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${DHAV_ENV}"
else
  echo "[env] no venv '${DHAV_ENV}' and no conda on PATH; set DHAV_ENV" >&2
  exit 2
fi
export PYTHONUNBUFFERED=1
echo "[env] python $(command -v python)"
