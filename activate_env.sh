# Run from the repository root: source activate_env.sh
# Activates the local Python environment and the project-local Java installation.
if [ ! -f .venv/bin/activate ] || [ ! -x .tools/java17/Contents/Home/bin/java ]; then
    printf '%s\n' 'Project environment not found. Run this from the repository root after setup.' >&2
    return 1
fi

. .venv/bin/activate
export JAVA_HOME="${VIRTUAL_ENV%/.venv}/.tools/java17/Contents/Home"
export PATH="$JAVA_HOME/bin:$PATH"
export SPARK_LOCAL_IP=127.0.0.1
export PYSPARK_PYTHON="$VIRTUAL_ENV/bin/python"
export MPLCONFIGDIR="${VIRTUAL_ENV%/.venv}/.tools/matplotlib"
export JUPYTER_CONFIG_DIR="${VIRTUAL_ENV%/.venv}/.tools/jupyter/config"
export JUPYTER_DATA_DIR="${VIRTUAL_ENV%/.venv}/.tools/jupyter/data"
export JUPYTER_RUNTIME_DIR="${VIRTUAL_ENV%/.venv}/.tools/jupyter/runtime"
export IPYTHONDIR="${VIRTUAL_ENV%/.venv}/.tools/ipython"
export PIP_CACHE_DIR="${VIRTUAL_ENV%/.venv}/.tools/pip-cache"
mkdir -p "$MPLCONFIGDIR" "$JUPYTER_CONFIG_DIR" "$JUPYTER_DATA_DIR" "$JUPYTER_RUNTIME_DIR" "$IPYTHONDIR" "$PIP_CACHE_DIR"
