ARG AIRFLOW_IMAGE=apache/airflow:3.4.0-python3.12
FROM ${AIRFLOW_IMAGE}

# LightGBM needs the OpenMP runtime (libgomp). The base image is a hardened Debian with its own
# patched gcc-14-base, so "apt-get install libgomp1" cannot resolve its dependencies, and one of
# its apt sources (dhi.io) answers 403. So the .deb is downloaded and only the library file is
# unpacked, with no dependency resolution. The import check near the end fails the build if
# LightGBM still cannot load it.
USER root
RUN if [ -n "$(find /usr/lib /lib -name 'libgomp.so.1*' 2>/dev/null | head -1)" ]; then \
        echo "libgomp is already present"; \
    else \
        (apt-get update || true) \
        && mkdir /tmp/gomp && cd /tmp/gomp \
        && apt-get download libgomp1 \
        && dpkg-deb -x libgomp1_*.deb . \
        && cp -a usr/lib/*/libgomp.so.1* /usr/local/lib/ \
        && cd / && rm -rf /tmp/gomp /var/lib/apt/lists/*; \
    fi
ENV LD_LIBRARY_PATH=/usr/local/lib

# /opt is owned by root, so the folders the airflow user builds in are created and handed over here.
RUN mkdir -p /opt/olist /opt/olist-venv && chown airflow:0 /opt/olist /opt/olist-venv

USER airflow
WORKDIR /opt/olist
COPY --chown=airflow:0 pyproject.toml README.md ./
COPY --chown=airflow:0 src ./src

# The project lives in its own virtual environment so its pinned libraries (MLflow, scikit-learn,
# LightGBM) can never clash with the ones Airflow itself needs. DAG tasks call it by full path.
RUN python -m venv /opt/olist-venv \
    && /opt/olist-venv/bin/pip install --no-cache-dir ".[train]" \
    && /opt/olist-venv/bin/python -c "import lightgbm, mlflow, sklearn"

WORKDIR /opt/airflow
