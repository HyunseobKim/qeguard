FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG QE_VERSION=7.5
ARG QE_SOURCE_SHA256=7e1f7a9a21b63192f5135218bee20a5321b66582e4756536681b76e9c59b3cc8

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        gfortran \
        git \
        libfftw3-dev \
        liblapack-dev \
        libopenblas-dev \
        libopenmpi-dev \
        libscalapack-openmpi-dev \
        openmpi-bin \
        python3 \
    && rm -rf /var/lib/apt/lists/*

RUN curl --fail --location \
        "https://gitlab.com/QEF/q-e/-/archive/qe-${QE_VERSION}/q-e-qe-${QE_VERSION}.tar.gz" \
        --output /tmp/qe.tar.gz \
    && echo "${QE_SOURCE_SHA256}  /tmp/qe.tar.gz" | sha256sum --check - \
    && mkdir -p /opt/qe-src \
    && tar -xzf /tmp/qe.tar.gz --strip-components=1 -C /opt/qe-src \
    && rm /tmp/qe.tar.gz

WORKDIR /opt/qe-src

RUN ./configure --prefix=/opt/qe --enable-parallel \
    && make -j2 pw ph \
    && mkdir -p /opt/qe/bin \
    && cp PW/src/pw.x PHonon/PH/ph.x /opt/qe/bin/

ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    QE_CASE_STUDY_ROOT=/workspace/experiments/qe_case_studies \
    PATH=/opt/qe/bin:${PATH}

WORKDIR /workspace/experiments/qe_case_studies

CMD ["python3", "scripts/run_study.py", "--help"]
