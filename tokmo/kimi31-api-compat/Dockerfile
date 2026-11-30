ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG SOURCE_COMMIT
LABEL io.tokmo.k31.api-compat-source="${SOURCE_COMMIT}"
COPY . /opt/tokmo/kimi31-api-compat/
RUN python3 /opt/tokmo/kimi31-api-compat/apply_backend.py --check \
    && python3 /opt/tokmo/kimi31-api-compat/apply_backend.py
