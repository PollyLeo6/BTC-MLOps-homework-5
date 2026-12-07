FROM apache/airflow:2.10.5-python3.12

USER airflow
WORKDIR /opt/project

COPY requirements.txt /opt/project/requirements.txt
RUN pip install --no-cache-dir \
    --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt \
    "apache-airflow==2.10.5" \
    -r /opt/project/requirements.txt

COPY app/ /opt/project/app/
COPY dags/ /opt/airflow/dags/

ENV PYTHONPATH=/opt/project
