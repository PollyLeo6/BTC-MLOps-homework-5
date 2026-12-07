# ДЗ №5: MLOps для BTC/USDT

Для проекта я взяла свечи BTC/USDT с Binance. Airflow проверяет источник каждые пять минут и сохраняет данные в CSV. Если набралось 12 новых свечей, примерно через час запускается переобучение.

## Схема

~~~mermaid
flowchart TB
    subgraph collect["1. Сбор данных · каждые 5 минут"]
        direction LR
        A["Airflow"] --> B["Binance API<br/>свечи BTC/USDT по 5 минут"] --> C["Парсер и очистка<br/>JSON → проверка → дубликаты"] --> D["CSV-датасет<br/>признаки и целевое значение"]
    end

    subgraph train["2. Обучение · после 12 новых свечей"]
        direction LR
        D --> E["Optuna и модель-кандидат"] --> F{"Сравнение MAE<br/>на свежих данных"}
        F -->|"кандидат лучше"| G["Назначить новую версию<br/>champion в MLflow"]
        F -->|"иначе"| H["Оставить текущую<br/>версию champion"]
    end

    subgraph results["3. Метрики и прогноз"]
        direction LR
        G --> I["FastAPI<br/>прогноз следующей свечи"]
        H --> I
        J["Отдельная PostgreSQL<br/>история запусков и метрики"] --> K["Grafana<br/>дашборд"]
    end

    A --> J
    F --> J

    classDef node font-size:17px,padding:12px;
    class A,B,C,D,E,F,G,H,I,J,K node;
~~~

Binance отдаёт свечи в JSON через [Kline/Candlestick API](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/market). Парсер раскладывает ответ по столбцам, отбрасывает незакрытые свечи, проверяет значения и удаляет дубликаты. При первом запуске загружаются данные за 30 дней. Потом CSV пополняется новыми свечами.

Модель использует доходности за предыдущие интервалы, волатильность, диапазон цены, объём и число сделок. Она оценивает изменение цены следующей свечи. Последние семь дней идут на проверку, более ранние данные используются для обучения. Optuna подбирает параметры модели. Если кандидат показывает меньшую MAE на свежих данных, MLflow назначает его прод-моделью с меткой `champion`. На первом успешном обучении модель становится первой прод-версией. Для обучения нужно не меньше 500 строк.

## Запуск на Windows, Linux и macOS

Для запуска нужен Docker Compose. На Windows и macOS установи Docker Desktop. На Linux нужны Docker Engine и плагин Docker Compose. Если Docker в Linux требует права администратора, добавляй `sudo` перед командами.

Распакуй архив и открой терминал в папке `mlops-btc`. Скопируй `.env.example` в `.env` и задай четыре разных длинных пароля для базы MLflow, базы статистики, Airflow и Grafana. В Windows CMD скопировать файл можно командой `copy .env.example .env`, в Linux и macOS командой `cp .env.example .env`. Затем открой `.env` в текстовом редакторе и заполни пустые значения. Файл `.env` исключён из Git.

Windows, Командная строка (CMD):

~~~cmd
cd /d "C:\путь\к\папке\mlops-btc"
~~~

Linux и macOS, Terminal:

~~~bash
cd "/путь/к/папке/mlops-btc"
~~~

Дальше команды одинаковые:

~~~text
docker compose up --build -d
docker compose ps
~~~

При первом запуске Compose собирает образы. Airflow загружает историю и обучает первую модель, поэтому запуск может занять несколько минут. Логин Airflow указан в `.env.example`, пароль задаётся в `.env`. В Grafana логин по умолчанию `admin`, пароль также берётся из `.env`. Не отправляй `.env` в GitHub.

## Команды для проверки

Сначала проверь, что контейнеры запущены, а Airflow видит DAG и его задачи:

~~~text
docker compose ps
docker compose exec airflow airflow dags list
docker compose exec airflow airflow tasks list btc_5m_mlops_pipeline
~~~

Airflow сам запускает DAG каждые пять минут. Посмотреть предыдущие запуски или запустить его вручную можно так:

~~~text
docker compose exec airflow airflow dags list-runs -d btc_5m_mlops_pipeline
docker compose exec airflow airflow dags trigger btc_5m_mlops_pipeline
~~~

История прогонов и состояние прод-модели хранятся в отдельной базе. Эти запросы покажут последние записи:

~~~text
docker compose exec stats-db psql -U stats -d metrics -c "SELECT run_at, status, new_rows, dataset_rows, candidate_mae, production_mae, champion_version, promoted FROM pipeline_runs ORDER BY run_at DESC LIMIT 10;"
docker compose exec stats-db psql -U stats -d metrics -c "SELECT * FROM model_state;"
~~~

CSV появятся в папке проекта `data`. Проверить файлы внутри контейнера и запросить прогноз можно так:

~~~text
docker compose exec airflow ls -lh /opt/project/data
curl http://localhost:8000/health
curl http://localhost:8000/predict
~~~

В Windows CMD для HTTP-запросов используй `curl.exe`. На Linux и macOS команда `curl` уже есть.

## Где смотреть результаты

| Сервис | Адрес | Что там есть |
| --- | --- | --- |
| Airflow | [http://localhost:8080](http://localhost:8080) | DAG, расписание, задачи и логи |
| MLflow | [http://localhost:5000](http://localhost:5000) | Запуски, метрики и версии модели `btc_5m_return` |
| Grafana | [http://localhost:3000](http://localhost:3000) | Дашборд BTC/USDT MLOps pipeline |
| FastAPI | [http://localhost:8000/docs](http://localhost:8000/docs) | Документация API и запрос `GET /predict` |

В Grafana открой дашборд BTC/USDT MLOps pipeline. В Airflow можно посмотреть логи каждого запуска. Для прогноза открой Swagger UI по адресу FastAPI и вызови `GET /predict`. Пока не закончится первое обучение, прод-модели не будет и API не сможет выдать прогноз.

Остановить контейнеры можно из папки проекта:

~~~text
docker compose down
~~~

## Файлы проекта

~~~text
app/
  config.py          настройки
  data_pipeline.py   загрузка из API, парсинг, очистка и CSV
  database.py        ORM-модели и статистика запусков
  training.py        Optuna, обучение и сравнение моделей
  service.py         API и обновление прод-модели
dags/
  btc_pipeline.py    DAG Airflow
grafana/
  dashboards/        дашборд
  provisioning/      источник данных и загрузка дашборда
data/                CSV после запуска
docker-compose.yml   сервисы проекта
Dockerfile           Airflow и FastAPI
Dockerfile.mlflow    сервер MLflow
~~~

MLflow хранит запуски и модели в одной PostgreSQL-базе. История DAG и версия прод-модели записываются во вторую базу. Код работает с ней через SQLAlchemy ORM и закрывает сессии через контекстные менеджеры. После запуска в `data` появятся `raw_candles.csv` с очищенными свечами и `btc_5m_dataset.csv` с признаками для обучения.