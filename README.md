# ДЗ №5: MLOps для BTC/USDT

В этом проекте я использую пятиминутные свечи BTC/USDT с Binance. Пайплайн сам загружает данные, готовит из них CSV, обучает модель и сохраняет результаты. Airflow запускает его каждые пять минут.

Немного мемов к теме проекта:

<p align="center">
  <img src="assets/meme-crypto-coins.png" alt="Мем-монеты" height="120">
  &nbsp;&nbsp;
  <img src="assets/meme-candle-dog.png" alt="Собака со свечой" height="120">
  &nbsp;&nbsp;
  <img src="assets/meme-mlops-stairs.png" alt="Ступени MLOps" height="120">
  &nbsp;&nbsp;
  <img src="assets/meme-market-dog.png" alt="Собака на фоне биржевого графика" height="120">
</p>

## Как устроен пайплайн

```mermaid
flowchart TB
    A["Airflow: сбор каждые 5 минут"] --> B["Binance API: свечи BTC/USDT"]
    B --> C["Парсер: разбор JSON и очистка"]
    C --> D["CSV: свечи и признаки для модели"]
    D --> E["После 12 новых свечей: Optuna и обучение"]
    E --> F{"MAE кандидата ниже?"}

    E --> M["MLflow: модели, запуски и метрики"]
    F --> M
    F -->|Да| G["Назначить новую версию champion"]
    F -->|Нет| H["Оставить текущий champion"]
    G --> I["FastAPI: прогноз следующей свечи"]
    H --> I

    A --> J["PostgreSQL: история запусков"]
    F --> J
    J --> K["Grafana: дашборд"]
```

### Что происходит при запуске

1. Airflow обращается к Binance и получает данные о свечах BTC/USDT. При первом запуске он загружает историю за 30 дней.
2. Парсер разбирает ответ Binance в формате JSON. Он оставляет только закрытые свечи, проверяет значения и удаляет дубликаты.
3. Очищенные свечи записываются в `data/raw_candles.csv`. Для обучения из них собирается второй файл, `data/btc_5m_dataset.csv`, с признаками и целевым значением.
4. Модель использует доходность, волатильность, диапазон цены, объём и число сделок. Она оценивает изменение цены в следующей свече.
5. Первое обучение начинается после загрузки истории, когда накопилось достаточно данных. Для обучения нужно не меньше 500 строк. Затем переобучение запускается после появления 12 новых свечей, примерно раз в час.
6. Optuna подбирает параметры модели. Кандидат и текущая прод-модель проверяются на свежих данных. Для сравнения используется MAE: это средняя ошибка прогноза, и чем она меньше, тем лучше.
7. MLflow записывает параметры, метрики и версии моделей. Если кандидат показывает меньшую MAE, он становится новой прод-моделью с меткой `champion`. Если не показывает, остаётся прежняя версия.
8. После каждого запуска Airflow сохраняет статистику в отдельной базе PostgreSQL. Grafana показывает эту историю на дашборде.
9. FastAPI выдаёт прогноз следующего изменения цены. Если MLflow назначает нового `champion`, API подхватывает эту версию при следующем запросе.

Binance возвращает свечи через [Kline/Candlestick API](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/market).

## Запуск на Windows, Linux и macOS

Для запуска нужны Docker и Docker Compose. На Windows и macOS установите Docker Desktop. На Linux установите Docker Engine и плагин Docker Compose.

Распакуйте проект и откройте терминал в папке `mlops-btc`.

Windows, Командная строка (CMD):

~~~cmd
cd /d "C:\путь\к\папке\mlops-btc"
~~~

Linux и macOS, Terminal:

~~~bash
cd "/путь/к/папке/mlops-btc"
~~~

Перед запуском создайте локальный файл с паролями. Его содержимое не отправляется в GitHub.

Windows CMD:

~~~cmd
copy .env.example .env
notepad .env
~~~

Linux и macOS:

~~~bash
cp .env.example .env
~~~

В `.env` заполните поля `MLFLOW_DB_PASSWORD`, `STATS_DB_PASSWORD`, `AIRFLOW_WWW_USER_PASSWORD` и `GRAFANA_ADMIN_PASSWORD`. Задайте для них разные длинные пароли из латинских букв и цифр. Не используйте символы `@`, `:` и `/`. Файл `.env` уже добавлен в `.gitignore`.

Запустите систему:

~~~text
docker compose up --build -d
docker compose ps
~~~

При первом запуске Docker соберёт образы. Airflow загрузит историю и обучит первую модель, поэтому запуск может занять несколько минут. При следующих запусках он будет работать по расписанию.

## Для чего нужны сервисы

| Сервис | Что делает |
| --- | --- |
| Airflow | Запускает сбор данных и обучение по расписанию, показывает состояние задач и их логи |
| Binance API | Источник свечей BTC/USDT |
| MLflow | Хранит запуски, метрики, модели и их версии |
| PostgreSQL для MLflow | Хранит данные MLflow |
| Отдельная PostgreSQL | Хранит историю запусков пайплайна и текущую версию прод-модели |
| Grafana | Показывает статистику из отдельной базы на дашборде |
| FastAPI | Отдаёт прогноз через HTTP-запрос |

## Что посмотреть при проверке

Список DAG и задач Airflow:

~~~text
docker compose ps
docker compose exec airflow airflow dags list
docker compose exec airflow airflow tasks list btc_5m_mlops_pipeline
~~~

Посмотреть историю запусков или запустить DAG вручную:

~~~text
docker compose exec airflow airflow dags list-runs -d btc_5m_mlops_pipeline
docker compose exec airflow airflow dags trigger btc_5m_mlops_pipeline
~~~

Посмотреть последние записи в отдельной базе статистики:

~~~text
docker compose exec stats-db psql -U stats -d metrics -c "SELECT run_at, status, new_rows, dataset_rows, candidate_mae, production_mae, champion_version, promoted FROM pipeline_runs ORDER BY run_at DESC LIMIT 10;"
docker compose exec stats-db psql -U stats -d metrics -c "SELECT * FROM model_state;"
~~~

Посмотреть созданные CSV:

~~~text
docker compose exec airflow ls -lh /opt/project/data
~~~

Проверить API. В Windows используйте `curl.exe`, в Linux и macOS используйте `curl`:

~~~text
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/predict
~~~

В Linux и macOS замените `curl.exe` на `curl`. Запрос `/health` проверяет, что API запущено. Запрос `/predict` возвращает прогноз и версию модели, которая его сделала. До первого обучения прод-модели ещё нет, поэтому прогноз появится после успешного запуска обучения.

## Веб-интерфейсы

| Сервис | Адрес | Что смотреть |
| --- | --- | --- |
| Airflow | [http://localhost:8080](http://localhost:8080) | Расписание, задачи и логи запусков |
| MLflow | [http://localhost:5000](http://localhost:5000) | Эксперименты, метрики и версии модели `btc_5m_return` |
| Grafana | [http://localhost:3000](http://localhost:3000) | Дашборд BTC/USDT MLOps pipeline |
| FastAPI | [http://localhost:8000/docs](http://localhost:8000/docs) | Документация API и запрос `GET /predict` |

В Airflow откройте DAG `btc_5m_mlops_pipeline`, чтобы посмотреть расписание и ход выполнения задач. В MLflow откройте эксперимент `btc_5m_forecast`. В Grafana выберите дашборд **BTC/USDT MLOps pipeline**. Для прогноза в FastAPI откройте `/docs` и вызовите `GET /predict`.

Остановить контейнеры можно так:

~~~text
docker compose down
~~~

Команда останавливает сервисы. CSV остаются в папке `data`, а данные баз и файлы моделей сохраняются в Docker volumes.

## Файлы проекта

~~~text
app/
  config.py          настройки и пути к данным
  data_pipeline.py   загрузка свечей, парсинг, очистка и CSV
  database.py        таблицы статистики и работа с базой через ORM
  training.py        обучение, подбор параметров и сравнение моделей
  service.py         API прогноза и обновление модели
dags/
  btc_pipeline.py    расписание и задачи Airflow
grafana/
  dashboards/        дашборд
  provisioning/      источник данных и загрузка дашборда
data/                CSV после запуска
docker-compose.yml   запуск сервисов
Dockerfile           образ для Airflow и FastAPI
Dockerfile.mlflow    образ сервера MLflow
.env.example         пример настроек без паролей
~~~

MLflow использует одну базу PostgreSQL для своих запусков и моделей. История DAG и версия прод-модели записываются во вторую базу через SQLAlchemy ORM. Сессии базы закрываются контекстными менеджерами.