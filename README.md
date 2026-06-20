# Stock Market Pulse — Model Serving with MLflow & FastAPI

> Homework 3 — ML პროექტის სრული ციკლი: **Idea → Dataset → EDA → Model → MLflow → FastAPI → Prediction**

ეს პროექტი წინა ორი დავალების გაგრძელებაა. წინა ეტაპებზე შევქმენი იდეა (აქციის მიმართულების პროგნოზირება) და საბაზისო Logistic Regression მოდელი. ამ ეტაპზე მოდელს
ვატრენინგებ **MLflow**-ით (experiment tracking) და ვიყენებთ **FastAPI**-ის
`POST /predict` endpoint-ით.

The model predicts the **next-day direction** of a stock:
- `1` (UP) — tomorrow's Close **>** today's Close
- `0` (DOWN) — tomorrow's Close **≤** today's Close

---

## Features (input)

| Feature | აღწერა |
|---------|--------|
| `Open`, `High`, `Low`, `Close` | დღიური ფასები |
| `Volume` | ვაჭრობის მოცულობა |
| `MA5`, `MA10` | 5 და 10 დღის მცოცავი საშუალო (ტენდენცია) |

**Target:** ბინარული ცვლადი `Target` (1 = UP, 0 = DOWN).

---

## Project structure

```
ai-task-3/
├── data/
│   └── stock_data.csv          # dataset 
├── src/
│   ├── generate_data.py        # builds the dataset 
│   ├── train.py                # trains model + MLflow logging
│   └── app.py                  # FastAPI service (POST /predict)
├── models/
│   └── model.pkl               # trained pipeline (created by train.py)
├── requirements.txt
├── README.md
├── PRESENTATION.md           
├── Dockerfile                  # FastAPI container (bonus)
├── Dockerfile.train            # training/MLflow container (bonus)
└── docker-compose.yml          # run both containers (bonus)
```

---

## 🚀 Run instructions (გაშვების ინსტრუქცია)

### 1. Setup — ვირტუალური გარემო და დამოკიდებულებები

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate the dataset — მონაცემების შექმნა

```bash
python src/generate_data.py
```
> სკრიპტი ჯერ ცდილობს რეალური Apple (AAPL) მონაცემების ჩამოტვირთვას `yfinance`-ით.
> თუ ინტერნეტი/პაკეტი მიუწვდომელია, ავტომატურად აგენერირებს რეპროდუცირებად
> სინთეზურ მონაცემებს (`seed=42`), ასე რომ პროექტი ყოველთვის გაეშვება.

### 3. Train + MLflow logging — მოდელის ტრენინგი

```bash
python src/train.py
```
ეს ქმნის `stock-market-pulse` experiment-ს და ლოგავს:
- **Parameters:** `model_type`, `C`, `max_iter`, `test_size`, `n_features`, `n_train`
- **Metrics:** `accuracy`, `precision`, `recall`, `f1`
- **Model:** sklearn pipeline (`mlflow.sklearn.log_model`)

გახსენი MLflow UI:
```bash
mlflow ui          # → http://127.0.0.1:5000
```

### 4. Serve the API — FastAPI სერვისის გაშვება

```bash
uvicorn src.app:app --reload
```
- Swagger UI: **http://127.0.0.1:8000/docs**
- Health check: **http://127.0.0.1:8000/health**

---

## Prediction example — `POST /predict`

**Request:**
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Open": 185.20,
    "High": 187.50,
    "Low": 184.00,
    "Close": 186.30,
    "Volume": 52100000,
    "MA5": 184.90,
    "MA10": 183.10
  }'
```

**Response:**
```json
{
  "prediction": 0,
  "label": "DOWN",
  "probability_up": 0.3436
}
```

| Endpoint | Method | აღწერა |
|----------|--------|--------|
| `/` | GET | სერვისის ინფო |
| `/health` | GET | მოდელი ჩატვირთულია თუ არა |
| `/predict` | POST | პროგნოზი JSON input-ზე |

---

## 🐳 Docker (Bonus)

ორი დამოუკიდებელი კონტეინერი — ერთი ტრენინგისთვის/MLflow-სთვის, მეორე API-სთვის.

```bash
# 1) Train the model inside a container (writes models/ + mlruns/ to host)
docker compose run --rm trainer

# 2) Serve the trained model in a separate container
docker compose up api          # → http://localhost:8000/docs
```

ცალკეული build/run (compose-ის გარეშე):
```bash
# API image
docker build -t stock-pulse-api .
docker run -p 8000:8000 stock-pulse-api

# Training image
docker build -f Dockerfile.train -t stock-pulse-train .
docker run -v "$(pwd)/models:/app/models" -v "$(pwd)/mlruns:/app/mlruns" stock-pulse-train
```

---

## Tech stack

- **scikit-learn** — Logistic Regression baseline
- **MLflow** — experiment tracking & model logging
- **FastAPI + Uvicorn** — model serving
- **pandas / numpy** — data processing
- **Docker** — containerization (bonus)

---

## Note on accuracy

ვინაიდან აქციის მიმართულების პროგნოზირება არსებითად რთული (თითქმის შემთხვევითი)
ამოცანაა, baseline მოდელის accuracy ~50%-ის მახლობლადაა — ეს მოსალოდნელია და
პროექტის მიზანი არის **სრული ML pipeline-ის** დემონსტრირება (tracking + serving),
და არა ბაზრის "დამარცხება".
