# Support Ticket Triage API

Routes incoming customer support tickets to the right team, and escalates the ones it is not sure
about to a human queue instead of guessing. FastAPI + scikit-learn, 21 tests, no external services.

![Interactive API docs](docs/screenshots/api-docs.png)

## The problem

A small shop that sells online gets the same five kinds of message all day: *where is my order*,
*you charged me twice*, *the app is broken*, *change my email*, *I want a refund*. Somebody has to
read each one and forward it. That is ten minutes per ticket of pure sorting, and the messages that
matter most (an angry refund, a broken checkout) sit in the same inbox as the rest.

This service does the sorting: one HTTP call in, a category and a confidence out. Below the
confidence threshold it says `needs_human_review: true` and a person reads it, which is the
behaviour a shop owner actually wants. A wrong auto-route costs more than a manual read.

## How it works

1. **Features** - TF-IDF over word 1-2 grams plus character 3-5 grams. Character n-grams keep
   typos, Arabic transliteration and odd spacing from breaking a match.
2. **Model** - multinomial logistic regression, balanced class weights. Small, fast (sub-millisecond
   per ticket), and its probabilities are usable for a threshold, which a raw SVM's are not.
3. **Policy** - `confidence >= threshold` routes automatically; below it, the ticket is flagged for a
   human and the two runner-up categories are returned to help that person.
4. **Release gate** - `tests/test_training.py` fails the build if holdout accuracy or macro F1 drops
   below the bar, so a dependency upgrade cannot quietly degrade routing.

## Measured quality

Trained on 125 hand-written tickets (25 per category), 80/20 stratified split, seed 42:

| Metric | Value |
| --- | --- |
| Holdout accuracy (25 tickets) | **0.80** |
| Holdout macro F1 | **0.79** |
| 5-fold cross-validated macro F1 | **0.777 ± 0.074** |

Per category on the holdout:

| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| account | 1.00 | 1.00 | 1.00 | 5 |
| billing | 0.67 | 0.40 | 0.50 | 5 |
| refund | 0.67 | 0.80 | 0.73 | 5 |
| shipping | 0.83 | 1.00 | 0.91 | 5 |
| technical | 0.80 | 0.80 | 0.80 | 5 |

The weak spot is honest and predictable: **billing vs refund** share vocabulary ("charged",
"money back", "invoice"). That is exactly what the confidence threshold is for, and it is why the
service returns the runner-up category instead of a bare label.

### Choosing the threshold

Out-of-fold predictions over the whole dataset, so the number is not tuned on the test split:

| Threshold | Share of tickets auto-routed | Accuracy on those tickets |
| --- | --- | --- |
| 0.30 | 94% | 82% |
| 0.35 | 82% | 86% |
| 0.40 | 70% | 90% |
| **0.45 (default)** | **53%** | **94%** |
| 0.50 | 45% | 93% |
| 0.60 | 24% | 93% |

At 0.45 the service routes about half the traffic on its own at 94% accuracy and hands the rest to a
person. Raise `TRIAGE_CONFIDENCE_THRESHOLD` if a wrong route is expensive; lower it if reading every
ticket is expensive.

## Quick start

Requires Python 3.11+ (the version the CI job and the Docker image use; the pinned FastAPI release does not support 3.10).

```bash
git clone <your-repo-url> ticket-triage-api
cd ticket-triage-api

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make train     # writes models/triage.joblib and models/metrics.json
make run       # uvicorn on http://127.0.0.1:8000
```

- Interactive docs: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>
- Model card as JSON: <http://127.0.0.1:8000/model>

## API

### `POST /classify`

```bash
curl -s -X POST http://127.0.0.1:8000/classify \
  -H 'Content-Type: application/json' \
  -d '{"text":"I was charged twice for the same order"}'
```

```json
{
  "category": "billing",
  "confidence": 0.8484,
  "alternatives": [
    {"category": "refund", "confidence": 0.052},
    {"category": "shipping", "confidence": 0.0431}
  ],
  "needs_human_review": false
}
```

An ambiguous ticket is escalated instead:

```bash
curl -s -X POST http://127.0.0.1:8000/classify -H 'Content-Type: application/json' -d '{"text":"hello"}'
```

```json
{
  "category": "technical",
  "confidence": 0.239,
  "alternatives": [{"category": "billing", "confidence": 0.207}, {"category": "shipping", "confidence": 0.1915}],
  "needs_human_review": true
}
```

Pass `"threshold": 0.7` in the body to override the server default for one request.

### `POST /classify/batch`

Up to 100 tickets per call; your `id` comes back untouched so you can join the result to your inbox.

```bash
curl -s -X POST http://127.0.0.1:8000/classify/batch \
  -H 'Content-Type: application/json' \
  -d '{"items":[{"id":"t-1","text":"where is my parcel"},{"id":"t-2","text":"I want a refund for order 9921"}]}'
```

```json
{
  "results": [
    {"id": "t-1", "prediction": {"category": "shipping", "confidence": 0.5885, "needs_human_review": false, "alternatives": []}},
    {"id": "t-2", "prediction": {"category": "refund", "confidence": 0.8978, "needs_human_review": false, "alternatives": []}}
  ],
  "needs_human_review": 0
}
```

### `GET /health`, `GET /live` and `GET /model`

`/health` is the **readiness** probe: `200` with `status: ok` when a model is loaded, and **`503`**
with `status: degraded` when it is not, because a deploy that forgot `make train` has to fail its
container check instead of answering every `/classify` with `503` while being declared healthy. The
status code is the part a container check, a load balancer and `healthCheckPath` actually read.

`/live` is **liveness**: `200 {"status":"alive"}` whenever the process is serving, whatever the model
is doing.

`/model` returns the version, categories, training timestamp and the full metrics object.

## Tests

```bash
pytest
```

```
18 passed
```

- `tests/test_api.py` - HTTP behaviour: clear tickets route, vague ones escalate, threshold override,
  validation (422 on short text, whitespace-only text and empty batches), batch id preservation, model card
- `tests/test_model.py` - ranking and normalisation of the prediction wrapper
- `tests/test_training.py` - dataset integrity, holdout quality gates, threshold-table invariants

## Project layout

```
ticket-triage-api/
├── app/
│   ├── config.py     settings read from the environment at call time
│   ├── main.py       FastAPI app, routes, model loading on startup
│   ├── model.py      prediction wrapper and confidence policy
│   └── schemas.py    Pydantic request/response models
├── training/train.py pipeline, evaluation, threshold analysis, artifact writing
├── data/tickets.csv  125 labelled tickets
├── models/           metrics.json (committed) and triage.joblib (generated)
├── tests/
├── Dockerfile
└── Makefile
```

## Security notes

- The service stores nothing about the caller: no accounts, no ticket history, no request logs with
  message text.
- Input is bounded (3-2000 visible characters per ticket, 100 tickets per batch), and whitespace-only
  text is rejected instead of being classified.
- CORS defaults to open for the public demo; set `TRIAGE_ALLOWED_ORIGINS` to a comma-separated list to
  lock it to your own pages.
- `main` is protected and only the owner can change the code. See [SECURITY.md](SECURITY.md).

## Design decisions

- **A confidence threshold instead of a bare label.** Support routing is asymmetric: a wrong route
  creates a delayed customer and a duplicate reply, a human read costs a minute.
- **Character n-grams as well as words.** Real tickets are short and typo-heavy ("parcel", "parcle",
  "barcod").
- **The model file is not committed.** `make train` reproduces it from the CSV and the seed; only the
  metrics are committed, so a reviewer can see the quality without trusting an opaque binary.
- **Metrics are a test.** The quality bar lives in `tests/test_training.py`, not in a README claim.
- **Settings are read per call.** That is what lets the tests point the app at a throwaway model.

## Deploy on Render (free tier)

### Live instance

<https://ticket-triage-api-yi5w.onrender.com> - Docker web service on Render's free plan, Oregon. Checked on 31 Dec 2026:

```
$ curl -s https://ticket-triage-api-yi5w.onrender.com/health
{"status":"ok","model_loaded":true,"model_version":"1.0.0"}

$ curl -s -X POST https://ticket-triage-api-yi5w.onrender.com/classify \
    -H 'Content-Type: application/json' \
    -d '{"text":"I was charged twice for my subscription and nobody replies to my emails"}'
{"category":"billing","confidence":0.7367,"alternatives":[{"category":"account","confidence":0.0878},{"category":"shipping","confidence":0.0791}],"needs_human_review":false}
```

A free instance sleeps after about 15 minutes without traffic, and the first request afterwards can
hang rather than merely be slow: measured on 31 Dec 2026, repeated requests did not wake it and a
redeploy did. It stays awake because `healthwatch` probes its `/health` every 60 seconds and an
external keep-alive pings `healthwatch` every 5 minutes. If it is asleep anyway, trigger a deploy.

Interactive docs: `/docs`.

`render.yaml` describes the Docker service, the health check and the confidence threshold:

```bash
# in the Render dashboard: New -> Blueprint -> pick this repository
```

The image trains the model at build time, so the service starts with a working classifier and no
external storage.

## Limitations

- 125 hand-written tickets is a demo dataset, not a production one. Real deployment needs a few
  thousand real tickets per category, and a re-train cadence.
- English only. Egyptian Arabic support needs its own labelled set (character n-grams will help, but
  it must be measured, not assumed).
- No active learning loop yet: the human-reviewed tickets are not fed back into training.
- No drift monitoring: a new product line can add a sixth category that the model will silently
  misroute into an existing one.

## Roadmap

- Arabic tickets with a separate labelled set and per-language metrics
- Feedback endpoint that stores human corrections for the next training run
- Confidence calibration (temperature scaling) so the threshold means the same thing across retrains
- A tiny web page for the support team: paste a ticket, see the route
