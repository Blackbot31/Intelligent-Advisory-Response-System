# IARMS

Intelligent Advisory and Response Management System for infectious disease outbreaks.

An officer enters the state of an outbreak. The system suggests a coordination action, gives health advice, sets the severity, shares out resources, registers stakeholders and saves an encrypted report. It also forecasts new cases for the next 14 days. When the real count comes in, it is compared with the forecast and the models are updated.

IARMS supports decisions. An officer should review every suggestion.

## Run it

Python 3.10 or newer.

```
pip install -r requirements.txt
python main.py
```

Open http://127.0.0.1:8000. The first start prints a password for each demo account. You can set your own instead, see `.env.example`.

The forecast needs at least 13 daily case counts.

## Test it

```
python -m pytest tests
```

## Repeat the results

```
python -m evaluation.outcome_study cholera
python -m evaluation.learning_study cholera
python -m evaluation.coordination
python -m evaluation.holdout
python -m evaluation.forecast_comparison cholera
python -m evaluation.forecast_comparison cholera simple
```

Use `covid`, `influenza` or `mpox` in place of `cholera`. Results are saved in `evaluation/results`. The rules we set before testing are in `evaluation/PROTOCOL.md`, and the data sources are in `data/README.md`. The mpox file has to be downloaded first. The forecast comparison also needs `pip install statsforecast`.

To train the models again:

```
python -m training.train_forecaster
python -m training.train_cce
```

## Folders

| Folder | Content |
|---|---|
| `subsystems` | The six units, the forecaster and the outcome score |
| `database` | Tables and saved records |
| `models` | Trained weights |
| `training` | Training scripts and the 27 scenarios |
| `evaluation` | Studies and results |
| `data` | Public case counts |
