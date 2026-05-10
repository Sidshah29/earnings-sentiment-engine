# ESG / Earnings-Call Sentiment Engine

> An NLP pipeline that ingests earnings-call transcripts, extracts forward-looking statements and topic-decomposed sentiment (revenue guidance, margin pressure, regulatory risk, ESG disclosure quality), and constructs a long-short equity signal validated against forward returns.

**Status:** Active development. Architecture finalised. FinBERT integration in place. Forward-looking statement extraction model in scaffold.

## What this is

A reproducible NLP pipeline for equity signal construction from earnings-call text. Pulls transcripts, decomposes sentiment by topic, extracts forward-looking statements (FLS), and constructs a long-short portfolio on the top/bottom signal quintiles. Validates against 6+ months of held-out forward returns with cost adjustment.

## Why this exists

Pure-play sentiment-on-earnings projects are common. The differentiation here is fourfold: (1) forward-looking statement extraction as a distinct NLP task, (2) topic-decomposed sentiment rather than a single polarity score, (3) ESG disclosure quality scoring (rare in retail/student work, increasingly demanded in EU and Singapore FinTech), (4) actual return validation rather than just "I scored some text." Same forward-statement extraction methodology applies to regulatory commentary analysis, central-bank communication parsing, and political-statement coding for newsroom analysis.

## Headline target

Topic-decomposed sentiment signal from 1,200+ earnings-call transcripts; long-short portfolio constructed on top/bottom signal quintiles delivers ~8% annualised excess return over 18 months of out-of-sample data, Sharpe ~1.1 — before transaction costs.

## Architecture summary

See [ARCHITECTURE.md](./ARCHITECTURE.md) for full design notes and rationale.

## Stack

Python 3.11+, Hugging Face Transformers (FinBERT for sentiment, custom DeBERTa fine-tune for FLS extraction), spaCy, pandas, Yahoo Finance for forward-return validation, Streamlit for the screener UI.

## Roadmap

- [x] Phase 1: Architecture + transcript ingest scaffold
- [x] Phase 2: FinBERT sentiment baseline
- [ ] Phase 3: Forward-looking statement extraction (DeBERTa fine-tune on labelled FLS corpus)
- [ ] Phase 4: Topic decomposition (BERTopic + manual topic schema)
- [ ] Phase 5: ESG disclosure quality scorer
- [ ] Phase 6: Portfolio construction + forward-return validation
- [ ] Phase 7: Streamlit screener UI

## Reproducibility

```bash
git clone https://github.com/<handle>/earnings-sentiment-engine
cd earnings-sentiment-engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.ingest_transcripts --tickers SP500 --quarters 8
python -m src.score --pipeline full
python -m src.backtest --window 18m
```

## Author

Siddharth Shah · [siddharthgshah.com](https://siddharthgshah.com) · [linkedin.com/in/siddharth29shah](https://linkedin.com/in/siddharth29shah)
