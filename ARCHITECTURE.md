# Architecture

## Design goals

- Topic-decomposed signal: a single sentiment score is information loss; topic-level sentiment carries actionable signal
- Forward-looking statement isolation: FLS sentences are disproportionately predictive; mixing them with backward-looking accounting commentary dilutes signal
- Honest validation: forward-return validation on out-of-sample windows, with explicit cost adjustment
- ESG quality, not ESG sentiment: the question is whether disclosures are substantive, not whether they sound positive

## System diagram

```mermaid
graph TD
    A[Earnings Call Transcripts] --> B[Speaker + Section Parser]
    B --> C[Sentence Tokenizer]
    C --> D[FLS Classifier<br/>DeBERTa fine-tune]
    D --> E[Forward-Looking Sentences]
    D --> F[Backward-Looking Sentences]
    E --> G[Topic Classifier]
    G --> H[Topic-Decomposed FLS]
    H --> I[FinBERT Sentiment]
    I --> J[Topic-Sentiment Matrix<br/>per company per quarter]
    J --> K[ESG Disclosure Scorer]
    J & K --> L[Composite Signal]
    L --> M[Quintile Portfolio Construction]
    M --> N[Forward-Return Validation]
    N --> O[Tear Sheet + Cost-Adjusted Sharpe]
```

## Component breakdown

**Speaker + section parser.** Earnings calls have a predictable structure: prepared remarks (CEO, CFO, others) followed by Q&A. The parser segments by speaker role and section. Prepared remarks and analyst questions are scored separately because their information content differs systematically.

**FLS classifier.** Forward-looking statements (FLS) are sentences containing forward-projecting language ("we expect," "guidance for," "anticipate," "plan to"). DeBERTa-v3 fine-tuned on the FLS-Sentences corpus from prior academic work (Yang et al. 2020). Classification is binary at the sentence level. FLS sentences are disproportionately predictive — separating them is a major lift over treating all sentences equally.

**Topic classifier.** Pre-defined topic schema covering: revenue guidance, margin pressure, capex plans, regulatory risk, M&A activity, supply chain, labour, ESG. Trained as a multi-label classifier on a small (~1K sentence) hand-labelled set, with weak supervision via topic keyword lists for scaling.

**FinBERT sentiment.** ProsusAI/finbert as the base sentiment model — domain-specific, well-validated on financial text. Output is a continuous polarity score in [-1, 1].

**Topic-sentiment matrix.** Per company per quarter, a 8-topic × 1-polarity vector summarising the FLS content. This is the per-observation feature vector for downstream signal construction.

**ESG disclosure scorer.** Distinct from ESG sentiment. Scores disclosure _quality_: presence of quantitative metrics, time-bound commitments, third-party assurance references, segment-level breakdowns. Higher quality scores indicate substantive disclosure regardless of sentiment polarity.

**Composite signal.** Weighted combination of topic-sentiments and ESG quality. Weights tuned on a validation window via cross-validated regression against forward returns; held-out test window is the 18-month out-of-sample period reported in the headline metric.

**Forward-return validation.** Quintile portfolios constructed monthly. Long the top-quintile, short the bottom-quintile, equal-weighted within quintiles. Returns measured at 1-month, 3-month, 6-month horizons. Cost adjustment uses the same realistic cost model as the quant-backtest project (consistency across the FinTech vector portfolio).

## Key design decisions

- **FLS extraction as separate stage.** The strongest version of this signal requires isolating FLS — mixing them with accounting commentary dilutes the prediction. Most retail finance NLP projects skip this step.
- **Topic-decomposed over single polarity.** The single sentiment score "this earnings call sounded positive" is too coarse. Margin-pressure-negative-while-revenue-positive is a different signal than uniformly-positive.
- **ESG quality, not ESG sentiment.** ESG sentiment scoring rewards greenwashing. ESG quality scoring rewards substance. The latter is what EU FinTech increasingly demands.
- **Quintile portfolios over linear regression.** Linear regression assumes monotonic signal-return relationships. Quintile sorting is robust to non-linearity and is the standard quant practice.

## Open questions

- Cross-sectional vs time-series signal: the current setup is cross-sectional within each quarter. Time-series signals (this company vs its own history) may add information.
- FLS extraction accuracy ceiling: published research achieves roughly 92% F1 on FLS classification. Gap between published and our results is small; whether further fine-tuning is worth the effort is unclear.
- Topic schema completeness: the 8 topics cover most material disclosed content but miss firm-specific themes. Investigating dynamic topic discovery as a Phase 7 stretch goal.
