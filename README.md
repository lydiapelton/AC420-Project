# AC420-Project
# Automated Financial Advisor (AC420 Project)

**Team:** Lydia Pelton & Sydney Pitts · Boston University, AC420 (Fall 2026)

- **Live app:** https://robo-financial-advisor.streamlit.app/
- **Model training notebook (Colab):** [Open in Colab](https://colab.research.google.com/github/lydiapelton/AC420-Project/blob/main/AC420_Model_Training.ipynb)

## What it does
A robo-advisor that recommends which stocks to hold, how much of each, and how much risk to take.

| Tab | What it does |
|---|---|
| Home | What the app does, which tab to use, key terms |
| Start from scratch | Age + risk tolerance → target beta → picks 10–30 stocks and weights with the highest Sharpe ratio, adding T-bills when less risk is needed |
| Improve my portfolio | Scores an existing portfolio (CAPM, Fama-French, Sharpe, alpha) and recommends weight changes, new stocks for new money, and substitutes to reach the user's goals |
| App Source Code | The full app code, read live from this repository |
| Code Sources & Attribution | Libraries, data sources, references and AI assistance |
| Theory & Help | Every formula, assumption and data source, plus help |

## Models
- **CAPM** and **Fama-French 3-factor** regressions (statsmodels OLS) on monthly excess returns for every stock in the S&P 1500
- **Expected returns** from factor loadings × long-run factor premiums (since July 1963)
- **Portfolio optimization:** maximize the Sharpe ratio at the user's target beta (SciPy), with Ledoit-Wolf covariance

## Data
- **WRDS:** Fama-French Factors, Monthly Frequency (`wrds_ff_factors.csv`), used to train the models
- **Yahoo Finance** (yfinance): monthly stock prices and the 13-week T-bill rate
- **Wikipedia:** current S&P 500, 400 and 600 company lists

## Files
| File | Purpose |
|---|---|
| `streamlit_app.py` | The Streamlit app |
| `requirements.txt` | Python packages |
| `wrds_ff_factors.csv` | WRDS Fama-French monthly factors (07/1926–09/2026) |
| `AC420_Model_Training.ipynb` | Colab notebook showing the WRDS training step and regressions |

*Class project, not investment advice. AI assistance (Claude, Anthropic) was used to help write and debug the code; see the Code Sources & Attribution tab.*
