# 

# \# Optivest

# \### A Data-Driven Portfolio Optimization and Risk Forecasting System

# 

# !\[Python](https://img.shields.io/badge/Python-3.11-blue)

# !\[Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

# !\[Finance](https://img.shields.io/badge/Domain-Quantitative%20Finance-green)

# !\[Status](https://img.shields.io/badge/Status-Completed-brightgreen)

# 

# \## Project Overview

# 

# Optivest is a financial analytics and decision-support system that integrates quantitative finance, statistical modeling, portfolio optimization, Monte Carlo simulation, and artificial intelligence.

# 

# The system helps users explore investment strategies, evaluate financial risk, and understand the relationship between portfolio risk and return through an interactive dashboard.

# 

# This project was developed as a Data Science senior capstone at Mississippi State University.

# 

# \## Key Features

# 

# \- Historical financial market analysis

# \- Modern Portfolio Theory

# \- Mean-variance portfolio optimization

# \- Efficient Frontier visualization

# \- Capital Asset Pricing Model (CAPM)

# \- Sharpe Ratio analysis

# \- Monte Carlo risk forecasting

# \- Value at Risk (VaR)

# \- Conditional Value at Risk (CVaR)

# \- FinBERT financial sentiment analysis

# \- Historical portfolio backtesting

# \- Interactive Streamlit dashboard

# 



\## Dashboard Screenshots



\### Dashboard Overview



!\[Optivest Overview](screenshots/overview.png)



\### Portfolio Optimization



!\[Portfolio Optimization](screenshots/portfolio\_optimization.png)



\### Monte Carlo Risk Forecasting



!\[Risk Forecasting](screenshots/risk\_forecasting.png)



\### AI Financial Sentiment Analysis



!\[Financial Sentiment](screenshots/financial\_sentiment.png)



\### Backtesting and Validation



!\[Backtesting and Validation](screenshots/backtesting.png)



# \## Technology Stack

# 

# | Technology | Purpose |

# |---|---|

# | Python | Core programming language |

# | Pandas | Data processing |

# | NumPy | Numerical computing |

# | SciPy | Portfolio optimization |

# | Matplotlib | Statistical visualization |

# | Seaborn | Exploratory data analysis |

# | Plotly | Interactive visualization |

# | yfinance | Financial data acquisition |

# | PyTorch | AI model inference |

# | Transformers | Financial sentiment analysis |

# | FinBERT | Financial text classification |

# | Scikit-learn | Model evaluation |

# | Streamlit | Interactive dashboard |

# | Jupyter Notebook | Research and experimentation |

# 

# \## Research Methodology

# 

# Optivest consists of six analytical notebooks:

# 

# | Notebook | Description |

# |---|---|

# | 01 | Historical market data analysis |

# | 02 | Portfolio optimization and Efficient Frontier |

# | 03 | CAPM and beta analysis |

# | 04 | Monte Carlo risk forecasting |

# | 05 | FinBERT financial sentiment analysis |

# | 06 | Backtesting and system validation |

# 

# The system evaluates four financial assets:

# 

# \- AAPL — Apple

# \- MSFT — Microsoft

# \- GOOGL — Alphabet

# \- SPY — S\&P 500 ETF

# 

# Three portfolio strategies are evaluated:

# 

# \- Equal Weight

# \- Minimum Volatility

# \- Maximum Sharpe

# 

# \## Research Results

# 

# \### Historical Backtesting

# 

# | Portfolio | Cumulative Return |

# |---|---:|

# | Maximum Sharpe | 43.47% |

# | Equal Weight | 41.15% |

# | SPY Benchmark | 28.73% |

# 

# The Maximum Sharpe portfolio achieved the highest cumulative return, while the Equal Weight portfolio achieved the highest realized Sharpe Ratio of 0.8576.

# 

# \### Monte Carlo Risk Forecasting

# 

# The Maximum Sharpe portfolio was evaluated using 10,000 simulated paths over 252 trading days with an initial investment of $10,000.

# 

# | Metric | Result |

# |---|---:|

# | Expected Ending Value | $11,872.56 |

# | Probability of Loss | 27.45% |

# | 95% Value at Risk | $2,225.41 |

# | 95% Conditional Value at Risk | $2,965.77 |

# 

# \### FinBERT Evaluation

# 

# | Metric | Result |

# |---|---:|

# | Unique Headlines | 102 |

# | Classification Accuracy | 64.71% |

# | Balanced Accuracy | 59.02% |

# | Macro F1 Score | 0.5265 |

# 

# FinBERT achieved a higher macro F1 score than the majority-class baseline, although its overall accuracy was lower.

# 

# Financial sentiment is presented as supplementary information rather than a direct portfolio allocation signal.

# 

# \### System Validation

# 

# \- 6 analytical notebooks

# \- 8 interactive dashboard pages

# \- 24 out of 24 automated checks passed

# 

# \## Interactive Dashboard

# 

# The Optivest dashboard includes eight pages:

# 

# 1\. Overview

# 2\. Market Analysis

# 3\. Portfolio Optimization

# 4\. CAPM Analysis

# 5\. Risk Forecasting

# 6\. AI Financial Sentiment

# 7\. Portfolio Comparison

# 8\. Backtesting and Validation

# 

# \## Installation

# 

# Clone the repository:

# 

# ```bash

# git clone https://github.com/JalenMSU/Optivest.git

# cd Optivest

# ```

# 

# Create and activate a Conda environment:

# 

# ```bash

# conda create -n optivest python=3.11 -y

# conda activate optivest

# ```

# 

# Install dependencies:

# 

# ```bash

# python -m pip install -r requirements.txt

# ```

# 

# \## Running the Project

# 

# Launch Jupyter Notebook:

# 

# ```bash

# jupyter notebook

# ```

# 

# Execute the analytical notebooks in numerical order.

# 

# Generate the required data and results files before launching the dashboard. Financial sentiment evaluation may require manually labeled evaluation data.

# 

# Launch the dashboard:

# 

# ```bash

# python -m streamlit run app.py

# ```

# 

# Open the following address in your browser:

# 

# http://localhost:8501

# 

# \## Data Sources

# 

# \- Yahoo Finance

# \- Historical adjusted closing prices

# \- Financial news headlines

# \- Pretrained ProsusAI FinBERT model

# 

# Third-party data are subject to their respective provider terms. Restricted source data are not included in the public repository.

# 

# \## Limitations

# 

# \- Historical performance does not guarantee future returns.

# \- Portfolio optimization is sensitive to historical input estimates.

# \- Monte Carlo distributional assumptions may underestimate extreme losses.

# \- Financial sentiment classification may contain errors.

# \- The current asset universe is limited.

# \- Historical sentiment-based portfolio optimization remains future work.

# 

# \## Future Improvements

# 

# \- Expanded asset universe

# \- Automated financial data pipelines

# \- Macroeconomic indicator integration

# \- Historical sentiment-based forecasting

# \- Advanced tail-risk modeling

# \- Walk-forward portfolio validation

# \- Cloud deployment

# 

# \## Academic Information

# 

# \*\*Author:\*\* Jalen Nixon

# 

# \*\*University:\*\* Mississippi State University

# 

# \*\*Degree:\*\* Bachelor of Science in Data Science

# 

# \*\*Concentration:\*\* Statistical Modeling

# 

# \*\*Faculty Advisor:\*\* Dr. Mohammad Sepehrifar

# 

# \*\*Completion:\*\* December 2026

# 

# \## Disclaimer

# 

# Optivest is intended for educational and research purposes only. It does not provide personalized financial advice or guarantee investment performance.

