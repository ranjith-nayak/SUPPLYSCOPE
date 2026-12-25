<div align="center">

# SUPPLYSCOPE

### Your supply chain. One conversation.

Ask a supply chain question in plain English. The AI plans the analysis, Python does the maths, and you get an answer you can check.

<a href="https://supplyscope.streamlit.app"><img src="https://img.shields.io/badge/Try_the_live_demo-45E0C1?style=for-the-badge&logo=streamlit&logoColor=black" alt="Try the live demo"></a>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?style=for-the-badge&logo=mysql&logoColor=white)
![Tableau](https://img.shields.io/badge/Tableau-E97627?style=for-the-badge&logo=tableau&logoColor=white)

[How it works](#how-it-works) · [Four ways to use it](#four-ways-to-use-it) · [Run it yourself](#run-it-yourself) · [Dashboards](#the-dashboards) · [Limitations](#limitations)

<img src="docs/images/chat.png" alt="SUPPLYSCOPE chat workspace with suggested questions about revenue, suppliers, inventory and deliveries" width="100%">

</div>

---

> **About the demo:** it allows 10 AI questions per visit. If nobody has used it for a while, it may be asleep, so click the button to wake it and give it a minute.

## The idea

Language models can sound certain and still get the numbers wrong. In a supply chain, a confident wrong number costs money.

So SUPPLYSCOPE splits the job:

> **The AI talks. The code calculates.**

Gemini works out what you are asking and writes a structured plan. Pandas runs that plan on the real tables. Gemini then explains the result, using only the numbers Pandas returned.

## How it works

```mermaid
flowchart TD
    Q["Your question"] --> P["Gemini writes an analysis plan"]
    P --> V["Pydantic checks the plan's structure"]
    V --> E["Pandas joins, filters and calculates"]
    D[("8 datasets")] --> E
    E --> G["Gemini explains the result"]
    G --> A["Plain-English answer"]
```

Ask **"Which product earned the most?"** and the plan is simple: join Orders to Products, add up Revenue, group by product, sort from highest. Pandas gets **CoolMax Refrigerator, 2.71 million**, from all 20,000 orders. Follow-up questions keep the context of earlier ones.

## Four ways to use it

| Mode | What it does | Needs an API key |
|---|---|:---:|
| **Chat** | Answers questions about orders, suppliers, stock, shipments and forecasts | Yes |
| **Document QA** | Answers from Word, PDF, Excel and text files, and shows its sources | Yes |
| **Investigation** | Runs a full health check and flags what needs attention | No |
| **Root Cause Analysis** | Compares regions, suppliers, warehouses and transport to find weak spots | No |

### Investigation mode

One view of the whole operation. In the sample data, it finds that **2,046 of 20,000 orders (10.23%)** are delayed or pending.

<img src="docs/images/investigation.png" alt="Investigation mode showing order totals, an unfulfilled rate of 10.23 percent and key findings" width="100%">

### Root cause analysis

Rates, not just counts, so a busy supplier is not blamed for being busy.

<img src="docs/images/root-cause.png" alt="Root cause analysis listing the region, supplier, warehouse and transport mode with the highest problem rates" width="100%">

### Document QA

Drop files into `Documents/uploaded` and ask about them. Every answer lists the files it came from.

<img src="docs/images/document-qa.png" alt="Document QA mode with 121 searchable passages indexed" width="100%">

## Run it yourself

You need Python 3.11 or newer. Chat and Document QA also need a [Gemini API key](https://aistudio.google.com/apikey).

**1. Get the code**

```bash
git clone https://github.com/ranjith-nayak/SUPPLYSCOPE.git
cd SUPPLYSCOPE
```

**2. Create an environment and install**

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS or Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**3. Add your key**

Copy `.env.example` to `.env` and put your key in it:

```env
GEMINI_API_KEY=your_api_key_here
```

`.env` is ignored by Git, so your key stays on your computer.

**4. Start the app**

```bash
python -m streamlit run app.py
```

### Put it online

The app runs on [Streamlit Community Cloud](https://share.streamlit.io). Point it at `app.py` and add this in **Advanced settings → Secrets**:

```toml
GEMINI_API_KEY = "your_api_key_here"
```

`demo_guard.py` protects the shared key: 10 AI questions per visit and 150 a day. Change them with `DEMO_SESSION_LIMIT` and `DEMO_DAILY_LIMIT`. Set `SUPPLYSCOPE_DEBUG=1` on your own computer to see full error details.

### Questions to try

- Which region generates the highest revenue, and how much does it contribute?
- Which products are below their reorder point across warehouses?
- Compare delivery performance by transport mode.
- Show monthly revenue.

## The dashboards

SUPPLYSCOPE began as a SQL and Tableau project. The five dashboards are in `Tableau/Supplyscope.twbx`.

<img src="docs/images/dashboard-executive.png" alt="Executive Control Tower dashboard with revenue, orders and fulfillment rate" width="100%">

| Inventory | Suppliers |
|:---:|:---:|
| <img src="docs/images/dashboard-inventory.png" alt="Inventory dashboard"> | <img src="docs/images/dashboard-suppliers.png" alt="Supplier performance dashboard"> |
| **Logistics** | **Demand forecasting** |
| <img src="docs/images/dashboard-logistics.png" alt="Logistics dashboard"> | <img src="docs/images/dashboard-forecasting.png" alt="Demand forecasting dashboard"> |

**Watch:** [walkthrough of the original version](https://youtu.be/tm4KE1aMjng), recorded before the AI was added.

## The data

All data is synthetic, generated with Python and Faker. No real company's information is used.

| Dataset | Rows | Dataset | Rows |
|---|---:|---|---:|
| Orders | 20,000 | Inventory | 25 |
| Shipments | 20,000 | Suppliers | 10 |
| Demand forecast | 300 | Warehouses | 5 |
| Products | 25 | Regions | 5 |

## Project structure

```text
SUPPLYSCOPE/
├── app.py                          Streamlit app
├── Dataset/
│   ├── *.csv                       The 8 datasets
│   ├── gemini_planner.py           Turns a question into a plan
│   ├── multi_dataset_executor.py   Runs the plan with Pandas
│   ├── gemini_response_generator.py  Explains the result
│   ├── Investigation/              Health check and root cause engines
│   └── Document_Intelligence/      File loading, search and answers
├── Documents/uploaded/             Sample documents for Document QA
├── SQL/                            Database setup and analytics queries
├── Python/                         Data generation, EDA and forecasting notebooks
├── Tableau/                        Dashboard workbook
└── Documentation/                  Data dictionary, model and business rules
```

## Tests

These run without an API key:

```bash
python -m Dataset.test_orders_execution
python -m Dataset.test_query_results
python test_document_loader.py
```

The first runs 25 order questions through the rule-based planner and Pandas. The second checks percentage shares and filters that compare two columns. The third checks that every sample document can be read. The `test_gemini*.py` scripts call Gemini, so they need a key.

## Limitations

- The data is generated, so the findings show how the tool works, not how a real business performs.
- Gemini can misread a question. Open **Explore result details** under an answer to see what was calculated.
- Root cause analysis shows where problems cluster. It does not prove what caused them.
- Tableau labels revenue in $ and the chat answers in ₹. The underlying values are the same, with no conversion.
- Forecasts use moving averages, not a trained model.

## What's next

- Automated tests on every change
- Trained forecasting models
- Upload your own dataset

## Author

**Ranjith A R** · [GitHub](https://github.com/ranjith-nayak) · [LinkedIn](https://www.linkedin.com/in/ranjith-a-r) · [Portfolio](https://ranjith-a-r.vercel.app)

Licensed under [Apache 2.0](LICENSE).

If this gave you an idea, a ⭐ helps other people find it.
