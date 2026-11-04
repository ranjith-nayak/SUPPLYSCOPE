# SUPPLYSCOPE

### AI-Powered Supply Chain Intelligence & Predictive Operations Platform

> Transforming Supply Chain Data into Strategic Business Decisions

<p align="left">
  <img src="https://img.shields.io/badge/Python-Data%20Processing-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/MySQL-Database-orange?style=for-the-badge&logo=mysql" />
  <img src="https://img.shields.io/badge/Tableau-Visualization-blue?style=for-the-badge&logo=tableau" />
  <img src="https://img.shields.io/badge/Streamlit-AI%20Application-red?style=for-the-badge&logo=streamlit" />
  <img src="https://img.shields.io/badge/Google%20Gemini-LLM%20Integration-8E75B2?style=for-the-badge&logo=googlegemini" />
  <img src="https://img.shields.io/badge/Domain-Supply%20Chain-purple?style=for-the-badge" />
</p>

---

# Project Overview

SUPPLYSCOPE is an end-to-end **Supply Chain Intelligence & Predictive Operations Platform** designed to provide visibility, analytical intelligence, and decision support across supply chain operations.

The platform integrates multiple business functions into a unified analytical environment, helping users understand operational performance, identify inefficiencies, evaluate business trends, and make data-driven decisions.

SUPPLYSCOPE combines:

* SQL-based Business Analytics
* Python Data Processing and Exploration
* Demand Forecasting
* Interactive Tableau Dashboards
* AI-Powered Conversational Analytics

A key feature of the platform is its AI chatbot, which allows users to interact with supply chain datasets using natural language instead of manually writing queries or navigating multiple dashboards.

---

# Business Problem

Supply chain operations generate large volumes of data across procurement, inventory, warehousing, transportation, and customer orders.

However, disconnected information and limited analytical visibility can create challenges such as:

* Inventory shortages and overstocking.
* Supplier performance inefficiencies.
* Delayed shipments and delivery issues.
* Increasing transportation costs.
* Inaccurate demand planning.
* Difficulty identifying operational bottlenecks.
* Time-consuming business reporting and analysis.

SUPPLYSCOPE addresses these challenges through integrated analytics, predictive techniques, interactive visualizations, and AI-assisted data exploration.

---

# Solution Architecture

The platform follows a layered architecture that connects data generation, processing, storage, analytics, visualization, and AI-powered interaction.

```text
                 DATA GENERATION
                        |
                        v
               SYNTHETIC DATASETS
                        |
                        v
               PYTHON DATA PROCESSING
                        |
                        v
                  MYSQL DATABASE
                        |
             +----------+----------+
             |                     |
             v                     v
       SQL ANALYTICS          PYTHON ANALYTICS
             |                     |
             v                     v
       BUSINESS KPIs         DEMAND FORECASTING
             |                     |
             +----------+----------+
                        |
                        v
                TABLEAU DASHBOARDS
                        |
                        |
                AI CHATBOT LAYER
                        |
                        v
                STREAMLIT INTERFACE
                        |
                        v
                  GEMINI LLM
                        |
                        v
              STRUCTURED QUERY PLAN
                        |
                        v
              PYTHON / PANDAS ENGINE
                        |
                        v
              CALCULATED DATA RESULTS
                        |
                        v
              GEMINI RESPONSE GENERATION
                        |
                        v
               NATURAL LANGUAGE ANSWERS
```

---

# Technology Stack

| Category                    | Technologies                      |
| --------------------------- | --------------------------------- |
| Programming                 | Python                            |
| Data Processing             | Pandas, NumPy                     |
| Data Generation             | Python, Faker                     |
| Database                    | MySQL                             |
| Query Language              | SQL                               |
| Data Visualization          | Tableau                           |
| Forecasting                 | Python, Moving Average Techniques |
| AI Model Integration        | Google Gemini API                 |
| AI Application Framework    | Streamlit                         |
| Data Execution              | Pandas                            |
| Structured Query Validation | Pydantic                          |
| Version Control             | Git, GitHub                       |

---

# Data Layer

SUPPLYSCOPE uses synthetically generated supply chain datasets representing the operations of a simulated logistics company.

The datasets were generated using Python and Faker to create realistic sample business records without exposing confidential company information.

### Dataset Overview

| Dataset         |    Records | Description                       |
| --------------- | ---------: | --------------------------------- |
| Orders          |     20,000 | Customer order transactions       |
| Products        |         25 | Product and category information  |
| Suppliers       |         10 | Supplier information              |
| Inventory       |         25 | Product inventory records         |
| Shipments       |     20,000 | Shipment and delivery information |
| Warehouses      |          5 | Warehouse information             |
| Regions         |          5 | Regional business information     |
| Demand Forecast |        300 | Demand forecasting records        |
| **Total**       | **40,370** | **Across 8 datasets**             |

The datasets form the foundation for SQL analysis, Python-based exploration, Tableau dashboards, and AI-powered conversational analytics.

---

# Core Platform Modules

## 1. Executive Control Tower

Provides an executive-level overview of overall supply chain performance.

**Key Performance Indicators**

* Total Revenue
* Total Orders
* Average Order Value
* Fulfillment Rate

**Analytical Insights**

* Revenue Trends
* Regional Performance
* Category Contribution
* Top Revenue-Generating Products

## 2. Inventory Intelligence

Monitors inventory distribution, stock availability, and warehouse-level performance.

**Key Performance Indicators**

* Total Inventory Units
* Total Warehouses
* Product Categories
* Product Count

**Analytical Insights**

* Inventory Distribution
* Warehouse Performance
* Category Inventory Analysis
* Product-Level Stock Analysis

## 3. Supplier Performance

Evaluates supplier contribution and performance across business operations.

**Key Performance Indicators**

* Total Suppliers
* Supplier Revenue
* Average Revenue per Supplier
* Total Orders

**Analytical Insights**

* Supplier Revenue Trends
* Supplier Rankings
* Regional Supplier Analysis
* Category Contribution

## 4. Logistics Performance

Provides visibility into shipment operations and transportation efficiency.

**Key Performance Indicators**

* Total Shipments
* On-Time Delivery Rate
* Shipping Cost
* Delayed Shipments

**Analytical Insights**

* Shipment Trends
* Delivery Status Analysis
* Transport Mode Performance
* Shipping Cost Distribution

## 5. Demand Forecasting

Supports demand planning and inventory-related decision-making through forecasting techniques.

**Key Performance Indicators**

* Forecast Demand
* Forecast Accuracy
* Safety Stock
* Average Stock Gap

**Analytical Insights**

* Forecast Demand Trends
* Demand Prioritization
* Category Forecast Analysis
* Product-Level Forecast Planning

---

# AI-Powered Conversational Analytics

One of the major components of SUPPLYSCOPE is its **AI-powered Supply Chain Chatbot**.

The chatbot allows users to interact with supply chain datasets through natural language.

Instead of manually writing SQL queries or navigating multiple dashboards, users can ask business questions and receive analytical answers.

### Key Capabilities

* Natural Language Querying
* Multi-Dataset Analysis
* Automated Query Planning
* Data Filtering and Aggregation
* Business Metric Calculation
* Contextual Response Generation

### Technology Used

| Component           | Technology      | Responsibility                                            |
| ------------------- | --------------- | --------------------------------------------------------- |
| User Interface      | Streamlit       | Provides the chatbot interface                            |
| Language Model      | Google Gemini   | Understands questions and generates responses             |
| Query Planning      | Python + Gemini | Converts questions into structured analysis plans         |
| Data Execution      | Python + Pandas | Executes analytical operations                            |
| Plan Validation     | Pydantic        | Validates structured query plans                          |
| Response Generation | Gemini          | Converts calculated results into natural-language answers |

### Chatbot Architecture

```text
          USER QUESTION
                |
                v
        STREAMLIT INTERFACE
                |
                v
        GEMINI QUERY ENGINE
                |
                v
         GEMINI PLANNER
                |
                v
       STRUCTURED ANALYSIS PLAN
                |
                v
      MULTI-DATASET EXECUTOR
                |
                v
          PANDAS ENGINE
                |
                v
        CALCULATED RESULTS
                |
                v
      GEMINI RESPONSE GENERATOR
                |
                v
       NATURAL LANGUAGE ANSWER
                |
                v
         STREAMLIT DISPLAY
```

### How It Works

**Step 1: User Input**

The user asks a question in natural language.

Example:

`How many fulfilled orders do we have?`

**Step 2: AI Interpretation**

Gemini interprets the question and generates a structured analysis plan describing the required dataset, filters, and aggregation.

**Step 3: Query Execution**

The Python-based execution engine processes the structured plan using Pandas.

It performs the actual filtering, calculations, and aggregations on the datasets.

**Step 4: Response Generation**

The calculated result is passed to Gemini, which converts it into a clear business-oriented response.

**Step 5: Result Display**

The final answer is displayed through the Streamlit interface.

### Example Questions

* How many orders do we have?
* How many fulfilled orders are there?
* What is the total revenue?
* Which region has the highest number of orders?
* What is the average order value?
* Which suppliers contribute the most revenue?
* Which products have inventory shortages?

**Core Concept:**

Gemini handles natural-language understanding and response generation, while Python and Pandas perform the actual data calculations.

The chatbot uses a pretrained language model through the Gemini API. The model is not trained or fine-tuned as part of this project.

---

# SQL Analytics Layer

The SQL analytics layer contains business-oriented queries designed to extract insights from supply chain operations.

### Executive Analytics

* Revenue Analysis
* Order Analysis
* Category Performance
* Regional Performance

### Inventory Analytics

* Inventory Distribution
* Warehouse Analysis
* Product Stock Analysis
* Inventory Trends

### Supplier Analytics

* Supplier Revenue Analysis
* Supplier Ranking
* Category Contribution

### Logistics Analytics

* Shipping Cost Analysis
* Delivery Performance
* Transport Mode Analysis

### Demand Analytics

* Forecast Accuracy
* Demand Prioritization
* Safety Stock Analysis
* Stock Gap Analysis

### Advanced SQL Concepts

* Common Table Expressions (CTEs)
* Window Functions
* Ranking Functions
* Running Aggregations
* Revenue Contribution Analysis
* Regional Performance Rankings

---

# Python Analytics & Forecasting

Python is used for data generation, data processing, exploratory analysis, and forecasting.

### Data Processing

* Synthetic Dataset Generation
* Data Cleaning
* Data Transformation
* Data Type Conversion
* Dataset Preparation

### Exploratory Data Analysis

* Revenue Distribution
* Regional Analysis
* Product Performance
* Delivery Patterns
* Operational Trends

### Demand Forecasting

The project uses historical demand patterns and moving-average techniques to demonstrate demand forecasting and inventory planning.

The forecasting component supports:

* Demand Trend Analysis
* Future Demand Estimation
* Product-Level Planning
* Inventory Requirement Analysis

---

# Project Repository Structure

```text
SUPPLYSCOPE/
│
├── Assets/
│
├── Dataset/
│   ├── Orders.csv
│   ├── Products.csv
│   ├── Suppliers.csv
│   ├── Inventory.csv
│   ├── Shipments.csv
│   ├── Warehouses.csv
│   ├── Regions.csv
│   ├── Demand_Forecast.csv
│   │
│   ├── gemini_planner.py
│   ├── gemini_response_generator.py
│   ├── multi_dataset_executor.py
│   └── ...
│
├── Documentation/
│
├── Python/
│   ├── Data_Generation.ipynb
│   ├── Exploratory_Data_Analysis.ipynb
│   └── Demand_Forecasting.ipynb
│
├── SQL/
│   ├── Database_Setup.sql
│   ├── Executive_Control_Tower.sql
│   ├── Inventory_Intelligence.sql
│   ├── Supplier_Intelligence.sql
│   ├── Logistics_Intelligence.sql
│   ├── Demand_Forecasting.sql
│   └── Advanced_Analytics.sql
│
├── Tableau/
│   └── Supplyscope.twbx
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── LICENSE
```

*Note: The structure above illustrates the intended organisation. Adjust file and directory names to match the actual repository.*

---

# Installation & Setup

### Prerequisites

* Python 3.10+
* MySQL
* Tableau Desktop (for workbook editing)
* Google Gemini API key

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd SUPPLYSCOPE
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_actual_api_key
```

The `.env` file must not be committed to GitHub.

### 5. Run the Chatbot

```bash
python -m streamlit run app.py
```

The application will open in your browser.

*Database setup and dataset paths may require configuration according to your local environment.*

---

# Project Impact

SUPPLYSCOPE demonstrates how multiple technologies can work together to create a unified supply chain intelligence environment.

The platform provides:

* Improved visibility into supply chain operations.
* Centralized analytical insights across business functions.
* Better inventory and demand planning support.
* Supplier and logistics performance evaluation.
* Interactive business intelligence dashboards.
* Natural-language access to operational datasets through AI.

---

# Future Enhancements

* Real-Time Supply Chain Data Integration
* Automated Demand Forecasting
* Supplier Risk Prediction
* Intelligent Inventory Replenishment
* Predictive Logistics Optimization
* AI-Assisted Root Cause Analysis
* Advanced Supply Chain Decision Support

---

# Project Highlights

* End-to-End Supply Chain Intelligence Platform
* Eight Integrated Synthetic Datasets
* Python-Based Data Generation and Processing
* SQL Business Analytics
* Five Tableau Business Dashboards
* Demand Forecasting and Inventory Planning
* Gemini-Powered Conversational Analytics
* Multi-Dataset Natural Language Querying
* Streamlit-Based AI Application

---

# Author

**Ranjith A R**

* Portfolio: https://ranjith-nayak.github.io
* GitHub: https://github.com/ranjith-nayak
* LinkedIn: https://www.linkedin.com/in/ranjith-nayak

---

*SUPPLYSCOPE | Turning Supply Chain Data into Intelligence.*
