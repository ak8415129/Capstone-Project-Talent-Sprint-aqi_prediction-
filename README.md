# Seeing the Air: AQI Prediction & AI Awareness for Indian Cities

**Seeing the Air** is an end-to-end data science, machine learning, and generative AI capstone project that predicts the Air Quality Index (AQI) of Indian cities ahead of time from a **city and date** or locally from an **outdoor sky photo**, then uses **Gemini AI** to explain what the score means, what causes it, how to stay safe, and how to help reduce pollution.

> **Why two live links?** The full Python app runs on **Render** with live Gemini/Groq API responses, while a standalone single-file HTML version (`seeing_the_air_presentation.html`) is deployed on **GitHub Pages** for presentations and always-on demos because Render's free tier sleeps after inactivity and can occasionally go down.

| Deployment | Link | What It Runs | Best Used For |
| --- | --- | --- | --- |
| **GitHub Pages (Demo & Slides)** | `[Open GitHub Pages Demo](YOUR_GITHUB_PAGES_URL)` | Standalone `seeing_the_air_presentation.html` (browser 300-tree photo model, Dec 2026 & monthly date predictions, Gemini Demo Mode, 12-slide presentation) | Live presentations, always-on demo, zero cold starts |
| **Render (Full Python App)** | `[Open Render Web App](YOUR_RENDER_URL)` | `app.py` (Gradio + scikit-learn `aqi_app_bundle.joblib` + live Gemini / Groq API) | Live date prediction for any date + live LLM chat |

*(Replace `YOUR_GITHUB_PAGES_URL` and `YOUR_RENDER_URL` above with your live deployment URLs.)*

---

## Table of Contents

1. [Problem Statement, Gap, and Goal](#1-problem-statement-gap-and-goal)
2. [System Architecture](#2-system-architecture)
3. [Data Collection](#3-data-collection)
4. [Data Cleaning, Verification, and Joining](#4-data-cleaning-verification-and-joining)
5. [Exploratory Data Analysis (EDA)](#5-exploratory-data-analysis-eda)
6. [Feature Engineering](#6-feature-engineering)
7. [Validation Strategy and Model Training](#7-validation-strategy-and-model-training)
8. [Model Evaluation Results](#8-model-evaluation-results)
9. [Gemini AI Integration](#9-gemini-ai-integration)
10. [Repository Structure and Deployment Guide](#10-repository-structure-and-deployment-guide)
11. [Limitations and Future Improvements](#11-limitations-and-future-improvements)
12. [Data Sources, Credits, and Disclaimer](#12-data-sources-credits-and-disclaimer)

---

## 1. Problem Statement, Gap, and Goal

### The Problem in India

Air pollution across Indian cities is severe and repeats every year, driven by vehicle emissions, road and construction dust, crop stubble and waste burning, industrial output, and cold winter air that traps pollutants close to the ground:

- **10x the WHO limit:** According to the IQAir World Air Quality Report 2024, India's annual average PM2.5 reached **50.6 µg/m³** (over 10 times the WHO annual guideline of 5 µg/m³), ranking 5th globally with **13 of the world's 20 most polluted cities**.
- **Widespread unhealthy days:** Across our 3-year CPCB dataset (**235,785 city-days** across **292 cities**), **44.5%** of city-days sit above AQI 100 and only **17.8%** fall in the Good band.
- **Severe winter spikes:** **27.2%** of city-days from November to January are Poor or worse (AQI above 200). Delhi averages **356** in November compared with **89** in July.
- **Fine particles dominate:** PM10 or PM2.5 is recorded as a prominent pollutant on **84.2%** of days.

### The Gap Today

- **Live data only (reactive):** India's official CPCB dashboard and SAMEER app report live and historical AQI well, but they do not let users pick a future date to plan ahead. By the time a spike appears live, exposure has already happened.
- **Forecasts cover few cities:** Existing forecasting systems like SAFAR (1 to 3 days) and AQEWS serve only a handful of major metropolitan areas, leaving out hundreds of Indian cities.
- **Sparse local monitors:** **77.0%** of daily readings in our CPCB dataset come from a single monitoring station per city, leaving other neighbourhoods without local visibility.
- **Numbers without plain guidance:** Seeing a score like "AQI 289" does not tell a family what it means for health, which mask or purifier to use, or what steps help cut pollution.

### Our Goal and Solution

Seeing the Air shifts air quality from **reacting late** to **preparing early**:

1. **Predict early by city and date (292 cities):** Estimate expected AQI ahead of high-pollution weeks so families can plan travel, masks, and purifiers early, and local communities can plan dust control, transit, and burning prevention ahead of peak periods.
2. **Check locally from an outdoor photo:** Estimate AQI from visible sky haze combined with the city's typical seasonal baseline when no monitor is nearby.
3. **Build awareness with Gemini AI:** Translate every numeric AQI score into plain-language health meaning, likely causes grounded in CPCB pollutant data, personal protection steps, pollution-control actions, and 5 interactive follow-up Q&As.

### India's Official CPCB AQI Scale (0 to 500)

| AQI Range | Category | Official CPCB Health Impact |
| --- | --- | --- |
| 0 to 50 | Good | Minimal impact |
| 51 to 100 | Satisfactory | Minor breathing discomfort to sensitive people |
| 101 to 200 | Moderate | Breathing discomfort to people with lungs, asthma and heart diseases |
| 201 to 300 | Poor | Breathing discomfort to most people on prolonged exposure |
| 301 to 400 | Very Poor | Respiratory illness on prolonged exposure |
| 401 to 500 | Severe | Affects healthy people and seriously impacts those with existing diseases |

---

## 2. System Architecture

```mermaid
flowchart LR
    A[Kaggle Datasets<br/>CPCB Daily AQI + Outdoor Photos] --> B[Google Colab Notebook<br/>Clean, Join, EDA, Features]
    B --> C[ML & DL Training<br/>HistGradientBoosting + EfficientNetB0 Check]
    C --> D[aqi_app_bundle.joblib<br/>Trained Models & City Stats]
    D --> E[Render Web Service<br/>app.py Gradio + Live Gemini/Groq API]
    D --> F[Static HTML Builder<br/>seeing_the_air_presentation.html]
    F --> G[GitHub Pages<br/>Always-On Demo + 12-Slide Presentation]
```

---

## 3. Data Collection

We combined two public Kaggle datasets traced back to official and academic sources, plus the image directory file list used to verify every photo:

| Dataset | Rows / Files | Columns | Coverage | Original Source |
| --- | --- | --- | --- | --- |
| **Daily City AQI Table** | 235,785 rows | 9 | 292 cities, 32 states/UTs, 1 Apr 2022 to 30 Apr 2025 (1,125 days) | CPCB Daily Bulletin, Government of India (via Kaggle) |
| **Outdoor Photo Labels** | 10,069 rows | 14 | 7 Indian locations across 105 photo sessions | Air Pollution Image Dataset from India and Nepal (Rouniyar et al., via Kaggle) |
| **Photo Folder File List** | 12,240 files | 7 | 10,069 matched Indian photos; 2,171 unlabelled / Nepal files excluded | Companion image archive |

**Key columns used:**
- **Daily AQI table:** `date`, `state`, `area` (city), `number_of_monitoring_stations`, `prominent_pollutants`, `aqi_value`, `air_quality_status`.
- **Outdoor photo table:** `Location`, `Filename`, `Year`, `Month`, `Day`, `Hour`, `AQI`, `PM2.5`, `PM10`, `O3`, `CO`, `SO2`, `NO2`, `AQI_Class`.

**Why combine both datasets?**
The CPCB daily table provides wide 3-year seasonal coverage across 292 Indian cities, while the photo dataset captures real visual haze in the sky. Joining them lets us verify the photo labels against official readings and give the photo model each city's seasonal AQI context.

---

## 4. Data Cleaning, Verification, and Joining

Before training any model, we ran automated integrity checks and standardized all three files in Python (`pandas`, `NumPy`):

| Verification Check | Result |
| --- | --- |
| CPCB status labels matching official AQI thresholds | 235,784 of 235,785 (only 1 mismatch) |
| Duplicate city-day rows or unreadable AQI values | 0 |
| Labelled photos matched 1-to-1 to image files | 10,069 of 10,069 (100%) |
| Unlabelled / Nepal image files skipped | 2,171 |
| Cross-check correlation (Photo AQI vs CPCB AQI across 105 sessions) | **0.91** (average gap: **31 AQI points**) |

### Cleaning and Joining Steps

1. **Parse dates and numeric types:** Converted raw text columns into typed timestamps and floating-point AQI values, confirming zero blank AQI entries.
2. **Create a unique city key (`city, state`):** Built `city_key` from both city and state because **Aurangabad** appears in both Bihar and Maharashtra.
3. **Unify onto one AQI scale:** The photo dataset used a different category naming scheme, so we kept numeric AQI values and mapped all predictions uniformly to India's 6-band CPCB scale.
4. **Match image files by exact filename:** Joined the 10,069 labelled rows to the 12,240-file directory list by filename and excluded the 2,171 unlabelled/Nepal files.
5. **Link photo locations to CPCB data:** Mapped all 7 Indian photo locations to the daily CPCB table:
   - **5 exact city matches:** Bengaluru, Delhi (`ITO, Delhi`), Faridabad (`New Ind Town, Faridabad`), Greater Noida (`Knowledge park, Greater Noida`), Mumbai.
   - **2 state-level matches:** Dimapur (`Dimapur, Nagaland` -> Nagaland) and Tamil Nadu.
6. **City name aliases and fuzzy matching:** Added **21 common aliases** (such as `Bangalore -> Bengaluru`, `Bombay -> Mumbai`, `Calcutta -> Kolkata`, `Madras -> Chennai`, `Gurgaon -> Gurugram`, `New Delhi -> Delhi`) plus typo-tolerant search (so inputs like `"Banglore"` resolve cleanly).
7. **Group burst photos into sessions:** Photos captured at the same location, date, and hour share a single AQI measurement. Grouping them identified **105 distinct sessions** (median **87 photos per session**), which is essential for leak-free validation.

---

## 5. Exploratory Data Analysis (EDA)

Key patterns discovered during EDA directly shaped our feature engineering and AI prompts:

- **Strong seasonal cycle:** Poor-or-worse city-days (AQI above 200) jump to **27.2%** in winter (Nov to Jan, peaking at **30.5%** in November) and drop to **0.8%** (under 1%) in monsoon (Jul to Sep). -> *Added circular day-of-year and month features.*
- **Huge gap between cities:** Among cities with at least 300 recorded days, average AQI ranges from **240** (Byrnihat), **207** (Begusarai), **206** (Delhi), and **202** (Greater Noida) down to **38** (Madikeri). -> *Added city ID and city/state historical averages.*
- **Category distribution across all 235,785 city-days:**
  - Good: **17.8%** | Satisfactory: **37.7%** | Moderate: **32.9%** | Poor: **9.0%** | Very Poor: **2.4%** | Severe: **0.2%** (overall **44.5%** above 100 and **11.6%** above 200).
- **Dominant pollutants and sparse stations:** PM10 or PM2.5 appears as a prominent pollutant on **84.2%** of days, and **77.0%** of readings rely on a single monitoring station. -> *Grounded Gemini prompts with each city's actual recorded pollutants.*
- **Haze vs colourfulness in photos:** Across the 105 photo sessions, photo colourfulness correlates at **-0.46** with measured AQI (hazier days look noticeably duller, though camera scenes vary too much for any single metric alone). -> *Combined 14 visual haze cues with the city's monthly AQI prior.*

---

## 6. Feature Engineering

Machine learning models require numeric vectors rather than raw city names, dates, or images. We engineered two clean, leak-free feature sets.

### Date Model Features (9 Numeric Inputs)

| Feature | Type | Purpose |
| --- | --- | --- |
| `city_id` | Categorical ID | Unique numeric code for each of the 292 cities (`-1` if unseen) |
| `doy_sin`, `doy_cos` | Cyclical (2) | Sine and cosine of day-of-year so 31 Dec sits smoothly next to 1 Jan |
| `month`, `dow`, `year` | Calendar (3) | Month (1 to 12), day of week (0 to 6), and fractional year trend |
| `clim_city_month` | Historical avg | Typical AQI for that city and month (training rows only) |
| `clim_city` | Historical avg | Overall typical AQI for that city (training rows only) |
| `clim_state_month` | Historical avg | Typical AQI for that state and month (training rows only) |

- **Missing-month fallback chain:** `clim_city_month -> clim_state_month -> clim_city -> overall mean`.
- **No data leakage:** During evaluation, all historical averages are calculated strictly from the training period (`Apr 2022 to Apr 2024`), never from the test year.

### Photo Model Features (15 Numeric Inputs on 224 x 224 RGB Images)

Every photo is converted to RGB and resized to **224 x 224 pixels**, then summarized into **14 physics-inspired haze cues** plus **1 city-month CPCB prior**:

| Group | Count | Exact Features | What Haze Does |
| --- | --- | --- | --- |
| **Shadow / Dark Channel** | 2 | `dark_mean`, `dark_p90` (15x15 min filter) | Haze lifts dark shadows into milky grey |
| **Brightness & Contrast** | 2 | `gray_mean`, `gray_std` | Smog shifts overall lightness and flattens contrast |
| **Colour Richness** | 3 | `sat_mean`, `sat_std`, `colorfulness` | Particulate haze washes out saturation and colour |
| **Sharpness & Detail** | 3 | `edge_mean`, `edge_p90`, `entropy` | Haze blurs distant edges and reduces texture detail |
| **Sky Region (Top Third)** | 4 | `top_gray`, `top_sat`, `top_blue_minus_red`, `top_edge` | Captures sky whiteness, blue-vs-red shift, and horizon blur |
| **City Seasonal Prior** | 1 | `city_prior` | City's usual monthly AQI from the CPCB table |

**Deep learning experiment (Colab notebook):** We also extracted **1,280 embeddings** per photo from a frozen ImageNet-pretrained **EfficientNetB0** (`TensorFlow`), compressed them via `StandardScaler` + `PCA(32)` fitted strictly inside each training fold, and tested a **47-feature** model (`14 haze + 1 city prior + 32 PCA`).

---

## 7. Validation Strategy and Model Training

### Why We Avoided Random Splits

- **Date data:** Adjacent calendar days share weather systems. A random split lets the model interpolate between yesterday and tomorrow, hiding real forecasting error.
- **Photo data:** Each session has ~87 near-identical photos taken in the same hour. A random split puts near-copies in both train and test, rewarding scene memorization instead of haze learning.

### Fair Validation Splits

- **Date model (Chronological Time Split):**
  - **Train:** Apr 2022 to Apr 2024 (**149,855 rows, 64%**)
  - **Test:** May 2024 to Apr 2025 (**85,930 rows, 36%**, completely unseen future year)
- **Photo model (Grouped Cross-Validation):**
  - **Test A (New session, known city):** 5-fold `GroupKFold` grouped by `session` (all photos from an hour stay together).
  - **Test B (City never photographed):** 7-fold `GroupKFold` grouped by `Location` (holds out an entire location at a time).

### Model Choice and Hyperparameters

We chose **`HistGradientBoostingRegressor`** (`scikit-learn`) because it trains quickly on 235,000+ rows, models non-linear seasonal and haze interactions well, requires no heavy GPU at inference time, and exports compactly enough to run inside a web browser.

- **Date model:** `max_iter=400`, `learning_rate=0.05`, `max_leaf_nodes=63`, `min_samples_leaf=40`, `l2_regularization=1.0`. After test-year evaluation, the final deployment model is refit on all **235,785 rows**.
- **Photo model:** `max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=1.0`. Final model refit on all **10,069 photos**.
- **Output post-processing:** Predictions are clipped to `[0, 500]`, rounded to a whole integer AQI, and mapped to India's 6-band CPCB scale.

### Metrics Used

- **MAE (Mean Absolute Error):** Average error in AQI points (lower is better).
- **RMSE (Root Mean Squared Error):** Penalizes large spike misses more heavily (lower is better).
- **Exact Category Accuracy:** Share of predictions landing in the exact CPCB category.
- **Within-1-Category Accuracy:** Share landing in the exact CPCB category or one neighbouring band (for example, Poor vs Very Poor).

---

## 8. Model Evaluation Results

### Model 1: Date Prediction (85,930 Unseen City-Days, May 2024 to Apr 2025)

| Model | MAE (AQI pts) | RMSE | Exact CPCB Band | Within 1 Band |
| --- | ---: | ---: | ---: | ---: |
| Baseline: City average only | 45.4 | 59.1 | 42.9% | 89.7% |
| Baseline: City-by-month average | 36.0 | 50.8 | 53.4% | 95.7% |
| **Our Date Model (400 trees)** | **34.1** | **48.3** | **54.1%** | **96.1%** |

- **Monthly error variation:** Error is lowest during monsoon (**July: +/- 21 AQI**, **August: +/- 25**, **September: +/- 24**) and highest during winter smog episodes (**November: +/- 45**, **December: +/- 47**, **January: +/- 46**).
- **Honest interpretation:** The date model beats the plain city average by **11.3 points** and the city-by-month average by **1.9 points**. The margin over the monthly baseline is modest because a calendar date captures seasonality, not that specific day's wind speed, rain, or sudden smoke events.

### Model 2: Photo Prediction & Deep Learning Comparison (10,069 Photos)

| Validation Test | Model | Inputs | MAE | RMSE | Exact Band | Within 1 Band |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Test A:** New session, known city | Baseline: City prior only | 1 | 58.6 | 77.3 | 44.1% | 89.9% |
| **Test A:** New session, known city | Photo haze only | 14 | 76.6 | 105.4 | 40.5% | 81.2% |
| **Test A:** New session, known city | **Haze + City prior (Deployed)** | **15** | **53.0** | **72.4** | **44.7%** | **91.4%** |
| **Test A:** New session, known city | Haze + EfficientNetB0 + PCA(32) | 47 | 51.5 | 68.3 | 43.7% | 91.9% |
| **Test B:** City never photographed | Baseline: City prior only | 1 | 58.6 | 77.3 | 44.1% | 89.9% |
| **Test B:** City never photographed | Photo haze only | 14 | 118.2 | 145.7 | 22.4% | 64.0% |
| **Test B:** City never photographed | **Haze + City prior (Deployed)** | **15** | **69.4** | **91.3** | **28.5%** | **86.9%** |
| **Test B:** City never photographed | Haze + EfficientNetB0 + PCA(32) | 47 | 70.3 | 90.7 | 32.4% | 88.2% |

- **Why we deployed the 15-feature haze model instead of EfficientNetB0:** Adding TensorFlow EfficientNetB0 improved known-city MAE by only **1.5 AQI points** (53.0 -> 51.5) and was **0.9 points worse** in unseen cities (69.4 -> 70.3), while requiring a heavy TensorFlow runtime. The lightweight 15-feature model gives nearly identical accuracy and runs directly inside a browser in milliseconds.
- **Unseen-city transparency:** Because training photos cover only 7 Indian locations, photo predictions for cities without training photos are less reliable, and the web app explicitly flags this on the result card.

---

## 9. Gemini AI Integration

An AQI score alone does not tell a citizen how to act. After either ML model produces a prediction, the app passes a structured, grounded context to **Gemini AI** containing:
- The selected city and date (month and year)
- The predicted AQI number and official CPCB band
- Whether the estimate came from the date model or the photo model
- The city's **actual recorded prominent pollutants** for that month from the CPCB dataset (so the model explains real local pollutants instead of guessing)

### What Users Get

1. **4-Part Air-Quality Briefing:**
   - What this AQI means for health
   - Likely causes in this city and season
   - How to stay safe today
   - Steps to reduce pollution
2. **5 Interactive Follow-Up Questions:**
   - Which air purifier do I need?
   - Which mask should I wear, and when?
   - Advice for children, older people, and people with asthma or heart disease
   - Is it safe to exercise or go outdoors today?
   - How can we reduce pollution at home and in our area?

### Runtime & Security Modes

- **Render / Local Python (`app.py`) and Colab:** Reads `GEMINI_API_KEY` (and optional `GROQ_API_KEY` fallback for Llama chat models) from **environment variables only**. API keys are never stored in the codebase. If no key is configured, the app falls back to standard CPCB guidance.
- **GitHub Pages (`seeing_the_air_presentation.html`):** Runs in a clearly labelled offline **Gemini Demo Mode** grounded in official CPCB categories and each city's recorded pollutants, keeping all API keys off the client side and ensuring presentations never fail due to rate limits or server downtime.

---

## 10. Repository Structure and Deployment Guide

### Repository Structure

```text
.
├── app.py                              # Gradio web app (Render / local Python + live Gemini/Groq API)
├── aqi_app_bundle.joblib               # Trained ML models, city stats & priors (~2.7 MB, from Colab Step 14)
├── seeing_the_air_presentation.html    # Standalone HTML demo + 12-slide presentation (GitHub Pages, ~896 KB)
├── requirements.txt                    # Pinned Python dependencies for Render / local runs
├── Dockerfile                          # Python 3.13 container image definition
├── hero_photos.jpg                     # Clean vs polluted hero visual for app.py
├── photo_grid.jpg                      # Six sample photos visual for app.py
└── README.md                           # Project documentation (this file)
```

### Option A: GitHub Pages Deployment (Always-On Presentation & Demo)

Because Render's free tier spins down after idle periods and can occasionally hit server errors during demos, we host `seeing_the_air_presentation.html` on **GitHub Pages** so the demo and 12-slide capstone deck are always fast and available.

What works inside `seeing_the_air_presentation.html` with **no backend server**:
- Live **300-tree photo model** running directly in JavaScript on any uploaded JPG/PNG/WebP photo (plus 2 quick demo photos).
- Exact trained date-model predictions for all **31 days of December 2026** across **30 major Indian cities** (including Delhi, Mumbai, Bengaluru, Noida, Kolkata, and Madikeri), plus trained monthly estimates for all **292 cities**.
- Offline CPCB-grounded **Gemini Demo Mode** briefing and 5 interactive follow-up questions.
- The built-in **12-slide Presentation tab** walking through Problem -> Gap -> Solution -> Data -> Cleaning -> EDA -> Features -> Splits -> Date ML -> Photo ML -> AI App -> Next Steps.

**Setup steps on GitHub:**
1. Push `seeing_the_air_presentation.html` to your repository's `main` branch.
   - *(Optional)* Copy or rename it to `index.html` if you want your root GitHub Pages link to open directly without typing the filename.
2. In your GitHub repository, open **Settings -> Pages**.
3. Under **Build and deployment**, set **Source** to **Deploy from a branch**, select branch **`main`** and folder **`/ (root)`**, then click **Save**.
4. After 1 to 2 minutes, your demo is live at:
   - `https://<your-username>.github.io/<your-repo>/seeing_the_air_presentation.html` (or `https://<your-username>.github.io/<your-repo>/` if using `index.html`).

### Option B: Render Deployment (Full Python App + Live Gemini/Groq API)

Render runs the full Gradio + scikit-learn backend (`app.py`) with live date predictions for any date and live Gemini/Groq responses.

**Setup steps on Render:**
1. Create a **New Web Service** on [Render](https://render.com) and connect this GitHub repository.
2. Choose **Docker** (uses the included `Dockerfile` with Python 3.13) or **Python** runtime with:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python app.py`
   - *(Note: `app.py` automatically reads Render's `PORT` environment variable and binds to `0.0.0.0`.)*
3. Under **Environment Variables**, add at least one AI key (never commit keys to GitHub):
   - `GEMINI_API_KEY` (from Google AI Studio)
   - `GROQ_API_KEY` *(optional fallback; optionally set `GROQ_MODEL`)*
4. Click **Deploy Web Service**.

### Option C: Run Locally

**Quickest (static demo & slides):**
Double-click `seeing_the_air_presentation.html` to open it directly in any modern browser.

**Full Python Gradio app:**
```bash
pip install -r requirements.txt

# Optional: enable live Gemini or Groq advice
export GEMINI_API_KEY="your-api-key-here"
# export GROQ_API_KEY="your-groq-key-here"

python app.py
```

### Retraining Models (Google Colab)

All data loading, cleaning, EDA, feature extraction, cross-validation, EfficientNetB0 comparison, Gemini testing, and export live in a 14-step Google Colab notebook. Running Step 14 regenerates `aqi_app_bundle.joblib` (loaded by `app.py`) and the compact model metadata used to build `seeing_the_air_presentation.html`.

---

## 11. Limitations and Future Improvements

| Current Limitation | Planned Next Step |
| --- | --- |
| **No live weather inputs:** A calendar date cannot see sudden rain, wind shifts, or crop-burning plumes. | Add weather forecasts (wind speed, rainfall, humidity, temperature) and recent 1 to 7 day lag AQI. |
| **Higher winter error:** December MAE (+/- 47 AQI) is more than double July (+/- 21 AQI). | Connect a live daily CPCB feed for sharper short-term winter alerts. |
| **Small photo footprint:** 10,069 photos cover only 7 Indian locations and 105 sessions, hurting unseen-city accuracy. | Collect outdoor photos across more Indian cities, seasons, and fixed skyline cameras. |
| **Single-station coverage:** 77% of daily readings reflect just one station per city. | Incorporate hyper-local station coordinates and low-cost sensor networks where available. |
| **Free-tier server sleep:** Render's free tier can sleep or time out during live traffic. | Host a lightweight always-on API proxy for live Gemini replies and automated early AQI alerts. |

---

## 12. Data Sources, Credits, and Disclaimer

- **Daily AQI Data:** Central Pollution Control Board (CPCB) daily bulletin, Government of India (sourced via Kaggle). Health impact wording per category follows official CPCB definitions.
- **Outdoor Photo Dataset:** *Air Pollution Image Dataset from India and Nepal* (Rouniyar et al., sourced via Kaggle), used strictly for **non-commercial / educational purposes**.
- **Global Context:** IQAir *World Air Quality Report 2024* and World Health Organization (WHO) annual PM2.5 guideline (5 µg/m³).
- **Disclaimer:** All AQI predictions are statistical estimates from historical data and visual cues, not official forecasts. AI-generated health and pollution-control suggestions are general informational guidance and not medical advice.
