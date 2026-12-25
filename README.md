# Movie Recommendation System

Data science portfolio project · Content-based filtering, API and dashboard

An end-to-end project that recommends movies similar to what a user has **recently viewed**, using **TF-IDF** on plot overviews, served through **FastAPI** and a **Streamlit** dashboard. It is designed to plug into an e-commerce site.

> **Headline.** Give it one or more titles and it returns the closest plots from 4,803 films. Recommendation quality has not been measured against real user behaviour.

---

## Table of contents
1. [Project overview](#1-project-overview)
2. [Repository structure](#2-repository-structure)
3. [Data](#3-data)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [Gaps between the brief and the data](#6-gaps-between-the-brief-and-the-data)
7. [Installation and running](#7-installation-and-running)
8. [FastAPI reference](#8-fastapi-reference)
9. [Streamlit dashboard](#9-streamlit-dashboard)
10. [Automating the data flow](#10-automating-the-data-flow)
11. [Deployment options](#11-deployment-options)
12. [Limitations and next steps](#12-limitations-and-next-steps)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Project overview
**Question.** Which movies should we show a shopper, given what they just viewed?

```
movies.csv ──> clean ──> TF-IDF on overview ──> cosine similarity ──> FastAPI ──> Streamlit
```

## 2. Repository structure
```
.
├── main.py            # recommender and FastAPI service
├── Ui.py              # Streamlit dashboard
├── movies.csv         # dataset
├── requirements.txt
└── README.md
```

## 3. Data
4,803 films after cleaning.

| Column | Use |
|---|---|
| `title` | Lookup and display |
| `overview` | Text used for similarity |
| `genres`, `release_date` | Display and charts |
| `vote_average`, `vote_count` | Charts; `vote_count` also settles repeated titles |

The raw file has 4,809 rows and 1,265 columns. A few records broke across lines, leaving fragment rows and empty columns. These are removed on load.

## 4. Methodology
- English stop words are removed and each overview becomes a TF-IDF vector.
- For several recent views, their vectors are averaged into one profile.
- Films are ranked by cosine similarity to the profile; viewed films are excluded.
- Repeated titles are labelled by year, such as `Batman (1966)`.

## 5. Results
The API and dashboard were run on the full dataset. There is no user interaction data, so precision, recall and click-through are not reported.

## 6. Gaps between the brief and the data
1. The dataset has no users or view history; the store must send recent titles.
2. There are no product links, prices or stock information.
3. A few films have no overview and cannot be matched on text.

## 7. Installation and running
Requires **Python 3.12**.

```bash
python -m venv venv
# Windows (PowerShell):  venv\Scripts\Activate.ps1
# macOS/Linux:           source venv/bin/activate
pip install -r requirements.txt

python main.py             # terminal 1, http://localhost:8000/docs
streamlit run Ui.py        # terminal 2, http://localhost:8501
```

## 8. FastAPI reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Status message |
| GET | `/titles` | All movie names |
| GET | `/recommend?title=Avatar&top_n=5` | Similar to one movie |
| GET | `/recommend/recent?titles=Avatar&titles=Spectre` | Similar to recent views |

`top_n` is 1–20 (default 5). Unknown titles return `404`. Matching ignores case.

To test in the browser: open `/docs`, expand `GET /recommend`, click **Try it out**, type a title and click **Execute**.

## 9. Streamlit dashboard
Select recent views and a result count. It shows a results table, a similarity chart, a genre chart and a rating-by-year chart. The API must be running.

## 10. Automating the data flow
**Implemented:** replace `movies.csv` and restart the API to rebuild the model.

**Recommended, not yet built:** read the catalogue from the store database, validate new rows, and record recommendation clicks.

## 11. Deployment options
- Run the API on Render, Railway or a VPS: `uvicorn main:app --host 0.0.0.0 --port $PORT`.
- Host the dashboard on Streamlit Community Cloud, after changing `API` in `Ui.py` to the public API address.
- Add authentication and rate limiting before public use.

## 12. Limitations and next steps
- Plot wording alone can miss genre, cast and director links.
- Next: add `genres`, `keywords`, `cast` and `director` to the text, then compare results.
- With user histories, add collaborative filtering and an A/B test.

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| Dashboard cannot reach the API | Start `python main.py` first |
| `FileNotFoundError` | Keep `movies.csv` beside `main.py` |
| `ERR_ADDRESS_INVALID` | Browse to `localhost`, not `0.0.0.0` |
| Port already in use | Stop the other process, or change the port and `API` in `Ui.py` |

## Disclaimer
Educational project. Check the dataset's usage terms before commercial use.
