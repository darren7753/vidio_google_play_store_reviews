<div align="center">

# Vidio Google Play Store Reviews

**What <!-- reviews -->284,000<!-- /reviews --> Google Play Store reviews, written since May 2015, say about Indonesia's Vidio app: scraped every day, read by an Indonesian language model from 2023 on, and shown in a live dashboard.**

[![Open the dashboard](https://img.shields.io/badge/open-the%20dashboard-FC0F3A?logo=streamlit&logoColor=white)](https://vidioreviews.streamlit.app/)
[![Update reviews](https://github.com/darren7753/vidio_google_play_store_reviews/actions/workflows/update-reviews.yml/badge.svg)](https://github.com/darren7753/vidio_google_play_store_reviews/actions/workflows/update-reviews.yml)
[![Tests](https://github.com/darren7753/vidio_google_play_store_reviews/actions/workflows/tests.yml/badge.svg)](https://github.com/darren7753/vidio_google_play_store_reviews/actions/workflows/tests.yml)

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/query-DuckDB-FFF000?logo=duckdb&logoColor=black)
![Parquet](https://img.shields.io/badge/storage-Parquet-50ABF1?logo=apacheparquet&logoColor=white)
![Sahabat-AI](https://img.shields.io/badge/LLM-Sahabat--AI%209B-FFB23E?logo=huggingface&logoColor=black)
![llama.cpp](https://img.shields.io/badge/inference-llama.cpp-555)
![Kaggle](https://img.shields.io/badge/GPU-Kaggle-20BEFF?logo=kaggle&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/schedule-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

<img src="docs/media/demo.gif" alt="From a day with unusually many complaints to the reviews behind it, then to the Ads topic" width="900">

</div>

## Why I built it

[Vidio](https://www.vidio.com/) is one of Indonesia's biggest streaming apps, and I interned there. Its Google Play Store page says **<!-- store-rating -->4.39 stars<!-- /store-rating -->**. But people who took the time to *write* a review in the last 12 months gave it **<!-- written-rating -->2.60<!-- /written-rating -->** on average, and I wanted to know what they were trying to say.

I built the first version in 2023 with GPT-3.5 and MongoDB. It worked until GitHub switched the schedule off for inactivity, and I left it there. In December 2026 I rebuilt it from scratch, with three rules: **it runs by itself, it costs nothing, and it doesn't depend on a paid API.**

| | 2023 | 2026 |
|---|---|---|
| **Who reads the reviews** | GPT-3.5 Turbo, paid per token | Sahabat-AI 9B, an open Indonesian model on a free GPU |
| **Time for the full history** | About 22 hours for 20,707 reviews, including translation | **About 4.5 hours for 49,475** |
| **Storage** | MongoDB Atlas, fully reloaded every run | Parquet files in this repo, queried with DuckDB |
| **If a call fails** | Silently saved as "Others" | Nothing is saved, and the next run tries again |
| **Edited reviews** | Never noticed | Found, updated and labeled again |

## What the reviews say

The latest day, week, month, quarter and year, as Sahabat-AI sums them up at the top of the dashboard. Click one to open it.

<!-- summary -->
<details>
<summary><b>Daily: 22 Dec 2026</b>, compared with 21 Dec 2026</summary>

- **Is it better or worse?** Negative reviews were worse on 22 Dec 2026, with **65.22%** of reviews negative, up **10.67 pp** from **54.55%** on 21 Dec 2026. This is within the normal ups and downs, given 23 reviews.
- **Is it a trend?** Negative reviews are steady: **66.67%** over the last four days, and **51.72%** in the four before.
- **What is behind it?** The biggest complaint was **Buffering & playback**, in **17.39%** of reviews. No single complaint clearly grew or shrank.
- **What are people saying?** Reviewers said buffering and playback problems were common, especially during live matches like Serie A and Super League Indonesia. Some people complained about slow speeds and lag, even with good internet connections. Others said they couldn't access their subscriptions or claimed to have been scammed.

</details>

<details open>
<summary><b>Weekly: Week 52, so far</b> (21 Dec – 22 Dec 2026), compared with the same days of week 51 (14 Dec – 15 Dec 2026)</summary>

- **Is it better or worse?** Negative reviews are within the normal ups and downs, at **60.00%** of reviews, down **4.52 pp** from **64.52%** in the same days of week 51.
- **Is it a trend?** Negative reviews are steady, at **63.18%** over the last four weeks, and **62.47%** in the four before.
- **What is behind it?** The biggest complaint was **Buffering & playback**, in **15.56%** of reviews. No single complaint clearly grew or shrank.
- **What are people saying?** Reviewers said buffering and playback problems made it hard to watch, especially live matches. They also complained about too many ads and small screens.

</details>

<details>
<summary><b>Monthly: Dec 2026, so far</b> (1 Dec – 22 Dec 2026), compared with the same days of Nov 2026 (1 Nov – 22 Nov 2026)</summary>

- **Is it better or worse?** Negative reviews are slightly better, down **0.81 pp** to **63.57%** of reviews, with 387 reviews, which is within the normal ups and downs.
- **Is it a trend?** Negative reviews are steady, at **67.36%** over the last four months, and **67.71%** in the four before.
- **What is behind it?** The biggest complaint was **Buffering & playback**, in **15.76%** of reviews. No single complaint clearly grew or shrank. 12 Dec stood out, with 37 negative reviews instead of the usual 9.00.
- **What are people saying?** Reviewers said they couldn't watch BYON, and had problems with PPV. Some people were happy about BYON. They complained about buffering, lag, poor live streams, and being unable to watch despite paying. They said they were charged for express but couldn't watch, and that the app was stealing their money. They said they couldn't watch despite having a subscription, and that they were charged for PPV but couldn't watch.

</details>

<details>
<summary><b>Quarterly: Q4 2026, so far</b> (1 Oct – 22 Dec 2026), compared with the same days of Q3 2026 (1 Jul – 21 Sep 2026)</summary>

- **Is it better or worse?** Negative reviews are down slightly, within the normal ups and downs. **66.82%** of reviews were negative, down **1.50 pp** from **68.32%** in the same days of Q3 2026.
- **Is it a trend?** Negative reviews are rising over time. **66.43%** over the last four quarters, up **9.11 pp** from **57.32%** in the four before.
- **What is behind it?** Fewer people complained about **Ads**, but **Buffering & playback** was the biggest complaint. **12.53%** of reviews mentioned Ads, down **5.10 pp**. **17.21%** of reviews mentioned Buffering & playback. 21 Oct was the worst day, with 90 negative reviews instead of the usual 11.00.
- **What are people saying?** Reviewers said the app crashed and lagged during the Persija vs Arema match, making it hard to watch. They also complained about problems with BYON and PPV, and some were unhappy about not being able to watch BYON.

</details>

<details>
<summary><b>Yearly: 2026, so far</b> (1 Jan – 22 Dec 2026), compared with the same days of 2025 (1 Jan – 22 Dec 2025)</summary>

- **Is it better or worse?** Negative reviews are worse than in the same days of 2025, up **9.23 pp** to **66.43%**.
- **Is it a trend?** Negative reviews are rising, up **3.12 pp** over the last two years to **60.88%**.
- **What is behind it?** More people complained about **Ads** (up **5.67 pp**) and **Buffering & playback** (up **1.08 pp**). 10 days stood out, with 31 Jan the worst, at 128 negative reviews.
- **What are people saying?** Reviewers complained about not being able to watch certain shows and events, like Persib vs Persis Solo, Piala Dunia 2026 on TVRI, and Allobank Festival 2026, Cortis, and Pildun on Vidio. They also said the app crashed, they couldn't watch Trans7 and Trans TV, and were charged for a service they couldn't use.

</details>

> [!NOTE]
> Written by Sahabat-AI, so it can make mistakes. Its numbers are checked against the data; the rest is what reviewers said, not proven facts. A period that isn't over yet is marked *so far* and compared with the same days of the one before. Rewritten every night. [The dashboard](https://vidioreviews.streamlit.app/) has every period since 2023.
<!-- /summary -->

## The big picture

```mermaid
flowchart LR
    GP["Google Play Store<br/>reviews and<br/>store stats"]
    SC["GitHub Actions<br/>every night after 00:37<br/><b>scrape + upsert</b>"]
    REV[("<b>reviews</b><br/>one Parquet file<br/>per month")]
    LLM["Kaggle, free GPU<br/><b>Sahabat-AI 9B</b><br/>labels and summaries"]
    LAB[("<b>labels + summaries</b><br/>topics, sentiment,<br/>four answers")]
    DB["<b>DuckDB</b><br/>joins and<br/>queries"]
    APP["<b>Streamlit</b><br/>dashboard"]

    GP --> SC --> REV --> LLM --> LAB --> DB --> APP
    REV --> DB

    classDef ext fill:#f1f1f1,stroke:#777,color:#222
    classDef job fill:#fff4e0,stroke:#e08a00,color:#222
    classDef ml fill:#ece8ff,stroke:#6410cf,color:#222
    classDef data fill:#e6f0ff,stroke:#0060af,color:#222
    classDef app fill:#ffe5ea,stroke:#fc0f3a,color:#222
    class GP ext
    class SC job
    class LLM ml
    class REV,LAB,DB data
    class APP app
```

There's no server and no database to look after. The data lives in Git, so every daily change is a commit I can read, compare or undo. The same job also refreshes this README: the review count, both ratings and the summaries above all come from the data.

## The data pipeline

### Collecting

A run reads backwards from the newest review until it reaches what's already stored, and always re-reads at least the latest 2,000. That's how it catches edits and late replies, not only new reviews.

If Google stops sending pages too early, the run **fails instead of saving what it has**. Saving half a result would leave a hole that no later run could see.

### Storing

```mermaid
flowchart LR
    IN["Scraped<br/>review"] --> Q1{"New or<br/>changed?"}
    Q1 -- "no" --> SKIP["Write nothing"]
    Q1 -- "yes" --> UPD["Rewrite its month<br/><i>or two, if an edit<br/>moved its date</i>"]
    UPD --> Q2{"New<br/>text?"}
    Q2 -- "no" --> KEEP["Keep its label"]
    Q2 -- "yes" --> TODO["Send to<br/>Sahabat-AI"]

    classDef inflow fill:#e3f6e8,stroke:#2e9d4f,color:#222
    classDef box fill:#fff4e0,stroke:#e08a00,color:#222
    classDef data fill:#e6f0ff,stroke:#0060af,color:#222
    classDef ml fill:#ece8ff,stroke:#6410cf,color:#222
    class IN inflow
    class Q1,Q2 box
    class SKIP,UPD,KEEP data
    class TODO ml
```

One Parquet file per month means a normal day only touches one or two small files. All <!-- reviews -->284,000<!-- /reviews --> reviews since May 2015 fit in about <!-- size -->18 MB<!-- /size -->.

### Things I learned from the data

- **The Google Play Store shows reviews about 24 hours late.** At any moment, the newest review available was about a day old. So the latest *full* day is always **the day before yesterday**, and the dashboard stops there. Otherwise every chart would end in a fake drop. Google doesn't document this; it's what I observed.
- **The old data had two time zones.** My first scrape ran on a laptop in Jakarta and later ones on servers in UTC, in the same column. I compared 5,544 old reviews with the live store and found the exact point where it changed: 23 March 2023, 12:25.
- **An edited review moves in time.** Google changes its date to the day of the edit, so it can jump to another month.
- **The version isn't always there.** About 28% of recent reviews don't say which app version they came from, so the release page says how many it can use.

### Privacy

The repo is public, so reviewer names, photos and even Vidio's replies (which greet people by name) are never stored. Only the review, its stars and its dates are.

## The machine learning

### Why Sahabat-AI

The reviews are Indonesian, but not the kind in textbooks: *"lemoooot banget, tiap mau nonton tapi videonya ga mau ke putaran sma skali"*. [Sahabat-AI](https://huggingface.co/GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct) was made for this: it's an open model for Indonesian, Javanese and Sundanese, started by **GoTo Group** (the company behind Gojek and Tokopedia) and **Indosat Ooredoo Hutchison**, and developed by GoTo with **AI Singapore**. Because it's open, I can run it myself.

For every review since 2023, even a single "mantap", it picks:

- the **sentiment**: positive, neutral or negative
- **one main topic** out of nine, from *Payment & access* to *Ads*
- **up to two other topics**, but only when it's at least 70% sure

### Labels without writing a word

Asking a language model to write an answer is slow, and you have to hope it sticks to the format. In 2023, more than 1,100 of GPT's answers came back in the wrong format.

So for the labels, this one doesn't write anything. Each topic is a letter, and I read **how likely the model thinks each letter is** as its next word:

```mermaid
flowchart LR
    P["Instructions + 9 topics<br/><i>the same for every review,<br/>computed once</i>"] --> M["Sahabat-AI 9B"]
    R["The review<br/><i>'kenapa suka bgt ngelag,<br/>terlalu banyak iklan...'</i>"] --> M
    M --> L["How likely is each letter?<br/><b>E: 92%</b>"]
    L --> T["Main topic<br/><b>Buffering & playback</b>"]
    T --> A["Ask again:<br/>any other topic?"]
    A --> E["<b>Ads 99%</b><br/>above 70%, so keep it"]

    classDef inp fill:#f1f1f1,stroke:#777,color:#222
    classDef ml fill:#ece8ff,stroke:#6410cf,color:#222
    classDef out fill:#ffe5ea,stroke:#fc0f3a,color:#222
    class P,R inp
    class M,L,A ml
    class T,E out
```

That gives three things for free: **no answer to parse**, **a confidence for every label**, and **speed**. Putting the review at the *end* of the prompt also means the long instructions are only computed once, which made it 4× faster in my tests, with the same labels.

### Fixing my own mistake

The first full run looked fine until a closer look at the labels. *"I paid but I still can't watch"* kept landing in **Subscription & price**, next to people who just find it expensive. Those are very different problems.

I rewrote the two topics, tested them on 200 reviews, and labeled everything again. **2,746 reviews moved from Subscription to Payment**, and what had looked like a small topic turned out to be the biggest complaint of 2025.

### Then it writes the summary

At the top of the dashboard, Sahabat-AI answers four questions about the day, week, month, quarter or year you pick: is it better or worse, is it a trend, what is behind it, and what are people saying?

```mermaid
flowchart LR
    M["Metrics<br/><i>the same code that<br/>feeds the charts</i>"] --> F["Facts for each question<br/><i>'83.56% negative, up<br/>14.70 pp from week 42'</i>"]
    W["Words suddenly used<br/>at least 8× more<br/><i>'persija', 'arema'</i>"] --> R["The reviews<br/>that use them"]
    F --> AI["Sahabat-AI 9B<br/>writes four lines"]
    R --> AI
    AI --> C{"Do the checks<br/>pass?"}
    C -- "yes" --> D["Dashboard"]
    C -- "no: here's what<br/>was wrong" --> AI

    classDef inp fill:#f1f1f1,stroke:#777,color:#222
    classDef ml fill:#ece8ff,stroke:#6410cf,color:#222
    classDef box fill:#fff4e0,stroke:#e08a00,color:#222
    classDef out fill:#ffe5ea,stroke:#fc0f3a,color:#222
    class M,W,F,R inp
    class AI ml
    class C box
    class D out
```

- **It never calculates.** It gets finished facts, from the same code that feeds the charts, and only has to put them into words.
- **Every line is checked.** Each number must belong to that question, with the right unit, topic, direction and period. Each name must appear in the reviews it was given. A change that could be chance can't be called "significant".
- **Counting finds the story.** When I asked it to sum up a whole week, I got the same bland "people complained about buffering" almost every time. Now code first finds the words that are suddenly everywhere, and it reads the reviews behind them. That's how it knows about matches like Persija vs Arema.
- **There's always a fallback.** If no text passes after six tries, or the numbers change later, the page shows the plain facts instead.

My first version of these checks only looked at numbers and names, and reading the texts showed that wasn't enough. It called a change that could be chance "significant", called a drop in negative reviews "worse", gave a whole day's negative reviews to one topic, and said December's share was November's. All of these are now rejected. In the first full run, **1,716 of 1,724 periods** ended up with a text that passes.

It can still misread a review, so the dashboard says that these texts are written by AI and can be wrong.

### Short reviews matter too

At first I skipped reviews with only one or two words, because "bagus" doesn't say much. That was a mistake: they averaged **4.09 stars**, against 2.38 for the longer ones. Leaving them out made the app look far worse than it is. With them, the negative share for 2026 up to 21 December is **66.43%** instead of 78.96%.

Then they caught me out again. Someone wrote only "Vidio", with 5 stars, and it was labeled negative. The model had to choose between happy, mixed and unhappy, and none of those fits a review without an opinion. So I gave it one more choice, "the text gives no opinion about the app", which counts as neutral. In a test on 323 short reviews, it went from getting 17% of the ones without an opinion right to **all of them**, and clear complaints stayed negative. After labeling all 49,514 reviews again, the negative share since 2023 went from 62.41% to **58.96%**.

### Bigger wasn't better

I also tested GoTo's newer 27B model on the same 200 reviews:

| | Sahabat-AI 9B | GoTo-AI 27B |
|---|---|---|
| "I paid but can't watch" | Sometimes misses it | **Better** |
| Short, vague reviews | **Usually "Other"** | Often invents a problem |
| Main topics it was ≥99% sure of | 15% | 97%, even when wrong |
| Seconds per review | **About 0.4** | About 1.1 |

The 27B is almost always completely sure of itself, so its confidence says nothing and the 70% rule stops working. With this setup, the 9B is the better tool.

> [!NOTE]
> **The labels are a guide, not the truth.** Samples were checked by eye, but the accuracy hasn't been measured yet, so I don't claim a number. A set of 300 reviews and a small app to label them by hand ([`labeling/app.py`](labeling/app.py)) are ready for that.

## The dashboard

**[vidioreviews.streamlit.app](https://vidioreviews.streamlit.app/)**

<table>
  <tr>
    <td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/overview-dark.webp"><img src="docs/media/overview-light.webp" alt="Overview page with a short summary, four key numbers, the trend, the complaints behind it and real reviews"></picture></td>
    <td width="50%"><img src="docs/media/topics.webp" alt="Topics page with every topic's share, change and trend, and a closer look at Ads"></td>
  </tr>
  <tr>
    <td><b>Overview.</b> Any day, ISO week, month, quarter or year in four questions: is it better or worse, is it a trend, what is behind it, and what are people saying?</td>
    <td><b>Topics.</b> One complaint at a time: how common it is, where it's going, what else comes up with it, and what people say.</td>
  </tr>
  <tr>
    <td><img src="docs/media/releases.webp" alt="Releases page in dark mode, comparing complaints between two app versions"></td>
    <td><img src="docs/media/reviews.webp" alt="Reviews page with a search, and one review open with its labels and confidence"></td>
  </tr>
  <tr>
    <td><b>Releases.</b> Was the new version received better or worse than the one before, and what did people complain about?</td>
    <td><b>Reviews.</b> Search and filter the real reviews. Each one shows its topics and sentiment, and how sure Sahabat-AI was of both.</td>
  </tr>
</table>

Some choices behind it:

- **It knows noise from news.** Of the last 120 weekly changes in the negative share, 99 were small enough to be chance. So every change is green or red, but it's only called "a clear change" when it's bigger than chance alone would produce 19 times out of 20. The others say "could be chance".
- **Every number has its unit.** A share that goes from 60% to 63% went up 3 percentage points, not 3%, so changes in a share are written in **pp**.
- **The parts add up.** Each complaint is measured as a share of *all* reviews, so the nine topics add up to the negative share, and their changes explain its change exactly.
- **Unfinished periods are compared fairly.** You can look at a day, an ISO week, a month, a quarter or a year. If it isn't over yet, it's compared with the same number of days of the one before, so it never looks like a drop.
- **"Unusual" has a definition.** A day is flagged when it has at least twice its usual number of negative reviews *and* is well outside the normal range of the eight weeks before.
- **Colors have fixed jobs.** Vidio's red is for buttons and links, blue is for ordinary numbers, and green, yellow and red only ever mean good, neutral and bad. It works in light and dark mode.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/). The data is already in the repo.

```bash
git clone https://github.com/darren7753/vidio_google_play_store_reviews
cd vidio_google_play_store_reviews
uv run streamlit run streamlit_app.py
```

| Command | What it does |
|---|---|
| `uv run python -m vidio_reviews.update` | Collect new and edited reviews |
| `uv run python -m scripts.label_on_kaggle` | Label new reviews and write new summaries on Kaggle (needs a Kaggle login, and your own username in the script) |
| `uv run python -m scripts.update_readme` | Refresh the README's numbers and summaries from the data |
| `uv run pytest` | Run the tests |

To label the full history, open [`labeling/sahabat_ai_labeling.ipynb`](labeling/sahabat_ai_labeling.ipynb) on Kaggle with a T4 GPU. The exact code of my last full run is in [`labeling/kaggle_full_run.ipynb`](labeling/kaggle_full_run.ipynb).

```text
vidio_reviews/   scraping, storage, labeling and the definition of every metric
scripts/         the daily Kaggle run, the README refresh, and the one-off import of the 2023 data
labeling/        notebooks, and the app for labeling by hand
dashboard/       data, charts and the four pages
data/            reviews, labels and store stats, updated every day
```

## Credits

- **[Gemma2 9B CPT Sahabat-AI v1 Instruct](https://huggingface.co/GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct)** reads the reviews. Sahabat-AI was co-initiated by PT GoTo Gojek Tokopedia Tbk and Indosat Ooredoo Hutchison, and this model was developed by PT GoTo Gojek Tokopedia Tbk and [AI Singapore](https://aisingapore.org/). It builds on Google's Gemma 2 and is used under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- **[gmonsoon](https://huggingface.co/gmonsoon/gemma2-9b-cpt-sahabatai-v1-instruct-GGUF)** made the compressed GGUF version, and **[llama.cpp](https://github.com/ggml-org/llama.cpp)** runs it.
- **[google-play-scraper](https://github.com/JoMingyu/google-play-scraper)** by JoMingyu collects the reviews.

## What's next

- Measure the labels against 300 reviews labeled by hand

## License

The code is released under the [MIT License](LICENSE), © Mathew Darren Kusuma. It covers the code only, not the reviews, the Vidio name and logo, or Sahabat-AI, which belong to their owners and keep their own terms.

<sub>A personal project, not affiliated with or endorsed by Vidio.</sub>
