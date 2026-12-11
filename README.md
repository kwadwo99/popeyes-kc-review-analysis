# What customers say about Popeyes on Prospect Avenue

I read through Google Maps reviews of the Popeyes at 31st and Prospect in Kansas City to see what customers liked and which complaints kept coming up. I started with the star ratings from 290 reviews, then looked at what people wrote. Customers often praised the chicken, while complaints kept coming back to wrong orders, slow or rude drive-thru service, and cleanliness.

**Notebook:** [`KC_Review_Analysis.ipynb`](KC_Review_Analysis.ipynb), which runs in Google Colab (use a T4 GPU for Parts 6–7)

**Tools:** Python, pandas, matplotlib, SerpAPI, spaCy, NLTK (VADER), scikit-learn (LDA), pytextrank, Hugging Face Transformers (Pegasus, Qwen2.5-3B-Instruct), sentence-transformers

---

## Contents

1. [Introduction](#1-introduction)
2. [The review dataset](#2-the-review-dataset)
3. [Summary of findings](#3-summary-of-findings)
4. [Methods and results](#4-methods-and-results)
   - [Step 1: Descriptive statistics](#step-1-descriptive-statistics-notebook-part-1)
   - [Step 2: Named entity recognition](#step-2-named-entity-recognition-notebook-part-2)
   - [Step 3: Sentiment analysis](#step-3-sentiment-analysis-with-vader-notebook-part-3)
   - [Step 4: Topic modeling](#step-4-topic-modeling-with-lda-notebook-part-5)
   - [Step 5: Text summarization](#step-5-text-summarization-notebook-part-6)
   - [Step 6: Retrieval-augmented generation](#step-6-retrieval-augmented-generation-notebook-part-7)
5. [Text analytics combined with numerical analysis](#5-text-analytics-combined-with-numerical-analysis)
6. [Conclusion and recommendations](#6-conclusion-and-recommendations)
7. [Limitations](#7-limitations)
8. [Repository contents and how to run](#8-repository-contents-and-how-to-run)

---

## 1. Introduction

The restaurant is **Popeyes Louisiana Kitchen at 3102 Prospect Ave, Kansas City, MO 64128**. Reviewers call it “the Popeyes on 31st & Prospect.”

- **Type:** quick-service chicken restaurant, part of a national franchise chain. The menu is fried chicken, chicken sandwiches, tenders and Louisiana-style sides (red beans & rice, Cajun fries, biscuits).
- **How customers order:** most come for **take-out** (104 of the 140 reviewers who said how they ordered), then dine-in (26) and delivery through DoorDash and Uber Eats (10). There is a drive-thru, an in-store counter and the Popeyes mobile app.
- **Spend:** most customers pay **$10–20 per person**.
- **Reputation:** **3.2★ on Google from 2,077 reviews**. The store is in an urban neighborhood, and several reviewers mention the area (panhandling, security) as well as the store itself.

---

## 2. The review dataset

| Item | Value |
|---|---|
| Source | Google Maps reviews, collected with the SerpAPI `google_maps_reviews` engine |
| Sample | The **290 most recent reviews** (sorted newest first, 15 API pages) |
| Date range | June 2024 – November 2026 |
| Share of all reviews | about 14% of the 2,077 on Google |
| Columns | 37: review ID, rating (1–5), date, review text, likes, photo count, owner response and date, Local Guide flag, the reviewer's total review count, and optional Google "details" (food / service / atmosphere sub-scores, order type, meal type, price per person, parking, noise level, etc.) |
| Reviews with written text | **124 (43%)**. The other 166 are a star rating only |
| Languages | 120 English, 4 Spanish (the Spanish ones were left out of the text models) |
| Text analyzed in Parts 2–7 | the **120 English written reviews** |

Google lets reviewers skip the extra questions. About 30% of reviews have no food sub-score, and 98% give no wheelchair accessibility details. About a quarter of reviews (26%) have no reply from the owner.

**Sampling note:** the sample averages **3.81★**, while the store's long-run Google rating is **3.2★**. Recent reviews are more positive than the store's full history, so the findings describe recent customer experience.

> The raw data is **not** included in this repository because it contains reviewers' public display names. The notebook rebuilds it from SerpAPI with your own API key (see [section 8](#8-repository-contents-and-how-to-run)).

---

## 3. Summary of findings

| Method | What I found | What I’d do with it |
|---|---|---|
| Ratings and review length | Nearly half the reviews gave 5 stars (49%), and 15% gave 1 star. The average 1-star review ran about 40 words, compared with 4 for a 5-star review. The owner replied to 74% overall and 63% of 1-star reviews. Food averaged 4.10, service 3.81 and atmosphere 3.41. | Read the longer complaints first and make time to answer every 1-star review. |
| Named entity recognition | Chicken came up most often and usually drew praise. Reviews mentioning the drive-thru averaged 2.29★. Mentions of customer service, the app, tenders and wait times appeared only in 1–2★ reviews. | Start with the drive-thru and check what happens when an app or delivery order needs to be corrected. Look for mistakes in sandwich and tender orders. |
| VADER sentiment | Tone and stars generally moved together (Spearman ρ = 0.57, p < 0.001). VADER agreed with the ratings 75% of the time in the 1–2★ and 4–5★ groups. Longer reviews tended to sound more negative, and sarcasm, slang and mixed feedback tripped up the model. | Use VADER to flag reviews worth reading, including complaints with high star ratings. |
| Topic modeling | Four themes emerged overall. Reviews about cold food, hygiene and slow lines averaged 2.04★. In the most negative group, the theme covering wrong orders, food safety and app or delivery orders averaged 1.36★. Positive reviews described hot food, quick service and friendly staff. | Prioritize order checks and food handling. Look at what the drive-thru does on shifts when customers report fast service. |
| Summarization | Four of the ten longest low-rated reviews mentioned order accuracy, and four mentioned how staff treated them at the drive-thru. Food safety came up too. Pegasus-xsum inserted details such as McDonald’s and Sonic. | Use TextRank or Pegasus-cnn_dailymail to catch up on long reviews and check the source when a detail matters. |
| Review question answering | The tool found examples involving rude drive-thru staff, a window reported closed at 10:17 a.m., stolen DoorDash orders and a dirty lobby or bathroom. Hybrid search found 82% of relevant reviews when the question used the topic word and 36% when it was paraphrased. The tool counted 2 wait complaints, while pandas found 12. | Ask the tool for examples with citations. Calculate totals and trends directly from the dataset. |

---

## 4. Methods and results

### Step 1: Descriptive statistics (notebook Part 1)

I pulled the reviews with SerpAPI and turned the JSON into a table. I added columns to track the rating group, whether the reviewer wrote anything, how much they wrote and whether the owner replied. I used those columns to compare ratings and response rates, then checked how the ratings changed over time and which words each group used most.

**Ratings are polarized**

| Stars | Reviews | % |
|---|---|---|
| 1★ | 43 | 14.8% |
| 2★ | 15 | 5.2% |
| 3★ | 39 | 13.4% |
| 4★ | 51 | 17.6% |
| 5★ | 142 | 49.0% |

Mean 3.81, median 4, standard deviation 1.46, skew −0.91.

![Rating distribution](images/01_rating_distribution.png)

**Unhappy customers write much more**

| Stars | Reviews | % with text | Mean words | Median words |
|---|---|---|---|---|
| 1★ | 43 | 79% | 39.6 | 28 |
| 2★ | 15 | 60% | 29.0 | 5 |
| 3★ | 39 | 36% | 7.4 | 0 |
| 4★ | 51 | 45% | 10.4 | 0 |
| 5★ | 142 | 31% | 4.0 | 0 |

Spearman correlation between rating and word count: **−0.39**.

![Review length](images/02_review_length.png)

Monthly averages bounced around. June 2025 averaged 2.56★ and January 2026 reached 4.78★, with no sustained rise or fall across the period. Weekday averages ranged from 3.38★ on Tuesdays to 4.15★ on Wednesdays, with about 40 reviews for each day.

![Monthly volume and rating](images/03_monthly_volume_rating.png)

**1-star reviews had the lowest owner response rate**

| Stars | Reviews | Response rate |
|---|---|---|
| 1★ | 43 | **63%** |
| 2★ | 15 | 80% |
| 3★ | 39 | 87% |
| 4★ | 51 | 65% |
| 5★ | 142 | 77% |

**Sub-scores:** food **4.10** > service **3.81** > atmosphere **3.41** (about 200 reviewers each).

**Most frequent words:** negative reviews use *order, ordered, wrong, time, drive, sandwich, horrible*. Positive reviews use *chicken, good, fresh, fast, quick, delicious*.

The 1-star reviews gave me the most detail to work with. They were more likely to include a comment, and those reviews were longer on average. They also had the lowest owner response rate (63%). One customer later added that the owner's reply had missed their complaint, which made me look at what the owner said as well as how often they replied. Food scored highest of the three Google sub-scores, with service and atmosphere trailing it.

---

### Step 2: Named entity recognition (notebook Part 2)

I ran spaCy `en_core_web_sm` with an `EntityRuler` of **138 business-specific patterns** that runs before the statistical model. The patterns cover menu items, service channels, staff roles, delivery partners, competitors and local places, and each maps to one canonical name (for example *DoorDash / Doorsdash / DD* all become **DoorDash**). I checked every entity the model found by hand and removed 47 false positives with a documented exclusion list. **After that check, I kept 171 of the 218 mentions. They covered 50 distinct entities across 76 of the 120 reviews.** 87% of the final entities came from the custom patterns. The plain model had tagged "Honey BBQ Wings" as a person and "Popeyes" as a city.

![Entity mentions by category](images/04_entity_categories.png)

**Most-mentioned entities and how the reviews that mention them rate the store**

| Entity | Type | Reviews | Avg ★ | % negative |
|---|---|---|---|---|
| Chicken | PRODUCT | 21 | 3.38 | 33% |
| Drive-thru | SERVICE | 14 | **2.29** | 50% |
| Popeyes | BRAND | 13 | 3.62 | 31% |
| Chicken sandwich | PRODUCT | 12 | 2.67 | 58% |
| Staff | STAFF | 11 | 3.27 | 36% |
| Customer service | SERVICE | 6 | **1.17** | 100% |
| Tenders | PRODUCT | 5 | **1.40** | 100% |
| Mobile app | SERVICE | 4 | **1.50** | 100% |
| Red beans & rice | PRODUCT | 4 | 3.75 | 25% |
| DoorDash | DELIVERY | 3 | 2.00 | 67% |

![Average rating of reviews mentioning each entity](images/05_entity_avg_rating.png)

Every mention of a wait, including “over 20 minutes” and “almost an hour,” came from a low-rated review. Those reviews averaged 1.17★. Reviews that mentioned DoorDash or Uber Eats averaged 1.60★ and described missing or stolen orders and refunds that never arrived. When people compared restaurants, they named other Popeyes locations.

The chicken and red beans and rice drew praise. The complaints gave me more specific places to look, including the drive-thru window, how staff handle app and delivery refunds, and whether sandwich and tender orders are complete.

---

### Step 3: Sentiment analysis with VADER (notebook Part 3)

I used NLTK’s VADER to score the tone of each English review. I compared its negative, neutral, positive and overall (compound) scores with one another, with the star ratings and with review length. Then I read the reviews where the tone and stars disagreed most.

| Metric | Value |
|---|---|
| Mean / median compound | 0.15 / 0.30 |
| VADER positive / neutral / negative | 57% / 12% / 31% |
| Mean compound, 1★ vs 5★ | −0.36 vs 0.43 |
| Spearman ρ, rating vs compound | **0.57** (p = 1.1e-11). Pearson r = 0.63 |
| Agreement with rating groups, 3 classes | 68% |
| Agreement, clear 1–2★ vs 4–5★ only | 75% |

![Distribution of VADER scores](images/06_vader_distributions.png)

![Correlation matrix](images/07_vader_correlation.png)

**Length and sentiment**

| Words | Reviews | Mean compound | % neutral | Mean ★ |
|---|---|---|---|---|
| 1–5 | 26 | 0.29 | 38% | 4.27 |
| 6–20 | 42 | 0.27 | 7% | 3.76 |
| 21–50 | 35 | 0.07 | 6% | 2.63 |
| 50+ | 17 | −0.22 | 0% | **1.71** |

![Compound vs length](images/08_compound_vs_length.png)

![Compound by star rating](images/09_compound_by_rating.png)

VADER gave one 1-star review a score of +0.63. The customer said “the food came fast,” then explained that everything was cold. “It’s literally the best part” was enough to put a complaint about tenders with “NO BREADING” on the positive side. The model also read “Good food no complaints” and “Hard working staff!” as negative, and it tended to read sarcasm as neutral.

I’d use the score to get a sense of the tone across a group of reviews. For individual complaints, the wording still matters. Two 5-star reviews described a rude shift manager and a bathroom door with no lock. Reviews over 50 words averaged 1.71★, which gave me a reason to read the longer reviews more closely in the next steps.

---

### Step 4: Topic modeling with LDA (notebook Part 5)

I split the reviews into words with NLTK and removed common words. Then I passed the text through scikit-learn’s `CountVectorizer` and `TfidfTransformer` before fitting **Latent Dirichlet Allocation** with `random_state=42`. I added about 90 custom stop words (the business name, generic praise, filler verbs) and merged "drive thru / drive-thru / drive through" into one token. I tried two to five themes for each group and kept the version whose themes were easiest to describe.

**All reviews: 4 themes** (100 of 120 reviews had enough words to place)

| Theme | Top words | Reviews | Avg ★ | Avg compound |
|---|---|---|---|---|
| Speed & fresh, hot food | fast fresh hot quick order efficient everything delicious | 30 | 3.57 | 0.21 |
| Staff, drive-thru & the neighborhood | drivethru clean working hard inside horrible safe worth | 28 | 3.11 | 0.03 |
| Cold food, hygiene & slow lines | cold hands order strips slow twice line understand | 24 | **2.04** | −0.03 |
| Menu items (favorites & missing items) | sandwich rice beans red staff atmosphere order classic | 18 | 3.28 | 0.19 |

**Top 30% most negative reviews: 3 themes** (36 reviews, average 1.89★)

| Theme | Reviews | Avg ★ | What it's about |
|---|---|---|---|
| Wrong orders, food safety & app/delivery orders | 14 | **1.36** | Customers reported missing items in app orders, a stolen DoorDash order, illness and a mouse |
| Drive-thru & dining room: rudeness, waits, panhandlers | 14 | 1.93 | Customers described rude service at the window, waits of 20–25 minutes and an early drive-thru closure |
| Staff attitude & communication | 7 | 2.43 | Reviewers described trouble communicating with staff or getting help |

**Top 30% most positive reviews: 2 themes** (36 reviews, average 4.19★)

| Theme | Reviews | Avg ★ | What it's about |
|---|---|---|---|
| Fresh, hot, delicious food & friendly staff | 12 | 4.17 | "Very good chicken fresh and delicious and hot" |
| Quick, clean & efficient (plus red beans & rice) | 11 | 3.64 | Reviewers praised the clean dining room, quick service and sides |

The theme that covered wrong orders and food safety had the lowest average rating (1.36★). The drive-thru stood out because people described both quick visits and long waits or rude interactions. The positive reviews give the staff something specific to aim for on every shift: hot chicken, quick service, a clean dining room and consistently good red beans and rice.

---

### Step 5: Text summarization (notebook Part 6)

I compared two ways of summarizing the **10 longest 4–5★** and **10 longest 1–2★** English reviews.
- **Extractive:** TextRank (`pytextrank` on spaCy `en_core_web_lg`), keeping about a third of each review's sentences (1–3).
- **Abstractive:** Pegasus `google/pegasus-cnn_dailymail` (main) and `google/pegasus-xsum` (comparison), with a token budget matched to the TextRank length. Run on a Colab T4 GPU.

| | Highest (4–5★) | Lowest (1–2★) |
|---|---|---|
| Average review length (words) | 57.8 | 121.8 |
| TextRank summary (words) | 28.0 | 53.3 |
| Pegasus cnn_dailymail (words) | 22.1 | 40.7 |
| Pegasus xsum (words) | 19.8 | 29.7 |
| New words not in the review, cnn_dailymail | 1% | 0% |
| New words not in the review, **xsum** | **49%** | **46%** |
| Overlap of cnn_dailymail with TextRank | 61% | 64% |

**Example: the longest negative review (2★, 233 words)**

| Method | Summary |
|---|---|
| TextRank | *"If anything I don't even want a refund or full points I really just wanted my missing sandwich 💔 … I had order a spicy chicken sandwich meal and the surf and turf meal ghost pepper. Instead I received a bacon chicken sandwich and a blackended surf and turf."* |
| Pegasus cnn_dailymail | *"I normally put my orders online and every time I come here I unfortunately am always missing something. I don't cause a ruckus or anything I just get disappointed when I get home and check on it."* |
| Pegasus xsum | *"I have been coming to this place for the past two years and it's always a bit of a hassle…"* (the customer never said "two years") |

On other reviews, xsum moved the store to **McDonald's**, **Sonic** and **San Antonio, Texas**, and summarized one review as *"I had a wonderful stay at the hotel."*

Four of the ten longest low-rated reviews described something missing, wrong or swapped without asking. Four brought up the way staff spoke to customers at the drive-thru. The summaries also surfaced reports of chicken being put back in the fryer and a meal that two people said made them sick.

The highest-rated group had comments about friendly staff, quick service and good value. It also included two reviews that read like complaints, and some satisfied customers still mentioned the area or a dark drive-thru that needed repairs. One 1-star reviewer came back to say, in capital letters, that the owner’s reply had ignored what they wrote. A reply that names the issue would give that customer a clearer sense of what happens next.

I’d use TextRank for a quick digest on a laptop or Pegasus-cnn_dailymail when I want a shorter summary. The facts Pegasus-xsum added make it a poor fit for this task.

---

### Step 6: Retrieval-augmented generation (notebook Part 7)

I built a question-and-answer tool for the 120 English reviews. It uses retrieval-augmented generation (RAG), which means it searches the reviews first and uses what it finds to write an answer.
1. I indexed the reviews two ways, using TF-IDF for keyword matches and the 384-dimensional embeddings from `all-MiniLM-L6-v2` for matches in meaning.
2. For each question, I pulled five reviews using keyword search, embedding search or both. The combined search merges their rankings with reciprocal rank fusion. I could also filter by star rating.
3. I asked `Qwen2.5-3B-Instruct` to answer using those reviews, cite their review numbers and say “The reviews don’t say” if it couldn’t find an answer. I ran an automatic citation check on each sentence.

**Retrieval test** (6 topics, with ground truth taken from the Step 2 entities)

| Share of relevant reviews found in the top 5 | keyword | embedding | hybrid |
|---|---|---|---|
| Question uses the topic word | 0.78 | 0.62 | **0.82** |
| Question is paraphrased | 0.24 | 0.30 | **0.36** |

![Retrieval test](images/10_rag_retrieval_test.png)

**Questions a store manager would ask**

| What I asked | What the tool found | What I saw when I checked |
|---|---|---|
| What bothered 1–2★ reviewers about the drive-thru? | Rude service, a window reported closed at 10:17 a.m., an order forgotten during a 20-minute wait and a dripping wet drink. | The reviews supported all five citations. |
| How did employees treat customers? | Customers described rude staff, slow orders and a rude shift manager. | It picked up the complaint about the shift manager in a 5-star review. |
| What went wrong with app or delivery orders? | Incorrect orders, a stolen DoorDash order with no refund and an app order with no full refund or points. | The answer missed a substitution complaint in one of the reviews it had retrieved. |
| What did customers say about cleanliness or food safety? | Reviews described trash on tables and a bathroom that needed cleaning. | The examples checked out. The search missed the review about chicken sitting out. |
| Which dishes did 4–5★ reviewers praise? | “The reviews do not specify.” | The search returned five short reviews and missed the ones that named dishes. |
| What did customers say about a playground? | “The reviews don’t say.” | The dataset has no playground mention. |

![Citation audit of the RAG answers](images/11_rag_citation_audit.png)

**Counting complaints with RAG**

| Method | Reviews read | Answer to "How many customers complain about slow service or long waits?" |
|---|---|---|
| RAG, k = 5 | 5 | "2 customers" |
| RAG, k = 30 | 30 | Repeated citations without giving a count |
| Plain count (pandas) | 120 | **12 reviews** (7 of them 1–2★) |

A manager could ask *“What are people saying about the drive-thru?”* and use the citations to read the original reviews. In the usual setup, the tool only reads five reviews per question. When I asked how many customers complained about slow service, it found two, while a count across all 120 reviews turned up 12. I’d use the tool to find examples and pandas to count how often they come up.

---

## 5. Text analytics combined with numerical analysis

Reading the reviews helped me understand what people were reacting to. Comparing what they wrote with their star ratings, review length and the owner’s replies helped me see which complaints deserved a closer look.

**Example A: named entities × star rating (Step 2).** Each entity extracted from the text is joined to the numeric rating of the reviews that mention it, giving an average rating and a % negative per entity ([chart above](#step-2-named-entity-recognition-notebook-part-2)). Text alone says customers talk about "chicken" and "drive-thru" a lot. Numbers alone say the store is at 3.2★. **Together** they show that *chicken* reviews average 3.38★ while *drive-thru* reviews average 2.29★, and *customer service*, *mobile app* and *tenders* reviews average 1.17–1.50★. That gives the manager a starting point for looking into the lowest-rated experiences.

**Example B. Compare tone, stars and length (Step 3).** VADER’s compound score generally rose with the star rating (ρ = 0.57). Reviews over 50 words averaged 1.71★ with a mean score of −0.22. Where the two measures disagreed, reading the review helped. For example, two 5-star ratings contained complaints about a rude manager and a bathroom without a lock.

**Example C. Compare topics with ratings and replies (Steps 1 and 4).** Reviews in the wrong orders and food safety theme averaged 1.36★. Drive-thru rudeness and waits averaged 1.93★, and staff attitude averaged 2.43★. Most reviews across those themes gave 1 star, the group the owner answered least often (63%).

**Why using both methods together helps this business**
1. **Deciding where to start.** I used the ratings to see which recurring complaints went with the lowest scores. That puts the drive-thru and order accuracy near the top of the list.
2. **Including ratings without comments:** 57% of reviews have no text. The numbers cover everyone, and the text explains why. Neither alone gives the full picture.
3. **Catching hidden problems:** disagreement between text and stars finds complaints inside 5★ reviews so those problems show up in the analysis.
4. **Checking whether changes help.** The manager can compare future drive-thru reviews with the 2.29★ baseline and track progress toward answering every 1-star review, up from 63%.

---

## 6. Conclusion and recommendations

The food received an average sub-score of 4.10, and customers often praised the chicken and sides. In the lower-rated reviews, I found repeated complaints about incorrect orders, drive-thru service, refunds and cleanliness. I’d start by checking orders before handoff and improving drive-thru service. Both problems came up repeatedly in low-rated reviews.

1. **Check each bag against the receipt before handing it over.** Give app and delivery orders the same check and seal the delivery bags afterward. If something is out of stock, ask the customer before swapping it. Track whether complaints about missing items and incorrect sandwiches or tenders fall.

2. **Work on what happens at the drive-thru window.** A greeting, a quick readback of the order and a thank-you give staff a simple routine. Put a shift lead at the window during lunch and dinner rushes, stick to posted hours and time how long orders take. Aim to lift the average for reviews mentioning the drive-thru from 2.29★ to above the store average.

3. **Answer every 1- and 2-star review within 48 hours.** Acknowledge what happened and give the customer a next step, such as a replacement or a direct way to reach the manager. Give staff one process for handling refund requests from app and delivery customers. The goal is to answer 100% of reviews in both rating groups.

4. **Make food handling and cleaning part of each shift.** Check handwashing and how long cooked chicken has been held before it is served. Walk through the lobby and bathroom hourly, fix the bathroom lock, and check the dining room heat. One customer reported a reading of 46°F. Repair and light the drive-thru so customers and staff can see clearly after dark.

5. **Make it easier for customers to feel comfortable outside.** Some customers mentioned panhandling near the drive-thru even when they liked their meal. Better exterior lighting and a visible staff presence are changes the store can make. The manager could also talk with the property owner and local outreach groups about what would help.

6. **Keep serving the things customers come back for.** The 5-star reviews mention hot chicken served quickly, red beans and rice, and good-value meals. Keep cook-to-order standards consistent. Since 69% of 5-star reviewers left only a rating, a receipt or counter prompt could invite customers to share what they liked.

7. **Re-run the analysis every month and track the numbers.** Pull the latest reviews with SerpAPI and run the notebook again. Track average rating, % of 1★ reviews, 1–2★ response rate, and the mention counts and ratings for *drive-thru*, *mobile app*, *wait times* and *wrong order*. Use the RAG tool for quick "what are people saying about X?" questions, and the counts and charts for "how many".

---

## 7. Limitations

- **Sample:** the 290 most recent reviews (14% of the total), and only 120 English reviews have text. With so few mentions of some topics, treat those patterns as tentative.
- **Recent reviews skew positive.** The sample averaged 3.81★ and the store’s long-run rating was 3.2★, so the findings describe the period I sampled.
- **Model scores can miss context.** VADER struggles with sarcasm, slang and reviews that mix praise with criticism. LDA assigns one theme per review, and changing its seed (42 in the notebook) can change the themes.
- **The entity rules only cover phrases I anticipated.** If they missed another way of saying the same thing, the set of relevant reviews used to score retrieval may be incomplete.
- **The question-answering tool sees five reviews by default.** Its 3B model can miss relevant context or misread what it retrieves. Check its citations against the original reviews.

---

## 8. Repository contents and how to run

```
├── README.md                    # this report
├── KC_Review_Analysis.ipynb     # the full Colab notebook, with outputs
└── images/                      # charts exported from the notebook
```

**To run the notebook**
1. Open `KC_Review_Analysis.ipynb` in Google Colab and set **Runtime → Change runtime type → T4 GPU** (needed for Pegasus and Qwen in Parts 6–7).
2. Add your SerpAPI key as a Colab secret named **`SERPAPI_KEY`** (🔑 icon in the left sidebar). The key is never written in the notebook.
3. In section 0, set `DATA_DIR` to a folder in your Google Drive (it is `/content/drive/MyDrive/YOUR_FOLDER` in this copy).
4. Run all cells. The first run collects the reviews (15 SerpAPI searches). Later runs reuse the saved CSV unless `REFRESH = True`.

To analyze a different business, change `PLACE_ID` in section 1. The NER patterns in section 13 and the custom stop words in section 25 are specific to this restaurant and would need to be adapted.
