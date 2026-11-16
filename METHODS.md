# Methods provenance - every technique and its source

Every method, metric, and formula used in this project, with where it comes from.
Use this for the Methodology chapter so each step has a citation.

Legend: [review] = already in the thesis reference list · [add] = foundational source to add · [novel] = our contribution.

## Data and benchmark
- **M5 Walmart dataset; the ~4.7% ML-vs-Croston finding at product-store level.**
  Makridakis, Spiliotis & Assimakopoulos (2022), "The M5 accuracy competition", IJF 38(4). [review]

## Demand classification (Notebook 02)
- **ADI and CV-squared; the four classes smooth/erratic/intermittent/lumpy; cutoffs 1.32 and 0.49.**
  Syntetos, Boylan & Croston (2005), "On the categorization of demand patterns", JORS 56(5). [review]
- **Exact boundary refinement (4/3 and 0.5).**
  Kostenko & Hyndman (2006), "A note on the categorization of demand patterns", JORS 57(10). [add]

## Statistical forecasters (Notebook 03)
- **Croston's method** (size / interval smoothing for intermittent demand).
  Croston (1972), "Forecasting and stock control for intermittent demands", ORQ 23(3). [add, foundational]
- **SBA (Syntetos-Boylan Approximation)** - bias correction of Croston.
  Syntetos & Boylan (2005), "The accuracy of intermittent demand estimates", IJF 21(2). [add]
- **TSB (Teunter-Syntetos-Babai)** - updates demand probability, handles obsolescence.
  Teunter, Syntetos & Babai (2011), "Intermittent demand: linking forecasting to inventory obsolescence", EJOR 214(3). [add]
- Implementations via the `statsforecast` (Nixtla) library.

## Machine-learning forecaster (Notebook 04)
- **Global gradient-boosted trees for retail forecasting.**
  Winning M5 solutions; Makridakis et al. (2022) [review]; Wellens, Boute & Udenio (2024), "Simplifying tree-based methods for retail sales forecasting with explanatory variables", EJOR 314(2) [review].
- **LightGBM algorithm.** Ke et al. (2017), "LightGBM: a highly efficient gradient boosting decision tree", NeurIPS. [add]
- **Tweedie objective** for zero-heavy count demand - standard in the M5 winning LightGBM solutions. [review, M5]

## Accuracy metric (Notebook 05)
- **RMSSE and dollar-weighted WRMSSE; the dollar weighting.**
  Makridakis, Spiliotis & Assimakopoulos (2022), M5 accuracy, IJF 38(4). Official M5 metric. [review]

## Probabilistic forecasts and tails (Notebooks 06-07)
- **Nine quantiles (0.005..0.995); scaled pinball loss (SPL/WSPL); weakness at the extreme tails.**
  Makridakis, Spiliotis, Assimakopoulos, Chen, Gaba, Tsetlin & Winkler (2022), "The M5 uncertainty competition", IJF 38(4). Official M5 uncertainty metric. [review]
- **Quantile regression and the pinball (quantile) loss used to train the ML quantile models.**
  Koenker & Bassett (1978), "Regression quantiles", Econometrica 46(1). [add]
- **Negative Binomial / Poisson distribution for intermittent demand** (point rate -> full distribution; NegBin for overdispersion).
  Standard intermittent-demand inventory theory; related probabilistic work in the review: Damato, Azzimonti & Corani (2025) "TweedieGP"; Bai & Chu (2025) "TSB-HB"; Wang, Kang & Petropoulos (2024). [review/Journey]

## Inventory-cost evaluation (Notebook 08)
- **Newsvendor model; critical ratio tau* = Cu/(Cu+Co); stockout cost tau/(1-tau); order-up-to policy.**
  Origin: Arrow, Harris & Marschak (1951), "Optimal inventory policy", Econometrica 19(3). [add, foundational]
  Used to judge forecasts by inventory cost by: Kourentzes, Trapero & Barrow (2020), "Optimising forecasting models for inventory planning", IJPE 225 [review]; Ulrich et al. (2022) (asymmetric shortage/holding) [review]; Theodorou, Spiliotis & Assimakopoulos (2025) [review]; Marik, Saha & Chatterjee (2026) [review]; FAME, Li et al. (2026) (underage 3x overage, service-level order-up-to) [review].
- period_service (cycle service level, P1) and fill_rate (P2) are standard inventory service measures.

## Routing / model selection (Notebooks 09-11)
- **Pattern-based model selection** (match method to demand pattern).
  Petropoulos & Kourentzes (2015), JORS 66(6) [review]; Ulrich et al. (2022), IJF 38(1) [review]; Zhang (2025), arXiv:2506.14810 [review]; FAME, Li et al. (2026), arXiv:2606.08896 [review].
- **Cost-based selection** (choose the method with lower cost per series, on a validation backtest).
  Ulrich et al. (2022) (economic profitability) [review]; FAME (2026) (offline replay / cost-aware routing) [review].
- **Accuracy does not equal inventory cost** (the motivation to measure cost, not accuracy).
  Kourentzes, Trapero & Barrow (2020) [review]; Theodorou, Spiliotis & Assimakopoulos (2025) [review].

## Novel to this thesis [novel]
- The **two-stage router** (pattern rule for clear series + cost test for borderline ones).
- The **joint evaluation on open M5** of routing against BOTH downstream inventory cost AND extreme-tail (0.005/0.995) probabilistic accuracy, with released code. No prior paper combines all three.
