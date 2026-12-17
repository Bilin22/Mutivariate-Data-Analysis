# Multivariate Data Analysis

| | Data | Question | Methods |
|---|---|---|---|
| [**1. Dry Bean**](#1-size-and-shape-in-dry-bean-morphology) | 13,611 beans × 16 shape features | How many dimensions does bean shape really have, and are the correlations real within each variety? | PCA, pooled vs. within-group analysis |
| [**2. Spotify**](#2-latent-structure-in-spotify-audio-features) | 113,999 tracks × 9 audio features | What hidden dimensions describe how a track sounds, and do different methods agree? | PCA, factor analysis, ICA, CCA, bootstrap |
| [**3. NHANES**](#3-cardiometabolic-health-profiles-in-us-adults) | 4,294 adults × 10 health measures | What health dimensions and profiles exist, and who falls where? | PCA, factor analysis, Gaussian mixtures, robust MCD |

Tools: Python, pandas, NumPy, SciPy, scikit-learn, factor_analyzer, pingouin, matplotlib/seaborn.

---

## 1. Size and Shape in Dry Bean Morphology

- 📓 [Notebook](project1/notebook.ipynb)
- 📄 [Report](project1/report.pdf)

> **Summary.** This project applies principal component analysis (PCA) to 16 image-derived shape features of 13,611 dry beans from seven varieties (UCI Dry Bean dataset). Four components explain 95.02% of the variance, and the first, an overall size and elongation axis, accounts for 55.47%. Varieties separate mainly by size. Correlations between features are much weaker within each variety than in the pooled data, so most of the pooled structure reflects differences between varieties, a Simpson's paradox-type effect. Even so, elongation along the major axis is the leading source of variation within every variety.

### Background and Research Question
Seed shape is used to identify and grade bean varieties. The [UCI Dry Bean dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) (Koklu and Ozkan, 2020) measures it from photographs, turning each bean into 16 geometric features. Many of these overlap: area, perimeter and convex area all measure size, for example. I wanted to know two things:
1. Can the 16 features be replaced by a few interpretable dimensions?
2. Is their correlation structure a real property of bean shape, or mostly a side effect of mixing seven varieties together?

### Data
13,611 beans from seven Turkish varieties (Barbunya, Bombay, Cali, Dermason, Horoz, Seker, Sira), with no missing values. The features fall into three groups:

| Group | Features |
|---|---|
| Size | Area, Perimeter, ConvexArea, EquivDiameter |
| Elongation | MajorAxisLength, MinorAxisLength, AspectRatio, Eccentricity |
| Compactness | Roundness, Compactness, Solidity, Extent, ShapeFactor1-4 |

Some are in pixels and some are unitless ratios, so all were standardized before analysis.

### Methods
- **Explored** marginal distributions and pairwise relationships with a corner plot colored by variety. I then compared the pooled correlation matrix with a separate correlation matrix for each variety.
- **Ran PCA on the pooled data**. I chose the number of components from three angles: variance explained, the gaps between consecutive eigenvalues, and the Kaiser criterion.
- **Ran PCA within each variety** after standardizing each one separately. This removes differences between varieties and shows what varies *inside* a variety.

### Results
- **Size and compactness form two opposing blocks.** The size features are highly correlated with each other, and so are the compactness features. The two blocks are negatively correlated: bigger, more elongated beans are less round.
- **Four components are enough.**

  | | PC1 | PC2 | PC3 | PC4 |
  |---|---|---|---|---|
  | Eigenvalue | 8.87 | 4.23 | 1.28 | 0.82 |
  | Variance explained | 55.47% | 26.43% | 8.01% | 5.11% |
  | Cumulative | 55.47% | 81.90% | 89.90% | 95.02% |

  Three components pass the Kaiser rule. I kept PC4 as well, because it adds 5% and has a clear shape interpretation.
- **The components have clear meanings.**
  - **PC1** is overall size and length (MajorAxisLength, Perimeter, Area).
  - **PC2** trades width against elongation: MinorAxisLength loads positive, AspectRatio negative.
  - **PC3 and PC4** capture compactness and how regular the outline is (Solidity, Extent).
- **Varieties separate mainly by size.** In the biplot, the varieties line up along PC1, with Bombay far out on its own. The mid-sized varieties overlap, and PC2 (shape) adds a secondary split between them.
- **The pooled correlations are misleading.** Within each variety the correlations are much weaker. Most of the pooled structure comes from differences between the variety averages, a Simpson's paradox-type effect.
- **One pattern survives within every variety.** In all seven within-variety PCAs, PC1 is led by MajorAxisLength, with a loading between 0.33 and 0.38. Variation in length is a shared feature of bean shape, not a by-product of pooling.

<table>
<tr>
<td width="50%"><img src="project1/figures/eda_corner_plot.png"><br><em>Size features move together. Bombay is clearly larger, while the mid-sized varieties overlap.</em></td>
<td width="50%"><img src="project1/figures/pca_biplot_pc1_pc2.png"><br><em>PC1 vs. PC2 biplot. Varieties separate mainly by size along PC1.</em></td>
</tr>
</table>

### Discussion
Bean morphology is low-dimensional. Size drives most of the variation, and shape refines the differences between varieties. More broadly, in grouped data a strong overall correlation can hide weak relationships within each group, so the two levels have to be analyzed separately.

**Limitations and future work.**
- The analysis uses only image-derived features, with no genetic or growing-condition data.
- PCA is linear.
- The varieties have very different sample sizes, which can affect the within-variety results.

A mixed-effects or hierarchical model could separate variation within and between varieties more formally.

---

## 2. Latent Structure in Spotify Audio Features

- 📓 [Notebook](project2/notebook.ipynb)
- 📄 [Report](project2/report.pdf)

> **Summary.** This project compares PCA, factor analysis and independent component analysis (ICA) on nine audio features for 113,999 Spotify tracks spanning 114 genres. All three methods recover the same three latent dimensions: intensity (energy and loudness versus acousticness), danceability/valence, and speechiness/liveness. Together they explain about 61% of the variance. The features are strongly non-normal, so reliability was assessed by bootstrap resampling, and the loadings proved stable. A canonical correlation analysis between proposed "intensity" and "expressive" feature blocks found only a moderate association (first canonical correlation 0.497).

### Background and Research Question
Spotify describes every track with engineered audio features such as energy, danceability and acousticness, and these feed its recommendation and playlist tools. The features clearly overlap, so I asked what simpler structure lies underneath them.

Instead of trusting a single method, I used several that define "structure" differently and checked whether they agree:
- PCA explains **total variance**.
- Factor analysis explains **shared covariance**.
- ICA looks for **independent, non-Gaussian sources**.

If all three find the same dimensions, those dimensions are likely real.

### Data
The [Kaggle Spotify Tracks dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Pandya, 2022), collected through the Spotify Web API. It has 114,000 tracks from 114 genres, and 113,999 remain after dropping one incomplete row. I analyzed the nine continuous audio features: danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence and tempo. Loudness and tempo were min-max scaled to [0, 1] to match the rest.

### Methods
- **Checked the assumptions first.** The distributions are far from normal:
  - speechiness and instrumentalness are mostly zeros;
  - energy and loudness pile up at high values;
  - tempo has several peaks.

  Mardia's tests on a 10,000-track subsample rejected multivariate normality outright (skewness 39.14, kurtosis 150.56, p ≈ 0). So I treated every model as descriptive and judged reliability by bootstrap stability, not by normal-theory p-values.
- **PCA** as the baseline. I chose the number of components with the Kaiser criterion and with parallel analysis against 2,000 random datasets.
- **Factor analysis** with principal axis factoring, which does not assume normality (maximum likelihood does). I used varimax rotation and cross-checked it against promax. Bartlett's test and KMO checked whether the data suit factor analysis at all.
- **FastICA** with three components, a natural fit for strongly non-Gaussian data. Each bootstrap fit was aligned to the reference solution, because ICA components have no fixed sign or order.
- **CCA** to test whether the features split into two related blocks: *intensity* (energy, loudness, acousticness, instrumentalness) and *expressive* (danceability, valence, speechiness, liveness, tempo).

### Results
- **Three dimensions.** Only three eigenvalues exceed 1, parallel analysis agrees, and together they explain about 61% of the variance.

  | Dimension | Defined by | Interpretation |
  |---|---|---|
  | 1 | energy, loudness (+) vs. acousticness (−) | Intensity: produced and loud vs. acoustic |
  | 2 | danceability, valence | Rhythm and mood |
  | 3 | speechiness, liveness | Spoken-word or live performance |

- **PCA loadings are stable.** All nine PC1 and PC2 loadings, and eight of nine PC3 loadings, have 95% bootstrap intervals that exclude zero.
- **Factor analysis agrees, despite weak factorability.** The overall KMO was only 0.595, with weak values for speechiness (0.347), liveness (0.471) and danceability (0.491). Even so, the three factors are nearly identical under varimax and promax (matched correlations above 0.98), and every loading's bootstrap interval excludes zero.
- **ICA arrives at the same place.** IC3 is almost exactly Factor 3 (r = −0.986). IC1 and IC2 each blend the intensity and mood factors, correlating 0.67-0.73 in absolute value with both. Across bootstrap samples, every component matched its reference with correlation 1.00.
- **The two-block idea did not hold up.** The first canonical correlation is a moderate 0.497, and the rest fall off quickly (0.345, 0.184, 0.013). The features are organized by dimensions that cut across both blocks, not by two blocks that predict each other.

<img src="project2/figures/loadings_pca_ica_fa.png" width="100%">

*Loadings from PCA, FastICA and factor analysis side by side. The same three-part pattern appears in all of them.*

<img src="project2/figures/pca_scree_plot.png" width="440">

*Scree plot with cumulative variance. Only three eigenvalues exceed the Kaiser threshold of 1.*

### Discussion
Despite having nine features, the way a track sounds comes down to three things: intensity, mood and rhythm, and whether it is spoken or live. The strongest evidence is agreement between methods. PCA, factor analysis and ICA make different assumptions and optimize different things, yet they recover the same structure.

**Limitations and future work.**
- The features are Spotify's proprietary summaries, not raw acoustic measurements, so the dimensions only mean what those features mean.
- Mixing 114 genres probably explains much of the non-normality.
- Genre, popularity and artist were not used.

The obvious next step is to test whether the same three dimensions hold within individual genres.

---

## 3. Cardiometabolic Health Profiles in US Adults

- 📓 [Notebook](project3/notebook.ipynb)
- 📄 [Report](project3/report.pdf)

> **Summary.** This project analyzes ten health measurements from 4,294 adults in the 2013-2014 National Health and Nutrition Examination Survey (NHANES). PCA and factor analysis identify four related cardiometabolic dimensions: adiposity, blood pressure, body composition/kidney function and blood sugar, which together explain 69.99% of the variance. A five-component Gaussian mixture model finds recurring health profiles. These range from a healthier group to a small adverse group (n = 157) with high creatinine and glycohemoglobin. Factor scores and profile membership vary most clearly by age, sex and education. A robust minimum covariance determinant (MCD) analysis flagged 1,058 multivariate outliers, compared with 306 under the classical estimate, so the results are somewhat sensitive to atypical observations.

### Background and Research Question
The National Health and Nutrition Examination Survey (NHANES), run by the CDC, combines interviews, physical exams and lab tests to monitor the health of the US population. I asked three connected questions:
1. What latent cardiometabolic dimensions sit underneath routine health measurements?
2. Do adults fall into distinct multivariate health profiles?
3. How do those dimensions and profiles differ by age, sex, race/ethnicity, education and income?

### Data
The 2013-2014 NHANES cycle: 5,367 adults aged 18-80 ([`nhanes_data.csv`](project3/nhanes_data.csv)).
- **10 health measures:**
  - body size: height, weight, waist circumference, BMI;
  - blood pressure: systolic, diastolic;
  - lipids: total and HDL cholesterol;
  - kidney function: creatinine;
  - long-term blood sugar: glycohemoglobin.
- **5 demographics:** age (grouped into life stages), sex, race/ethnicity, education, and income (quartiles of the income-to-poverty ratio).
- **Cleaning:** I recoded "refused" and "don't know" education answers and diastolic readings of 0 (which NHANES documents as failed measurements) as missing. This left 4,294 complete cases. The health measures were standardized.

### Methods
- **Checked the assumptions.** Most measures are right-skewed, with the heaviest tails in creatinine and glycohemoglobin. Mardia's tests rejected multivariate normality decisively (skewness statistic 225,315.68 on 220 df), so every later model is read as descriptive.
- **PCA** as the baseline. The Kaiser criterion and parallel analysis (2,000 random datasets) chose the number of components, and bootstrap intervals checked the loadings.
- **Factor analysis** with principal axis factoring and varimax rotation, to get named, interpretable dimensions. Factorability was checked with Bartlett's test and KMO, and loadings with 300 bootstrap resamples.
- **Clustering.** K-means served as a benchmark. I then fitted Gaussian mixture models with 2-5 components and four covariance structures, chosen by BIC, because GMMs allow overlapping clusters with different shapes.
- **Compared demographic groups** on mean factor scores and cluster membership.
- **Stress-tested the covariance** by comparing classical Mahalanobis outliers with robust ones from the minimum covariance determinant (MCD).

### Results
- **Health varies along four dimensions, not one.** Both retention rules keep four principal components, which explain 69.99% of the variance. After rotation, the four factors are easy to name:

  | Factor | Main variables | Meaning |
  |---|---|---|
  | 1 | weight, waist, BMI | Adiposity |
  | 2 | systolic and diastolic BP, total cholesterol | Cardiovascular risk |
  | 3 | height, creatinine (+); total and HDL cholesterol (−) | Body composition and biochemistry |
  | 4 | glycohemoglobin | Blood sugar control |

- **People fall into five recurring profiles.** K-means preferred two clusters, but they were poorly separated (silhouette 0.199). The best mixture model by BIC had five full-covariance components:

  | Cluster | Profile | n |
  |---|---|---|
  | 0 | Intermediate: close to average, slightly taller | 1,588 |
  | 1 | Healthier: lower weight and blood pressure, higher HDL | 1,229 |
  | 2 | Lean but metabolically elevated: higher systolic BP and blood sugar | 644 |
  | 3 | High adiposity | 676 |
  | 4 | Adverse glycemic/renal: very high creatinine and blood sugar | 157 |

  Cluster 2 stands out: elevated metabolic risk is not limited to people with high body weight.
- **The patterns are socially structured.**
  - **Age:** adults aged 60-80 score markedly higher on the blood-sugar factor and moderately higher on blood pressure, and they are over-represented in the two higher-risk clusters (2 and 4). Younger adults cluster in the healthier profile.
  - **Sex:** men score much higher on the body-composition factor.
  - **Education:** blood-sugar scores are highest in the lowest education group and fall as education rises.
  - **Income:** differences are present but smaller.
- **Outliers are more common than the classical estimate suggests.** Classical distances flag 306 people as outliers, and robust MCD distances flag 1,058: all 306 plus 752 more. Extreme cases inflate the classical covariance estimate and hide other unusual profiles (masking). The dimensions and clusters above are therefore somewhat sensitive to these observations.

<table>
<tr>
<td width="55%"><img src="project3/figures/gmm_cluster_profiles.png"><br><em>Mean standardized health profile of each GMM cluster.</em></td>
<td width="45%"><img src="project3/figures/factor_scores_by_demographic_group.png"><br><em>Mean factor scores by demographic group.</em></td>
</tr>
</table>

<img src="project3/figures/factor_loadings_heatmap.png" width="520">

*Rotated factor loadings for the four-factor solution.*

### Discussion
Cardiometabolic health is not a single scale running from "healthy" to "unhealthy". People differ along several related dimensions and fall into recognizable profiles, and both are patterned by age, sex and education. The method choices follow from the data:
- There are no natural predictor and outcome blocks, so I did not use CCA or regression.
- There are no class labels, so I did not use LDA or logistic regression.

**Limitations and future work.**
- The analysis is unsupervised and unadjusted, so it describes *who* differs, not *why*.
- Complete-case analysis may introduce selection bias.
- The overall KMO of 0.536 means the factor model is a useful approximation rather than a definitive structure.
- The clusters overlap rather than forming sharply separated groups.

---

## Reference

Shorter notebooks, each working through one family of multivariate methods on a small dataset.

| Notebook | Topics |
|---|---|
| [Linear algebra and MVN testing](reference/linear_algebra_and_mvn_testing.ipynb) | Covariance and eigen-decomposition, standardized PCA, Mardia's test, Hotelling's T², Mahalanobis Q-Q plot |
| [PCA application and inference](reference/pca_application_and_inference.ipynb) | Scree plots, loading interpretation, reconstruction error, parallel analysis, probabilistic PCA, bootstrap loadings |
| [CCA, factor analysis and ICA](reference/cca_factor_analysis_ica.ipynb) | Canonical correlation, multivariate regression, factor loadings and uniqueness, FA vs. ICA |
| [Clustering and classification](reference/clustering_and_classification.ipynb) | Silhouette analysis, k-means, Gaussian mixtures with BIC, LDA, logistic regression |
| [Robustness and kernel methods](reference/robustness_and_kernel_methods.ipynb) | Classical vs. MCD robust outliers, Ledoit-Wolf shrinkage, RBF kernels, cross-validated classifiers |

## Repository layout

```
├── project1/      Dry Bean: notebook.ipynb, report.pdf, figures/
├── project2/      Spotify:  notebook.ipynb, report.pdf, figures/
├── project3/      NHANES:   notebook.ipynb, report.pdf, figures/, nhanes_data.csv
└── reference/     method notebooks, named by topic
```
