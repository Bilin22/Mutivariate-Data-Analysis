# Multivariate Data Analysis

Three applied projects from a University of Toronto course on multivariate data analysis, plus the assignment notebooks I wrote along the way. Each project starts from a real dataset and a question, works through a set of multivariate methods, and ends in a short report. Everything is in Python (pandas, scikit-learn, scipy, factor_analyzer, pingouin).

| | Dataset | Question | Main methods |
|---|---|---|---|
| [Project 1](#project-1-size-and-shape-in-dry-bean-morphology) | UCI Dry Bean: 13,611 beans, 16 shape features | Can bean shape be summarized in a few dimensions, and do pooled correlations hold within varieties? | PCA, pooled vs. within-group correlation |
| [Project 2](#project-2-latent-structure-in-spotify-audio-features) | Spotify Tracks: 113,999 tracks, 9 audio features | What latent dimensions underlie the audio features, and do different methods agree? | PCA, CCA, factor analysis, ICA, bootstrap |
| [Project 3](#project-3-cardiometabolic-health-profiles-in-us-adults) | NHANES 2013-2014: 4,294 adults, 10 health measures | What cardiometabolic dimensions and profiles exist, and how do they vary by demographic group? | PCA, factor analysis, k-means, GMM, robust MCD |

## Projects

### Project 1: Size and Shape in Dry Bean Morphology

[Notebook](project1/notebook.ipynb) · [Report](project1/report.pdf)

> **In short:** 16 image-based shape measurements collapse to about four dimensions, led by overall size. Most of the strong correlation between features comes from differences *between* bean varieties, but one direction of variation (elongation along the major axis) is shared by every variety.

**Background and question.** Seed shape matters for identifying and grading bean varieties. The [UCI Dry Bean dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) (Koklu and Ozkan, 2020) measures it with computer vision: each bean is photographed and reduced to 16 geometric features. Many of those features obviously overlap. Area, Perimeter and ConvexArea all measure size, for example. So I asked two questions. Can the 16 features be summarized by a few interpretable dimensions? And is the correlation structure a real property of bean shape, or mostly an artifact of pooling seven different varieties?

**Data.** 13,611 beans from seven Turkish varieties (Barbunya, Bombay, Cali, Dermason, Horoz, Seker, Sira), with no missing values. The features fall into three families: size (Area, Perimeter, ConvexArea, EquivDiameter), elongation (MajorAxisLength, MinorAxisLength, AspectRatio, Eccentricity) and compactness (Roundness, Solidity, Extent, ShapeFactor 1-4). Some are in pixels and some are unitless ratios, so everything was standardized.

**Approach.**
- **EDA:** a corner plot of five representative features colored by variety, then the pooled correlation matrix alongside one correlation matrix per variety.
- **Pooled PCA** on the standardized data. To choose how many components to keep, I used variance explained, the ratio between consecutive eigenvalues, and the Kaiser criterion.
- **Within-variety PCA:** each variety was standardized separately and given its own PCA, to see whether the main direction of variation is shared once differences between varieties are removed.

<img src="project1/figures/eda_corner_plot.png" width="560">

*Size features move almost in lockstep. Bombay beans are much larger than the rest, while the mid-sized varieties (Cali, Barbunya, Horoz, Sira) overlap heavily, so size alone can't separate them.*

**Findings.**
- **Two correlation blocks.** The size features are highly correlated with each other. So are the roundness, solidity and shape-factor features. The two blocks are negatively correlated: bigger, more elongated beans tend to be less round and compact.
- **About four dimensions are enough.** PC1 explains 55.47% of the variance, PC2 26.43% and PC3 8.01%. Together the first four explain 95.02%. There are clear gaps between the first three eigenvalues (8.87 → 4.23 → 1.28). Three components pass the Kaiser rule, and I kept a fourth (5.11%) because it has a clear shape meaning.
- **What the components mean.**
  - PC1 is a size and elongation axis (MajorAxisLength, Perimeter, Area).
  - PC2 contrasts width (MinorAxisLength) with elongation (AspectRatio): wider beans are less elongated.
  - PC3 and PC4 pick up compactness and boundary regularity (Solidity, Extent).
- **Varieties separate mostly by size.** In the biplot, the varieties spread out along PC1, with Bombay at the far end. PC2 adds a secondary split by shape.
- **Pooled correlation overstates within-variety structure.** Within each variety the correlations are much weaker. Most of the pooled pattern comes from differences in variety means, a Simpson's paradox-type effect.
- **One within-variety pattern is shared.** In all seven within-variety PCAs, PC1 is led by MajorAxisLength, with a loading between about 0.33 and 0.38. Elongation is a common mode of variation within every variety, not just a side effect of pooling.

<img src="project1/figures/pca_biplot_pc1_pc2.png" width="560">

*Beans projected onto PC1 and PC2, with selected loading arrows. Varieties separate mainly by size along PC1.*

**Takeaways and limitations.** Bean shape is low-dimensional. Size is the main source of variation, and shape refines the differences between varieties. The project also shows why global structure and within-group structure need to be analyzed separately in grouped data. Limitations: the analysis uses only image-derived features, with no genetic or growing-condition information. PCA is linear. The within-variety results may depend on the very different group sizes. A natural next step would be a hierarchical or mixed-effects model that separates within-variety from between-variety variation explicitly.

---

### Project 2: Latent Structure in Spotify Audio Features

[Notebook](project2/notebook.ipynb) · [Report](project2/report.pdf)

> **In short:** Spotify's nine audio features boil down to three dimensions: intensity, danceability/mood, and spoken/live sound. PCA, factor analysis and ICA all recover the same three, even though each method defines "structure" differently, and the result survives bootstrap resampling.

**Background and question.** Spotify describes every track with engineered audio features such as energy, danceability and acousticness. Recommendation and playlist tools rely on them. The features overlap a lot, so I wanted to know two things. Is there a simpler latent structure underneath them? And do methods with different goals agree on what it is? PCA explains total variance, factor analysis explains shared covariance, and ICA looks for statistically independent non-Gaussian sources.

**Data.** The [Kaggle Spotify Tracks dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Pandya, 2022), collected through the Spotify Web API: 114,000 tracks across 114 genres. I analyzed the nine continuous audio features: danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence and tempo. One incomplete row was dropped, leaving 113,999 tracks. Loudness and tempo were min-max scaled to [0, 1] to match the others.

**Approach.**
- **EDA.** The marginal distributions are far from normal: speechiness and instrumentalness are zero-inflated, energy and loudness pile up at high values, and tempo is multimodal. Correlations are mostly weak to moderate, and the clearest pattern is energy and loudness against acousticness.
- **Normality check.** I ran Mardia's tests and a Mahalanobis Q-Q plot on a 10,000-track subsample. Normality was strongly rejected (skewness 39.14, kurtosis 150.56, both p ≈ 0). From here on, every method is treated as descriptive, and reliability comes from bootstrap stability instead of normal-theory p-values.
- **PCA** as the baseline. The number of components was chosen with the Kaiser criterion and with parallel analysis against 2,000 random datasets.
- **CCA** between an "intensity" block (energy, loudness, acousticness, instrumentalness) and an "expressive" block (danceability, valence, speechiness, liveness, tempo).
- **Factor analysis.** I used principal axis factoring with varimax rotation, because maximum likelihood assumes normality. Factorability was checked with Bartlett's test and KMO, and the varimax solution was compared with promax.
- **FastICA** with three components, which suits this strongly non-Gaussian data. Each bootstrap fit was aligned to the reference solution to handle ICA's sign and order ambiguity.

<img src="project2/figures/pca_scree_plot.png" width="480">

*Scree plot: only three eigenvalues exceed 1, and parallel analysis agrees. Three components explain about 61% of the variance.*

**Findings.**
- **PCA keeps three components.**
  - PC1 is an *intensity* axis: energy and loudness against acousticness.
  - PC2 is a *danceability/valence* axis.
  - PC3 is a *speechiness/liveness* axis, which reads as spoken-word or live recordings.
  - All nine PC1 and PC2 loadings, and eight of nine PC3 loadings, have 95% bootstrap intervals that exclude zero.
- **Factor analysis finds the same three factors.** Factorability was only borderline (overall KMO 0.595, with weak per-variable values for speechiness 0.347, liveness 0.471 and danceability 0.491). Even so, the solution was very stable: promax and varimax factors correlate above 0.98, and every loading's bootstrap interval excludes zero.
- **ICA gives the same picture from a different angle.**
  - IC3 matches Factor 3 almost exactly (r = -0.986).
  - IC1 and IC2 are rotations that mix the intensity and danceability factors (correlations of about ±0.67-0.73).
  - Every bootstrap component correlated 1.00 with its reference component.
- **CCA was the weakest result.** The first canonical correlation is only 0.497, and r2 through r4 fall off quickly (0.345, 0.184, 0.013). The features are organized by a few dimensions that cut across both blocks, not by two blocks that predict each other.

<img src="project2/figures/loadings_pca_ica_fa.png" width="820">

*Loadings from PCA, FastICA and factor analysis side by side. All three methods recover intensity, danceability/valence and speechiness/liveness dimensions.*

**Takeaways and limitations.** Three latent dimensions describe how a track sounds: how intense it is, how danceable and positive it feels, and whether it sounds spoken or live. The strongest evidence is that three methods with different goals agree. Limitations: the features are Spotify's proprietary summaries, not direct acoustic measurements, so the dimensions only mean what those features mean. Mixing 114 genres likely drives the non-normality and multimodality. Genre, popularity and artist were left out. An obvious follow-up is to test whether the same three dimensions hold within individual genres.

---

### Project 3: Cardiometabolic Health Profiles in US Adults

[Notebook](project3/notebook.ipynb) · [Report](project3/report.pdf)

> **In short:** Ten standard health measures from NHANES reduce to four related dimensions: adiposity, blood pressure, body composition/kidney markers, and blood sugar. A mixture model finds five recurring health profiles, including a small high-risk group. Both the dimensions and the profiles differ clearly by age, sex and education.

**Background and question.** The National Health and Nutrition Examination Survey (NHANES), run by the CDC, combines interviews, physical exams and lab tests to track the health of the US population. My central question had three parts. What latent cardiometabolic dimensions underlie routine health measurements? Do adults fall into distinct multivariate health profiles? And how do the dimensions and profiles vary across age, sex, race/ethnicity, education and income?

**Data.** The 2013-2014 NHANES cycle: 5,367 adults aged 18-80 ([`nhanes_data.csv`](project3/nhanes_data.csv)).
- **Health variables (10):** height, weight, waist circumference, BMI, systolic and diastolic blood pressure, total and HDL cholesterol, creatinine (kidney function) and glycohemoglobin (long-term blood sugar).
- **Demographics (5):** age, sex, race/ethnicity, education and income. Age was grouped into life stages and income into quartiles of the income-to-poverty ratio.
- **Cleaning:** "refused" and "don't know" education codes were treated as missing, and so were diastolic readings of 0, which NHANES documents as measurement failures. That left 4,294 complete cases. The health variables were standardized.

**Approach.**
- **EDA and normality check.** Most variables are right-skewed, with the heaviest tails in creatinine and glycohemoglobin. Mardia's tests rejected normality decisively (skewness statistic 225,315.68 on 220 df), so every later model is read as descriptive.
- **PCA**, with the number of components chosen by the Kaiser criterion and parallel analysis (2,000 random datasets), plus bootstrap intervals for the loadings.
- **Factor analysis**: principal axis factoring with varimax rotation, after Bartlett's test and KMO, with bootstrap checks on the loadings (300 resamples).
- **Clustering**: k-means as a benchmark, then Gaussian mixture models with 2-5 components and four covariance structures, compared by BIC.
- **Demographic comparison** of mean factor scores and cluster membership across subgroups.
- **Robustness check**: classical Mahalanobis outliers compared with robust outliers from the minimum covariance determinant (MCD).

**Findings.**
- **Four dimensions, not one.** Four PCs explain 69.99% of the variance, and both retention rules agree on four. The rotated factors are easier to name:
  1. **Adiposity**: weight, waist, BMI.
  2. **Blood pressure / cardiovascular risk**: systolic, diastolic, total cholesterol.
  3. **Body composition and biochemistry**: height and creatinine up, cholesterol down.
  4. **Glycemic**: glycohemoglobin.
- **Five health profiles.** K-means preferred only two clusters, and those were weakly separated (silhouette 0.199). The best GMM by BIC had five full-covariance components:

  | Cluster | Profile | Size |
  |---|---|---|
  | 0 | Intermediate: near average, slightly taller | 1,588 |
  | 1 | Healthier: lower body size and blood pressure, higher HDL | 1,229 |
  | 2 | Leaner but metabolically elevated: higher systolic BP and glycohemoglobin | 644 |
  | 3 | High adiposity | 676 |
  | 4 | Adverse glycemic/renal: high creatinine and glycohemoglobin | 157 |

  Cluster 2 is a reminder that metabolic risk isn't limited to the heaviest people.

<img src="project3/figures/gmm_cluster_profiles.png" width="600">

*Mean standardized health profile of each GMM cluster.*

- **The patterns differ across demographic groups.**
  - **Age:** adults aged 60-80 score markedly higher on the glycemic factor and moderately higher on blood pressure. They are also over-represented in clusters 2 and 4, while younger adults concentrate in the healthier cluster 1.
  - **Sex:** men score much higher on the body-composition factor.
  - **Education:** the glycemic factor is highest in the lowest education group and falls as education rises.
  - **Income:** differences are present but modest.

<img src="project3/figures/factor_scores_by_demographic_group.png" width="460">

*Mean factor scores by demographic subgroup.*

- **Outliers matter more than the classical estimate suggests.** Classical distances flag 306 outliers. Robust MCD distances flag 1,058, including all 306 plus 752 more. Extreme cases inflate the classical covariance and mask other unusual profiles, so the latent dimensions and clusters are somewhat sensitive to these observations.

**Takeaways and limitations.** Cardiometabolic health in US adults can't be summarized by a single "healthy vs. unhealthy" scale. People differ along several related dimensions and fall into recognizable profiles, and both are patterned by age, sex and education. The method choices follow the data. There are no natural predictor and outcome blocks, so CCA and regression were not used. There are no class labels, so LDA and logistic regression were not used either. Limitations:
- The analysis is unsupervised and unadjusted, so it cannot explain *why* the groups differ.
- Complete-case analysis may introduce selection bias.
- The overall KMO of 0.536 makes the factor model an approximation.
- The GMM clusters overlap rather than forming sharply separate groups.

## Assignments

Shorter notebooks from the course assignments, in [`reference/`](reference/).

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
└── reference/     assignment notebooks, named by topic
```
