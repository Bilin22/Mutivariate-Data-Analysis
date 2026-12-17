# Multivariate Data Analysis (STA437)

Coursework from STA437 *Methods for Multivariate Data* at the University of Toronto. It is three applied projects, each written up as a short report, plus the weekly assignment notebooks. Everything is in Python and Jupyter (written in Google Colab).

The projects follow the course from dimension reduction toward latent-variable models and clustering:

| | Dataset | Main methods |
|---|---|---|
| [Project 1](#project-1-size-and-shape-structure-in-the-uci-dry-bean-dataset) | UCI Dry Bean (13,611 beans, 16 shape features) | PCA, pooled vs. within-group correlation |
| [Project 2](#project-2-latent-structure-in-spotify-audio-features) | Spotify Tracks (113,999 tracks, 9 audio features) | PCA, CCA, factor analysis, ICA, bootstrap |
| [Project 3](#project-3-latent-cardiometabolic-dimensions-and-health-profiles-in-us-adults-nhanes) | NHANES 2013-2014 (4,294 adults, 10 health measures) | PCA, factor analysis, k-means, GMM, robust MCD |

## Projects

### Project 1: Size and Shape Structure in the UCI Dry Bean Dataset

[Notebook](project1/notebook.ipynb) · [Report](project1/report.pdf)

**Background.** Seed shape is tied to how bean varieties are identified and graded. The UCI Dry Bean dataset (Koklu and Ozkan, 2020) turns photos of individual beans into 16 shape measurements, and many of those measurements look like they should overlap.

**Question.** Can these 16 measurements be summarized with a few dimensions? And are the strong correlations between them real within each variety, or mostly a result of mixing different varieties together?

**Data.** 13,611 beans from seven Turkish varieties (Barbunya, Bombay, Cali, Dermason, Horoz, Seker, Sira), with no missing values. The features cover size (Area, Perimeter, ConvexArea), elongation (MajorAxisLength, MinorAxisLength, AspectRatio, Eccentricity) and compactness (Roundness, Solidity, ShapeFactor ratios). Some are in pixels and others are unitless ratios, so I standardized everything first.

**Methods.**
- Exploratory corner plot of five representative features, colored by variety
- Correlation matrices for the pooled data and for each variety separately
- PCA on the standardized pooled data, using variance explained, eigenvalue ratios and the Kaiser criterion to pick how many components to keep
- PCA repeated within each variety after within-variety standardization

<img src="project1/figures/eda_corner_plot.png" width="600">

*Size variables move together almost perfectly; Bombay beans stand apart on size, while the mid-sized varieties overlap.*

**Results.** Size and shape fall into two correlated blocks that are negatively correlated with each other. In the PCA:
- PC1 explains 55.47% of the variance, PC2 26.43% and PC3 8.01%
- The first four components together explain 95.02%
- Three components pass the Kaiser criterion; I kept four because PC4 adds about 5% and has a clear shape interpretation

PC1 is mainly size and elongation (MajorAxisLength, Perimeter, Area). PC2 contrasts width (MinorAxisLength) with elongation (AspectRatio). Varieties separate mostly along PC1, with Bombay at the large end.

<img src="project1/figures/pca_biplot_pc1_pc2.png" width="600">

*Beans projected onto the first two principal components, with selected loading arrows. Varieties separate mainly by size along PC1.*

Within each variety, the correlations get much weaker, so most of the pooled correlation comes from differences between varieties, a Simpson's paradox-type effect. Even so, PC1 within every variety is led by MajorAxisLength, with loadings stable between roughly 0.33 and 0.38.

**Discussion & limitations.** Size is the main source of variation across beans and shape adds secondary detail. Elongation is a shared pattern within every variety, not just an artifact of pooling. The analysis uses only image-derived features, PCA is linear and may miss nonlinear relationships, and the within-variety results could be sensitive to differences in sample size between varieties.
---

### Project 2: Latent Structure in Spotify Audio Features

[Notebook](project2/notebook.ipynb) · [Report](project2/report.pdf)

**Background.** Spotify describes every track with a set of audio features such as energy, danceability and acousticness. These numbers feed recommendation and playlist tools, but they overlap a lot, so I wanted to see what simpler structure sits underneath them.

**Question.** Can the nine audio features be summarized by a few latent dimensions, and do different multivariate methods agree on what those dimensions are?

**Data.** The Kaggle Spotify Tracks dataset (Pandya, 2022), collected through the Spotify Web API: 114,000 tracks across 114 genres. I used the nine continuous audio features, dropped one row with a missing value (113,999 tracks left), and min-max scaled loudness and tempo onto [0, 1] like the other features.

**Methods.**
- EDA of the marginal distributions and the correlation matrix
- Multivariate normality check with Mardia's tests and a Mahalanobis Q-Q plot on a 10,000-track subsample
- PCA, with the number of components chosen by the Kaiser criterion and parallel analysis
- Canonical correlation analysis between an "intensity" block and an "expressive" block
- Factor analysis by principal axis factoring with varimax rotation, checked against promax
- FastICA with three components
- Bootstrap resampling to check that the PCA, FA and ICA loadings are stable

Normality was strongly rejected (Mardia skewness 39.14, kurtosis 150.56, both p-values equal to zero), so I treated the methods as descriptive and relied on bootstrap stability instead of normal-theory inference.

**Results.** The first three principal components explain about 61% of the variance, and both the Kaiser criterion and parallel analysis support keeping three. PCA, FA and ICA then recover much the same three dimensions: an intensity axis (energy and loudness against acousticness), a danceability/valence axis, and a speechiness/liveness axis that reads as spoken-word or live performance. The loadings held up under resampling. Every PC1 and PC2 loading had a 95% bootstrap interval excluding zero, the promax and varimax factors matched with correlations above 0.98, and IC3 lined up almost perfectly with Factor 3 (correlation -0.986). CCA was less useful: the first canonical correlation was only 0.497, so the two blocks I proposed are related but are not the main way the data is organized.

<img src="project2/figures/loadings_pca_ica_fa.png" width="800">

*Loadings from PCA, FastICA and factor analysis side by side: all three find intensity, danceability/valence and speechiness/liveness dimensions.*

<img src="project2/figures/pca_scree_plot.png" width="600">

*PCA scree plot: only the first three eigenvalues exceed 1.*

**Discussion & limitations.** The audio features are Spotify's own engineered summaries, not direct physical measurements, so the dimensions only mean as much as those features do. The dataset mixes many genres, which likely explains the non-normality and multimodality, and linear summaries will miss some of that structure. I also left out genre, popularity and artist information. A natural next step would be to check whether the same three dimensions hold within individual genres.
---

### Project 3: Latent Cardiometabolic Dimensions and Health Profiles in U.S. Adults (NHANES)

[Notebook](project3/notebook.ipynb) · [Report](project3/report.pdf)

**Background.** NHANES is a CDC survey that combines interviews, physical exams and lab tests to track the health of the U.S. population. I used the 2013-2014 cycle, which has 5,367 adults aged 18 to 80.

**Question.** What latent cardiometabolic dimensions and recurring health profiles describe U.S. adults, and how do they vary by age, sex, race/ethnicity, education and income?

**Data.** Ten continuous health measures (height, weight, waist, BMI, systolic and diastolic blood pressure, total and HDL cholesterol, creatinine, glycohemoglobin) plus five demographic variables. I recoded invalid education codes and diastolic readings of 0 as missing, kept the 4,294 complete cases, and standardized the health variables.

**Methods.**
- EDA and a multivariate normality check (Mardia's tests, chi-square Q-Q plot of Mahalanobis distances)
- PCA, with the number of components chosen by the Kaiser criterion and parallel analysis, and bootstrap CIs for loadings
- Factor analysis (principal axis factoring, varimax rotation) after Bartlett's test and KMO
- K-means as a benchmark, then Gaussian mixture models compared by BIC
- Comparison of factor scores and cluster membership across demographic groups
- Robust outlier detection with the minimum covariance determinant (MCD) as a sensitivity check

**Results.** Normality was clearly rejected, so I treat the later models as descriptive summaries. Four principal components explained 69.99% of the variance, and the four-factor solution separated into adiposity, blood pressure, a height/creatinine/cholesterol dimension, and a glycemic factor.

<img src="project3/figures/factor_loadings_heatmap.png" width="600">

*Rotated factor loadings: adiposity, blood pressure, body composition/biochemistry, and glycemic factors.*

The best GMM by BIC had five full-covariance clusters: a healthier profile, an intermediate one, a high-adiposity one, a leaner group with raised blood pressure and glycohemoglobin, and a small group (n = 157) with high creatinine and glycohemoglobin.

<img src="project3/figures/gmm_cluster_profiles.png" width="600">

*Standardized mean health profile of each of the five GMM clusters.*

Age, sex and education showed the clearest differences. Adults aged 60-80 scored higher on the glycemic factor, males scored much higher than females on Factor 3, and the glycemic factor was highest in the lowest education group. Income differences were modest.

<img src="project3/figures/factor_scores_by_demographic_group.png" width="500">

*Mean factor scores by demographic subgroup.*

**Discussion & limitations.** Cardiometabolic health here does not reduce to one gradient: people differ both along several continuous dimensions and in which profile they fit. The analysis is unsupervised and unadjusted, so it says nothing about causes. Complete-case analysis may add selection bias, the overall KMO of 0.536 was only borderline, and the GMM clusters overlap. MCD flagged 1,058 outliers against 306 under the classical estimate, so the covariance-based results are somewhat sensitive to atypical observations.

## Reference: course assignments

Shorter notebooks from the weekly assignments, in [`reference/`](reference/).

| Notebook | Topics |
|---|---|
| [Linear algebra and MVN testing](reference/linear_algebra_and_mvn_testing.ipynb) | Covariance and eigen-decomposition, standardized PCA, Mardia's test, Hotelling's T², Mahalanobis Q-Q plot |
| [PCA application and inference](reference/pca_application_and_inference.ipynb) | Scree plots, loading interpretation, reconstruction error, parallel analysis, probabilistic PCA, bootstrap loadings |
| [CCA, factor analysis and ICA](reference/cca_factor_analysis_ica.ipynb) | Canonical correlation, multivariate regression, factor loadings and uniqueness, FA vs. ICA |
| [Clustering and classification](reference/clustering_and_classification.ipynb) | Silhouette analysis, k-means, Gaussian mixtures with BIC, LDA, logistic regression |
| [Robustness and kernel methods](reference/robustness_and_kernel_methods.ipynb) | Classical vs. MCD robust outliers, Ledoit-Wolf shrinkage, RBF kernels, cross-validated classifiers |

## Repository layout

```
├── project1/            Dry Bean: notebook.ipynb, report.pdf, figures/
├── project2/            Spotify:  notebook.ipynb, report.pdf, figures/
├── project3/            NHANES:   notebook.ipynb, report.pdf, figures/, nhanes_data.csv
└── reference/           assignment notebooks, named by topic
```

## Running the notebooks

The notebooks were run in Google Colab and are saved with their outputs, so you can read them without running anything. To rerun one locally, remove the `google.colab` / `drive.mount` cell and put the data file next to the notebook. The packages used are `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `plotly`, `pingouin` and `factor_analyzer`.

Only the NHANES extract is in the repo. The other datasets are public: [UCI Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) (`dry_bean_data.csv`) and the [Kaggle Spotify Tracks dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (`spotify_data.csv`). The assignment data files (`sd3_data.csv`, `seeds_data.csv`, `diamonds_data.csv`) were provided by the course.
