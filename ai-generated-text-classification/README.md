# Linguistic Feature Importance and Interactions in AI-Generated Text Classification

![XAI](https://img.shields.io/badge/Explainable_AI-6C3483?style=flat-square)
![NLP](https://img.shields.io/badge/NLP-6C3483?style=flat-square)
![Stylometry](https://img.shields.io/badge/Stylometry-6C3483?style=flat-square)
![Text Classification](https://img.shields.io/badge/Text_Classification-6C3483?style=flat-square)
![Feature Importance](https://img.shields.io/badge/Feature_Importance-6C3483?style=flat-square)
![Feature Interactions](https://img.shields.io/badge/Feature_Interactions-6C3483?style=flat-square)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=flat-square)
![SHAP](https://img.shields.io/badge/SHAP-337AB7?style=flat-square)

## Research objective

This project investigates how linguistic feature construction affects
classification performance, feature importance and feature interactions
in AI-generated text detection.

Particular attention is given to text length as a potential confounding
variable and to the methodological limitations of interpreting
linguistic features through explainable AI techniques.

## Dataset

[julia-lukasiewicz-pater/small-GPT-wiki-intro-features](https://huggingface.co/datasets/julia-lukasiewicz-pater/small-GPT-wiki-intro-features)

- 100,000 human-written and AI-generated texts
- 48 original numerical predictors
- 44 revised predictors
- Lexical diversity, entropy, readability, morphosyntactic,
  dependency-based and coherence measures

## Methodology

### Data analysis and feature revision

- Exploratory data analysis
- Missing value and outlier analysis
- Feature correlation and redundancy analysis
- Investigation of text length dependence
- Revision of entropy and readability features

### Classification

- Length-only baseline
- Logistic Regression
- Random Forest
- XGBoost
- Hyperparameter optimization through randomized search
- Stratified cross-validation
- Paired bootstrap confidence intervals
- McNemar's test

### Explainable AI

- Model-specific feature importance
- Importance concentration analysis
- Permutation Feature Importance
- Global and local SHAP explanations
- SHAP dependence analysis
- LIME fidelity and sensitivity analysis
- Cross-method explanation agreement
- Global and local pairwise feature interactions
- Second-order k-SII decomposition using native XGBoost
  TreeSHAP interaction values

## Main findings

- Text length provides substantial predictive information,
  both directly and through length-sensitive linguistic measures.
- Feature revision improves tree-based classifiers but reduces
  Logistic Regression performance.
- The revised XGBoost model achieves a ROC-AUC of approximately 0.989.
- LIME approximation accuracy, neighbourhood fidelity and agreement
  with SHAP do not consistently improve together.
- Text length remains a central interacting variable after
  feature revision.
- Pairwise interactions can compensate for individual feature
  effects, preventing classification errors that cannot be
  explained through standard feature attributions alone.

## Notebook

[Full analysis notebook](ai_generated_text_classification_xai.ipynb)


## Reproducibility

The analysis was conducted using Python 3.11.1.

Install the required Python packages:

~~~bash
python -m pip install -r requirements.txt
~~~

Download the NLTK tokenization resource:

~~~bash
python -m nltk.downloader punkt_tab
~~~

No pretrained spaCy pipeline is required, as the notebook uses
a blank English pipeline for tokenization and sentence segmentation.

Open the notebook in Jupyter and run it from the project directory.
The dataset is obtained from Hugging Face.

The requirements file records the versions of the direct
project dependencies rather than a complete environment lockfile.

## Saved artifacts

The `artifacts/` directory contains:

- `models/`: nine fitted classifiers for the length-only,
  original and revised feature sets.
- `cv_results/`: complete cross-validation results from
  hyperparameter optimization.
- `tuning_times.csv`: recorded hyperparameter optimization times.

The saved models can be loaded using `joblib`, avoiding
repeated model training and hyperparameter optimization.

Use the package versions specified in `requirements.txt`
to minimize compatibility issues when loading serialized models.
Only load serialized models from trusted sources.

## Academic context

Explainable AI coursework — Second-level University Master's
programme in Data Analytics – AI and Social Data,
Roma Tre University.

## Author

Anna Alexandrova, 2026
