# ReviewSense | Clothing review sentiment and complaint themes

Can a small neural model improve complaint detection over TF-IDF and logistic regression? This notebook compares two classifiers on 3,962 reviews from 224 unseen clothing IDs. NMF explores recurring themes separately on low-rated training data.

![Model comparison](comparison.png)

## Findings from the recorded run

| Model | Accuracy | Negative precision | Negative recall | Macro F1 |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 93.66% | 67.56% | 90.51% | 86.84% |
| Keras embedding classifier | 90.59% | 56.67% | 90.51% | 82.06% |

**Recommendation** — Start with logistic regression for a review queue. Both methods caught 429 of 474 negative reviews. Logistic regression raised 206 false alarms, compared with 328 for Keras. That saves 122 unnecessary checks on this test set at equal recall. The two models may have caught different individual reviews.

**Business follow-up** — Of 1,895 low-rated training reviews, 449 had their strongest association with quality and fabric terms, and 343 with size and fit. Check fabric descriptions and garment measurements for frequently mentioned products. Inspect actual comments before attributing causes. The largest group (628 reviews) contains broad language about appearance and needs manual inspection. One review had no positive topic weight. Counts depend on the selected vocabulary and number of topics.

These are results from one split of English clothing reviews. Three-star ratings are excluded. If you retrain, use your own output for any claims.

## Run the notebook

Open ReviewSense_ML_DL.ipynb in Google Colab and run all cells. For local Jupyter, use Python 3.12, install the packages in requirements.txt in your notebook environment and restart the kernel. The notebook contains the recorded outputs. Training can vary by environment.

The first cell downloads [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews). If necessary, download the original archive and place it in the working directory as reviews.zip. No account credentials are included. Raw reviews are excluded from this repository.

## Study guide

Read the final notebook section for interview practice. To explore model behavior, edit the examples in section 10. Check negative precision alongside recall before using flags for human review.
