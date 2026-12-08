# dAIgnose

Machine learning and deep learning models that predict **lung cancer** and **stroke** risk from patient data, built to support earlier diagnosis.

Lung cancer and stroke are among the leading causes of death worldwide, and outcomes depend heavily on how early they are caught. dAIgnose trains and compares several classical ML models and TensorFlow neural networks on public Kaggle datasets to find the most effective predictor for each condition.

The project earned **$1,750 in grants** from regional and national competitions.

![Research poster](docs/poster.jpg)

## What's inside

| Path | Contents |
| --- | --- |
| [`notebooks/lung_cancer_prediction.ipynb`](notebooks/lung_cancer_prediction.ipynb) | Neural network, decision tree (with dtreeviz visualization), KNN, SVM, logistic regression, plus an early Flask deployment prototype |
| [`notebooks/stroke_prediction.ipynb`](notebooks/stroke_prediction.ipynb) | Two neural networks, logistic regression, KNN, SVM, decision tree, with confusion matrices and classification reports |
| [`data/`](data/) | Dataset sources and download steps (data files are not committed) |
| [`docs/poster.jpg`](docs/poster.jpg) | Research poster |

The notebooks were written and run in Google Colab and are committed **with their outputs**, so every chart, confusion matrix and score can be read on GitHub without running anything.

## Models

* **Neural networks** (TensorFlow / Keras): dense layers with ReLU, batch normalization, optional dropout, sigmoid output, Adam optimizer, binary cross entropy
* **Decision tree**
* **K nearest neighbors**
* **Support vector machine**
* **Logistic regression**

Each model is trained on a random train/test split and compared on test accuracy, with confusion matrices, precision, recall and ROC AUC where shown.

## Results

**Lung cancer:** the decision tree reached the best accuracy, **96.8%**, recorded in the notebook. Because each cell draws a new random split from a small dataset, scores shift between runs; the saved outputs show one run (decision tree 88.9%, KNN 94.4%, neural network 91.7%).

**Stroke:** the models reach roughly 91% to 96% accuracy in the saved run (SVM 95.8%, KNN 95.5%, neural network 94.9%, decision tree 91.4%).

### Notes and next steps

Looking back at this project with more experience, these are the improvements I would make:

* **Class imbalance:** only about 5% of the stroke records are positive, so a model can score about 95% accuracy while missing most strokes. The classification reports make this visible (low recall on the stroke class). Next steps are class weighting or resampling, and reporting recall, F1 and ROC AUC alongside accuracy.
* **Evaluation:** use a fixed random seed and k fold cross validation instead of a new split per model, so models are compared on the same data.
* **Preprocessing:** scale features for KNN, SVM and logistic regression, and impute missing BMI and glucose values instead of dropping those columns.

## Running the notebooks

**In Colab:** open a notebook, upload the dataset to your Google Drive at the path the notebook expects (`MyDrive/LCP/data.csv` or `MyDrive/Stroke/data.csv`), and run all cells.

**Locally:**

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Then skip the `drive.mount` cell and set `vpath` to your local `data/...csv` file. The notebooks were written against 2021 era libraries (for example `plot_confusion_matrix`, removed in scikit-learn 1.2), so `requirements.txt` pins compatible versions.

## Tech

Python, TensorFlow / Keras, scikit-learn, pandas, NumPy, Matplotlib, dtreeviz, Flask, Google Colab

## Author

**Shaan Merchant**, Computer Engineering and Computer Science @ Northeastern University
[Portfolio](https://smerchant-portfolio.vercel.app) · [LinkedIn](https://www.linkedin.com/in/shaan-s-merchant/)

## License

[MIT](LICENSE)
