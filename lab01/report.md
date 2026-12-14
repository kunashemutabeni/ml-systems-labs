# Lab 1: Environment and first system measurements

## Goal

Train two models that tell whether a tumour is cancer, measure how fast, big and memory-hungry each one is, and decide which devices each could run on: Cloud, Edge, Mobile or TinyML.

## Method

- **Setup:** Python 3.11.8 with the versions in `requirements.txt` (saved in `results/versions.txt`). One change: `pyarrow` is 15.0.2, not 16.1.0, because `mlflow 2.14.1` will not install with 16.1.0.
- **Computer:** Apple M2 laptop, 16 GB memory, no GPU used.
- **Data:** 569 tumours, 30 measurements each, built into scikit-learn. 70% used for training, 30% kept for testing, with the same mix of cancer/not-cancer in both. Seeds set to 42.
- **Models:** Logistic Regression (a simple formula) and Random Forest (100 decision trees that vote).
- **Training time:** trained once to warm up, then 5 more times; the middle time is reported.
- **Prediction time:** predicted one tumour 100 times; the middle time is reported.
- **File size:** each model saved to `results/model.joblib` and its size checked.
- **Memory:** the extra memory used while each model trained for the first time.
- **Device fit:** a model fits a device only if its memory, prediction time and file size are all under that device's limits.

## Results

**Measurements** (`results/measurements.csv`)

| Model | Accuracy | Training time | Prediction time | File size | Memory |
|---|---|---|---|---|---|
| Logistic Regression | 0.9415 | 0.08 s | 0.025 ms | 1.1 KB (1,103 bytes) | 0.9 MB |
| Random Forest | 0.9357 | 0.07 s | 1.2 ms | 284 KB (290,905 bytes) | 0.6 MB |

**Which devices fit** (`results/deployment_fit.csv`)

| Model | Cloud | Edge | Mobile | TinyML |
|---|---|---|---|---|
| Logistic Regression | yes | yes | yes | no (memory) |
| Random Forest | yes | yes | yes | no (memory, size) |

Both models are well within the Cloud, Edge and Mobile limits. TinyML allows only 256 KB of memory and a 100 KB file: both models need more memory than that, and the Random Forest's file is also too big.

**Note on memory:** the whole Python program uses about 290 MB, but almost all of that is the libraries, not the models. PyTorch alone is about 120 MB, and it is only loaded to set a seed. So the table uses the memory each model adds.

Running the script again gives the same accuracy and file sizes. The times change a little each run.

## Conclusions

1. The two models are almost equally accurate, but Logistic Regression is about 260× smaller and about 50× faster at predicting. For this task the simpler model is the better choice.
2. Most of the memory is used by Python libraries, not by the models. If memory is measured for the whole program, the models look like they would not fit on a phone, when really they need less than 1 MB.
3. The simple model was not faster to train. Logistic Regression uses all 1000 of its learning steps because the measurements are on very different scales. Scaling the data first would likely make it faster, but the manual sets these settings.
