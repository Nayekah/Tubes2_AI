# Tugas Besar 2 IF3170 - Inteligensi Artifisial

> Machine Learning Algorithms Implementation _from Scratch_


<p align="center">
  <img width="300" src="/doc/media/monkey-thinking.gif" alt="Monkey Learning">
</p>


<p align="center">
<a href="https://github.com/l0stplains/Tubes2_AI/releases">Releases</a>
   ·
<a href="/doc/IF3170_Tugas-Besar-2_Kelompok02-Sorry%20ref%2C%20kita%20ngecewain%20lu%20lagi.pdf">Project Report</a>

</p>

---

## Table of Contents

* [Sorry ref, kita ngecewain lu lagi](#sorry-ref-kita-ngecewain-lu-lagi)
* [About](#about)
* [Requirements](#requirements)
* [How to Run](#how-to-run)
  * [Clone this repository](#clone-this-repository)
  * [Using the Models](#using-the-models)
  * [Decision Tree C4.5](#decision-tree-c45)
  * [Logistic Regression](#logistic-regression)
  * [Support Vector Machine (SVM)](#support-vector-machine-svm)
* [Task Assignment](#task-assignment)

---

## Sorry ref, kita ngecewain lu lagi

<table>
       <tr align="left">
         <td><b>NIM</b></td>
         <td><b>Name</b></td>
         <td align="center"><b>GitHub</b></td>
       </tr>
       <tr align="left">
         <td>13523002</td>
         <td>Refki Alfarizi</td>
         <td align="center" >
           <div style="margin-right: 20px;">
           <a href="https://github.com/l0stplains" ><img src="https://avatars.githubusercontent.com/u/78079998?v=4" width="48px;" alt=""/> <br/> <sub><b> @l0stplains </b></sub></a><br/>
           </div>
         </td>
       </tr>
        <tr align="left">
         <td>13523028</td>
         <td>Muhammad Aditya Rahmadeni</td>
         <td align="center" >
           <div style="margin-right: 20px;">
           <a href="https://github.com/Kurondt" ><img src="https://avatars.githubusercontent.com/u/68522463?v=4" width="48px;" alt=""/> <br/> <sub><b> @Kurondt </b></sub></a><br/>
           </div>
         </td>
       </tr>
        <tr align="left">
         <td>13523090</td>
         <td>Nayaka Ghana Subrata</td>
         <td align="center" >
           <div style="margin-right: 20px;">
           <a href="https://github.com/Nayekah" ><img src="https://avatars.githubusercontent.com/u/138268904?v=4" width="48px;" alt=""/> <br/> <sub><b> @Nayekah </b></sub></a><br/>
           </div>
         </td>
       </tr>
       </tr>
        <tr align="left">
         <td>13523098</td>
         <td>Muhammad Adha Ridwan</td>
         <td align="center" >
           <div style="margin-right: 20px;">
           <a href="https://github.com/adharidwan" ><img src="https://avatars.githubusercontent.com/u/140234882?v=4" width="48px;" alt=""/> <br/> <sub><b> @adharidwan </b></sub></a><br/>
           </div>
         </td>
       </tr>
       </tr>
        <tr align="left">
         <td>13523116</td>
         <td>Fityatul Haq Rosyidi</td>
         <td align="center" >
           <div style="margin-right: 20px;">
           <a href="https://github.com/FityatulhaqRosyidi" ><img src="https://avatars.githubusercontent.com/u/164185496?v=4" width="48px;" alt=""/> <br/> <sub><b> @FityatulhaqRosyidi  </b></sub></a><br/>
           </div>
         </td>
       </tr>
</table>

---

## About

<div align="right">(<a href="#table-of-contents">back to top</a>)</div>

<p align="justify"> This repository is created as part of the <b>Tugas Besar 2 IF3170 Artificial Intelligence 2025/2026</b> at <a href="https://itb.ac.id" target="_blank">Institut Teknologi Bandung</a>. The project focuses on implementing core <b>machine learning algorithms</b> from scratch, including <b>Decision Tree Learning (DTL), Logistic Regression, and Support Vector Machine (SVM)</b>, and comparing their performance with scikit-learn equivalents. </p> <p align="justify"> The task involves applying these algorithms to the <b>UNSW-NB15 dataset</b>, executing preprocessing steps such as cleaning, transformation, feature selection, and model validation to build predictive models. The project also includes a <a href="https://www.kaggle.com/competitions/if-3170-tugas-besar-2-student-performance/overview" target="_blank">Kaggle submission</a>, capability to save and load trained models, and evaluation of results across methods. </p>


---

## Requirements

<div align="right">(<a href="#table-of-contents">back to top</a>)</div>

### Using the Models Directly

* Python 3.9+
* NumPy

### Running the Experiment Notebook

* Python 3.9+
* NumPy
* Pandas
* Matplotlib
* Seaborn
* SciPy
* Scikit-learn
* Imbalanced-learn

   

## How to Run

<div align="right">(<a href="#table-of-contents">back to top</a>)</div>

### Clone this repository

   ```bash
   git clone https://github.com/l0stplains/Tubes2_AI.git
   ```

### Using the Models

Import each model normally from the `src/models` directory:

```python
from src.models.DecisionTreeC45 import DecisionTreeC45
from src.models.LogisticRegression import LogisticRegression
from src.models.SVM import SVM
```

You can fit your data using any model with `fit(X, y)` and make predictions using `predict(X)`.


### Decision Tree C4.5

**Constructor parameters**

```python
DecisionTreeC45(
    min_samples_split=2,
    max_depth=100,
    pruning=False,
    gain_ratio_heuristic=False
)
```

**Example usage**

```python
model = DecisionTreeC45(
    min_samples_split=4,
    max_depth=10,
    pruning=True,
    gain_ratio_heuristic=True
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

### Logistic Regression

**Constructor parameters**

```python
LogisticRegression(
    learning_rate=0.1,
    max_iter=300,
    batch_size=64,
    lambda_reg=1e-4,
    tol=1e-4,
    fit_intercept=True,
    class_weight=None,
    random_state=None,
    verbose=0
)
```

**Example usage**

```python
logreg = LogisticRegression(
    learning_rate=0.05,
    max_iter=500,
    batch_size=32,
    tol=1e-5,
    verbose=1
)

logreg.fit(X_train, y_train)
preds = logreg.predict(X_test)
```

### Support Vector Machine (SVM)

**Constructor parameters**

```python
SVM(
    C=1.0,
    kernel="rbf",
    degree=3,
    gamma=None,
    coef0=1.0,
    tol=1e-3,
    eps=1e-3,
    max_passes=5,
    max_iter=1000,
    random_state=None,
    multi_class="ovo"
)
```

**Example usage**

```python
svm = SVM(
    C=2.0,
    kernel="rbf",
    max_iter=1500,
    multi_class="ovo"
)

svm.fit(X_train, y_train)
svm_preds = svm.predict(X_test)
```

> [!NOTE]
> - `X` must be a **2D array** or array-like structure shaped `(n_samples, n_features)`
> - `y` must be a **1D array** of labels


---

## Task Assignment

<div align="right">(<a href="#table-of-contents">back to top</a>)</div>

| Name                      | NIM      | Task Description                                                                |
| ------------------------- | -------- | ------------------------------------------------------------------------------- |
| Refki Alfarizi            | 13523002 | Repository setup, DTL Algorithm                                                 |
| Muhammad Aditya Rahmadeni | 13523028 | Preprocessing pipeline (EDA, cleaning, etc.)                                    |
| Nayaka Ghana Subrata      | 13523090 | SVM Algorithm, Carrying Kaggle submission score, Multiclass prediction for SVM |
| Muhammad Adha Ridwan      | 13523098 | Comparing ML algorithms from scratch with scikit-learn implementations          |
| Fityatul Haq Rosyidi      | 13523116 | Logistic Regression Algorithm                                                   |


---

<p align="center">
   © 2025 Ridwan Technology
</p>
