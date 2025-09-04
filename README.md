# Redshift Prediction Using a Decision Tree and Random Forest in NumPy.
Predicting redshift using a decision tree and random forest 
in NumPy from scratch.

## Installation
```bash
Python 3.11.9
pip install -r requirements.txt
```

## Project structure
```
Project/
├── data
│   ├── raw_data
│   │   └── star_classification.csv
│   └── processed_data
│       ├── training_data.csv
│       ├── validation_data.csv
│       └── testing_data.csv
├── model
│   └── random_forest_regression.py
├── preprocessing
│   └── preprocessing.py
├── main.py
├── README.md
└── requirements.txt
```

## How to use
Run the following command to train and test the model:
`python main.py`

## Results
All loss is reported in original units using RMSE.

### Decision tree
- validation loss: 0.3603
- testing loss: 0.3555

### Random forest
- validation loss: 0.3573
- testing loss: 0.3481

### Interpretation
The NumPy based decision tree showed results comparable to sklearn, demonstrating correctness of implementation. The random forest showed modest improvement with five estimators, but runtime constraints made further scaling impractical. Since the goal of the project was to build and understand the model rather than maximize predictive accuracy, optimizatin was intentionally limited. 

## Acknowledgements
Dataset sourced from [kaggle](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17/data)

## Author
George Peregoy