# RoadSurface monitor Machine Learning
Questa repository contiene il codice per un progetto di Machine Learning che utilizza un modello di Random Forest per classificare diverse attività motorie come:
- Good & Paved,
- Good & Unpaved,
- Bad & Paved,
- Bad & Unpaved

## Contenuto della repository
Nella direcotry data è possibile trovare il dataset utilizzato, tale dataset si può trovare nel seguente link: https://www.kaggle.com/datasets/dextergoes/pothole-sensor-data
## Funzionalità
- Addestramento del modello: Lo script classificatore5.py carica il file csv, separa le feature dal target, divide i dati in set di addestramento e test, addestra un modello di Random Forest e visualizza le sue prestazioni.
- Valutazione del modello: Le prestazioni valutate consistono in: accuratezza del modello, report di classificazione e matrice di confusione per le diverse classi di attività.
## Requisiti
- Python 3.x
- pandas
- scikit-learn
- numpy
- matplotlib
- seaborn
