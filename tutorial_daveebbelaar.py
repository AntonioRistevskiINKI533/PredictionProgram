from sktime.datasets import load_airline
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.model_selection import temporal_train_test_split
from sktime.forecasting.theta import ThetaForecaster
from sktime.performance_metrics.forecasting import mean_absolute_percentage_error
import pandas as pd
from sktime.utils.plotting import plot_series
import matplotlib.pyplot as plt

y = pd.DataFrame(load_airline())

#print(y)
y.plot()

#Имав потреба да инсталирам со pop install (непамтам како се викаше)
y_train, y_test = temporal_train_test_split(y, train_size=0.8) # Можи тука да се најди кој метод не е деприкејтет (0.8 = 80% од y)
fh = ForecastingHorizon(y_test.index, is_relative=False)

#print(fh)

forecaster = ThetaForecaster(sp=12) #sp = seasonal period (1 = yearly, 4 = quarterly, 12 = monthly)
print(y_train.head(10))
y_train.info()
forecaster.fit(y_train)

y_pred = forecaster.predict(fh)

#print(y_pred)

map = mean_absolute_percentage_error(y_test, y_pred)
#print(map)

plot_series(y, y_pred)

plt.show()
