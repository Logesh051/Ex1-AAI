
# Experiment 01: Implementation of Bayesian Networks

**Name:** Logesh N.A  
**Register Number:** 212223240078

## Aim
To implement a Bayesian Network using Python and understand the relationship between weather conditions and rainfall.

## Algorithm

1. Import the required Python libraries.
2. Create a weather dataset containing humidity, temperature and rainfall information.
3. Divide humidity and temperature into Low, Medium and High categories.
4. Create a Bayesian Network with three variables: Humidity, Temperature and Rain.
5. Define the relationships between the variables.
6. Calculate the Conditional Probability Distributions (CPDs).
7. Add the CPDs to the Bayesian Network.
8. Perform inference to find the probability of rainfall.
9. Display the Bayesian Network graph and inference result.

## Requirements

```bash
pip install pgmpy pandas networkx matplotlib
```

## Program

```python
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination

# 1. Create a weather dataset
data = {
    "HumidityBand": [
        "Low", "Low", "Low", "Low", "Low", "Low",
        "Medium", "Medium", "Medium", "Medium", "Medium", "Medium",
        "High", "High", "High", "High", "High", "High"
    ],

    "TempBand": [
        "Low", "Low", "Medium", "Medium", "High", "High",
        "Low", "Low", "Medium", "Medium", "High", "High",
        "Low", "Low", "Medium", "Medium", "High", "High"
    ],

    "RainTomorrow": [
        "Yes", "No", "Yes", "No", "No", "No",
        "Yes", "No", "Yes", "No", "Yes", "No",
        "Yes", "Yes", "Yes", "No", "Yes", "Yes"
    ]
}

df = pd.DataFrame(data)

print("Weather Dataset:")
print(df.head())

# 2. Define the Bayesian Network
model = DiscreteBayesianNetwork([
    ("HumidityBand", "RainTomorrow"),
    ("TempBand", "RainTomorrow")
])

# 3. Calculate CPDs from the dataset
model.fit(
    df,
    estimator=BayesianEstimator,
    prior_type="BDeu"
)

# 4. Check the model
print("\nModel is valid:", model.check_model())

# 5. Display CPDs
print("\nConditional Probability Distributions:")
for cpd in model.get_cpds():
    print(cpd)

# 6. Perform inference
inference = VariableElimination(model)

result = inference.query(
    variables=["RainTomorrow"],
    evidence={
        "HumidityBand": "High",
        "TempBand": "High"
    }
)

print("\nProbability of Rain Tomorrow:")
print(result)

# 7. Draw the Bayesian Network
G = nx.DiGraph()

G.add_edges_from([
    ("HumidityBand", "RainTomorrow"),
    ("TempBand", "RainTomorrow")
])

pos = {
    "HumidityBand": (0, 1),
    "TempBand": (2, 1),
    "RainTomorrow": (1, 0)
}

plt.figure(figsize=(8, 5))

nx.draw(
    G,
    pos,
    with_labels=True,
    node_color="skyblue",
    node_size=3000,
    font_size=10,
    font_weight="bold",
    arrows=True
)

plt.title("Bayesian Network")
plt.axis("off")
plt.show()
```

## Output

* Dataset after preprocessing (`df.head()`)

  <img width="1492" height="468" alt="image" src="https://github.com/user-attachments/assets/279de127-e02f-4f17-99b6-3d5af2af6dea" />
  

* Generated Bayesian Network graph

<img width="885" height="592" alt="image" src="https://github.com/user-attachments/assets/af275a2e-ab3b-41ef-bc21-4de1b2736993" />



## Result

Thus, a Bayesian Network was successfully implemented and visualized using Python for the given weather dataset.

