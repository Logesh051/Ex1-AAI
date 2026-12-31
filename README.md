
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
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

model = DiscreteBayesianNetwork([
    ('Humidity', 'Rain'),
    ('Temperature', 'Rain')
])

h = TabularCPD('Humidity', 3, [[0.2], [0.5], [0.3]],
               state_names={'Humidity': ['Low', 'Medium', 'High']})

t = TabularCPD('Temperature', 3, [[0.3], [0.4], [0.3]],
               state_names={'Temperature': ['Low', 'Medium', 'High']})

r = TabularCPD('Rain', 2, [
    [0.95, 0.90, 0.80, 0.90, 0.75, 0.55, 0.80, 0.55, 0.30],
    [0.05, 0.10, 0.20, 0.10, 0.25, 0.45, 0.20, 0.45, 0.70]
], evidence=['Humidity', 'Temperature'],
   evidence_card=[3, 3],
   state_names={
       'Rain': ['No', 'Yes'],
       'Humidity': ['Low', 'Medium', 'High'],
       'Temperature': ['Low', 'Medium', 'High']
   })

model.add_cpds(h, t, r)
print(model.check_model())

result = VariableElimination(model).query(
    ['Rain'],
    evidence={'Humidity': 'High', 'Temperature': 'High'}
)

print(result)
```

## Output

* Dataset after preprocessing (`df.head()`)

  <img width="1492" height="468" alt="image" src="https://github.com/user-attachments/assets/279de127-e02f-4f17-99b6-3d5af2af6dea" />
  

* Generated Bayesian Network graph

<img width="885" height="592" alt="image" src="https://github.com/user-attachments/assets/af275a2e-ab3b-41ef-bc21-4de1b2736993" />



## Result

Thus, a Bayesian Network was successfully implemented and visualized using Python for the given weather dataset.

