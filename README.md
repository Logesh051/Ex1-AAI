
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
    ('Cloudy', 'Sprinkler'),
    ('Cloudy', 'Rain'),
    ('Sprinkler', 'WetGrass'),
    ('Rain', 'WetGrass')
])

cpd_c = TabularCPD('Cloudy', 2, [[0.5], [0.5]])
cpd_s = TabularCPD('Sprinkler', 2, [[0.5, 0.1], [0.5, 0.9]], evidence=['Cloudy'], evidence_card=[2])
cpd_r = TabularCPD('Rain', 2, [[0.8, 0.2], [0.2, 0.8]], evidence=['Cloudy'], evidence_card=[2])
cpd_w = TabularCPD('WetGrass', 2, [[0.99, 0.2, 0.1, 0.01], [0.01, 0.8, 0.9, 0.99]], evidence=['Sprinkler', 'Rain'], evidence_card=[2, 2])

model.add_cpds(cpd_c, cpd_s, cpd_r, cpd_w)

inference = VariableElimination(model)
result = inference.query(['WetGrass'], evidence={'Cloudy': 1})

print(result)
```

## Output

* Dataset after preprocessing (`df.head()`)

  <img width="1492" height="468" alt="image" src="https://github.com/user-attachments/assets/279de127-e02f-4f17-99b6-3d5af2af6dea" />
  

* Generated Bayesian Network graph

<img width="885" height="592" alt="image" src="https://github.com/user-attachments/assets/af275a2e-ab3b-41ef-bc21-4de1b2736993" />



## Result

Thus, a Bayesian Network was successfully implemented and visualized using Python for the given weather dataset.

