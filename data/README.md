# Data

No raw data file is committed. The project uses the **Breast Cancer Wisconsin (Diagnostic) Data Set**, loaded directly with:

```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer(as_frame=True)
```

- 569 samples, 30 numeric features, binary target (`malignant` / `benign`)
- Original source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17) (Wolberg, Street & Mangasarian, University of Wisconsin)
