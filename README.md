# Interpreter Technology Perception — NLP Text Classification

**Student:** Aya Alshikh | **ID:** 222923091  
**Course:** Artificial Intelligence Project  
**Topic:** Translation Technologies in Oral Interpretation

---

## Problem Definition

This project addresses a key question in modern interpretation studies:  
**Can NLP models automatically classify interpreters' attitudes toward technology as positive or negative?**

Interpreter perception of technology directly impacts adoption rates, training needs, and the future of the profession. Manual survey analysis is time-consuming. This model automates perception classification from text responses.

---

## Dataset

- **100 survey-style text responses** (50 positive, 50 negative)
- Based on themes from: Fantinuoli (2018), Moser-Mercer (2005), Ko (2008), Braun (2015)
- **Labels:** `positive` (technology-supportive) / `negative` (technology-skeptical)
- **Split:** 80% train / 20% test | Stratified

---

## Models & Results

| Model | Accuracy | Precision | Recall | F1-Score | CV Accuracy (5-fold) |
|-------|----------|-----------|--------|----------|----------------------|
| Logistic Regression | 55% | 0.55 | 0.60 | 0.57 | **70% ± 8%** |
| Naive Bayes | **60%** | **0.58** | **0.70** | **0.64** | 68% ± 7% |
| Linear SVM | 55% | 0.55 | 0.60 | 0.57 | 69% ± 7% |

> Best model by test accuracy: **Naive Bayes (60%)**  
> Best cross-validation: **Logistic Regression (70% CV)**

---

## How to Run

```bash
pip install scikit-learn pandas numpy matplotlib seaborn
python main.py
```

---

## References

- Fantinuoli, C. (2018). *Interpreting and technology*. Language Science Press.
- Moser-Mercer, B. (2005). Remote interpreting: Issues of multi-sensory integration in a multilingual task. *Meta*, 50(2), 727–738.
- Ko, L. (2008). Teaching interpreting by distance mode: An empirical study. *Meta*, 53(4), 844–864.
- Braun, S. (2015). Remote interpreting. In H. Mikkelson & R. Jourdenais (Eds.), *The Routledge Handbook of Interpreting*. Routledge.
