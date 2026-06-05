# ============================================================
# Interpreter Technology Perception - NLP Classification
# Sözlü Çeviride Çeviri Teknolojileri: Çevirmenlerin Teknoloji Algısı
# Student: Aya Alshikh | 222923091
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. DATASET
# Survey-based responses about interpreter technology perception
# Inspired by: Fantinuoli (2018), Moser-Mercer (2005),
# Dillinger (1994), Ko (2008), Braun (2015)
# ============================================================

np.random.seed(42)

positive_samples = [
    "CAT tools significantly improve my translation consistency and speed",
    "I use speech recognition software every day in my booth",
    "Technology helps me manage terminology during simultaneous interpretation",
    "AI-assisted glossaries have transformed how I prepare for conferences",
    "Digital note-taking tools are essential for consecutive interpretation",
    "I rely on online terminology databases during live interpretation sessions",
    "Real-time transcription technology reduces cognitive load significantly",
    "Machine translation post-editing has become a core part of my workflow",
    "Remote simultaneous interpretation platforms expanded my career opportunities",
    "I actively seek new interpretation technology tools to improve my performance",
    "Using CAT tools has made my work faster and more accurate",
    "Speech recognition technology helps with difficult accents during interpretation",
    "I find technology indispensable for modern interpreting work",
    "AI terminology management tools are a game changer for conference preparation",
    "Digital platforms allow me to work with clients worldwide efficiently",
    "Technology integration in interpretation boosts my professional productivity",
    "I embrace AI tools that support real-time interpreting accuracy",
    "Remote interpreting software has opened new markets for my services",
    "I use AI-powered dictionaries and glossaries in every assignment",
    "Modern interpretation technology helps reduce errors in high-stakes settings",
    "Automated terminology extraction saves valuable preparation time",
    "Technology makes me a more confident and accurate interpreter",
    "I appreciate how digital tools help manage large terminology databases",
    "Cloud-based glossaries are invaluable during technical conference interpretation",
    "Technology training should be part of every interpreter's education",
    "I believe AI will help interpreters handle more complex assignments",
    "Electronic dictionaries and search tools improve my accuracy on specialized topics",
    "Video relay interpretation technology has expanded access to deaf communities",
    "Real-time captioning tools complement my interpretation work effectively",
    "Integration of technology into interpretation practice is highly beneficial",
    "Smart terminology software reduces the mental effort of specialized assignments",
    "Remote consecutive interpretation platforms offer great flexibility",
    "I recommend technology tools to all interpreter colleagues",
    "Using technology has improved client satisfaction with my interpretation services",
    "AI research tools help me prepare faster and more thoroughly",
    "Digital recording and replay tools help me improve my own performance",
    "Technology allows me to accept more assignments with greater confidence",
    "Automated quality checks in CAT tools catch terminology inconsistencies",
    "I value how technology connects interpreters globally for collaboration",
    "Modern tools help interpreters maintain consistency across long assignments",
    "Technology adoption is essential for staying competitive as an interpreter",
    "I find remote interpretation platforms user-friendly and effective",
    "AI-driven glossary builders save hours of manual preparation work",
    "Speech-to-text tools assist in post-interpretation review and correction",
    "Technology has made simultaneous interpretation more accessible to clients",
    "I trust reliable AI tools to support my work without replacing my skills",
    "Language technology integration enhances the overall quality of interpretation",
    "Terminology management software is a must-have for conference interpreters",
    "I actively train in new interpretation technologies to stay current",
    "Technology tools have increased the precision of my specialized interpretation",
]

negative_samples = [
    "Technology creates too many distractions during live interpretation",
    "I prefer traditional methods over AI-assisted interpretation tools",
    "Machine translation cannot replace the nuance of human interpretation",
    "I am concerned that AI will eventually eliminate interpretation jobs",
    "Technical failures during remote interpretation are stressful and unpredictable",
    "I find most interpretation software too complicated to use effectively",
    "Over-reliance on technology reduces the interpreter's cognitive skills",
    "AI tools often produce incorrect terminology in specialized domains",
    "Digital platforms compromise the confidentiality of sensitive meetings",
    "I do not trust machine translation for legal or medical interpretation",
    "Technology tools interrupt natural interpretation flow and rhythm",
    "I worry that younger interpreters depend too much on AI assistance",
    "Software interfaces are poorly designed for real-time interpreting tasks",
    "Technical training requirements for new tools are time-consuming",
    "I prefer booth interpretation over remote technology-based solutions",
    "Digital note-taking tools distract me from active listening",
    "AI suggestions during interpretation are often contextually wrong",
    "I feel technology undermines the professional status of interpreters",
    "Real-time AI tools are unreliable in noisy conference environments",
    "I avoid using technology during high-stakes diplomatic interpretation",
    "Remote platforms lack the interpersonal dynamics of in-person interpretation",
    "Technical issues during remote interpretation damage professional reputation",
    "I believe technology cannot fully capture cultural nuances in interpretation",
    "AI terminology tools generate false positives in specialized legal contexts",
    "Screen-based tools reduce eye contact and non-verbal communication",
    "Technology dependence weakens memory training among student interpreters",
    "I feel overwhelmed by the rapid pace of technology changes in interpretation",
    "AI cannot handle idioms and culturally specific expressions accurately",
    "Clients underestimate interpreter expertise when AI tools are involved",
    "Remote interpretation platforms reduce job opportunities for local interpreters",
    "I worry about data privacy when using cloud-based interpretation tools",
    "Technology creates unrealistic client expectations about interpretation speed",
    "I disagree that AI can replicate the judgment of experienced interpreters",
    "Technical vocabulary databases in AI tools are often outdated",
    "Software latency in remote platforms negatively affects interpretation quality",
    "I feel technology adoption is forced on interpreters without adequate training",
    "AI-assisted tools make interpreters overly dependent on machine suggestions",
    "Real-time transcription systems make errors that mislead the interpreter",
    "Technology cannot adapt to rapid topic shifts in live interpretation",
    "I believe traditional note-taking methods are superior to digital alternatives",
    "Machine-generated glossaries lack contextual accuracy in specialized fields",
    "Video interpretation platforms lose important paralinguistic cues",
    "I find AI terminology suggestions distracting rather than helpful",
    "Technology tools increase workload through setup and troubleshooting time",
    "Digital platforms introduce unnecessary complexity into interpretation workflows",
    "I trust my own judgment more than AI suggestions during interpretation",
    "Technology tools are not reliable enough for high-stakes interpretation",
    "AI-powered tools often fail to recognize domain-specific terminology correctly",
    "I prefer developing cognitive skills over relying on technological aids",
    "Technology in interpretation often solves problems that did not exist before",
]

df = pd.DataFrame({
    "response": positive_samples + negative_samples,
    "label": ["positive"] * len(positive_samples) + ["negative"] * len(negative_samples)
})

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Total samples : {len(df)}")
print(f"Positive      : {sum(df.label == 'positive')}")
print(f"Negative      : {sum(df.label == 'negative')}")
print()

# ============================================================
# 2. PREPROCESSING & FEATURE EXTRACTION
# ============================================================

X = df["response"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2),
    stop_words='english',
    sublinear_tf=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

print(f"Training samples : {X_train_vec.shape[0]}")
print(f"Testing samples  : {X_test_vec.shape[0]}")
print(f"TF-IDF Features  : {X_train_vec.shape[1]}")
print()

# ============================================================
# 3. MODEL TRAINING & EVALUATION
# ============================================================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, C=1.0),
    "Naive Bayes":         MultinomialNB(alpha=0.3),
    "Linear SVM":          LinearSVC(random_state=42, max_iter=2000, C=1.0)
}

results = {}

print("=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)

for name, model in models.items():
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label='positive', zero_division=0)
    rec  = recall_score(y_test, y_pred, pos_label='positive', zero_division=0)
    f1   = f1_score(y_test, y_pred, pos_label='positive', zero_division=0)

    # Cross-validation
    cv_scores = cross_val_score(model, vectorizer.transform(X), y, cv=5, scoring='accuracy')

    results[name] = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "CV Mean": cv_scores.mean(),
    }

    print(f"\n📊 {name}")
    print(f"   Accuracy       : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"   Precision      : {prec:.4f}")
    print(f"   Recall         : {rec:.4f}")
    print(f"   F1-Score       : {f1:.4f}")
    print(f"   CV Accuracy(5) : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print()
    print(classification_report(y_test, y_pred, zero_division=0))
    print("-" * 40)

# ============================================================
# 4. VISUALIZATIONS
# ============================================================

# Plot 1 — Model Comparison Bar Chart
metrics_df = pd.DataFrame(results).T[["Accuracy", "Precision", "Recall", "F1-Score"]]
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(metrics_df))
width = 0.2
colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
for i, (col, color) in enumerate(zip(metrics_df.columns, colors)):
    bars = ax.bar(x + i * width, metrics_df[col], width, label=col, color=color, edgecolor='white', alpha=0.9)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_title("Model Performance Comparison\nInterpreter Technology Perception — NLP Classification",
             fontsize=14, fontweight='bold', pad=15)
ax.set_ylabel("Score", fontsize=12)
ax.set_xlabel("Model", fontsize=12)
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(metrics_df.index, fontsize=11)
ax.set_ylim(0, 1.2)
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/project/model_comparison.png", dpi=150, bbox_inches='tight')
plt.close()

# Plot 2 — Confusion Matrix
best_model = models["Logistic Regression"]
y_pred_best = best_model.predict(X_test_vec)
cm = confusion_matrix(y_test, y_pred_best, labels=["positive", "negative"])
fig2, ax2 = plt.subplots(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Positive", "Negative"],
            yticklabels=["Positive", "Negative"],
            ax=ax2, linewidths=0.5, linecolor='gray',
            annot_kws={"size": 16, "weight": "bold"})
ax2.set_title("Confusion Matrix — Logistic Regression\nInterpreter Technology Perception",
              fontsize=12, fontweight='bold', pad=12)
ax2.set_xlabel("Predicted Label", fontsize=11)
ax2.set_ylabel("True Label", fontsize=11)
plt.tight_layout()
plt.savefig("/home/claude/project/confusion_matrix.png", dpi=150, bbox_inches='tight')
plt.close()

# Plot 3 — CV Score Distribution
cv_data = {}
for name, model in models.items():
    cv_data[name] = cross_val_score(model, vectorizer.transform(X), y, cv=5, scoring='accuracy')

fig3, ax3 = plt.subplots(figsize=(9, 5))
positions = range(len(cv_data))
bp = ax3.boxplot(cv_data.values(), patch_artist=True, notch=False)
for patch, color in zip(bp['boxes'], ['#2196F3', '#4CAF50', '#FF9800']):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax3.set_xticks(range(1, len(cv_data)+1))
ax3.set_xticklabels(cv_data.keys(), fontsize=11)
ax3.set_title("5-Fold Cross Validation Accuracy Distribution", fontsize=13, fontweight='bold')
ax3.set_ylabel("Accuracy", fontsize=11)
ax3.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/project/cv_scores.png", dpi=150, bbox_inches='tight')
plt.close()

print("\n✅ Plots saved: model_comparison.png, confusion_matrix.png, cv_scores.png")

# ============================================================
# 5. SAMPLE PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("SAMPLE PREDICTIONS — Logistic Regression")
print("=" * 60)
test_sentences = [
    "AI tools help interpreters manage terminology effectively",
    "I am afraid technology will replace human interpreters soon",
    "Remote platforms have improved my interpretation workflow",
    "Machine translation errors cause problems during medical interpreting",
    "I trust technology tools to enhance my simultaneous interpretation",
]
for s in test_sentences:
    vec  = vectorizer.transform([s])
    pred = best_model.predict(vec)[0]
    emoji = "✅ POSITIVE" if pred == "positive" else "❌ NEGATIVE"
    print(f"  {emoji} | {s[:60]}")

print("\n✅ All done! Project completed successfully.")
