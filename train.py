import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

# ── Load & Preprocess ─────────────────────────────────────
sc = StandardScaler()
df = pd.read_csv(r"C:\Users\Rehan Ahmed\Downloads\framingham.csv")
df = df.dropna().reset_index(drop=True)
print(f"Dataset size after dropping NaN: {len(df)}")
for col in df.select_dtypes(include=['int64','float64']).columns:
    if df[col].nunique() > 2:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df[col] = df[col].clip(lower, upper)

feature = df.drop(columns=['TenYearCHD'])
target   = df['TenYearCHD']
feature  = sc.fit_transform(feature)

train_input  = feature[:3000]
test_input   = feature[3000:]
train_target = np.array(target[:3000])
test_target  = np.array(target[3000:])

# ══════════════════════════════════════════════════════════
#  YOUR CUSTOM LOGISTIC REGRESSION
# ══════════════════════════════════════════════════════════
def sigmoid(x):
    # Clip to avoid overflow in exp
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

def train_logistic_regression(X, Y, lr=0.05, steps=3000, verbose=True):

    X = np.array(X, dtype=float)
    Y = np.array(Y, dtype=float)
    w = np.zeros(X.shape[1])
    b = 0.0
    losses = []

    for i in range(steps):
        pred  = sigmoid(X @ w + b)
        error = pred - Y                       # (p - y)

        # Gradients
        dw = (X.T @ error) / len(X)
        db = error.mean()

        # Update
        w -= lr * dw
        b -= lr * db

        # Track loss every 100 steps
        if i % 100 == 0:
            eps  = 1e-15
            loss = -np.mean(Y * np.log(pred + eps) + (1 - Y) * np.log(1 - pred + eps))
            losses.append((i, loss))
            if verbose:
                print(f"  Step {i:5d}  |  Loss: {loss:.4f}")

    return w, b, losses

print("\n── Training Custom Model ──────────────────────────────")
w, b, losses = train_logistic_regression(train_input, train_target,
                                          lr=0.05, steps=3000)

# ══════════════════════════════════════════════════════════
#  SKLEARN LOGISTIC REGRESSION
# ══════════════════════════════════════════════════════════
print("\n── Training Sklearn Model ─────────────────────────────")
sk_model = LogisticRegression(max_iter=1000, random_state=42)
sk_model.fit(train_input, train_target)

# ══════════════════════════════════════════════════════════
#  PREDICTIONS
# ══════════════════════════════════════════════════════════
# Custom
custom_prob  = sigmoid(test_input @ w + b)

custom_class = (custom_prob >= 0.2).astype(int)

# Sklearn
sk_prob  = sk_model.predict_proba(test_input)[:, 1]
sk_class = sk_model.predict(test_input)

# ══════════════════════════════════════════════════════════
#  METRICS COMPARISON
# ══════════════════════════════════════════════════════════
def get_metrics(y_true, y_pred_class, y_pred_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_class).ravel()
    return {
        "Accuracy"  : accuracy_score(y_true, y_pred_class),
        "Precision" : precision_score(y_true, y_pred_class, zero_division=0),
        "Recall"    : recall_score(y_true, y_pred_class, zero_division=0),
        "F1 Score"  : f1_score(y_true, y_pred_class, zero_division=0),
        "ROC-AUC"   : roc_auc_score(y_true, y_pred_prob),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    }

custom_metrics = get_metrics(test_target, custom_class, custom_prob)
sk_metrics     = get_metrics(test_target, sk_class,     sk_prob)

print("\n" + "═" * 52)
print(f"{'Metric':<12}  {'Custom':>10}  {'Sklearn':>10}  {'Match?':>8}")
print("─" * 52)
for key in ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]:
    cv, sv = custom_metrics[key], sk_metrics[key]
    match  = "✓ close" if abs(cv - sv) < 0.02 else "✗ diff"
    print(f"{key:<12}  {cv:>10.4f}  {sv:>10.4f}  {match:>8}")
print("═" * 52)

# Weight comparison
print(f"\nCustom  bias (b): {b:.4f}")
print(f"Sklearn bias (b): {sk_model.intercept_[0]:.4f}")
weight_corr = np.corrcoef(w, sk_model.coef_[0])[0, 1]
print(f"Weight vector correlation: {weight_corr:.4f}  (1.0 = identical direction)")

# ══════════════════════════════════════════════════════════
#  PLOTS
# ══════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 14))
fig.suptitle("Custom Logistic Regression vs Sklearn — Full Comparison",
             fontsize=14, fontweight='bold')

# ── 1. Training Loss Curve ────────────────────────────────
ax1 = fig.add_subplot(3, 3, 1)
steps_plot, loss_plot = zip(*losses)
ax1.plot(steps_plot, loss_plot, color='royalblue', linewidth=2)
ax1.set_title("Custom Model — Training Loss")
ax1.set_xlabel("Step")
ax1.set_ylabel("Binary Cross-Entropy Loss")
ax1.grid(True, alpha=0.3)

# ── 2. ROC Curves ─────────────────────────────────────────
ax2 = fig.add_subplot(3, 3, 2)
for label, prob, color in [("Custom",  custom_prob, 'royalblue'),
                             ("Sklearn", sk_prob,    'tomato')]:
    fpr, tpr, _ = roc_curve(test_target, prob)
    auc = roc_auc_score(test_target, prob)
    ax2.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})", color=color, linewidth=2)
ax2.plot([0,1],[0,1], 'k--', alpha=0.4)
ax2.set_title("ROC Curves")
ax2.set_xlabel("False Positive Rate")
ax2.set_ylabel("True Positive Rate")
ax2.legend()
ax2.grid(True, alpha=0.3)

# ── 3. Predicted Probabilities Scatter ───────────────────
ax3 = fig.add_subplot(3, 3, 3)
ax3.scatter(custom_prob, sk_prob, alpha=0.3, s=10, color='mediumseagreen')
ax3.plot([0,1],[0,1], 'r--', linewidth=1.5, label="Perfect agreement")
ax3.set_title("Predicted Probabilities\n(Custom vs Sklearn)")
ax3.set_xlabel("Custom Model Probability")
ax3.set_ylabel("Sklearn Probability")
ax3.legend()
ax3.grid(True, alpha=0.3)

# ── 4. Confusion Matrices ─────────────────────────────────
for idx, (label, metrics) in enumerate([("Custom", custom_metrics),
                                          ("Sklearn", sk_metrics)], start=4):
    ax = fig.add_subplot(3, 3, idx)
    cm = np.array([[metrics["TN"], metrics["FP"]],
                   [metrics["FN"], metrics["TP"]]])
    im = ax.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    fontsize=14, fontweight='bold',
                    color='white' if cm[i, j] > cm.max()/2 else 'black')
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual 0", "Actual 1"])
    ax.set_title(f"Confusion Matrix — {label}")
    plt.colorbar(im, ax=ax)

# ── 5. Metrics Bar Chart ──────────────────────────────────
ax6 = fig.add_subplot(3, 3, 6)
metric_names = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
x   = np.arange(len(metric_names))
w_  = 0.35
cv_ = [custom_metrics[m] for m in metric_names]
sv_ = [sk_metrics[m]     for m in metric_names]
ax6.bar(x - w_/2, cv_, w_, label='Custom',  color='royalblue',    alpha=0.8)
ax6.bar(x + w_/2, sv_, w_, label='Sklearn', color='tomato', alpha=0.8)
ax6.set_xticks(x)
ax6.set_xticklabels(metric_names, rotation=15, ha='right')
ax6.set_ylim(0, 1.1)
ax6.set_title("Metrics Comparison")
ax6.set_ylabel("Score")
ax6.legend()
ax6.grid(True, alpha=0.3, axis='y')
for i, (cv, sv) in enumerate(zip(cv_, sv_)):
    ax6.text(i - w_/2, cv + 0.02, f"{cv:.2f}", ha='center', fontsize=7)
    ax6.text(i + w_/2, sv + 0.02, f"{sv:.2f}", ha='center', fontsize=7)

# ── 6. Sample Comparison — Probabilities (all 3) ─────────
ax7 = fig.add_subplot(3, 3, 7)
n = min(80, len(test_target))
x_axis = np.arange(n)
ax7.plot(x_axis, test_target[:n],   label="Actual Target",    color='black',
         marker='o', markersize=4, linewidth=1.2, linestyle='-')
ax7.plot(x_axis, custom_prob[:n],   label="Custom (prob)",    color='royalblue',
         marker='', linewidth=1.5, linestyle='--', alpha=0.85)
ax7.plot(x_axis, sk_prob[:n],       label="Sklearn (prob)",   color='tomato',
         marker='', linewidth=1.5, linestyle=':', alpha=0.85)
ax7.axhline(0.5, color='grey', linewidth=0.8, linestyle='--', alpha=0.5, label="Threshold 0.5")
ax7.set_xlabel("Sample Index")
ax7.set_ylabel("Value / Probability")
ax7.set_title("Sample Comparison — Actual vs Probabilities (first 80)")
ax7.legend(fontsize=7)
ax7.grid(True, alpha=0.3)

# ── 7. Sample Comparison — Predicted Classes (all 3) ─────
ax8 = fig.add_subplot(3, 3, 8)
ax8.plot(x_axis, test_target[:n],   label="Actual Target",      color='black',
         marker='o', markersize=4, linewidth=1.5, linestyle='-')
ax8.plot(x_axis, custom_class[:n],  label="Custom (class)",     color='royalblue',
         marker='x', markersize=4, linewidth=1.2, linestyle='--', alpha=0.85)
ax8.plot(x_axis, sk_class[:n],      label="Sklearn (class)",    color='tomato',
         marker='+', markersize=4, linewidth=1.2, linestyle=':', alpha=0.85)
ax8.set_yticks([0, 1])
ax8.set_xlabel("Sample Index")
ax8.set_ylabel("Class (0 / 1)")
ax8.set_title("Sample Comparison — Actual vs Predicted Classes (first 80)")
ax8.legend(fontsize=7)
ax8.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r"C:\Users\Rehan Ahmed\Downloads\logistic_comparison.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("\nPlot saved to Downloads folder.")