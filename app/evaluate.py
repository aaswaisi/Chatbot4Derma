"""The notebook's evaluation: three bilingual queries, keyword match on the top result.

Prints the same sources and metrics as the paper's Fig. 4 and saves the Fig. 5 chart.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from app.kb import get_collection, rag_query

OUT_DIR = os.environ.get("OUT_DIR", "out")

sample_queries = [
    "What causes Allergic contact dermatitis?",
    "طرق علاج القرحة قلاعية عند البالغين",
    "How do I identify fungal skin infection?",
]

expected_keywords = [
    ["allergic", "contact", "dermatitis"],
    ["قلاعية", "علاج", "مراهم"],
    ["fungal", "infection", "rash"],
]


def evaluate_responses(collection, test_queries, expected):
    preds, trues = [], []
    for query, keywords in zip(test_queries, expected):
        result = rag_query(collection, query, top_k=1)
        for i in range(len(result["documents"][0])):
            print(f"\n🔎 Source {i+1}: {result['metadatas'][0][i]['title']}")
            print(f"📚 Category: {result['metadatas'][0][i]['category']}")
            print(f"📝 Content: {result['documents'][0][i][:1000]}...")
        answer = result["documents"][0][0].lower()
        preds.append(any(kw.lower() in answer for kw in keywords))
        trues.append(True)
    return (
        accuracy_score(trues, preds),
        precision_score(trues, preds),
        recall_score(trues, preds),
        f1_score(trues, preds),
    )


def main():
    acc, prec, rec, f1 = evaluate_responses(get_collection(), sample_queries, expected_keywords)

    print("\nEvaluation Results")
    print(f"Accuracy: {acc:.2f}")
    print(f"Precision: {prec:.2f}")
    print(f"Recall: {rec:.2f}")
    print(f"F1 Score: {f1:.2f}")

    plt.figure(figsize=(8, 5))
    plt.bar(
        ["Accuracy", "Precision", "Recall", "F1 Score"],
        [acc, prec, rec, f1],
        color=["skyblue", "lightgreen", "salmon", "gold"],
    )
    plt.ylim(0, 1)
    plt.title("Chatbot Performance on Dermatological Queries")
    plt.ylabel("Score")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    os.makedirs(OUT_DIR, exist_ok=True)
    plot_path = os.path.join(OUT_DIR, "performance_plot.png")
    plt.savefig(plot_path)
    print(f"Performance plot saved to {plot_path}")


if __name__ == "__main__":
    main()
