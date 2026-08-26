from typing import List, Dict
import evaluate

bleu_metric = evaluate.load("bleu")
chrf_metric = evaluate.load("chrf")
rouge_metric = evaluate.load("rouge")

def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.strip()
    return text

def compute_bleu(predictions: List[str], references: List[str]):
    predictions = [normalize_text(pred) for pred in predictions]
    references = [[normalize_text(ref)] for ref in references]
    
    results = {}
    for n in range(1, 5):
        score = bleu_metric.compute(
            predictions=predictions,
            references=references,
            max_order=n
        )

        results[f"bleu{n}"] = score["bleu"]
    return results

def compute_chrf(predictions, references):
    predictions = [normalize_text(pred) for pred in predictions]
    references = [[normalize_text(ref)] for ref in references]

    result = chrf_metric.compute(
        predictions=predictions,
        references=references
    )

    return {
        "chrf": result["score"]
    }

def compute_rouge(predictions, references):
    predictions = [normalize_text(pred) for pred in predictions]
    references = [[normalize_text(ref)] for ref in references]
    
    result = rouge_metric.compute(
        predictions=predictions,
        references=references
    )
    
    return {
        "rougeL": result["rougeL"]
    }

def compute_metrics(eval_preds) -> Dict:
    predictions = eval_preds.predictions
    references = eval_preds.label_ids

    if isinstance(predictions, tuple):
        predictions = predictions[0]

    predictions = list(predictions)
    references = list(references)

    bleu_scores = compute_bleu(predictions, references)
    chrf_score = compute_chrf(predictions, references)
    rouge_score = compute_rouge(predictions, references)
    
    return {
        **bleu_scores,
        **chrf_score,
        **rouge_score
    }