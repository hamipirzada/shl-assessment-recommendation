"""
Evaluation Script for SHL Assessment Recommendation System
Computes Mean Recall@K and generates predictions
"""

import pandas as pd
import json
from recommendation_engine import AssessmentRecommender
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def compute_recall_at_k(predicted_urls: list, ground_truth_urls: list, k: int = 10) -> float:
    """
    Compute Recall@K for a single query

    Args:
        predicted_urls: List of predicted assessment URLs
        ground_truth_urls: List of ground truth assessment URLs
        k: Number of top predictions to consider

    Returns:
        Recall@K score
    """
    if not ground_truth_urls:
        return 0.0

    # Normalize URLs for comparison
    def normalize_url(url):
        url = url.strip().lower()
        # Remove trailing slash
        if url.endswith('/'):
            url = url[:-1]
        # Handle different URL formats - extract just the view name
        url = url.replace('https://www.shl.com/solutions/products/product-catalog/view/', '')
        url = url.replace('https://www.shl.com/products/product-catalog/view/', '')
        url = url.replace('https://www.shl.com/', '')
        # Remove any remaining path prefixes
        if 'product-catalog/view/' in url:
            url = url.split('product-catalog/view/')[-1]
        return url

    predicted_normalized = set(normalize_url(url) for url in predicted_urls[:k])
    ground_truth_normalized = set(normalize_url(url) for url in ground_truth_urls)

    # Count matches
    relevant_retrieved = len(predicted_normalized & ground_truth_normalized)

    # Recall = relevant retrieved / total relevant
    recall = relevant_retrieved / len(ground_truth_normalized)

    return recall

def compute_mean_recall_at_k(predictions: dict, ground_truth: dict, k: int = 10) -> float:
    """
    Compute Mean Recall@K across all queries

    Args:
        predictions: Dict mapping query to list of predicted URLs
        ground_truth: Dict mapping query to list of ground truth URLs
        k: Number of top predictions to consider

    Returns:
        Mean Recall@K score
    """
    recalls = []

    for query, gt_urls in ground_truth.items():
        pred_urls = predictions.get(query, [])
        recall = compute_recall_at_k(pred_urls, gt_urls, k)
        recalls.append(recall)
        logger.info(f"Query: {query[:50]}... | Recall@{k}: {recall:.3f}")

    mean_recall = sum(recalls) / len(recalls) if recalls else 0.0
    return mean_recall

def evaluate_on_train_set(recommender: AssessmentRecommender, train_file: str = 'Gen_AI Dataset.xlsx'):
    """
    Evaluate the recommender on the training set

    Args:
        recommender: AssessmentRecommender instance
        train_file: Path to the Excel file with training data

    Returns:
        Mean Recall@10 score
    """
    # Load training data
    train_df = pd.read_excel(train_file, sheet_name='Train-Set')

    # Group by query to get ground truth
    ground_truth = {}
    for query, group in train_df.groupby('Query'):
        ground_truth[query] = group['Assessment_url'].tolist()

    # Generate predictions
    predictions = {}
    for query in ground_truth.keys():
        logger.info(f"Processing query: {query[:60]}...")
        recommendations = recommender.recommend(query, max_results=10)
        predictions[query] = [r['url'] for r in recommendations]

    # Compute Mean Recall@10
    mean_recall = compute_mean_recall_at_k(predictions, ground_truth, k=10)

    logger.info(f"\n{'='*60}")
    logger.info(f"EVALUATION RESULTS ON TRAINING SET")
    logger.info(f"{'='*60}")
    logger.info(f"Number of queries: {len(ground_truth)}")
    logger.info(f"Mean Recall@10: {mean_recall:.4f}")

    return mean_recall

def generate_test_predictions(recommender: AssessmentRecommender,
                            test_file: str = 'Gen_AI Dataset.xlsx',
                            output_file: str = 'predictions.csv'):
    """
    Generate predictions for the test set

    Args:
        recommender: AssessmentRecommender instance
        test_file: Path to the Excel file with test data
        output_file: Path to save predictions CSV
    """
    # Load test data
    test_df = pd.read_excel(test_file, sheet_name='Test-Set')

    # Generate predictions for each query
    results = []
    for _, row in test_df.iterrows():
        query = row['Query']
        logger.info(f"Generating predictions for: {query[:60]}...")

        recommendations = recommender.recommend(query, max_results=10)

        for rec in recommendations:
            results.append({
                'Query': query,
                'Assessment_url': rec['url']
            })

    # Create DataFrame and save
    output_df = pd.DataFrame(results)
    output_df.to_csv(output_file, index=False)

    logger.info(f"\nPredictions saved to {output_file}")
    logger.info(f"Total rows: {len(output_df)}")

    return output_df

if __name__ == "__main__":
    # Initialize recommender
    logger.info("Initializing recommender...")
    recommender = AssessmentRecommender()

    # Evaluate on training set
    logger.info("\n" + "="*60)
    logger.info("EVALUATING ON TRAINING SET")
    logger.info("="*60)
    mean_recall = evaluate_on_train_set(recommender)

    # Generate test predictions
    logger.info("\n" + "="*60)
    logger.info("GENERATING TEST SET PREDICTIONS")
    logger.info("="*60)
    generate_test_predictions(recommender)

    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Mean Recall@10 on Training Set: {mean_recall:.4f}")
    print(f"Predictions saved to: predictions.csv")
