# Project proposal: predicting golf results on a phone

**Student:** Kunashe Mutabeni | **Student ID:** 73477

## Problem

I enjoy golf. Before each tournament, fans and fantasy golf players try to guess which players are in good form. My project predicts whether a golfer will **finish in the top 10** of their next tournament, based on how well they played in their **last 5 tournaments**.

The model will run in a **phone app**, so it must be fast and small. My main question is:

> **How small can I make the model with pruning before its predictions get worse?**

## Data

- **PGA Tour Golf Data (2015–2022)**, free on Kaggle: about 37,000 rows, one per player per tournament.
- **Inputs:** the player's average "strokes gained" scores over their last 5 tournaments, for driving, approach shots, short game and putting.
- **Output:** top 10 or not.
- I train on 2015–2020, tune on 2021 and test on 2022, so the model is always predicting the future from the past.
- I check and clean the data the same way as in Lab 4.

## Model and optimization

1. Train a small neural network (an MLP, as in Lab 3) with my Lab 6 training setup.
2. Compare it with simple models from Lab 1: logistic regression and a Random Forest.
3. **Prune** the network: remove the least useful neurons a bit at a time, retraining briefly after each step, until accuracy starts to drop.
4. Check whether the pruned model beats a small model trained from scratch.

## How I will measure success

| What | Target |
|---|---|
| Prediction quality (AUC) | at least 0.70 |
| Pruned model | as small as possible while losing no more than 0.01 AUC |
| Speed | 50 ms or less per prediction |
| Size | 5 MB or less |

## Risks

Golf results are hard to predict, so the model won't be perfect. If pruning doesn't beat a small model, I will report that honestly.
