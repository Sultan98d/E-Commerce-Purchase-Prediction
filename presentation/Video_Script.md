# Browser-only demo | target 4 minutes
Before recording: start both services, verify a prediction, close unrelated tabs, zoom for readability. Record the browser only, not code or terminals.

**0:00–0:20** — Commerce Intelligence is a research prototype for e-commerce managers and marketing analysts. It helps explore historical shopping behavior and understand what a purchase-propensity model can and cannot tell us.

**0:20–1:10** — On Overview, show the 12,330 historical sessions and 15.5% observed conversion rate. Select November, explain the changed denominator, then restore all months. These are descriptive patterns, not causal effects.

**1:10–2:10** — Open Session simulator. A marketing analyst wants to understand a historical visitor profile. Choose High-score historical example and estimate. The model assigns 77.33% to purchase and 22.67% to no purchase, but the actual visitor did not buy. A high score is not a guarantee.

**2:10–2:55** — Choose Close decision example and estimate. The probabilities are 50.09% and 49.91%. Point to the warning: the 40–60% band is a heuristic, not a confidence interval. This is a case where the model should not drive a firm decision.

**2:55–3:35** — Open Model audit. A calibrated random forest was selected using training cross-validation. On held-out profiles, ROC-AUC is about 0.76, but recall is only 13.1% at the demonstration threshold. The confusion matrix shows 332 missed purchases. Accuracy alone is misleading.

**3:35–4:00** — Open Responsible use. These are historical single-site session summaries, not validated live predictions. Do not use this tool for automated individual targeting, pricing or consequential decisions. Future work requires time-stamped inputs and external validation.
