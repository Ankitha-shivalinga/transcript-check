# How the Final Model is Chosen

Written before any Hugging Face model was scored.

1. Only the real models can be chosen (classical, image or text). The two baselines are shown for comparison. A model must answer one upload in under five seconds on a laptop CPU, including OCR for text models.

2. The measure is F1 for the transcript class on the validation rows, mean over seeds 0, 1 and 2. The best mean F1 sets the top.

3. Any model within 0.01 of the top is called tied.

4. Among tied models, the one with the higher cross-source recall wins (trained on drawn pages only, scored on MERIT pages in train and val). Cross-source recall counts only if that model's validation precision is at least 0.80, the same bar as SCOPE.md. A model below 0.80 gets no credit for it. If it is still tied, the faster model wins.

5. The test rows are scored once for the chosen model only.

6. Limits I know about: the models are deterministic so seeds repeat: one split of 272 validation rows. It is read next to the false alarms on validation.