"""Training data and training jobs: teacher runs into SFT conversations, and the SFT run itself.

Heavy dependencies (torch, transformers, peft, trl) are imported only inside the training entry
points, which run on Kaggle; the data code here runs anywhere.
"""
