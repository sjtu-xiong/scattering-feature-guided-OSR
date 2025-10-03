# SFRL-OSR Network  (scattering feature guided SCRL open-set recognition network model)

File Description

1. loaddata.py: Reads radar signal data from .mat files, shuffles it, and splits it into training/validation/test sets.

2. train_open.py: Main training script with two main branches:

2.1 Interpretable Pretraining (jieshi_main)

(a) Load raw .mat data → build AconvNet → perform both classification and reconstruction tasks, constraining features with cross-entropy + MSE losses.

(b) Each epoch: forward pass → backpropagation and update → validation accuracy → save the best model and curves.

2.2 Classification Training (main_worker)

(a) Load preprocessed .pt data → build BconvNet → use ARPLoss for closed-set classification, while performing open-set detection (ACC, AUROC, OSCR) on external datasets.

(b) Each epoch: train and update class centers → evaluate on validation set → periodically test and save models and logs.

3. ConvNet.py: Contains the concrete model structures for AconvNet and BconvNet described above.