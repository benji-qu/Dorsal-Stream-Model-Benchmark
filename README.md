# Dorsal-Stream-ML

Predicting how neurons in the monkey dorsal visual stream respond to short videos, using 3D convolutional neural networks (CNNs) and the STSBench dataset.

This is a group project for the Machine Learning in Neuroscience course (Bar-Ilan University).

## The idea

The dorsal visual stream (areas MT and MST) processes motion and where things are in space. Models that predict neuron responses are good for the ventral stream (object recognition) but rare for the dorsal stream, because large datasets were missing. STSBench is a new dataset that fills this gap.

We train **encoding models**: a model takes a short video clip and predicts the firing rate of every recorded neuron. The paper only trained plain 3D CNNs end-to-end (the best has 5 layers, and more layers did not help). Our question:

> Does a deeper or more structured network predict better, or does it just overfit?

Planned models (all with the same readout, loss, splits and tuning effort):

1. **3D CNN-5**: the paper's baseline.
2. **3D ResNet**: the same idea with skip connections, trained from scratch.
3. **R(2+1)D**: each 3D filter split into a 2D spatial step and a 1D temporal step.
4. **CNN + ConvLSTM** (optional): adds memory across frames.

## The data (STSBench)

- Paper: *STSBench: A Large-Scale Dataset for Modeling Neuronal Activity in the Dorsal Stream of Primate Visual Cortex* (Trepka et al., NeurIPS 2025 Datasets and Benchmarks). It is in `papers/`.
- Dataset: https://www.kaggle.com/datasets/ethantrepka1/stsbench
- Authors' code: https://github.com/et22/stsbench (MIT licence)

What it contains: 2,244 neurons recorded in 8 sessions from 2 monkeys (A and T) while they watched natural first-person videos. Each video is 200 ms long (5 frames of 360 x 640 pixels). There are 4,533 videos: 4,493 for training and 40 for testing. Each neuron's firing rate is the response 40 to 240 ms after the video starts, z-scored using the training videos.

### Setting up the data

On Kaggle, attach the `ethantrepka1/stsbench` dataset using **Add Input** and select a **GPU** accelerator in Notebook options. The Notebooks automatically locate `dorsal_stream_dataset.pickle` under `/kaggle/input`; no API token or download step is needed. They use CUDA when available and save caches/results under `/kaggle/working`, since Kaggle inputs are read-only.

For local runs, place the downloaded data in `data/`. The notebooks expect this layout (the `data` folder is not in git because it is large):

```
data/
  dorsal_stream_dataset.pickle          firing rates and video IDs
  dorsal_stream_neuron_table.pickle     one row per neuron (session, monkey, cell type, ...)
  dorsal_stream/dorsal_stream/*.mp4     the video files
```

## Notebooks

| Notebook | What it does |
|---|---|
| `00_data_analysis.ipynb` | Loads the data, checks it against the paper, and makes a first set of plots. |
| `01_baseline_reproduction.ipynb` | Rebuilds the paper's 3D CNN-5 step by step and computes the paper's test score. |
| `03_residual_3dcnn5.ipynb` | Tests a 3D CNN-5 model with residual connections. |
| `04_depth_search.ipynb` | Compares residual CNN depths from 3 to 9 layers. |

Kaggle's notebook image provides the main scientific Python and PyTorch libraries used here. If running locally, install numpy, pandas, matplotlib, opencv-python-headless, pillow, tqdm and torch.

`01_baseline_reproduction.ipynb` starts with `QUICK_TEST = True`, a tiny run (200 videos, 2 epochs) that only checks the code works. Set it to `False` for the real run. At the time of writing the notebook has not been run yet, so there are no reproduction results here.

## What we learnt from the data (notebook 00)

- **Shapes:** training activity is 4,493 videos x 2,244 neurons; test activity is 40 x 2,244. Every video has 5 frames of 360 x 640 pixels.
- **Lots of missing values.** About 44% of the training table is empty (`nan`), because each recording session showed only some of the training videos. A neuron has between 1,003 and 3,822 training videos (median 2,025). All neurons in one session share the same gaps. Most videos were seen by 3 to 5 of the 8 sessions. The test table has no gaps. Any loss function must ignore the empty cells.
- **Z-scoring checks out.** On the training videos every neuron has mean 0 and spread 1. The test values spread less (about 0.56), because each test video was shown many times and the responses were averaged.
- **The values are skewed.** More than half of the training values are below zero (median about -0.36), with a long tail of large positive values. Extreme values are rare (325 of 5.6 million are above 10, the largest is about 40) but come from 218 different neurons. They could have a large effect on a squared-error loss.
- **Neurons:** all 2,244 pass the paper's reliability filter (above 0.5). There are 899 axonal-spiking, 885 regular-spiking and 460 fast-spiking neurons. Monkey A has 5 sessions and monkey T has 3.
- **Videos:** every training and test video has a file. The Kaggle download has 5,063 files, so about 530 are not used by the dataset. Nothing in the data or the authors' code refers to them, and they can be ignored.

## What we learnt from the authors' code (notebook 01)

We read the authors' encoding code in full before reproducing it. The main points:

- **The paper's "R²" is a squared correlation.** For each neuron, we take the Pearson correlation between predictions and the 40 test responses, square it, and average over neurons (reporting the standard error across neurons). We use this paper-defined score throughout; the published 3D CNN-5 value is 0.338.
- **Data preparation:** every video gets the same 150 x 150 pixel crop (top-left corner at row 115, column 260), resized to 64 x 64 for the 3D CNN models. Training responses look like single trials, while each test response is an average over many repeats.
- **Neuron filter:** reliability above 0.5, mean training rate above 2 Hz, and a non-zero test mean.
- **Validation:** a random 10% of the training videos (seed 42), not grouped by source video.
- **Model:** five 3D convolution layers with 32 filters (first layer 5 x 11 x 11, then 3 x 3 x 3, the first three layers moving in steps of 2 pixels). A readout gives each neuron its own 64 spatial weights (an 8 x 8 receptive-field map) and 160 feature weights. The convolution layers have about 170,000 parameters and the readout about 500,000, so the readout is the larger part.
- **Training:** Adam, learning rate 0.001 (divided by 10 after 10 epochs), 15 epochs, batch size 32, no early stopping. The loss is squared error plus a smoothness penalty on the spatial weights. The authors tuned the penalty and the weight decay with a 3 x 3 grid, choosing on validation correlation.
- **Missing values in the loss:** missing cells are set to zero in both the prediction and the target, so they add no error, but they are still counted in the average. This shrinks the loss for neurons with many gaps. We copy this for the reproduction and treat a proper masked average as a later improvement.
- **One seed only:** the authors report a single run with one seed, so there are no error bars over random starts. Running several seeds would add something new.
- **A hidden residual model:** the authors' code contains a small end-to-end residual network (`Simple3DResNet5`, about 34,000 parameters) that has no config and no reported result. The paper itself reports only plain 3D CNNs trained end-to-end.
- **Compute:** the authors' grid search took about 1 to 10 hours per model on one L40S GPU. A single run of the baseline is much cheaper. For a fair comparison we need to decide how much tuning each model gets.

## Things to keep in mind

- The test set is only 40 videos, so scores are noisy. Report confidence intervals (for example by bootstrapping over the test videos) and use several random seeds.
- Compare models by the size of the feature extractor, because the readout is the same for all of them.
- Check whether the train and validation videos can come from the same long recording (the authors do not group by source video).

## Status and next steps

- [x] Data downloaded, loaded and checked (notebook 00)
- [x] Baseline reproduction code written (notebook 01)
- [ ] Run the baseline reproduction and compare with the paper's 0.338
- [ ] Share one evaluation setup for all models (splits, loss, seeds, confidence intervals)
- [ ] Add the 3D ResNet and R(2+1)D models
- [ ] Optional: ConvLSTM, results by cell type and by session, and a masked loss

## Not in git

The `data` folder, the `.venv` virtual environment, model checkpoints and the cloned `stsbench` folder (the authors' repository, kept only for reference) are large or belong to someone else, so they should not be committed.
