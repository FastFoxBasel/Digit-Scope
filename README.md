Digit Scope (work in progress) turns the classic "MNIST Digit Classifier", a convolutional neural network trained on 28×28 grayscale digits, into a full-scale interactive web application where users can draw or upload multiple digits on a live canvas, going well beyond pre-cropped MNIST data.

It also opens up the "black box" of the CNN in real time, showing how the convolutional layers break a 28×28 sketch into edges, curves, and heatmaps of the exact strokes driving each prediction, instead of forcing a blind guess when probabilities are spread thin, it flags low-certainty inputs as uncertain, rather than embarrassing itself by confidently calling a smiley face an 8.

A core milestone of the project is a split-screen model duel comparing the baseline CNN I started with against an augmented, normalized, and calibrated CNN, letting users test tough, tilted, or off-center drawings on both models side-by-side to see how the hardened version holds up.

Lastly, the app includes an interactive error and embedding explorer: a clickable confusion matrix that lets users see where the model fails most, filter specific confusion pairs (for example, 4 predicted as 9), and sort mistakes by highest-confidence errors, exposing both ambiguous handwriting and questionable labels inside MNIST itself.

Alongside it, a "2D UMAP" map of the network's internal 50-feature representations plots all 10,000 test digits as visual clusters, highlighting mistakes in red along the borders where look-alike digits (4 vs. 9, 3 vs. 5) overlap.


