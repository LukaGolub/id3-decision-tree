# ID3 Decision Tree Classifier

A from-scratch Python implementation of the **ID3 decision tree learning algorithm**, trained and evaluated on CSV-style datasets, with support for optional depth limiting, human-readable branch printing, and evaluation via accuracy and a confusion matrix.

## Description

This project implements the classic **ID3** algorithm for building decision trees over categorical, discrete-valued datasets. The tree is grown recursively by selecting, at each node, the feature that yields the highest **information gain** (based on Shannon entropy), splitting the data by that feature's values, and recursing until all remaining examples share a class, no features remain, a subset is empty, or an optional maximum depth is reached. Once trained, the tree can predict labels for new examples and report accuracy and a confusion matrix against known labels.

## Features

- **Entropy & information gain** computed from scratch (no external ML libraries)
- **Recursive ID3 tree construction** following the standard textbook recursion (majority-class fallback for empty subsets, pure-class leaves, feature exhaustion, and unseen split values)
- **Optional maximum depth** limiting via a CLI argument
- **Deterministic tie-breaking** — when multiple features have equal information gain, the alphabetically first feature name wins; when multiple classes are equally frequent, the alphabetically first label wins
- **Human-readable branch printing** — prints every root-to-leaf path as `depth:feature=value ...` followed by the predicted class
- **Prediction on unseen values** — if a test example has a feature value never seen during training at that node, it falls back to the node's majority class
- **Evaluation** — reports per-example predictions, overall accuracy, and a full confusion matrix

## Requirements

- Python 3.7+
- No external dependencies (standard library only: `math`, `collections`)

## Usage

```bash
python id3.py <train_file> <test_file> [max_depth]
```

- `train_file` — CSV-style file used to build the tree
- `test_file` — CSV-style file used to evaluate the tree
- `max_depth` *(optional)* — integer maximum tree depth; if omitted, the tree grows until a natural stopping condition is reached

### Examples

```bash
python id3.py train.csv test.csv
python id3.py train.csv test.csv 3
```

## Input File Format

Both the train and test files use a simple CSV-like format:

```
# Lines starting with # are comments and are ignored
feature1,feature2,feature3,label
sunny,hot,high,no
overcast,hot,high,yes
rain,mild,high,yes
```

- **First non-comment line**: header row — feature names, with the **last column being the class/label**
- **Remaining lines**: comma-separated data rows, with the **last value being the class label**

## Output

```
[BRANCHES]:
1:feature1=sunny 2:feature2=hot no
1:feature1=overcast yes
...
[PREDICTIONS]: yes no yes ...
[ACCURACY]: 0.85714
[CONFUSION_MATRIX]:
3 1
0 3
```

- **`[BRANCHES]`** — every decision path from root to leaf, one per line
- **`[PREDICTIONS]`** — the predicted label for each test example, in order
- **`[ACCURACY]`** — fraction of correct predictions, to 5 decimal places
- **`[CONFUSION_MATRIX]`** — rows/columns ordered by sorted label names; row = actual class, column = predicted class

## Algorithm Notes

- **Information gain** for a feature is `entropy(D) - Σ (|D_v| / |D|) * entropy(D_v)` over each value `v` of that feature.
- **Stopping conditions**, checked in order: empty subset → predict the parent's majority class; no features left or all examples share a class → predict that class; max depth reached → predict the current node's majority class.
- **Unseen split values at prediction time** fall back to the node's stored majority class rather than failing.

## License

Feel free to use, modify, and distribute this project. Consider adding an explicit license file (e.g. MIT) if you plan to share it publicly.
