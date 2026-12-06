# Exercise 5 - Sum vs mean GNNs

I compared the two layers from problem 2 on a graph classification task. The
main difference is how they combine neighbour features: one adds them up,
the other takes their mean. Rest of the setup is same for the two.

Two datasets from TUDataset were used (as asked, from different domains), namely:

- MUTAG: molecular graphs, 188 graphs, 2 classes, around 17.93 nodes per graph
  on average. The node labels are represented as 7-dimensional one-hot vectors.
- IMDB-BINARY: social networks, 1000 graphs, 2 classes, around 19.77 nodes per
  graph on average. It has no node features, so I put 1 for every node.

I used a stratified 70/15/15 train/validation/test split. That gives us 131/28/29 graphs for MUTAG and 700/150/150 for IMDB-BINARY. The same split is used for every configuration and both models.

For each dataset and aggregation type, I tried:

- Hidden dimension: 32 or 64
- Number of GNN layers: 2 or 3
- Graph pooling: sum or mean

The activation stays ReLU. This gives 8 configurations per model and dataset.
Each configuration is trained with seeds 0, 1 and 2, so 96 training runs i.e. models in
total. 

Training uses Adam, learning rate 0.001, batch size 32 and cross-entropy loss,
with no dropout or weight decay. Each run has at most 100 epochs and stops
after 20 epochs without a better validation score. the checkpoint with
the best validation accuracy is kept, using lower validation loss to break ties.
Then I select the configuration with the best mean validation accuracy across
seeds, with mean validation loss as the tie-breaker. So in the end we only evaluate this config on the test set. 

## Results

The results below are from the full 96-run experiment run locally. Val acc is the mean
validation accuracy of the selected configuration. Test acc is the mean +/-
sample standard deviation across its three runs.

| Dataset | Layer | Val acc | Test acc +/- SD | Layers | Dim | Pool |
| --- | --- | --- | --- | --- | --- | --- |
| MUTAG | sum | 88.10% | 78.16 +/- 3.98% | 3 | 32 | sum |
| MUTAG | mean | 79.76% | 72.41 +/- 3.45% | 3 | 64 | sum |
| IMDB-BINARY | sum | 73.56% | 70.44 +/- 1.92% | 3 | 64 | mean |
| IMDB-BINARY | mean | 60.00% | 46.67 +/- 0.00% | 2 | 64 | sum |

As we see, sum did better on both datasets in this run: about 5.75 percentage points on
MUTAG and 23.78 on IMDB-BINARY.

Interpretation: mean loses counts of repeated neighbour features. This is especially relevant
for IMDB: every node starts with a 1, so averaging its neighbours gives the
same vector regardless of how many there are, unless it has no neighbours - that is far from expressive.
Sum, on the otehr hand, can retain that information.

## Running it

Running the exercise5.py file executes the whole experiment suite:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python exercise5.py
```

