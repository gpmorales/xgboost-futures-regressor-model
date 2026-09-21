import xgboost as xgb
import polars as pl
import sys
from tabulate import tabulate

"""
  ============== XGBoost ML Model ==============

  Recall how the Random Forest ensemble works. It's a collection of Decision Trees that are independently trained on
  a series of bootstrapped datasets (rows sampled with replacement), with a random subset of the features considered
  at each split. For classification, we provide a new data input, x_new, provide it to each DT and then assign the
  majority output as the classification of x_new. For regression, we simply average the values of each DT.

  Now, instead of training trees independently, XGBoost builds one tree at a time. After each tree it recomputes the
  residual [res_i = y_i - pred_i], the gap between the running prediction and the truth. That residual is the error of
  the model so far, and it becomes the training target of the next tree.

  ============== Training XGBoost Trees ==============
  Recall the classifier Decision Trees. When constructing our tree, we searched for the split with the highest
  information gain. Entropy measures how mixed a group of labels is. Information gain is the drop in entropy from the
  parent to its two children. So the best split is the one that leaves each child as pure as possible.

  [True, True, True, True, True | False, False, False, True] is a better split than [True, False, True, True, True | False, True, False, True]

  The first split isolates all five True labels. The second leaves both sides mixed, so neither child commits to a label.


  In the XGBoost Decision trees, the same if/else structure is present, but the leaves hold weights, not labels.

                  return < 0.001 ?
                 /              \
          vol_ratio < 2 ?      leaf: +0.04
           /          \
    leaf: -0.02    leaf: +0.11

  Each leaf value is a correction, not a prediction of y. To predict for some input data x_new, you provide x_new to
  each tree, collect one leaf value from each, and add them to the starting guess.

  *** PREDICTION(X_NEW) = BASE_SCORE + TREE_1(X_NEW) + TREE_2(X_NEW) + TREE_3(X_NEW) + ... + TREE_K(X_NEW)

  *** BASE_SCORE is the prediction before any tree exists. For regression, it is the mean of y over the training set.

  Now instead of maximizing the I.G in splits, our job is to find splits in our features that group similar residuals
  together.

  ** RESIDUAL_I = Y_I - PRED_I (where y is the actual output)

  A large residual means a large error, so it is a large correction still owed. Splits are not judged on residual tightness and magnitude.

  Tightness (low spread) makes the guess accurate, because the average then equals what each row actually needs for a more correct answer.
  Magnitude makes the guess worth adding, because a weight near zero leaves the prediction where it already was.

  EXPLANATION:
  The error works as a target because the leaf weight is ADDED to the running prediction. If pred_i is 0.0008 and y_i is
  0.0012, the number you must add is 0.0004, which is exactly y_i - pred_i. So the residual is not only a measure of how
  wrong the model is. IT IS THE LITERAL VALUE THE NEXT TREE HAS TO OUTPUT TO ACHIEVE THE TRUE y_i.

  A leaf with both low spread (rows where the residual are close in value) and large magnitude (the average size of residuals)
  emits ONE LARGE, ACCURATE correction, and the loss drops!

  [+5, +3, +4 | -2, -6, -4] is a better split than [+5, -6, +4 | +3, -2, -4]

  The second split mixes signs, so both leaves average near zero and correct nothing.

  <<< EXAMPLE TABLE I >>>
  Input one training row X_i with the return Y_i = 0.0012:

                          pred      residual (Y - pred)
  BASE_SCORE = 0.0002   0.0002        0.0010   <- owed
  tree1 gives +0.0006   0.0008        0.0004   <- still owed
  tree2 gives +0.0003   0.0011        0.0001   <- still owed
  tree3 gives +0.0001   0.0012        0.0000   <- paid


  ============== Building the XGBoost Tree ==============

  The same greedy, recursive process used for classic DTs. Only the scoring function changes.

  Every row carries its own residual (res_i). Tree 1 has no previous trees, so every pred_i is BASE_SCORE:

  *** residual_i = y_i - BASE_SCORE

  All rows start in the root. To split a node:
    1. Pick a feature X_j.
    2. Sort the node's rows by X_j, then walk every threshold that sits between two adjacent values.
    3. Score each threshold with GAIN (below). Select feature split with max GAIN
    4. Repeat for every feature. Keep the single best (feature, threshold) pair.
    5. Recurse on the left rows and on the right rows.

  This is greedy. The root split is chosen once and never revisited, even if a later split makes it look wrong.


  ============== Scoring a Split ==============

  SIMILARITY replaces entropy. It is computed per group of rows:

  *** SIMILARITY = (sum of residuals)^2 / (count + LAMBDA)

  *** GAIN = SIMILARITY(left) + SIMILARITY(right) - SIMILARITY(parent)

  NOTE: Both the magnitude (sum squared) and tightness (sum) of the residuals is captured by this computation
  The sum is squared BEFORE it is divided. That is what rewards tightness. Residuals of one sign accumulate and are then
  squared, so the score grows fast. Mixed signs cancel toward zero first, so the score stays small.


  ============== When to Stop ==============

  A node becomes a leaf when any of these hold:
    - MAX_DEPTH is reached.
    - the node holds too few rows (MIN_CHILD_WEIGHT).
    - the best GAIN found is below GAMMA, so no split is worth taking.


  ============== The Leaf Weight ==============

  *** WEIGHT = (sum of residuals in the leaf) / (count + LAMBDA)

  With LAMBDA = 0 this is the plain average of the residuals. LAMBDA above 0 pulls the weight toward zero, and it pulls
  hardest on small leaves, because count is small there (the SIMILARITY value drops).

  NOTE that the output weight (TREE_K(X) = weight) is scaled by the LEARNING RATE (ETA) before it reaches the prediction:

  *** tree_k(x_i) = WEIGHT
  *** pred_i += ETA * WEIGHT

  Refer to this formula: PREDICTION(X_NEW) = BASE_SCORE + TREE_1(X_NEW) + TREE_2(X_NEW) + TREE_3(X_NEW) + ... + TREE_K(X_NEW)
  pred_i is simply our running sum which converges above!

  ETA below 1 makes each tree pay off only part of what is owed. This is why EXAMPLE TABLE I closes the gap in multiple steps instead of in one jump.

  Read TABLE I top to bottom. Each line is one TREE. Before any tree exists, [i=0] pred_i = BASE_SCORE = 0.0002, so the
  residual is 0.0010. Tree 1 contributes +0.0006, moving pred_i to 0.0008 and updating the current residual to 0.0004. Tree 2 is then
  trained on a pred_i of 0.0008, and returns a 0.0003 of what remains. Each contribution is already scaled by ETA, which is why no single tree closes the gap.


  ============== TRAINING ALGORITHM ==============

  Note that each training row i consists of the feature vector X_i <x1, x2, x3,... x_i> and the label y_i.

    # The very first tree's pred_i will simply be the BASE_SCORE
    for each training row i:
        pred_i = BASE_SCORE

    # Every tree after the first will
    for k = 1..K:
        for each i:   res_i = y_i - pred_i          # compute the residuals (targets) for each row in this tree
        build tree_k from (X_i, res_i) over all i   # train the current tree, splits chosen by GAIN (dep on residual)
        for each i:   pred_i += ETA * tree_k(X_i)   # X_i falls to a leaf, take its weight (***)

  NOTE:
  TABLE I follows one iteration with 1 input vector X_i = <x1, x2, x3,..., xi> and Y_i.
  There are N rows , all used compute residual_i, to build tree_k, and then compute the next prediction_i

  *** PRED_I = BASE_SCORE + ETA*tree_1(X_i) + ETA*tree_2(X_i) + ... + ETA*tree_k(X_i)      (***)
                            ^^^^^^^^^^^^^^^^^^^^ the sum runs over TREES (k), never over rows (i), and X_i is one row

  The two lines do different jobs:

    build tree_k from (X_i, res_i)  -> ALL N rows pooled. Splits come from GAIN over the whole set, and each leaf
                                       weight is the average residual of every row that landed in it. This is the
                                       learning step, and this is where the full dataset matters.

    pred_i += ETA * tree_k(X_i)     -> Provide each input training row from the full dataset to this finished tree,
                                       returning a weight back out.

  The per-row sums (3) exist because the next tree needs per-row targets (res_i) to calculate splits for the new tree.
  Note that pred_i is per row, not summed across rows. The i is the row index.

"""

def train(
  input_features_path: str,
  residual_regularizer_lambda: int,
  split_gain_minimum: float,
  max_tree_depth: int,
  learning_rate_eta: float = 0.05,
  max_trees: int = 2000,
  validation_fraction: float = 0.2,
  early_stopping_rounds: int = 50,
  minimum_leaf_size: int = 200
):

  # Prepare training data
  input_features_df = pl.read_parquet(input_features_path)

  true_return = input_features_df['next_return']  # Yi
  input_features_df.drop_in_place('next_return')  # Xi

  # These rows are a time series, so the split is CHRONOLOGICAL, never random. A random split
  # puts future bars in the training set and past bars in validation, so the model is scored on
  # data it already saw the other side of. The score comes out good and means nothing.
  split_at = int(input_features_df.height * (1 - validation_fraction))
  train_features, validation_features = input_features_df[:split_at], input_features_df[split_at:]
  train_returns, validation_returns = true_return[:split_at], true_return[split_at:]

  # Set parameters
  model = xgb.XGBRegressor(
    n_estimators=max_trees,                     # K, the hard cap on tree count
    learning_rate=learning_rate_eta,            # ETA
    max_depth=max_tree_depth,                   # MAX_DEPTH
    reg_lambda=residual_regularizer_lambda,     # LAMBDA
    gamma=split_gain_minimum,                   # GAMMA
    objective='reg:squarederror',               # makes res_i = y_i - pred_i the negative gradient
    tree_method='hist',                         # bin features before scanning thresholds
    eval_metric='rmse',
    early_stopping_rounds=early_stopping_rounds,
    n_jobs=-1,                                  # CUDA is unavailable on macOS, so use every CPU core
    min_child_weight=minimum_leaf_size
  )

  # n_estimators is only a ceiling. Training stops once validation RMSE has not improved for
  # early_stopping_rounds trees, and best_iteration records where that happened.
  model.fit(
    train_features,
    train_returns,
    eval_set=[(train_features, train_returns), (validation_features, validation_returns)],
    verbose=False,
  )

  print_learning_curve(model, train_returns, validation_returns, max_trees)
  return model


"""
  Prints the per-tree learning curve, with RMSE rescaled to R^2 x 100 so the numbers are readable.

  RMSE alone cannot be compared across the two columns. The train and validation slices cover
  different stretches of the year, so their labels have different spreads, and the slice with
  smaller moves posts a smaller error whether or not the model knows anything.

  Dividing by std(y) removes that. std(y) is the error of a model that always predicts the mean,
  so it is the no-skill score for that slice. ddof=0 divides by n, matching how RMSE averages.

  *** R^2 = 1 - (RMSE / std(y))^2      0 means no better than predicting the mean, 100 is perfect

  Read the two columns against each other. Train climbing while validation falls is overfitting:
  every tree past the validation low is fitting noise. Both columns going flat means no legal
  split is left, usually MIN_CHILD_WEIGHT or MAX_DEPTH, and every later tree is a zero-weight stump.
"""
def print_learning_curve(model, train_returns, validation_returns, max_trees):
  evaluation = model.evals_result()
  train_rmse, validation_rmse = evaluation['validation_0']['rmse'], evaluation['validation_1']['rmse']
  train_std, validation_std = train_returns.std(ddof=0), validation_returns.std(ddof=0)
  best_tree, trees_built = model.best_iteration, len(train_rmse)

  print(f'\nstd(y) train = {train_std:.9f}    std(y) valid = {validation_std:.9f}   <- constant, the no-skill error')

  milestones = sorted({0, 1, 2, 5, 10, 25, 50, 100, 200, 400, 800, best_tree, trees_built - 1})
  rows = [
    [
      tree,
      f'{train_rmse[tree]:.9f}',
      f'{(1 - (train_rmse[tree] / train_std) ** 2) * 100:+.4f}',
      f'{validation_rmse[tree]:.9f}',
      f'{(1 - (validation_rmse[tree] / validation_std) ** 2) * 100:+.4f}',
      '<- best holdout' if tree == best_tree else '',
    ]
    for tree in milestones if tree < trees_built
  ]

  # disable_numparse keeps tabulate from re-parsing the formatted strings and stripping the sign and trailing zeros
  print(tabulate(
    rows,
    headers=['tree', 'train RMSE', 'train R2x100', 'valid RMSE', 'valid R2x100', ''],
    tablefmt='simple',
    colalign=('right', 'right', 'right', 'right', 'right', 'left'),
    disable_numparse=True,
  ))
  print(f'\nstopped at tree {best_tree} of {max_trees}, validation R^2 x 100 = {(1 - (model.best_score / validation_std) ** 2) * 100:+.4f}')

def main(argv=None):
  start_date = "2025-01-01"
  end_date = "2026-01-01"
  bar_resolution = "1min"
  product_code = "YM"

  train(
    input_features_path=f'../training_data/{product_code}-FROM-{start_date}-TO-{end_date}-TRAINING.parquet',
    max_tree_depth=5,
    max_trees=500,
    residual_regularizer_lambda=1,
    split_gain_minimum=0.0,
    learning_rate_eta=0.05,
    minimum_leaf_size=300
  )



if __name__ == "__main__":
  sys.exit(main())
