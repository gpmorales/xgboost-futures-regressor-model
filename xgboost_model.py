"""
  ========= XGBoost ML Model =========

  Recall how the Random Forest ensemble works. It's a collection of Decision Trees that are independently trained on
  a series of bootstrapped datasets (rows sampled with replacement), with a random subset of the features considered
  at each split. For classification, we provide a new data input, x_new, provide it to each DT and then assign the
  majority output as the classification of x_new. For regression, we simply average the values of each DT.

  Now, instead of training trees independently, XGBoost builds one tree at a time. After each tree it recomputes the
  residual [res_i = y_i - pred_i], the gap between the running prediction and the truth. That residual is the error of
  the model so far, and it becomes the training target of the next tree.

  ==== Training XGBoost Trees ====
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

  *** pred(x_new) = BASE_SCORE + tree_1(x_new) + tree_2(x_new) + tree_3(x_new) + ... + tree_k(x_new)

  *** BASE_SCORE is the prediction before any tree exists. For regression, it is the mean of y over the training set.

  Now instead of maximizing the I.G in splits, our job is to find splits in our features that group similar residuals
  together.

  ** residual_i = y_i - pred_i (where y is the actual output)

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

  EXAMPLE:
  One row with the true return y = 0.0012:

                          pred      residual (y - pred)
  BASE_SCORE = 0.0002   0.0002        0.0010   <- owed
  tree1 gives +0.0006   0.0008        0.0004   <- still owed
  tree2 gives +0.0003   0.0011        0.0001   <- still owed
  tree3 gives +0.0001   0.0012        0.0000   <- paid

  ==== Building the Tree ====
  The same process used for classic DTs. Start with the root node. Try every
  input feature X_i which leads to the maximal residual gain. Split the dataset by X_i and greedily find the input
  feature to split on.

"""
