# Squint Quiz Answers

## Logistic Regression

1. `df.dropna(inplace=True)` — what happens to the row count here? What's one downside of just deleting rows instead of filling in a guess?
   Row count shrinks (any row with a missing value is dropped). Downside: you lose data/signal, and if missingness isn't random you can bias the dataset.

2. `pd.get_dummies(df, columns=['island', 'sex'])` — how many columns does the `sex` column turn into, and why does a model need numbers instead of the words "MALE" / "FEMALE"?
   Two columns (`sex_FEMALE`, `sex_MALE`). Models do math on inputs; they can't do arithmetic on strings, so categories get encoded as 0/1 numbers.

3. Find the line where `species` — the thing we're predicting — is removed from the feature matrix. What would happen if you accidentally left it in?
   `X = df.drop('species', axis=1)`. If left in, the model could just "cheat" off the label itself — near-perfect training accuracy, useless on new data.

4. `train_test_split(..., shuffle=True)` has no `random_state`. Why would that matter if you wanted to fairly compare this model's accuracy against another one, like SVM?
   Without a fixed `random_state`, each run gets a different random split, so two models being compared aren't even tested on the same data — differences could be split luck, not model quality.

5. Somewhere in the output there's a warning about the solver "failing to converge." What is it telling you, and what's one fix it suggests?
   It means the optimizer hit `max_iter` before the solution stabilized. Fixes it suggests: raise `max_iter`, or scale the features.

6. `LogisticRegression` computes a probability internally before it ever reports a class label. Where in this notebook do you only ever see the final label, never the probability?
   `model.predict(X_test)` — it returns hard class labels; the underlying probabilities (what `predict_proba` would show) are never printed.

7. Compare `precision` and `recall` in the classification report. If misidentifying a penguin species mattered for a real conservation decision, which of the two would you want to protect more?
   Recall — you'd rather not miss/misclassify a true case of a species (false negatives) even at the cost of some false alarms.

## SVM

1. This notebook has a `StandardScaler` step that Logistic Regression's notebook doesn't bother with. What is it about how SVM measures "distance" to the margin that makes feature scale matter so much?
   SVM's margin is a geometric distance calculation; features with larger raw ranges (like `body_mass_g`) would dominate that distance and drown out smaller-scale features unless everything is on the same scale.

2. Find where `scaler.fit(...)` is called, and find where `train_test_split` happens. Which one comes first in the notebook — and should it?
   `scaler.fit` runs before the split, on the whole dataframe. It shouldn't — that lets test-set statistics leak into the scaling, which is a form of data leakage.

3. `pd.get_dummies(df, columns=['island', 'sex'])` turns the `island` column into several 0/1 columns. How many, and why can't `SVC` just use the text "Biscoe" / "Dream" / "Torgersen" directly?
   Three columns (`island_Biscoe`, `island_Dream`, `island_Torgersen`). SVC needs numeric input to compute distances/margins; it has no built-in notion of string categories.

4. Find the line that separates the *answer* (`species`) from everything else the model is allowed to see. What would `model.fit()` do if that line were deleted?
   `y = df['species']` (with `X = scaled_df` holding everything else). Without that separation, the label would be mixed into the features and the model would effectively cheat.

5. `train_test_split(..., shuffle=True)` has no `random_state`. If you re-run this notebook top to bottom twice, will you get the exact same accuracy both times?
   No — the split changes each run, so accuracy can shift slightly (or a lot, on a small dataset) between runs.

6. `SVC()` is created with no arguments. Which kernel is it using by default, and what does that imply about the shape of the decision boundary it's allowed to draw?
   The default kernel is `rbf`, which allows curved/non-linear decision boundaries, not just straight lines.

7. The accuracy you're about to see is very high, on a fairly small test set. Is that a reason to trust the model more, or a reason to be a little suspicious?
   Be suspicious — a small test set (~100 rows) makes near-perfect accuracy easy to hit by chance or because the dataset is easy, and it doesn't prove the model generalizes.
