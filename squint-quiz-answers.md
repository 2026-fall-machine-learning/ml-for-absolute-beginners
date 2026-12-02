# Squint Quiz Answers

## Logistic Regression

1. `df.dropna(inplace=True)` — what happens to the row count here, and why do we do this before training a model?
   Row count shrinks (rows with a missing value are dropped). Most models can't handle `NaN` values, so they need to go before training.

2. `pd.get_dummies(df, columns=['island', 'sex'])` turns words like "MALE" / "FEMALE" into 0s and 1s. Why does a model need that?
   Models do math on their inputs; they can't do arithmetic on text, so categories get encoded as numbers (one-hot columns) instead.

3. Find the line where `species` — the thing we're predicting — is removed from the feature matrix. Why does it have to come out before training?
   `X = df.drop('species', axis=1)`. If the answer stayed in the features, the model could "cheat" off the label instead of learning to predict it.

4. Scroll down to the confusion matrix. The diagonal numbers are correct predictions for each species. Pick one off-diagonal number — did the model predict the wrong species for a penguin (false positive for that species), or miss one it should've caught (false negative)?
   Either answer is fine as long as it's justified: an off-diagonal count in a species' *column* is a false positive for that species (predicted it, wasn't it); an off-diagonal count in a species' *row* is a false negative (was that species, model said something else).

5. Somewhere in the output there's a warning about the solver "failing to converge." In one sentence, what is that warning telling you?
   The optimizer ran out of iterations before settling on a final answer — it didn't fully finish learning.

## SVM

1. This notebook scales the features with `StandardScaler`. In one sentence, why does SVM care about feature scale more than some other models?
   SVM's margin is based on distance between points, so a feature with a much bigger numeric range (like `body_mass_g`) would unfairly dominate that distance unless everything is on the same scale.

2. `pd.get_dummies(df, columns=['island', 'sex'])` — how many 0/1 columns does `island` turn into?
   Three (`island_Biscoe`, `island_Dream`, `island_Torgersen`).

3. Find the line that separates the *answer* (`species`) from everything else the model is allowed to see. Why does it have to come out before training?
   `y = df['species']` (with `X = scaled_df` holding everything else). If the answer stayed mixed into the features, the model could cheat instead of learning.

4. Scroll down to the confusion matrix. The diagonal numbers are correct predictions for each species. Pick one off-diagonal number — did the model predict the wrong species for a penguin (false positive for that species), or miss one it should've caught (false negative)?
   Same idea as logreg: a column-wise off-diagonal count is a false positive for that species; a row-wise one is a false negative.

5. `SVC()` is created with no arguments. What kernel does it default to, and what does that let the decision boundary do?
   Defaults to `rbf`, which lets the decision boundary curve instead of only drawing straight lines.
