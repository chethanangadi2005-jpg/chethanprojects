library(tidyverse)

# ============================================================
# IMDB Top 1000 Movies - Linear Regression Analysis
# Adapted from movie_training.csv script to top_1000.txt
# ============================================================

setwd("C:/Users/chethan/.gemini/antigravity-ide/scratch/imdb_analysis")

# ---------- Load Data ----------
movie_data <- read_csv("C:/Users/chethan/Downloads/top_1000.txt")

cat("\n===== RAW DATA SUMMARY =====\n")
print(summary(movie_data))
cat("\nColumn names:\n")
print(colnames(movie_data))
cat("\nDimensions:\n")
print(dim(movie_data))

# ============================================================
# DATA CLEANING
# Column mapping from original script -> top_1000.txt:
#   gross        -> Gross
#   title_year   -> Released_Year
#   budget       -> (not in dataset; Meta_score used as proxy numeric feature)
#   IMDB_score   -> IMDB_Rating
#   genres       -> Genre
#   duration     -> Runtime  (stored as "142 min" - need to parse)
#   content_rating -> Certificate
#   movie_title  -> Series_Title
# ============================================================

data_clean <- movie_data %>%
  # Select & rename to align with original script's variable names
  select(
    movie_title    = Series_Title,
    title_year     = Released_Year,
    IMDB_score     = IMDB_Rating,
    genres         = Genre,
    duration_raw   = Runtime,
    content_rating = Certificate,
    gross_raw      = Gross,
    meta_score     = Meta_score,
    no_of_votes    = No_of_Votes
  ) %>%

  # --- Parse numeric fields ---
  mutate(
    duration   = as.numeric(str_extract(duration_raw, "\\d+")),
    gross      = as.numeric(str_remove_all(gross_raw, ",")) / 1e6,
    title_year = suppressWarnings(as.numeric(title_year)),
    budget     = suppressWarnings(as.numeric(meta_score))
  ) %>%

  # --- Filter: keep only rows with a valid IMDB score ---
  filter(!is.na(IMDB_score)) %>%

  # --- Impute missing values with column mean ---
  mutate(
    gross      = ifelse(is.na(gross),      mean(gross,      na.rm = TRUE), gross),
    budget     = ifelse(is.na(budget),     mean(budget,     na.rm = TRUE), budget),
    duration   = ifelse(is.na(duration),   mean(duration,   na.rm = TRUE), duration),
    title_year = ifelse(is.na(title_year), median(title_year, na.rm = TRUE), title_year)
  ) %>%

  # --- Genre: keep only the first genre listed ---
  separate_wider_delim(genres, names = "genre", delim = ",", too_many = "drop") %>%
  mutate(genre = str_trim(genre)) %>%
  group_by(genre) %>%
  mutate(
    n_movies = n(),
    genre    = ifelse(n_movies <= 10, "Other", genre),
    genre    = as.factor(genre)
  ) %>%
  ungroup() %>%

  # --- Content rating / Certificate ---
  group_by(content_rating) %>%
  mutate(
    n_movies = n(),
    rating   = ifelse(n_movies <= 10, "Other", content_rating),
    rating   = ifelse(rating %in% c("Not Rated", "Unrated", "Passed", "Approved",
                                    "TV-PG", "TV-14", "TV-MA", "GP", "X"), "Other", rating),
    rating   = ifelse(is.na(rating), "Other", rating),
    rating   = as.factor(rating)
  ) %>%
  ungroup() %>%
  select(-content_rating) %>%

  # --- Expensive flag: above avg gross within rating group ---
  group_by(rating) %>%
  mutate(
    avg_gross = mean(gross, na.rm = TRUE),
    expensive = as.factor(ifelse(gross > avg_gross, "YES", "NO"))
  ) %>%
  ungroup() %>%

  # --- Final column selection ---
  select(movie_title, gross, budget, title_year, duration,
         genre, rating, expensive, IMDB_score, no_of_votes)

cat("\n===== CLEANED DATA SUMMARY =====\n")
print(summary(data_clean))
cat("\nGenre distribution:\n")
print(table(data_clean$genre))
cat("\nRating distribution:\n")
print(table(data_clean$rating))

# ============================================================
# LINEAR REGRESSION MODELS
# ============================================================

cat("\n\n===== MODEL 1: Numeric predictors only =====\n")
model1 <- lm(data = data_clean, IMDB_score ~ gross + title_year + budget)
print(summary(model1))

cat("\n===== MODEL 2: + Rating (categorical) =====\n")
model2 <- lm(data = data_clean, IMDB_score ~ gross + title_year + budget + rating)
print(summary(model2))

cat("\n===== MODEL 3: + Interaction gross*rating =====\n")
model3 <- lm(data = data_clean, IMDB_score ~ gross + title_year + budget + rating + gross * rating)
print(summary(model3))

# ============================================================
# SINGLE-ROW PREDICTION
# ============================================================

cat("\n\n===== PREDICTIONS FOR 'I Love Data Mining' =====\n")

dm_movie <- data.frame(gross = 1000, title_year = 2023, budget = 75)
est_IMDB1 <- predict(model1, newdata = dm_movie)
cat(sprintf("Model 1 predicted IMDB score: %.2f\n", est_IMDB1))

dm_movie_2 <- data.frame(gross = 1000, title_year = 2023, budget = 75,
                          rating = factor("A", levels = levels(data_clean$rating)))
est_IMDB2 <- predict(model2, newdata = dm_movie_2)
cat(sprintf("Model 2 predicted IMDB score: %.2f\n", est_IMDB2))

# ============================================================
# TRAIN / VALIDATION SPLIT (70/30)
# ============================================================

set.seed(42)
train_insts <- sample(nrow(data_clean), 0.7 * nrow(data_clean))
data_train  <- data_clean[ train_insts, ]
data_valid  <- data_clean[-train_insts, ]

cat(sprintf("\nTrain rows: %d | Validation rows: %d\n", nrow(data_train), nrow(data_valid)))

model1_tr <- lm(data = data_train, IMDB_score ~ gross + title_year + budget)
model2_tr <- lm(data = data_train, IMDB_score ~ gross + title_year + budget + rating)
model3_tr <- lm(data = data_train, IMDB_score ~ gross + title_year + budget + rating + gross * rating)

# ============================================================
# RMSE & MAE ON VALIDATION SET
# ============================================================

m1_predict <- predict(model1_tr, newdata = data_valid)
m2_predict <- predict(model2_tr, newdata = data_valid)
m3_predict <- predict(model3_tr, newdata = data_valid)

m1_RMSE <- sqrt(mean((m1_predict - data_valid$IMDB_score)^2, na.rm = TRUE))
m2_RMSE <- sqrt(mean((m2_predict - data_valid$IMDB_score)^2, na.rm = TRUE))
m3_RMSE <- sqrt(mean((m3_predict - data_valid$IMDB_score)^2, na.rm = TRUE))

m1_MAE  <- mean(abs(m1_predict - data_valid$IMDB_score), na.rm = TRUE)
m2_MAE  <- mean(abs(m2_predict - data_valid$IMDB_score), na.rm = TRUE)
m3_MAE  <- mean(abs(m3_predict - data_valid$IMDB_score), na.rm = TRUE)

cat("\n===== MODEL COMPARISON ON VALIDATION SET =====\n")
results <- data.frame(
  Model = c("Model 1 (numeric only)",
            "Model 2 (+ rating)",
            "Model 3 (+ gross*rating interaction)"),
  RMSE  = round(c(m1_RMSE, m2_RMSE, m3_RMSE), 4),
  MAE   = round(c(m1_MAE,  m2_MAE,  m3_MAE),  4)
)
print(results)

best_model <- results$Model[which.min(results$RMSE)]
cat(sprintf("\nBest model by RMSE: %s\n", best_model))

# ============================================================
# VISUALIZATIONS (saved as PNG files)
# ============================================================

# 1. Actual vs Predicted - Model 3
png("actual_vs_predicted_model3.png", width = 800, height = 600)
valid_df <- data.frame(
  Actual    = data_valid$IMDB_score,
  Predicted = m3_predict
)
valid_df <- valid_df[complete.cases(valid_df), ]
plot(valid_df$Predicted, valid_df$Actual,
     xlab = "Predicted IMDB Score", ylab = "Actual IMDB Score",
     main = "Model 3: Actual vs Predicted IMDB Scores",
     col  = "#2196F3", pch = 16, cex = 0.8)
abline(0, 1, col = "red", lwd = 2, lty = 2)
legend("topleft", legend = "Perfect Prediction", col = "red", lty = 2, lwd = 2)
dev.off()

# 2. RMSE Comparison Bar Chart
png("rmse_comparison.png", width = 700, height = 500)
barplot(
  results$RMSE,
  names.arg = c("Model 1", "Model 2", "Model 3"),
  col       = c("#EF5350", "#FFA726", "#66BB6A"),
  main      = "RMSE Comparison Across Models",
  ylab      = "RMSE",
  ylim      = c(0, max(results$RMSE) * 1.3),
  border    = NA
)
text(
  x      = c(0.7, 1.9, 3.1),
  y      = results$RMSE + 0.01,
  labels = round(results$RMSE, 4),
  cex    = 1.1, font = 2
)
dev.off()

# 3. IMDB Score Distribution
png("imdb_score_distribution.png", width = 700, height = 500)
hist(data_clean$IMDB_score,
     breaks = 30,
     col    = "#42A5F5",
     border = "white",
     main   = "Distribution of IMDB Scores (Top 1000 Movies)",
     xlab   = "IMDB Score",
     ylab   = "Frequency")
abline(v = mean(data_clean$IMDB_score), col = "red", lwd = 2, lty = 2)
legend("topright",
       legend = paste("Mean =", round(mean(data_clean$IMDB_score), 2)),
       col = "red", lty = 2, lwd = 2)
dev.off()

# 4. Genre vs IMDB Score Boxplot
png("genre_vs_imdb.png", width = 900, height = 600)
par(mar = c(10, 4, 4, 2))
boxplot(IMDB_score ~ genre, data = data_clean,
        las      = 2,
        col      = rainbow(length(levels(data_clean$genre))),
        main     = "IMDB Score by Genre",
        ylab     = "IMDB Score",
        xlab     = "",
        cex.axis = 0.8)
dev.off()

cat("\n===== PLOTS SAVED =====\n")
cat("1. actual_vs_predicted_model3.png\n")
cat("2. rmse_comparison.png\n")
cat("3. imdb_score_distribution.png\n")
cat("4. genre_vs_imdb.png\n")
cat("\nAll plots saved in: C:/Users/chethan/.gemini/antigravity-ide/scratch/imdb_analysis/\n")
