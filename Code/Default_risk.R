library(gbm)

set.seed(2026)
accounts <- read.csv("~/Documents/AEDS 6300/Project 2/harbor_bank_credit_portfolio.csv")
n <- nrow(accounts)

# ---- Stratified 60/20/20 split ----
accounts$split <- NA_character_
for (g in split(seq_len(n), accounts$default_next_month)) {
  g <- sample(g); k <- length(g)
  accounts$split[g[1:floor(.6 * k)]]                   <- "train"
  accounts$split[g[(floor(.6 * k) + 1):floor(.8 * k)]] <- "valid"
  accounts$split[g[(floor(.8 * k) + 1):k]]             <- "test"
}

# ---- Features ----
st <- paste0("payment_status_m", 1:6)
accounts$max_delay         <- do.call(pmax, accounts[st])
accounts$months_delinquent <- rowSums(accounts[st] >= 1)
accounts$util_m1           <- accounts$bill_amount_m1 / accounts$credit_limit
accounts$pay_ratio_m1      <- accounts$payment_amount_m1 / pmax(accounts$bill_amount_m1, 1)
accounts$bill_trend        <- (accounts$bill_amount_m1 - accounts$bill_amount_m6) / accounts$credit_limit

predictors <- c("credit_limit", st, "max_delay", "months_delinquent",
                "util_m1", "pay_ratio_m1", "bill_trend")
keep  <- c(predictors, "default_next_month")
train <- accounts[accounts$split == "train", keep]
valid <- accounts[accounts$split == "valid", keep]
test  <- accounts[accounts$split == "test",  keep]

# ---- Model A: logistic regression (preprocessing learned on training only) ----
lo <- sapply(train[predictors], quantile, probs = 0.01, names = FALSE)
hi <- sapply(train[predictors], quantile, probs = 0.99, names = FALSE)
wins <- function(d) { for (v in predictors) d[[v]] <- pmin(pmax(d[[v]], lo[v]), hi[v]); d }
tr_w <- wins(train)
mu   <- sapply(tr_w[predictors], mean)
sdv  <- sapply(tr_w[predictors], sd)
prep <- function(d) { d <- wins(d)
for (v in predictors) d[[v]] <- (d[[v]] - mu[v]) / sdv[v]; d }

fit_lr <- glm(default_next_month ~ ., data = prep(train), family = binomial)
summary(fit_lr)

# ---- Model B: gradient boosting, tuned by 5-fold CV on the training set ----
K <- 5
max_trees <- 2000
grid <- expand.grid(depth = c(1, 2, 3, 5), shrinkage = c(0.02, 0.05))
grid$best_trees <- NA; grid$cv_loss <- NA
fits <- vector("list", nrow(grid))
for (i in seq_len(nrow(grid))) {
  set.seed(2026)
  f <- gbm(default_next_month ~ ., data = train, distribution = "bernoulli",
           n.trees = max_trees, interaction.depth = grid$depth[i],
           shrinkage = grid$shrinkage[i], n.minobsinnode = 20, bag.fraction = 0.7,
           cv.folds = K, verbose = FALSE)
  grid$best_trees[i] <- which.min(f$cv.error)
  grid$cv_loss[i]    <- min(f$cv.error)
  fits[[i]] <- f
}
print(grid[order(grid$cv_loss), ], row.names = FALSE)

ib     <- which.min(grid$cv_loss)
best   <- grid[ib, ]
fit_gb <- fits[[ib]]
summary(fit_gb, n.trees = best$best_trees, plotit = FALSE)   # variable importance

# ============================================================
# Out-of-sample evaluation + interpretation
# ============================================================
# ---- Helper metrics ----
logloss <- function(y, p) { p <- pmin(pmax(p, 1e-6), 1 - 1e-6)
-mean(y * log(p) + (1 - y) * log(1 - p)) }
auc <- function(y, s) { r <- rank(s); n1 <- sum(y == 1); n0 <- sum(y == 0)
(sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }

# ---- Predicted probabilities ----
nt <- best$best_trees
p_lr <- list(valid = predict(fit_lr, prep(valid), type = "response"),
             test  = predict(fit_lr, prep(test),  type = "response"))
p_gb <- list(valid = predict(fit_gb, valid, n.trees = nt, type = "response"),
             test  = predict(fit_gb, test,  n.trees = nt, type = "response"))

# ---- Performance measures ----
#  AUC                 ranking quality
#  Log loss / Brier    quality of the predicted probabilities
#  Calibration slope   are probabilities the right size? (ideal = 1)
evaluate <- function(y, p) {
  lp <- qlogis(pmin(pmax(p, 1e-6), 1 - 1e-6))
  c(AUC = auc(y, p), LogLoss = logloss(y, p), Brier = mean((p - y)^2),
    CalSlope = unname(coef(glm(y ~ lp, family = binomial))[2]))
}
mk <- function(model, set, y, p) data.frame(Model = model, Set = set, t(evaluate(y, p)))
res <- rbind(mk("Logistic regression", "Validation", valid$default_next_month, p_lr$valid),
             mk("Gradient boosting",   "Validation", valid$default_next_month, p_gb$valid),
             mk("Logistic regression", "Test",       test$default_next_month,  p_lr$test),
             mk("Gradient boosting",   "Test",       test$default_next_month,  p_gb$test))
print(res, digits = 3, row.names = FALSE)

# ---- Uncertainty: bootstrap the TEST-set difference between models ----
# Positive = boosting better. If the interval includes 0, the gap is within noise.
set.seed(2026)
yt <- test$default_next_month
d  <- t(replicate(1000, { i <- sample(length(yt), replace = TRUE)
c(AUC_gain     = auc(yt[i], p_gb$test[i]) - auc(yt[i], p_lr$test[i]),
  LogLoss_gain = logloss(yt[i], p_lr$test[i]) - logloss(yt[i], p_gb$test[i])) }))
boot <- rbind(estimate = colMeans(d), apply(d, 2, quantile, c(.025, .975)))
cat("\nBoosting minus logistic, test set (bootstrap 95% interval):\n")
print(round(boot, 4))

# ---- Like-for-like review comparison ----
# Baseline: review accounts with payment_status_m1 >= 1.
# Models: review the same NUMBER of accounts (the ones with the highest predicted risk).
review_stats <- function(y, sel) {
  r <- sum(sel); tp <- sum(y[sel])
  c(Reviewed = r, Caught = tp, Precision = tp / r, Recall = tp / sum(y))
}
rows <- list()
for (set in c("valid", "test")) {
  dd <- get(set); yy <- dd$default_next_month
  N  <- sum(dd$payment_status_m1 >= 1)
  top_n <- function(p) rank(-p, ties.method = "first") <= N
  rows[[length(rows) + 1]] <- data.frame(Set = set, Rule = "Baseline (status >= 1)",
                                         t(review_stats(yy, dd$payment_status_m1 >= 1)))
  rows[[length(rows) + 1]] <- data.frame(Set = set, Rule = "Logistic regression",
                                         t(review_stats(yy, top_n(p_lr[[set]]))))
  rows[[length(rows) + 1]] <- data.frame(Set = set, Rule = "Gradient boosting",
                                         t(review_stats(yy, top_n(p_gb[[set]]))))
}
print(do.call(rbind, rows), digits = 3, row.names = FALSE)

# ============================================================
# What did the models learn?  (computed on the VALIDATION set)
# ============================================================
pred_gb <- function(d) predict(fit_gb, d, n.trees = nt, type = "response")
pred_lr <- function(d) predict(fit_lr, prep(d), type = "response")
y <- valid$default_next_month

# ---- Method 1: Permutation importance (drop in AUC when a variable is shuffled) ----
perm_importance <- function(pred_fun, reps = 20) {
  base <- auc(y, pred_fun(valid))
  set.seed(2026)
  sapply(predictors, function(v)
    mean(replicate(reps, { d <- valid; d[[v]] <- sample(d[[v]]); base - auc(y, pred_fun(d)) })))
}
imp_tab <- data.frame(variable = predictors,
                      gbm      = perm_importance(pred_gb),
                      logistic = perm_importance(pred_lr))
imp_tab <- imp_tab[order(-imp_tab$gbm), ]
print(imp_tab, digits = 3, row.names = FALSE)

# ---- Method 2: Partial dependence (function used for the figure below) ----
pd <- function(pred_fun, v, grid) sapply(grid, function(x) { d <- valid; d[[v]] <- x; mean(pred_fun(d)) })
top4 <- imp_tab$variable[1:4]

# ============================================================
# Blog outputs: one results table + three figures
# ============================================================
blue <- "#0072B2"; orange <- "#D55E00"   # boosting = blue, logistic = orange

# ---- Table 1: test-set results ----
tt <- res[res$Set == "Test", ]
rv <- do.call(rbind, rows); rv <- rv[rv$Set == "test", ]
results_table <- data.frame(
  Model    = c("Baseline (status >= 1)", tt$Model),
  AUC      = c(auc(yt, test$payment_status_m1), tt$AUC),     # baseline scored by latest status
  LogLoss  = c(NA, tt$LogLoss),
  Brier    = c(NA, tt$Brier),
  CalSlope = c(NA, tt$CalSlope))
idx <- match(results_table$Model, rv$Rule)
results_table$Reviewed  <- rv$Reviewed[idx]
results_table$Caught    <- rv$Caught[idx]
results_table$Precision <- rv$Precision[idx]
results_table$Recall    <- rv$Recall[idx]
write.csv(results_table, "results_table.csv", row.names = FALSE)

# ---- Display version ----
num <- function(x, d = 3) ifelse(is.na(x), "—", formatC(x, format = "f", digits = d))
pct <- function(x) sprintf("%.1f%%", 100 * x)
results_display <- data.frame(
  Model               = sub(">=", "≥", results_table$Model),
  AUC                 = num(results_table$AUC),
  `Log loss`          = num(results_table$LogLoss),
  `Brier score`       = num(results_table$Brier),
  `Calibration slope` = num(results_table$CalSlope),
  `Accounts reviewed` = format(results_table$Reviewed, big.mark = ","),
  `Defaulters caught` = results_table$Caught,
  Precision           = pct(results_table$Precision),
  Recall              = pct(results_table$Recall),
  check.names = FALSE)

# ---- Save the table as a PNG ----
save_table_png <- function(df, file, cex = 0.85, pad = 0.2, row_h = 0.3, hdr_h = 0.55) {
  m   <- sapply(df, function(x) trimws(as.character(x)))
  m   <- gsub("\u2014", "-", gsub("\u2265", ">=", m))   # plain symbols for safe rendering
  hdr <- gsub(" ", "\n", names(df))                     # two-line column headers
  # measure column widths (in inches) on the same kind of device used for the output
  tmp <- tempfile(fileext = ".png")
  png(tmp, width = 5, height = 5, units = "in", res = 200)
  par(mar = c(0, 0, 0, 0)); plot.new()
  w <- sapply(seq_along(hdr), function(j)
    max(strwidth(hdr[j], units = "inches", cex = cex, font = 2),
        strwidth(m[, j], units = "inches", cex = cex)))
  dev.off(); unlink(tmp)
  cw  <- w + pad
  W   <- sum(cw) + 0.4
  H   <- hdr_h + nrow(m) * row_h + 0.4
  x0  <- 0.2 + c(0, cumsum(cw))[seq_along(cw)]
  top <- H - 0.2
  png(file, width = W, height = H, units = "in", res = 200, bg = "white")
  par(mar = c(0, 0, 0, 0), xaxs = "i", yaxs = "i")
  plot.new(); plot.window(xlim = c(0, W), ylim = c(0, H))
  xl <- function(j) if (j == 1) x0[j] + pad / 2 else x0[j] + cw[j] - pad / 2
  al <- function(j) if (j == 1) 0 else 1                # first column left, others right
  for (j in seq_along(cw)) {
    text(xl(j), top - hdr_h / 2, hdr[j], adj = c(al(j), 0.5), font = 2, cex = cex)
    for (i in seq_len(nrow(m)))
      text(xl(j), top - hdr_h - (i - 0.5) * row_h, m[i, j], adj = c(al(j), 0.5), cex = cex)
  }
  segments(0.2, top, W - 0.2, top, lwd = 1.5)                                   # top rule
  segments(0.2, top - hdr_h, W - 0.2, top - hdr_h, lwd = 0.8)                   # under header
  segments(0.2, top - hdr_h - nrow(m) * row_h, W - 0.2,
           top - hdr_h - nrow(m) * row_h, lwd = 1.5)                            # bottom rule
  dev.off()
}
save_table_png(results_display, "results_table.png")

# ---- Figure 1: permutation importance, both models side by side (top 8) ----
top8 <- head(imp_tab, 8)
m <- t(as.matrix(top8[, c("gbm", "logistic")]))
m <- m[, ncol(m):1]                                   # largest at the top
png("fig_blog_importance.png", width = 6, height = 4.5, units = "in", res = 200)
par(mar = c(4.2, 9, 2.5, 1))
barplot(m, beside = TRUE, horiz = TRUE, names.arg = rev(top8$variable), las = 1,
        cex.names = 0.8, col = c(blue, orange),
        xlab = "Drop in AUC when the variable is shuffled",
        main = "What drives each model?")
legend("bottomright", c("Gradient boosting", "Logistic regression"),
       fill = c(blue, orange), bty = "n", cex = 0.8)
dev.off()

# ---- Figure 2: partial dependence, top 2 variables ----
png("fig_blog_partial_dependance.png", width = 6, height = 4.5, units = "in", res = 200)
par(mfrow = c(1, 2), mar = c(4.2, 4.2, 2.5, 1))
for (v in top4[1:2]) {
  u  <- sort(unique(valid[[v]]))                      # whole-number variables use their actual values
  g  <- if (length(u) < 10) u else
    unique(quantile(valid[[v]], seq(0.02, 0.98, length.out = 25), names = FALSE))
  pg <- pd(pred_gb, v, g); pl <- pd(pred_lr, v, g)
  ty <- ifelse(length(g) < 10, "b", "l")              # points for discrete variables
  plot(g, pg, type = ty, pch = 19, lwd = 2, col = blue, ylim = range(c(pg, pl)),
       xlab = v, ylab = "Avg. predicted default probability", main = v)
  lines(g, pl, type = ty, pch = 19, lwd = 2, lty = 2, col = orange)
  if (v == top4[1]) legend("topleft", c("Gradient boosting", "Logistic regression"),
                           col = c(blue, orange), lty = c(1, 2), lwd = 2, bty = "n", cex = 0.8)
}
dev.off()

# ---- Figure 3: defaults caught as the review volume grows (test set) ----
# Accounts are ranked from riskiest to safest by each method.
# Baseline ranking: latest payment status, then months delinquent (extra ties by row order).
gains_curve <- function(y, ord) data.frame(share  = seq_along(y) / length(y),
                                           caught = cumsum(y[ord]) / sum(y))
g_base <- gains_curve(yt, order(-test$payment_status_m1, -test$months_delinquent))
g_lr   <- gains_curve(yt, order(-p_lr$test))
g_gb   <- gains_curve(yt, order(-p_gb$test))
n_share <- sum(test$payment_status_m1 >= 1) / nrow(test)    # review volume used in the table

png("fig_blog_gains.png", width = 6, height = 4.5, units = "in", res = 200)
par(mar = c(4.2, 4.2, 2.5, 1))
plot(c(0, 0.7), c(0, 1), type = "n", xlab = "Share of accounts reviewed",
     ylab = "Share of defaulters caught", main = "Defaults caught vs. review volume (test set)")
abline(0, 1, lty = 3, col = "grey50")                        # reviewing at random
abline(v = n_share, lty = 3, col = "grey70")                 # volume used in the results table
lines(g_base$share, g_base$caught, lwd = 2, col = "black")
lines(g_lr$share,   g_lr$caught,   lwd = 2, lty = 2, col = orange)
lines(g_gb$share,   g_gb$caught,   lwd = 2, col = blue)
legend("bottomright", c("Gradient boosting", "Logistic regression", "Baseline rule", "Random review"),
       col = c(blue, orange, "black", "grey50"), lty = c(1, 2, 1, 3), lwd = c(2, 2, 2, 1),
       bty = "n", cex = 0.8)
dev.off()

# ---- Same information as numbers: share of defaulters caught at several volumes ----
vols   <- c(0.05, 0.10, 0.20, 0.30, 0.40, n_share)
at_vol <- function(gc, s) gc$caught[ceiling(s * nrow(gc))]
gain_tab <- data.frame(Volume   = round(vols, 3),
                       Baseline = sapply(vols, function(s) at_vol(g_base, s)),
                       Logistic = sapply(vols, function(s) at_vol(g_lr,   s)),
                       Boosting = sapply(vols, function(s) at_vol(g_gb,   s)))
print(round(gain_tab, 3), row.names = FALSE)