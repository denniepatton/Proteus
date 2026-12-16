# limma_de.R — limma differential expression, called from Python via rpy2.
# Do not run standalone.

run_limma_de <- function(expr_df, groups, contrast = "NEPC-ARPC", weights = NULL, block = NULL,
                         covariates = NULL, treat_lfc = NULL) {
    library(limma)

    expr_matrix <- as.matrix(expr_df)
    weights_matrix <- NULL
    if (!is.null(weights)) {
        weights_matrix <- as.matrix(weights)
        if (!all(dim(weights_matrix) == dim(expr_matrix))) {
            stop("weights matrix dimensions must match expression matrix")
        }
    }
    if (length(groups) != ncol(expr_matrix)) {
        stop("one group label is required per expression column")
    }

    group_factor <- factor(groups, levels = sort(unique(as.character(groups))))
    n_groups <- nlevels(group_factor)

    # Observation-level Proteus precision weights already encode uncertainty
    # differences that track purity / TFx, so the standard fits carry no TFx
    # covariate. `covariates` (samples x numeric columns) is for the paired
    # sensitivity fits that ask what a contrast is once tumor fraction or depth
    # is held equal: with patient blocks a covariate acts through its
    # within-patient difference, and the contrast is the change at no difference.
    if (is.null(block)) {
        design <- model.matrix(~ 0 + group_factor)
    } else {
        # Paired design: one coefficient per group plus one per patient beyond
        # the first, so the group contrast is estimated within patients.
        if (length(block) != ncol(expr_matrix)) {
            stop("one block label is required per expression column")
        }
        block_factor <- factor(block)
        design <- model.matrix(~ 0 + group_factor + block_factor)
        if (qr(design)$rank < ncol(design)) {
            stop("patient-blocked design is not full rank")
        }
        # makeContrasts needs syntactically valid names; patient identifiers are not.
        colnames(design)[-seq_len(n_groups)] <- paste0("block", seq_len(ncol(design) - n_groups))
    }
    colnames(design)[seq_len(n_groups)] <- levels(group_factor)
    covariate_names <- character(0)
    if (!is.null(covariates)) {
        covariate_matrix <- as.matrix(covariates)
        if (nrow(covariate_matrix) != ncol(expr_matrix) || !is.numeric(covariate_matrix) || any(!is.finite(covariate_matrix))) {
            stop("covariates need one finite numeric row per expression column")
        }
        covariate_names <- colnames(covariate_matrix)
        design <- cbind(design, covariate_matrix)
        if (qr(design)$rank < ncol(design)) {
            stop("design with covariates is not full rank")
        }
    }

    fit <- limma::lmFit(expr_matrix, design, weights = weights_matrix)

    cmat <- limma::makeContrasts(contrasts = contrast, levels = design)
    fit2 <- limma::contrasts.fit(fit, cmat)
    # limma-trend with robust empirical Bayes; the weighted lmFit front-end is
    # kept and neither voom() nor treat() is invoked.
    if (is.null(treat_lfc)) {
        fit2 <- limma::eBayes(fit2, trend = TRUE, robust = TRUE)
        results <- limma::topTable(
            fit2,
            coef = colnames(cmat)[1],
            number = Inf,
            adjust.method = "BH",
            sort.by = "none"
        )
    } else {
        # TREAT tests |log2FC| > treat_lfc itself, in place of filtering on the estimated fold change afterwards.
        fit2 <- limma::treat(fit2, lfc = treat_lfc, trend = TRUE, robust = TRUE)
        results <- limma::topTreat(
            fit2,
            coef = colnames(cmat)[1],
            number = Inf,
            adjust.method = "BH",
            sort.by = "none"
        )
    }
    se <- fit2$stdev.unscaled[, 1] * sqrt(fit2$s2.post)
    results$standard_error <- se[rownames(results)]
    results$df_total <- fit2$df.total[rownames(results)]
    # Residual degrees of freedom show which design was fitted: 2K - 2 for K
    # unpaired pairs of samples, K - 1 once the K patients are blocked.
    results$df_residual <- fit$df.residual
    if (length(covariate_names) > 0) {
        covariate_fit <- limma::eBayes(fit, trend = TRUE, robust = TRUE)
        for (name in covariate_names) {
            results[[paste0("coef_", name)]] <- covariate_fit$coefficients[rownames(results), name]
            results[[paste0("t_", name)]] <- covariate_fit$t[rownames(results), name]
            results[[paste0("P.Value_", name)]] <- covariate_fit$p.value[rownames(results), name]
        }
    }
    results
}
