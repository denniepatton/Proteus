# limma_de.R — limma differential expression, called from Python via rpy2.
# Do not run standalone.

run_limma_de <- function(expr_df, groups, contrast = "NEPC-ARPC", weights = NULL, block = NULL,
                         covariates = NULL, treat_lfc = NULL, repeated_patient = NULL) {
    library(limma)

    expr_matrix <- as.matrix(expr_df)
    weights_matrix <- NULL
    if (!is.null(weights)) {
        weights_matrix <- as.matrix(weights)
        if (!identical(dimnames(weights_matrix), dimnames(expr_matrix))) {
            stop("weights must match expression genes and samples in order")
        }
    }
    if (length(groups) != ncol(expr_matrix)) {
        stop("one group label is required per expression column")
    }

    # "A-B": B is the reference level, so the group coefficient is the effect A - B itself.
    # It is tested directly; a contrast of two group means would give an approximate
    # standard error when observation weights make the design non-orthogonal per gene.
    levels_of_contrast <- strsplit(contrast, "-", fixed = TRUE)[[1]]
    if (length(levels_of_contrast) != 2 || !setequal(unique(as.character(groups)), levels_of_contrast)) {
        stop("contrast must be 'A-B' and the samples must belong to exactly those two groups")
    }
    group_factor <- factor(groups, levels = rev(levels_of_contrast))
    effect <- "effect"

    # Only the within-patient visit comparison uses patient fixed effects.
    if (is.null(block)) {
        design <- model.matrix(~ group_factor)
    } else {
        # Paired design: an intercept, the effect and one coefficient per patient
        # beyond the first, so the effect is estimated within patients.
        if (length(block) != ncol(expr_matrix)) {
            stop("one block label is required per expression column")
        }
        design <- model.matrix(~ group_factor + factor(block))
    }
    colnames(design)[2] <- effect
    covariate_names <- character(0)
    if (!is.null(covariates)) {
        covariate_matrix <- as.matrix(covariates)
        if (!identical(rownames(covariate_matrix), colnames(expr_matrix)) || !is.numeric(covariate_matrix) || any(!is.finite(covariate_matrix))) {
            stop("covariates need one finite numeric row per expression column")
        }
        covariate_names <- colnames(covariate_matrix)
        design <- cbind(design, covariate_matrix)
    }
    if (qr(design)$rank < ncol(design)) {
        stop("design is not full rank")
    }

    if (is.null(repeated_patient)) {
        fit <- limma::lmFit(expr_matrix, design, weights = weights_matrix)
    } else {
        if (!is.null(block) || is.null(weights_matrix) || length(repeated_patient) != ncol(expr_matrix)) {
            stop("Repeated measures require one patient per sample, precision weights and no patient fixed effects")
        }
        consensus <- limma::duplicateCorrelation(expr_matrix, design, block = repeated_patient,
                                                 weights = weights_matrix)$consensus.correlation
        if (!is.finite(consensus)) stop("Nonfinite within-patient consensus correlation")
        fit <- limma::lmFit(expr_matrix, design, weights = weights_matrix,
                            block = repeated_patient, correlation = consensus)
    }
    # limma-trend with robust empirical Bayes; the weighted lmFit front-end is kept and voom() is not invoked.
    if (is.null(treat_lfc)) {
        tested <- limma::eBayes(fit, trend = TRUE, robust = TRUE)
        results <- limma::topTable(tested, coef = effect, number = Inf, adjust.method = "BH", sort.by = "none")
    } else {
        # TREAT tests |log2FC| > treat_lfc itself, in place of filtering on the estimated fold change afterwards.
        tested <- limma::treat(fit, lfc = treat_lfc, trend = TRUE, robust = TRUE)
        results <- limma::topTreat(tested, coef = effect, number = Inf, adjust.method = "BH", sort.by = "none")
    }
    # topTable keeps the gene order with sort.by = "none"; every per-gene vector below is in that order.
    genes <- rownames(expr_matrix)
    if (!identical(rownames(results), genes) || !identical(rownames(tested$coefficients), genes)) {
        stop("limma results are not in the order of the expression matrix")
    }
    results$standard_error <- unname(tested$stdev.unscaled[, effect] * sqrt(tested$s2.post))
    results$df_total <- as.numeric(tested$df.total)
    # Residual degrees of freedom show which design was fitted: samples minus design columns.
    results$df_residual <- as.numeric(fit$df.residual)
    results$design_rank <- qr(design)$rank
    if (!is.null(repeated_patient)) results$consensus_correlation <- consensus
    if (length(covariate_names) > 0) {
        covariate_fit <- limma::eBayes(fit, trend = TRUE, robust = TRUE)
        for (name in covariate_names) {
            results[[paste0("coef_", name)]] <- unname(covariate_fit$coefficients[, name])
            results[[paste0("t_", name)]] <- unname(covariate_fit$t[, name])
            results[[paste0("P.Value_", name)]] <- unname(covariate_fit$p.value[, name])
        }
    }
    results
}
