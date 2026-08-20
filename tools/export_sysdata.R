# Export the model parameters stored in the ds6021b R package's sysdata.rda
# to raw little-endian binary files (bit-exact doubles/ints) plus a JSON
# manifest. Run from anywhere:
#
#   Rscript export_sysdata.R <path/to/ds6021b/R/sysdata.rda> <output_dir>
#
# The companion script build_npz.py packs the output into the .npz file
# shipped inside the Python package.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript export_sysdata.R <sysdata.rda> <output_dir>")
rda_path <- args[1]
out_dir  <- args[2]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

load(rda_path)  # f1_X f1_y f2_trees out2 out3 out3_col_idx out4 out4_col_idx out5

write_dbl <- function(x, name) {
  writeBin(as.double(x), file.path(out_dir, paste0(name, ".f64")),
           size = 8, endian = "little")
}
write_int <- function(x, name) {
  writeBin(as.integer(x), file.path(out_dir, paste0(name, ".i32")),
           size = 4, endian = "little")
}

# f1: training data (matrix written column-major, dims in manifest)
write_dbl(f1_X, "f1_X")
write_dbl(f1_y, "f1_y")

# f2: flatten the 500 preprocessed trees into concatenated arrays + node counts
n_nodes <- vapply(f2_trees, function(t) length(t$terminal), integer(1))
write_int(n_nodes, "f2_n_nodes")
write_int(unlist(lapply(f2_trees, function(t) as.integer(t$terminal))), "f2_terminal")
write_dbl(unlist(lapply(f2_trees, `[[`, "prediction")),  "f2_prediction")
write_dbl(unlist(lapply(f2_trees, `[[`, "split_val")),   "f2_split_val")
write_int(unlist(lapply(f2_trees, `[[`, "split_feat")),  "f2_split_feat")
write_int(unlist(lapply(f2_trees, function(t) as.integer(t$left_child))),  "f2_left_child")
write_int(unlist(lapply(f2_trees, function(t) as.integer(t$right_child))), "f2_right_child")

# f3: spline model
write_dbl(out3$alphas,    "f3_alphas")
write_dbl(out3$beta,      "f3_beta")
write_dbl(out3$yunique,   "f3_yunique")
write_dbl(out3$knots$x1,  "f3_knots_x1")
write_dbl(out3$knots$x2,  "f3_knots_x2")
write_int(out3_col_idx,   "f3_col_idx")

# f4: spline model
write_dbl(out4$intercept, "f4_intercept")
write_dbl(out4$beta,      "f4_beta")
write_dbl(out4$knots$x1,  "f4_knots_x1")
write_dbl(out4$knots$x2,  "f4_knots_x2")
write_int(out4_col_idx,   "f4_col_idx")

# f5: layered model
write_dbl(out5$wts,    "f5_wts")
write_dbl(out5$center, "f5_center")
write_dbl(out5$scale,  "f5_scale")

manifest <- list(
  f1_X_dim    = dim(f1_X),
  f1_X_cols   = colnames(f1_X),
  f2_features = out2$features,
  f5_n_input  = out5$n_input,
  f5_n_hidden = out5$n_hidden,
  f5_cols     = names(out5$center)
)
writeLines(jsonlite::toJSON(manifest, auto_unbox = FALSE),
           file.path(out_dir, "manifest.json"))
cat("exported to", out_dir, "\n")
