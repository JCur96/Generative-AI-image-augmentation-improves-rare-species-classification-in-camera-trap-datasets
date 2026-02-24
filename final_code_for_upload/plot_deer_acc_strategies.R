library(ggplot2)
library(tidyverse)
library(viridis)
library(glue)
# df <- read.csv("../../syntheticImageAugmentation/data/model_output/full_cnn_eval_results.csv")
df <- read.csv("../../syntheticImageAugmentation/data/model_output/merged.csv")
# Choose which metric to plot (edit later)
metric <- "F1"
species <- "Deer"
model_name <- "RN152V2"
df <- df %>% filter(model == model_name)
df <- rename(df, c(F1 = f1, Recall = recall, Precision = precision))
df$species[df$species == "deer"] <- "Deer"
df$species[df$species == "fox"] <- "Fox"
df$eval_run[df$eval_run == "cct_data"] <- "Caltech Camera Traps"
df$eval_run[df$eval_run == "inat"] <- "iNaturalist"
df$eval_run[df$eval_run == "ood_ct_data"] <- "Composite camera trap data"

df$run[df$run == "real_only"] <- "No Augmentation"
df$run[df$run == "real_only_fox"] <- "No Augmentation"
df$run[df$run == "deer_aug_1k"] <- "1k Augmented"
df$run[df$run == "deer_aug_2k"] <- "2k Augmented"
df$run[df$run == "deer_replace_1k"] <- "1k Replaced"
df$run[df$run == "deer_replace_2k"] <- "2k Replaced"

df$run[df$run == "deer_fox_replace_1k"] <- "1k Replaced"
df$run[df$run == "deer_fox_replace_2k"] <- "2k Replaced"
df$run[df$run == "deer_fox_aug_1k"] <- "1k Augmented"
df$run[df$run == "deer_fox_aug_2k"] <- "2k Augmented"
# what should the plots actually look like?
# drop the baseline stuff, it isn't really interesing (though possibly just baseline alone might be useful?)
# drop all but ResNet, should create and merge in iNat and ood_ct eval runs here for other bars (eval is more interesting than model)
# fox ones might be their own thing / a plot with both deer and fox one pane each with treatment for x ticks, eval run for bar colour
# to do all that, need to get iNat and ood_ct eval run csvs made and merged into one with this one
# plus fox scores...

# filter out the baseline results 
df <- df %>% filter(facet != "baseline")
# and remove the 10k aug bits, they dont help the story
df <- df %>% filter(!grepl("_10k$", run))
df <- df %>% filter(!grepl("10k_aug_deer_gpt_removed$", run))


df_2 <- df %>% filter(facet == "cct20_plus_fox")
df <- df %>% filter(facet != "cct20_plus_fox")
df <- df %>% filter(run != "balanced_classes_only_assess_on_ood")



# Optional: set a sensible order for runs (otherwise alphabetical)
# run_levels <- c("baseline","baseline_aug_1k","baseline_aug_2k",
#                 "baseline_aug_10k",
#                 "real_only","deer_aug_1k","deer_replace_1k",
#                 "deer_aug_2k","deer_replace_2k",
#                 "deer_aug_10k","deer_replace_10k",
#                 "deer_fox_replace_1k","deer_fox_replace_2k"
#                 )
# run_levels <- c("real_only","deer_aug_1k","deer_replace_1k",
#                                  "deer_aug_2k","deer_replace_2k",
#                 "deer_fox_replace_1k","deer_fox_replace_2k")
run_levels <- c("No Augmentation", "1k Augmented", "2k Augmented", "1k Replaced", "2k Replaced")

df <- df %>% mutate(run = factor(run, levels = run_levels))
df_long <- df %>%
  pivot_longer(
    cols = c(Recall, Precision, F1),     # add/remove metrics here
    names_to = "metric_name",
    values_to = "value"
  ) %>%
  filter(metric_name == metric,
         model == model_name)          # keep single metric for now
# If you want to facet later, comment out the filter() line.

# Ensure run is treated as discrete
df_long <- df_long %>% mutate(run = as.factor(run))
df_long
# ---- publication theme ----
theme_pub <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(
      panel.grid.major.x = element_blank(),
      panel.grid.minor = element_blank(),
      axis.title = element_text(face = "bold"),
      axis.text.x = element_text(angle = 45, hjust = 1),
      legend.position = "top",
      legend.title = element_text(face = "bold"),
      strip.text = element_text(face = "bold"),
      plot.title = element_text(face = "bold"),
      plot.margin = margin(8, 10, 8, 10)
    )
}
plot_facet_bar_chart <- function(df_long, metric, species) {
  # ---- bar chart ----
  p <- ggplot(df_long, aes(x = run, y = value, fill = eval_run)) +
    geom_col(
      position = position_dodge(width = 0.8),
      width = 0.7,
      colour = "black",
      linewidth = 0.2
    ) +
    scale_y_continuous(
      limits = c(0, 1),
      expand = expansion(mult = c(0, 0.05))
    ) +
    scale_fill_viridis_d(option = "D", end = 0.85) +
    labs(
      x = "Augmentation Strategy",
      y = metric,
      fill = "Evaluation Data",
     # title = glue("{species} {metric} using augmentation or replacement") # edit this
     title = glue("Per Class {metric} Achieved Using Synthetic Data Augmentation or Replacement") # edit this
    ) +   
    # ---- FACETING (turn this on later) ----
    # facet_wrap(~ facet, ncol = 3, scales = "free_x") +
    facet_wrap(~ species, ncol = 2, scales = "free_x") +
    theme_pub() 
  return(p)
}

p <- plot_facet_bar_chart(df_long, metric, species)
p

species <- c("Deer", "Fox")
df_2 <- df_2 %>% mutate(run = factor(run, levels = run_levels))
df2_long <- df_2 %>%
  pivot_longer(
    cols = c(Recall, Precision, F1),     # add/remove metrics here
    names_to = "metric_name",
    values_to = "value"
  ) %>%
  filter(metric_name == metric,
         model == model_name) 
p2 <- plot_facet_bar_chart(df2_long, metric, species)
p2
# ---- saving (publication quality) ----
# Use PDF for vector output (best for papers); PNG for raster
ggsave("../../syntheticImageAugmentation/data/model_output/performance_by_run.pdf", p, width = 180, height = 110, units = "mm", dpi = 300)
ggsave("../../syntheticImageAugmentation/data/model_output/fox_deer_performance_by_run.pdf", p2, width = 180, height = 110, units = "mm", dpi = 300)
# ggsave("performance_by_run.png", p, width = 180, height = 110, units = "mm", dpi = 300)
# df_2 <- df %>% filter(model == model_name)
# df <- df %>% filter(model == model_name)
write.csv(df, "../../syntheticImageAugmentation/data/deer_table.csv")
write.csv(df_2, "../../syntheticImageAugmentation/data/deer_fox_table.csv")
