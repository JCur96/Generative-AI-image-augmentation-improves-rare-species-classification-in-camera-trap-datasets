import os
import csv
import pandas as pd
import argparse
import matplotlib.pyplot as plt
from plotnine import ggplot, aes, geom_col, theme_bw, labs, position_dodge, theme,element_text
import numpy as np

"""
File parser for collecting observations for each CNN training run and strategy.
Collates into a single csv for plotting. 
Optionally does the plotting.
"""


def create_full_csv(input_directory, evaluation_run, species):
    output_file_list = []
    if evaluation_run == "cct_data":
        file_ends_with = "test_class_accuracies_final_test_ct_images.csv"
    elif evaluation_run == "inat":
        file_ends_with = "test_class_accuracies_inat.csv" #oops _inat would be nice but that requires reconfiguring some things and renaming some others, and I don't want to 
    elif evaluation_run == "ood_ct_data":
        file_ends_with = "test_class_accuracies_ood_ct_data.csv"
    for root, dirs, files in os.walk(input_directory):
        if "old_runs" in root or "interim" in root:
            continue
        for file in files:
            if file.endswith(file_ends_with):
                # print(file)
                # split the name here
                model = file.split("_",1)[0]
                run = file.split("_" + file_ends_with)[0]
                run = run.split("_",1)[1]
                output_file_list.append([os.path.join(root, file), model, run])

    metrics_df = pd.DataFrame(columns=["run", "model", "recall", "precision", "f1", "accuracy_per_class"])
    
    for item in output_file_list:
        # atomise the name so we get some info out
        # read into a pd df with that info as a col
        # join to larger df?
        # OR
        # have got model and run info already in a tuple
        # read in df from path.
        # keep what data I want (probably only deer?)
        # appeand to df with model, run, deer recall, precision, f1 and accuracy
        tmp_df = pd.read_csv(item[0])
        tmp_df = tmp_df[tmp_df["class_name"] == species]
        tmp_df["model"] = item[1]
        tmp_df["run"] = item[2]
        if "baseline" in item[0]:
            facet = "baseline"
        elif "fox" in item[0]:
            facet = "cct20_plus_fox"
        else: 
            facet = "cct20"
        tmp_df["facet"] = facet
        tmp_df["species"] = tmp_df["class_name"]
        tmp_df = tmp_df.drop(columns="class_name")
        tmp_df["eval_run"] = evaluation_run
        metrics_df = pd.concat([metrics_df, tmp_df])
    return(metrics_df)

def generate_plots(full_csv):
    # group by model first? As this way we can look at one model changing over different strategies? 
    # well actually should have strategy along the x, then a metric up the y 
    # and can just plot multiple models for each x

    # plot_df = full_csv.copy()
    # plot_df["run"] = plot_df["run"].astype("category")

    # p = (
    #     ggplot(plot_df, aes(x="run", y="f1", fill="model"))
    #     + geom_col(position=position_dodge(width=0.9), width=0.8)
    #     + theme_bw()
    #     + labs(x="Run", y="F1 score", fill="Model")
    #     + theme(axis_text_x=element_text(rotation=45, ha="right"))
    # )
    # return p

    # df = full_csv  # your dataframe
    metric = "f1"    # swap later (e.g., "recall", "precision")

    # Ensure exactly one row per (run, model)
    plot_df = (
        full_csv.groupby(["run", "model"], as_index=False)[metric]
        .mean()
    )

    runs = plot_df["run"].unique()
    models = plot_df["model"].unique()

    x = np.arange(len(runs))
    n_models = len(models)
    group_width = 0.8
    bar_width = group_width / n_models

    fig, ax = plt.subplots(figsize=(12, 5))

    for i, m in enumerate(models):
        y = (
            plot_df.loc[plot_df["model"] == m]
            .set_index("run")
            .reindex(runs)[metric]
            .to_numpy()
        )
        ax.bar(
            x - group_width/2 + (i + 0.5)*bar_width,
            y,
            width=bar_width,
            label=m
        )

    ax.set_xticks(x)
    ax.set_xticklabels(runs, rotation=45, ha="right")
    ax.set_xlabel("Run")
    ax.set_ylabel(metric)
    ax.legend(title="Model")
    fig.tight_layout()

    # Save if you want:
    # fig.savefig("metric_by_run.png", dpi=300)

    plt.show()
    #return 


                


# class_name	test_images	trainval_images	precision	recall	f1	accuracy_per_class	tp	fp	fn	tn
# test_class_accuracies_final_test_ct_images

def main():
    parser = argparse.ArgumentParser(description="crawl subdirs of given dir, extract results and appeand to csv using subdir names for keys")
    parser.add_argument("-i", "--input_dir", type=str, help="top level dir containing CNN training runs", default="../data/model_output")
    parser.add_argument("-o", "--output_file", type=str, help="output file name", default="full_cnn_eval_results.csv")
    parser.add_argument("-p", "--plot", action="store_true", help="construct plots from created csv, optional.")
    parser.add_argument("-r", "--evaluation_run", help="which evaluation set did I use", default="cct_data", choices=["cct_data", "inat", "ood_ct_data"]) #inat ood_ct_data
    parser.add_argument("-s", "--species", help="deer or fox, for metrics", default="deer")
    args = parser.parse_args()

    output_csv = create_full_csv(args.input_dir, args.evaluation_run, args.species)
    output_path = os.path.join(args.input_dir, args.output_file)
    print(f"Saving output data to {output_path}")
    output_csv.to_csv(output_path, index=False, encoding="utf-8")
    if args.plot:
        # plot = generate_plots(output_csv)
        # output_path = os.path.join(args.input_dir, "test_plot.pdf")
        # plot.save(output_path, width=15, height=15)
        generate_plots(output_csv)


if __name__ == "__main__":
    main()

# could calculate an actual per model f1 over all classes
# though I think really we just care about deer + foxes as our "rare" classes(?)