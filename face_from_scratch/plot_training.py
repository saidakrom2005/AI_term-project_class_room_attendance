"""Create presentation-ready detector loss and overfitting plots from training CSV."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description="Plot detector train/validation loss history or console epoch log.")
    parser.add_argument("--history",type=Path,required=True,help="CSV history or epochs.txt console log")
    parser.add_argument("--output",type=Path,help="PNG output path; defaults beside the CSV")
    args=parser.parse_args()
    if not args.history.is_file():raise SystemExit(f"History CSV not found: {args.history}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:raise SystemExit("Install plotting dependency with: python -m pip install matplotlib") from exc
    content=args.history.read_text(encoding="utf-8-sig")
    is_text_log=args.history.suffix.lower()==".txt"
    expected_epochs=None
    if is_text_log:
        pattern=re.compile(r"epoch\s+(\d+)/(\d+)\s+train=([\d.]+)\s+val=([\d.]+)\s+val_obj=([\d.]+)\s+val_box=([\d.]+)",re.IGNORECASE)
        rows=[]
        for line in content.splitlines():
            match=pattern.search(line)
            if not match: continue
            epoch,total,train_loss,val_loss,val_obj,val_box=match.groups()
            rows.append({"epoch":epoch,"train_loss":train_loss,"val_loss":val_loss,
                         "val_obj_loss":val_obj,"val_box_loss":val_box})
            expected_epochs=int(total)
    else:
        rows=list(csv.DictReader(content.splitlines()))
    if not rows:raise SystemExit("The history CSV has no completed epochs to plot.")
    required={"epoch","train_loss","val_loss","val_obj_loss","val_box_loss"}
    if not required.issubset(rows[0]):raise SystemExit("The CSV is missing required loss columns; use a history file from the updated trainer.")
    def values(field):return [float(row[field]) for row in rows]
    epochs=values("epoch");train=values("train_loss");val=values("val_loss")
    val_obj=values("val_obj_loss");val_box=values("val_box_loss")
    gap=[v-t for t,v in zip(train,val)]
    best_index=min(range(len(val)),key=val.__getitem__);best_epoch=epochs[best_index]
    expected_epochs=expected_epochs or max(epochs)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig,axes=plt.subplots(3,1,figsize=(11,10),sharex=True,constrained_layout=True)
    axes[0].plot(epochs,train,label="Training loss",color="#2864dc",linewidth=2)
    axes[0].plot(epochs,val,label="Validation loss",color="#e26b28",linewidth=2)
    axes[0].axvline(best_epoch,color="#4d7c0f",linestyle="--",alpha=.75,label=f"Best validation epoch {int(best_epoch)}")
    axes[0].set_ylabel("Combined loss")
    axes[0].set_title(f"Scratch face detector training ({len(epochs)} of {int(expected_epochs)} epochs logged)" if len(epochs)<expected_epochs else "Scratch face detector training")
    axes[0].legend(frameon=True)
    axes[1].plot(epochs,val_obj,label="Validation objectness loss",color="#7b4ab5",linewidth=2)
    axes[1].plot(epochs,val_box,label="Validation box loss",color="#008b8b",linewidth=2)
    axes[1].set_ylabel("Component loss");axes[1].legend(frameon=True)
    axes[2].plot(epochs,gap,color="#b83280",linewidth=2,label="Validation − training loss")
    axes[2].axhline(0,color="#4b5563",linewidth=1)
    axes[2].fill_between(epochs,0,gap,where=[g>0 for g in gap],color="#ef4444",alpha=.15,label="Generalization gap")
    axes[2].set_ylabel("Loss gap");axes[2].set_xlabel("Epoch");axes[2].legend(frameon=True)
    fig.suptitle("Validation flattening while training loss falls can indicate overfitting",fontsize=14)
    output=args.output or args.history.with_suffix(".png")
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    print(f"Saved plot: {output}")
    if len(epochs)<expected_epochs:
        print(f"Note: this is a partial log ({len(epochs)} of {int(expected_epochs)} epochs); missing epochs are not plotted.")
    print(f"Best validation loss: {val[best_index]:.5f} at epoch {int(best_epoch)}")


if __name__=="__main__":main()
