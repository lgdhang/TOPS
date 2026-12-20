# TOPS: Topology-Free Prototype Stylization via Diffusion Models

Training-free, reference-based style transfer on a pre-trained BLIP-Diffusion backbone.
The method rewrites the decoder self-attention of the diffusion model: a second attention
branch reads the style reference and a content-anchored attention track keeps the layout of
the content image. The recommended configuration injects all style tokens (hard injection,
ArtFID 20.18 at 2.75 s per image on the 500-pair test set). Clustering the style tokens into
a small set of prototypes is an optional variant that compresses the injected signal but
improves no metric and increases the sensitivity to the arrangement of the reference; the
paper reports this as a negative result.

This repository contains the code, the evaluation scripts, the benchmark file lists and the
per-image metrics of the manuscript *Topology-Free Prototype Stylization via Diffusion
Models* (Ms. Ref. No. COMPELECENG-D-26-07105, Computers and Electrical Engineering).

## Layout

| Directory | Content |
| --- | --- |
| `code/` | the method (`pnp_style.py`, `tops_config.py`), the batch runners (`run_batch.py`, `run_stage.py`), the metric and figure scripts |
| `eval/` | the art-Inception network used by ArtFID and the script that downloads its weights |
| `benchmark/` | the pair list of every experiment (`pairs_*.csv`) and `manifest.json` |
| `metrics/` | the per-image metrics of every run (`*.csv`), the per-configuration summaries (`*.json`) and `results.json` |
| `scripts/` | the shell drivers that produced the runs |

## Requirements

Python 3.10 with the packages of `requirements.txt`, one GPU (the experiments used a single
NVIDIA RTX 6000D with 85 GB) and three checkpoints: BLIP-Diffusion, Stable Diffusion v1.5 and
the art-Inception weights of ArtFID (`eval/checkpoints/download_art_inception.sh`).

## Reproduction

1. Build the benchmark from a local copy of MS-COCO `val2017` and of the five WikiArt genres
   with `code/make_pairs.py`, or reuse the released lists with `code/relocate_benchmark.py`.
2. Run the generation drivers of `scripts/`: `run_all_blip.sh` for the BLIP-Diffusion runs,
   `run_rest.sh` for the baselines, the interpolation grid and the timing pass,
   `run_trade500.sh` for the content--style trade-off.
3. Run `scripts/eval_all.sh` and `scripts/eval_leak_all.sh`, then `code/collect_results.py`,
   which writes `metrics/results.json`.

The drivers in `scripts/` contain the absolute paths of the machine on which the experiments
were run; set the paths at the top of each script to your own layout. The Python entry points
in `code/` take the benchmark root and the output directory as arguments.

The interpolation grid (`--interp_alpha`) blends the query embeddings of the two style
references with the same weight that Eq. (13) uses for the attention outputs, so that
$\alpha=1$ and $\alpha=0$ reproduce the two single-style results and the intermediate
columns interpolate between them.

## License

MIT, see `LICENSE`.
