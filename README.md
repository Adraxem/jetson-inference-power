# jetson-inference-power

How much power and energy does a vision model use on a Jetson Orin Nano, and how much do precision, batch size and power mode change it?

This repo has the measurement code, the data and the plots. All results below come from the board's own power sensor (INA3221).

![Energy per iteration against batch size, for three power modes](results/figures/compare_energy.png)

*PyTorch runs, averaged over FP16 and FP32. One iteration is one batch.*

## What was measured

| Dataset | Rows | Models | Settings |
|---|---|---|---|
| `data/waveforms.csv` (PyTorch) | 540 | ResNet-18, ResNet-50, MobileNetV3-Large | FP32, FP16; batch 1 to 16; 15W, 25W, MAXN; inference and training |
| `data/waveforms_trt.csv` (TensorRT) | 540 | same three | FP32, FP16, INT8, INT4; batch 1 to 16; 15W, 25W, MAXN; inference |

Each setting was run three times.

## What came out

TensorRT inference, energy compared with FP32 at the same model, batch size and power mode (median over 45 settings):

| Precision | Energy vs FP32 |
|---|---|
| FP16 | 0.48x |
| INT8 | 0.27x |
| INT4 | 0.48x |

- INT8 used the least energy. INT4 did no better than FP16 here.
- Peak power stayed between 7.7 W and 22.8 W over all runs.

## Limits

- The sensor was read about every 5 ms, so faster spikes are not visible.
- Accuracy after quantization was not measured, so this shows cost only.
- The predictor in `predictor/` is scored on a random split. Repeats of one setting can land on both sides, so its scores (R² 0.98 for peak power) are optimistic for settings it has not seen.
- `datacenter/` is a simple scaling sketch, not a measurement.

## Run it

```bash
pip install -r requirements.txt
python run_sweep.py --smoke --out data/smoke.csv     # on a laptop: made-up power numbers, only checks that the code runs
```

On a Jetson Orin, check your power mode IDs with `sudo nvpmodel -q`, then:

```bash
python run_sweep.py --iters 300 --repeats 3 --out data/new_run.csv
```

## Relation to my thesis

This is a side study. My M.Sc. thesis is on battery state-of-charge estimation: [OhioLINK](https://rave.ohiolink.edu/etdc/view?acc_num=akron1794576277167047).

MIT License. Ardacan Yildiz, The University of Akron, 2026.
