# Running E6 (step 3: the normalised joint fit) on one H100

Instructions for the agent or person running this experiment on a rented GPU. Read the whole file once before
starting. Your job is to **run the experiment exactly as written and report the results**. Do not change the code,
the hyperparameters, or any tolerance. If a check prints `BROKEN` or `NON-FINITE`, stop and report: a failed check
is a result too. `DRIFT` warnings are not failures: let the run continue and list them in the report.

## Second attempt: what changed after the first H100 run (2026-12-16)

The first attempt went NaN in training (10 of 12 runs) and two runs ran out of GPU memory. The same run trains
cleanly on the laptop. The H100 can pick attention kernels (flash, cuDNN) that the laptop never uses (it runs memory-efficient or math), and
that is the likely cause of both the NaNs and the 0.2 to 1 point drift in the regression checks. Changes, all in
the bundle, so **do not patch any file on the GPU machine**:

- `src/joint_frontier.py` allows only the memory-efficient and math attention kernels on every GPU (flash and cuDNN off), the set the laptop uses. The preflight log's first
  line prints `SDPA kernel: efficient+math`.
- **Every regression check has two levels** (third version, after a smoke test stopped on rounding):
  - `OK`.
  - `DRIFT (warning, not a stop)`: rounding between GPUs. The run continues; the warning is saved in the output
    JSON and listed at the end of `run_all.sh`. Do not stop for it; include it in the report.
  - `BROKEN: ... stop`: far beyond rounding (at least 5 points, or 10% of the steered KL; generations below 10/20;
    probe more than 10 points off). This means a real fault: stop and report.
  Every value the H100 has produced so far is `OK` under these levels. Each check line prints its gap, its warn
  level and its stop level.
- A run stops at its first non-finite loss, gradient or bias with a `NON-FINITE ... stop` line, instead of
  training 6 epochs on NaN.
- `run_all.sh` runs a **probe** after the preflight: one full epoch of the run that failed (medical, w = 0.5,
  seed 0), alone on the GPU, about 3 to 5 min. It must finish without NaN; within 3 points of the laptop's
  epoch-1 numbers (79.5 / 83.6) is `OK`, 3 to 10 points is `DRIFT`, beyond 10 or NaN stops the script.
- At most 8 runs at once (`MAX_PAR=8`, was 12). A run that crashes for any other reason (for example out of
  memory) is retried once automatically with half as many at a time. `NON-FINITE` and `BROKEN` runs are never
  retried: the script stops and lists them.

## What this experiment is

The project asks how much of a narrow finetune is a per-layer bias term. E6 trains ONE bias vector per layer (28
vectors) for each of two chat finetunes of Qwen2.5-1.5B-Instruct (`recipe`, `medical`). The loss weighs unrelated
text by `w` and in-domain text by `1 - w`. The sweep covers 5 weights, plus a second seed at `w = 0.5`, for 12
runs. The output is a frontier: off-domain vs in-domain recovery of the finetune's output distribution. Design,
predictions and decision rule: `notes/lab_notebook.md`, section "Day 27c" (written before running). Code:
`src/joint_frontier.py`.

## What you need

| Item | Detail |
| --- | --- |
| GPU | 1x H100 80 GB (an A100 80 GB also works, about 1.5x slower) |
| Disk | 25 GB free |
| Bundle | `D:/projects/model-diffing-transfers/e6_bundle.tar` on the user's laptop (~200 MB): the code, reference tables, data files, fitted constants, LoRA adapters and tokenizer files, with a sha256 manifest. No GitHub needed |
| Base weights | `model.safetensors` of Qwen2.5-1.5B-Instruct (3.1 GB), downloaded in step 3 unless the bundle has it |
| Python | 3.12 or newer (the original runs used 3.14.5) |

## Steps

### 1. Build the bundle on the laptop and copy it to the GPU machine

On the laptop (Git Bash), from the project folder `D:/projects/model diffing`:

```bash
bash scripts/step3_h100/make_bundle.sh        # writes D:/projects/model-diffing-transfers/e6_bundle.tar and prints its sha256
```

Copy `D:/projects/model-diffing-transfers/e6_bundle.tar` to the GPU machine (for example `scp`). Check that its sha256 there matches
the one printed on the laptop.

### 2. Unpack the bundle and verify it

On the GPU machine:

```bash
mkdir e6 && cd e6
tar -xf /path/to/e6_bundle.tar
sha256sum -c scripts/step3_h100/bundle_manifest.sha256    # every line must say OK
cat scripts/step3_h100/BUNDLE_INFO.txt                    # git commit and uncommitted changes; keep for the report
ls src/joint_frontier.py scripts/step3_h100/run_all.sh
```

If any line fails, stop and report it. All later commands run from this `e6` folder.

### 3. Base model weights (skip if `models/Qwen2.5-1.5B-Instruct/model.safetensors` came in the bundle)

```bash
curl -L --retry 10 -C - -o models/Qwen2.5-1.5B-Instruct/model.safetensors \
  https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/model.safetensors
echo "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee  models/Qwen2.5-1.5B-Instruct/model.safetensors" | sha256sum -c
```

The hash must match: it is the exact file the paper's numbers were computed with. If it does not match, stop and
build the bundle with the weights instead (`WITH_WEIGHTS=1 bash scripts/step3_h100/make_bundle.sh`, 3.3 GB).

### 4. Python environment

Use these versions. `transformers` 5.x matters: the code depends on how 5.x reports hidden states.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130   # pick the CUDA build that matches the driver
pip install transformers==5.14.1 peft==0.20.0 accelerate==1.14.0 numpy pandas pyarrow matplotlib
python -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))"
```

If an exact version is unavailable, use the closest one, and write down what you used for the report.

### 5. Quick smoke test (about 5 minutes)

Checks that everything loads and runs end to end. Its outputs are named `*_smoke*` and are not results.

```bash
E6_SMOKE=1 python src/joint_frontier.py --stage train --target recipe --w 0.5 --seed 0
```

The smoke run already includes the regression checks: two `regression check recipe ... own@1 vs T1` lines and four
`anchor recipe ...` lines, each ending in `-> OK` or `-> DRIFT`, and the log ends with `DONE`. `DRIFT` lines are
fine: note them for the report and go on. A `BROKEN: ... stop` line means a real fault: stop and report the full
output.
When it passed, delete its outputs so they cannot be mistaken for results: `rm -f results/joint_frontier_smoke_*`.

### 6. Run the experiment

Run it inside `tmux` or `nohup`, so it survives a dropped connection:

```bash
tmux new -s e6
bash scripts/step3_h100/run_all.sh 2>&1 | tee results/joint_frontier_run.log
```

What happens:

1. **Preflight** (5 to 10 min): reproduces the paper's numbers for both finetunes and the stored generations. It
   writes `results/joint_frontier_preflight.ok` and `results/joint_frontier_preflight_drift.json` on success
   (`PREFLIGHT OK (n DRIFT warnings)`). Only a `BROKEN` check or a crash stops it: then do not edit anything,
   report `results/joint_frontier_logs/preflight.log`.
2. **Probe** (3 to 5 min): one epoch of medical w = 0.5 seed 0 alone. Ends with `PROBE OK (n DRIFT warnings)`, or
   the script stops: report `results/joint_frontier_logs/probe.log`.
3. **Training**: 12 runs, 8 at a time, about 50 to 70 min in total (two waves; each run trains 6 epochs, prints
   validation recovery per epoch and a progress line every 100 steps, then scores the best checkpoint on held-out
   text). Crashed runs are retried once automatically. If any run hits `NON-FINITE` or `BROKEN`, the script stops
   before the behaviour stage.
4. **Behaviour**: 12 runs, 6 at a time, about 10 to 20 min. Each generates 120 answers in float32 and counts the
   finetune's answer format. Same retry and stop rules.
5. **Summary**: writes `results/joint_frontier_summary.md`, `.json` and `.png`, then lists every `DRIFT` warning.

### 7. While it runs

- `watch -n 30 nvidia-smi`: memory should stay under 80 GB. Each run needs roughly 6 to 7 GB.
- `tail -f results/joint_frontier_logs/train_recipe_w0.5_s0.log` shows one run's progress. Check each run's
  first `epoch 1:` line: the numbers must be finite.
- `grep -l -E "NON-FINITE|BROKEN" results/joint_frontier_logs/*.log` lists runs that stopped on a real failure.
  If any appear, let the script reach its stop message (the other runs finish their wave), then stop and report.
  Do not rerun them.
- `grep -h "DRIFT (warning" results/joint_frontier_logs/*.log` lists rounding warnings. They are not stops.
- **Out of memory or another crash**: the script retries crashed runs once by itself. If runs are still missing
  when it finishes, rerun the script once with fewer at a time (finished runs are skipped):

  ```bash
  MAX_PAR=4 BEH_PAR=3 bash scripts/step3_h100/run_all.sh 2>&1 | tee -a results/joint_frontier_run.log
  ```

  The same error after that means stop and report.

### 8. Pack the results

```bash
tar -czf e6_results.tar.gz results/joint_frontier_* results/joint_frontier_logs
ls -la e6_results.tar.gz
```

Copy `e6_results.tar.gz` back to the laptop, to `D:/projects/model-diffing-transfers/` (not into the project folder), and tell the user where it
is. It contains every run's JSON, the trained biases (`.pt`), all logs and the summary. Do not unpack it into the
project, commit, or push anything unless the user asks you to.

## Stop conditions (stop, do not work around)

| Situation | What it means | What to do |
| --- | --- | --- |
| `BROKEN: ... stop` (a regression check, an anchor or the generations) | A difference far beyond rounding: wrong files or a real fault | Stop. Report the line and the full log |
| `PROBE FAILED` or `NON-FINITE` in the probe | Training is still unstable on this GPU | Stop. Report `probe.log` |
| `NON-FINITE` in a training run | That run hit a NaN | Let the script stop, report which runs and their last 20 log lines |
| A manifest or weight hash fails | Wrong input files | Stop. Ask the user for the right files |
| The same crash after the automatic retry and one manual rerun with `MAX_PAR=4` | Not a memory problem | Stop. Report the error |

`DRIFT (warning, not a stop)` is never a stop condition. Never edit code, a tolerance, a stored result or a
hyperparameter on the GPU machine.

## What to report back

1. The bundle's sha256 and `BUNDLE_INFO.txt`; GPU model, driver and CUDA version, and the Python, torch, transformers and peft versions used.
2. The preflight lines: the `SDPA kernel` line, the `regression check` and `anchor` lines for both finetunes, and
   the `identical to stored` counts. The probe's `epoch 1:` and `probe:` lines.
3. The contents of `results/joint_frontier_summary.md`.
4. Wall-clock time of each phase (from `results/joint_frontier_run.log`), and peak GPU memory if you noted it.
5. Every `DRIFT` warning (the list at the end of `run_all.sh`), automatic retries, out-of-memory events, version
   substitutions, and anything else unexpected.

Do not interpret the results or compare them with the predictions. The user and the lab notebook do that.

## Expected outputs

| File | One per | Contents |
| --- | --- | --- |
| `results/joint_frontier_{target}_w{w}_s{seed}.json` | run (12) | held-out KL closed with CIs (`ood`, `ind`), anchors, per-epoch validation log |
| `results/joint_frontier_{target}_w{w}_s{seed}.pt` | run (12) | the best bias and every epoch's bias |
| `results/joint_frontier_{target}_w{w}_s{seed}_beh.json` | run (12) | format counts and the 120 generations |
| `results/joint_frontier_logs/*.log` | run and stage | full output |
| `results/joint_frontier_summary.{md,json,png}` | experiment | table, verdict per finetune, frontier plot |
