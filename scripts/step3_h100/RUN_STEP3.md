# Running E6 (step 3: the normalised joint fit) on one H100

Instructions for the agent or person running this experiment on a rented GPU. Read the whole file once before
starting. Your job is to **run the experiment exactly as written and report the results**. Do not change the code,
the hyperparameters, or any tolerance. If something fails, stop and report: a failed check is a result too.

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
| Bundle | `D:/projects/e6_bundle.tar` on the user's laptop (~200 MB): the code, reference tables, data files, fitted constants, LoRA adapters and tokenizer files, with a sha256 manifest. No GitHub needed |
| Base weights | `model.safetensors` of Qwen2.5-1.5B-Instruct (3.1 GB), downloaded in step 3 unless the bundle has it |
| Python | 3.12 or newer (the original runs used 3.14.5) |

## Steps

### 1. Build the bundle on the laptop and copy it to the GPU machine

On the laptop (Git Bash), from the project folder `D:/projects/model diffing`:

```bash
bash scripts/step3_h100/make_bundle.sh        # writes D:/projects/e6_bundle.tar and prints its sha256
```

Copy `D:/projects/e6_bundle.tar` to the GPU machine (for example `scp`). Check that its sha256 there matches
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

The smoke run already includes the regression checks. Its log must contain `regression check recipe ood: ... OK`,
`regression check recipe ind: ... OK`, two `anchor` lines within 0.2 points, and end with `DONE`. A `stop`
message here means the machine does not reproduce the paper's numbers: stop and report the full output.
When it passed, delete its outputs so they cannot be mistaken for results: `rm -f results/joint_frontier_smoke_*`.

### 6. Run the experiment

Run it inside `tmux` or `nohup`, so it survives a dropped connection:

```bash
tmux new -s e6
bash scripts/step3_h100/run_all.sh 2>&1 | tee results/joint_frontier_run.log
```

What happens:

1. **Preflight** (5 to 10 min): reproduces the paper's numbers for both finetunes and the stored generations. It
   writes `results/joint_frontier_preflight.ok` on success. On failure the script stops: do not edit anything,
   report `results/joint_frontier_logs/preflight.log`.
2. **Training**: 12 runs in parallel, about 30 to 60 min in total (6 epochs each; the runs share the GPU). Each run trains 6 epochs, prints validation
   recovery per epoch, then scores the best checkpoint on held-out text.
3. **Behaviour**: 12 runs, 6 at a time, about 10 to 20 min. Each generates 120 answers in float32 and counts the
   finetune's answer format.
4. **Summary**: writes `results/joint_frontier_summary.md`, `.json` and `.png`.

### 7. While it runs

- `watch -n 30 nvidia-smi`: memory should stay under 80 GB. Twelve runs need roughly 5 to 7 GB each.
- `tail -f results/joint_frontier_logs/train_recipe_w0.5_s0.log` shows one run's progress.
- **Out of memory** (a log contains `CUDA out of memory`, or a run ends without `DONE`): wait until the other runs
  finish, then rerun with fewer at a time. Finished runs are skipped automatically:

  ```bash
  MAX_PAR=6 bash scripts/step3_h100/run_all.sh 2>&1 | tee -a results/joint_frontier_run.log
  ```

- **Any other error**: note which run failed, keep its log, and rerun the script once. The same error twice means
  stop and report.

### 8. Pack the results

```bash
tar -czf e6_results.tar.gz results/joint_frontier_* results/joint_frontier_logs
ls -la e6_results.tar.gz
```

Copy `e6_results.tar.gz` back to the laptop, to `D:/projects/` (not into the project folder), and tell the user where it
is. It contains every run's JSON, the trained biases (`.pt`), all logs and the summary. Do not unpack it into the
project, commit, or push anything unless the user asks you to.

## Stop conditions (stop, do not work around)

| Situation | What it means | What to do |
| --- | --- | --- |
| `regression check ... MISMATCH` or `evaluation does not reproduce T1; stop` | This machine's numbers differ from the paper's by more than 0.15 points | Stop. Report the two numbers printed |
| `anchor ... differs from T12a; stop` | A stored bias scores differently here | Stop. Report the line |
| `generation differs from stored; stop` (fewer than 18 of 20 identical) | Greedy generation differs on this GPU | Stop. Report the count |
| A manifest or weight hash fails | Wrong input files | Stop. Ask the user for the right files |

Never loosen a tolerance, edit a stored result, or change a hyperparameter to make a check pass.

## What to report back

1. The bundle's sha256 and `BUNDLE_INFO.txt`; GPU model, driver and CUDA version, and the Python, torch, transformers and peft versions used.
2. The preflight lines: the `regression check` and `anchor` lines for both finetunes, and the `identical to
   stored` counts.
3. The contents of `results/joint_frontier_summary.md`.
4. Wall-clock time of each phase (from `results/joint_frontier_run.log`), and peak GPU memory if you noted it.
5. Anything unexpected: reruns, warnings, out-of-memory events, version substitutions.

Do not interpret the results or compare them with the predictions. The user and the lab notebook do that.

## Expected outputs

| File | One per | Contents |
| --- | --- | --- |
| `results/joint_frontier_{target}_w{w}_s{seed}.json` | run (12) | held-out KL closed with CIs (`ood`, `ind`), anchors, per-epoch validation log |
| `results/joint_frontier_{target}_w{w}_s{seed}.pt` | run (12) | the best bias and every epoch's bias |
| `results/joint_frontier_{target}_w{w}_s{seed}_beh.json` | run (12) | format counts and the 120 generations |
| `results/joint_frontier_logs/*.log` | run and stage | full output |
| `results/joint_frontier_summary.{md,json,png}` | experiment | table, verdict per finetune, frontier plot |
