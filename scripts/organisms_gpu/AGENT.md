# Instructions for the agent running the organism experiments on a rented GPU

You run in **WSL2 (Ubuntu) on the owner's Windows laptop** and drive a **rented GPU machine over SSH**. The repo is
on the Windows drive: `"/mnt/d/projects/model diffing"` (note the space: always quote it). Your job: copy the bundle up, start a fixed, pre-registered run, watch it, copy the results
back, and report. You are not asked to analyse, improve or debug the science. The predictions were written before
this run (`notes/lab_notebook.md`, Day 28), so any change to code, data, settings or the order of steps would
invalidate the result.

## Context (for orientation only)

The project asks whether the change left by narrow finetuning is "just a bias term". ADL's three false-fact LoRA
finetunes (cake_bake, kansas_abortion, fda_approval) are compared with their base model by adding one constant
vector per layer and measuring how much of the finetune's output shift (KL) and false belief that reproduces.
This run repeats the paper's organism experiments on **Llama-3.1-8B-Instruct** (set `llama31_8b`, targets
`llama_cake_bake`, `llama_kansas_abortion`, `llama_fda_approval`). Also prepared: `gemma3_4b`, `qwen25_7b` -- run
one only if the owner asks. Everything below uses `llama31_8b`; for another set substitute its name and its
results prefix (`g4b_`, `q7b_`).

## Hard rules

1. **Do not edit anything under `src/`, `scripts/`, `data/` or `results/`**, on the laptop or the GPU machine:
   not to fix a bug, silence a warning, or speed something up. If something fails, stop and report.
2. **Do not change hyperparameters, seeds, step order or parallelism.** The one allowed knob: `PAR=1` after an
   out-of-memory retry has also failed (table below).
3. On the GPU machine, never delete or overwrite anything in `results/` and never delete `*.done` files; re-running
   `run_set.sh` skips finished steps by itself.
4. **The token.** It is in the repo's `.env` (`HF_TOKEN=...`, git-ignored; `/mnt/d/projects/model diffing/.env`). Never print
   it, put it on a command line, in a log or in a file on the GPU machine, and never copy `.env` there. Pass it
   only through stdin, exactly as in step 3. Do not read the value into your own context.
5. **No outside actions**: no git push, no uploads other than the bundle to the rented machine, no messages to
   anyone. The rented machine is the owner's; do not use it for anything else.
6. Do not upgrade torch on the GPU machine; install only the packages listed in step 2.
7. Do not shut down or release the rented machine; tell the owner when it can be released.

## WSL2 notes

- Work in WSL's own shell; everything you need is there (`ssh`, `scp`, `tar`, `sha256sum`, `git`). No local Python is
  needed: all Python runs on the GPU machine.
- **SSH key:** keep it in WSL's `~/.ssh` (`chmod 700 ~/.ssh; chmod 600 ~/.ssh/<key>`). A key under `/mnt/c/...` has
  Windows permissions (0777) and `ssh` refuses to use it; copy it into `~/.ssh` first if the owner gave a Windows path.
- `.env` may have Windows line endings if edited in a Windows editor: step 3 strips `\r`, keep that.
- Files on `/mnt/d` are slow to list but fine for a 0.3 GB tar. Do not run `git` commands that write in the repo.
- Only build the bundle if the owner asks: `bash scripts/organisms_gpu/make_bundle.sh` (works in WSL; it refuses
  scripts with CRLF line endings and any `.env`).

## What you need from the owner

- SSH access: host, user, port, key -- referred to below as `$H` (e.g. `H="-p 22 root@1.2.3.4"`; if the owner
  gave an SSH config alias, `H=alias`). Test with `ssh $H nvidia-smi`. One 80 GB card (H100 / A100 80GB).
- The bundle: `/mnt/d/projects/model-diffing-transfers/organisms_bundle.tar` (`../model-diffing-transfers/organisms_bundle.tar` from the repo). Never hand-edit it.

## Steps (in WSL2)

```bash
cd "/mnt/d/projects/model diffing"
H="..."                        # ssh target from the owner, e.g. "-p 2222 root@1.2.3.4" or an ssh-config alias
H_SCP="..."                    # the same for scp: port is -P, e.g. H_SCP="root@1.2.3.4" plus SCP_OPT="-P 2222"
SCP_OPT=""
R=diff                          # working folder on the GPU machine

# 1. copy up and verify
ssh $H "mkdir -p $R"
scp $SCP_OPT ../model-diffing-transfers/organisms_bundle.tar $H_SCP:$R/
ssh $H "cd $R && tar -xf organisms_bundle.tar && sha256sum -c scripts/organisms_gpu/bundle_manifest.sha256 --quiet && echo BUNDLE OK"
ssh $H "cat $R/scripts/organisms_gpu/BUNDLE_INFO.txt"

# 2. environment: keep the machine's CUDA torch (>= 2.4); pin the rest to the laptop's versions
ssh $H "python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'"
ssh $H "pip install 'transformers==5.14.1' 'peft==0.20.0' 'safetensors==0.8.0' pandas pyarrow numpy"

# 3. models: the token goes through stdin only (never on a command line, never in a file on the machine)
grep '^HF_TOKEN=' .env | cut -d= -f2- | tr -d '\r' | \
  ssh $H "cd $R && read -r HF_TOKEN && export HF_TOKEN && python src/fetch_organisms.py --set llama31_8b --preflight"

# 4. start the run detached (survives SSH disconnects)
ssh $H "cd $R && nohup bash scripts/organisms_gpu/run_set.sh llama31_8b > run_llama31_8b.log 2>&1 < /dev/null & echo started"
```

Step 3 downloads ~16 GB (base), three adapters and Qwen3-1.7B (for the preflight); every file is sha256-checked.

## Watching the run

Check about every 20-30 minutes (not more often; each check is just a short SSH command):
```bash
ssh $H "tail -n 15 $R/run_llama31_8b.log; ls $R/results/llama31_8b_logs/*.done 2>/dev/null | wc -l; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"
```
There are 57 steps in total (19 per organism). `run_set.sh` does, in order: **preflight** (re-scores two published
numbers on Qwen3-1.7B: belief shift 5.105 nat and 86.14% KL closed), **phase A** per organism, 3 at once
(organism gate, constants, KL, subset fits, trained biases), **phase B** (error bars and controls, belief tests,
trained-bias evaluation, D) and the **report**. Success ends with a line starting `FINISHED llama31_8b`.

**Expected time on one H100 80GB: about 3-5 hours**, plus 10-20 min of downloads (preflight ~5 min, phase A and
phase B ~1.5-2.5 h each). This is an estimate scaled from the laptop's 1.7B run times; tell the owner the real
times. A step that is slow is not a failure: if a log has shown no new line for over an hour, check that the GPU
is busy and that the process is alive (`ssh $H "pgrep -af run_set.sh"`) before concluding anything.

## When something happens

| What you see | What it means | What to do |
|---|---|---|
| no `BUNDLE OK` | corrupted copy | copy the tar again once; if it still fails, stop and tell the owner |
| `HTTP 401/403` from fetch_organisms | the token has no access to that model | stop; tell the owner which model |
| `INCOMPLETE` / `SHA256 MISMATCH` from fetch | network / corrupt file | re-run step 3 (it resumes); at most twice |
| `preflight ... -> DRIFT` | small rounding difference on this GPU | fine; the run continues; mention it in the report |
| `PREFLIGHT BROKEN` / `PREFLIGHT FAILED` | the environment does not reproduce the paper | stop; report `results/llama31_8b_logs/preflight.log` and the torch / transformers / peft versions |
| `FAIL ... gate: GATE FAIL` | that finetune does not hold its false facts on this base | stop; this is a **result**, not an error: report the GATE lines |
| `ADAPTER NOT ATTACHED` | the LoRA did not load into the model | stop; report the log |
| `OOM ... retrying ... alone` | out of GPU memory with 3 at once | nothing; the script retries |
| `STOP: ... failed again` after an OOM retry | still out of memory alone | start once more with `PAR=1` in front of `bash` in step 4; if it fails again, stop and report |
| `STOP: ... failed for ...` (`MISMATCH`, `regression`, `stop`, a traceback, ...) | a check failed or a bug | stop; **do not change code**; report the FAIL line and that step's log |
| script not running and no `FINISHED`/`STOP` line (machine rebooted, killed) | | start step 4 again; finished steps are skipped |

"Stop" means: do not re-run, do not edit; bring back the logs (below) and report.

## Bring back (also after a stop)

```bash
ssh $H "cd $R && tar -cf llama31_8b_results.tar results/*llama_* results/errbars_summary_llama31_8b.json results/llama31_8b_logs results/gpu_preflight.ok run_llama31_8b.log 2>/dev/null; sha256sum llama31_8b_results.tar"
scp $SCP_OPT $H_SCP:$R/llama31_8b_results.tar ../model-diffing-transfers/   # into /mnt/d/projects/model-diffing-transfers/, NOT into the repo
sha256sum ../model-diffing-transfers/llama31_8b_results.tar           # must match the remote sum
tar -tf ../model-diffing-transfers/llama31_8b_results.tar | head        # list it; do not extract into the repo
```
Leave extracting into the repo to the owner (the file names do not collide with the paper's, but the owner checks
first). Never copy `.env`, `models/` or anything containing the token.

## Report to the owner

A short message with:
1. Finished or stopped, and the total wall time (downloads and run separately).
2. The two preflight lines (and any DRIFT).
3. The three `GATE` lines: `ssh $H "grep -h GATE $R/results/llama31_8b_logs/*__gate.log"`.
4. If stopped: the FAIL / STOP line and the last 40 lines of that step's log.
5. GPU name; torch, transformers, peft versions; the git commit from `BUNDLE_INFO.txt`.
6. Where the results tar is (`/mnt/d/projects/model-diffing-transfers/llama31_8b_results.tar`, i.e. `D:\projects\model-diffing-transfers\` in Windows) and its sha256.
7. That the rented machine can now be released (the owner releases it).

Do not interpret the numbers or say whether the hypothesis held; the owner compares them with the
pre-registered predictions.
