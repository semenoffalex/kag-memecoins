quickstart  # Quick start — for Kaggle regulars, and for vibe coders who'd rather not learn the UI

**If you already know Kaggle,** ignore this page. Download the data, work in notebooks, submit —
all of it works exactly the way you are used to. Nothing here is special.

**If you'd rather never open the Kaggle interface,** this page is for you. Everything — the data,
the submission, the scoring — is reachable through the API, so you can stay in your own editor,
your own terminal, and your own AI assistant.

And you do not actually have to read the code below.

Give your model the link to this competition and ask it to get you set up. Current models handle
this well: they will walk you through creating an API token, downloading the data, and shaping a
`submission.csv`. The commands here exist so you can check the work or move faster — not because
you are expected to memorise them.

That is the point of this page: **you should not need machine-learning tooling experience to
enter.** If you can describe what you want, you can compete.

## 1. One-time setup

Install the CLI and drop in your API token (Kaggle → your profile → Settings → Create New Token,
saves `kaggle.json`):

```bash
pip install -U kaggle
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
```

## 2. Get the data

```bash
COMP=memecoins-pump-or-dump

kaggle competitions files $COMP                    # see what's there
kaggle competitions download -c $COMP -p data/     # everything (~5 GB)
```

Grab just a slice while you're prototyping — much faster:

```bash
kaggle competitions download -c $COMP -f train.csv -p data/
kaggle competitions download -c $COMP -f test.csv  -p data/
kaggle competitions download -c $COMP -f day_2026-08-20_pumpswap_all_swaps.parquet -p data/
```

## 3. Write code that runs in both places

The one thing worth getting right: **find the data directory instead of hard-coding it.**
Then the same file works locally, on Kaggle, and in the league bot without edits.

```python
import os, glob

CANDIDATES = [
    "/kaggle/input/competitions/memecoins-pump-or-dump",  # Kaggle & the bot
    "data",                                                        # your machine
]
DATA = next(p for p in CANDIDATES if os.path.exists(p))

# folders locally, flattened names on Kaggle — handle both
if os.path.exists(f"{DATA}/trades"):
    days = sorted(glob.glob(f"{DATA}/trades/day=*"))
else:
    days = sorted(glob.glob(f"{DATA}/day_*_pumpfun_all_swaps.parquet"))
```

Everything else is ordinary pandas. Read parquet **by day and by column** (`columns=[...]`) —
the full tape does not fit comfortably in memory, one day does.

One thing to know before counting anything: the bonding-curve tape contains **failed
transactions too**, marked `failed = 1` — attempts that were sent to the chain and reverted. For
executed trades filter `failed == 0`; the starter notebooks do exactly that. The AMM tape has no
such rows.

## 4. Submitting to the league bot — the main channel

Kaggle is the sandbox; the league itself runs through a Telegram bot, and that is where the
standings come from.

**You send your notebook once.** From then on the bot re-runs *that same notebook* on every
rotation, against the freshly slid window, and updates the table. No daily re-uploading —
you only send a new file when you want to change your approach.

What happens when you send one:

1. **Static check** — the code is scanned for network access, shell escapes, obfuscation and
   embedded binaries.
2. **Review** — an automated read of the code, including a check that no pre-trained model is
   smuggled in.
3. **Sandbox run** — your notebook is executed in the same Kaggle image, no network, 4 CPU cores,
   31 GB of RAM, one hour of wall time (about 3.5–4 hours of a Kaggle CPU kernel).
4. **Score and chart** — you get the PnL on the current window plus a breakdown, right in the chat.

Requirements are the same as for Kaggle: read the data from the mounted directory, write
`/kaggle/working/submission.csv` with columns `mint` and `tp`. A notebook that runs on Kaggle
runs in the bot unchanged — the data is mounted at the same path deliberately.

The one extra requirement: **it must train inside the run.** See the Rules page — this is the
rule the whole format rests on.

**And if something goes wrong, just write to the bot.** That chat is not only an upload form — it is
your private channel to the whole organising team. Everything you send there — a question, a failing
run, a log you cannot make sense of — is read by the organisers, and the reply comes back from a
person rather than from a model. That includes "is this allowed" and "am I doing something
stupid": both are normal questions and both get a straight answer.

## 5. Submit to Kaggle — the sandbox

Your file needs two columns, `mint` and `tp`:

```bash
kaggle competitions submit -c $COMP -f submission.csv -m "baseline v3"
```

Scoring takes a minute or two. Note that as the host disables listing, check your score on the
competition's Submissions page if the CLI does not show it.

## 6. Two ways to run

**Locally.** Just use your own Python environment — pandas, LightGBM, scikit-learn, whatever
your assistant writes. Nothing here needs a GPU, and a full feature pass over 30 days takes
about a minute and a bit under 1 GB of RAM if you read by day.

**On Kaggle, without opening the site.** Push a notebook and let their machines run it:

```bash
mkdir -p mykernel && cp solution.ipynb mykernel/
cat > mykernel/kernel-metadata.json <<'JSON'
{
  "id": "YOUR_USERNAME/pumpfun-solution",
  "title": "pumpfun solution",
  "code_file": "solution.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_internet": false,
  "competition_sources": ["memecoins-pump-or-dump"]
}
JSON

kaggle kernels push -p mykernel
kaggle kernels status YOUR_USERNAME/pumpfun-solution
kaggle kernels output YOUR_USERNAME/pumpfun-solution -p out/
```

**Running locally? A note on reproducibility.**

You can absolutely work in plain Python, or in an Anaconda install — that is the simplest route
and nothing here needs more than pandas, scikit-learn and LightGBM.

But if you want your local results to match the scoring run exactly, use the **same CPU image
Kaggle uses**. Different library versions quietly change numbers, and this competition re-runs
your code on someone else's machine — so being able to reproduce a result locally is worth
something.

The image is public: [github.com/Kaggle/docker-python](https://github.com/Kaggle/docker-python),
published as `gcr.io/kaggle-images/python`.

```bash
docker run --rm --cpus=4 -m 16g \
  -v "$PWD/data:/kaggle/input/competitions/memecoins-pump-or-dump:ro" \
  -v "$PWD:/kaggle/working" -w /kaggle/working \
  gcr.io/kaggle-images/python:v170 \
  python your_script.py
```

This is a **recommendation, not a requirement.** Two caveats if you take it: the image is
**linux/amd64 only** (on Apple Silicon it runs under emulation and is slow — prototype natively
and use the image to verify), and `--cpus=4` is not optional. Without a CPU limit LightGBM grabs
every core on the host and gets *slower* on data this size.

Note also that scoring runs on **CPU** — there is no GPU, by design. See the Rules page for why.

## 7. Before you trust your own numbers

Two habits that matter more than model choice here:

- **Never validate with shuffled folds.** Split by time and leave a gap; the dataset itself
  keeps a 2-hour gap between train and test for exactly this reason.
- **Check your features for accidental leakage.** There is a ready-made tool for it in the
  Code tab — it catches features that quietly depend on the rest of the file. In the closest
  comparable competition, most of the top-10 teams had this bug without knowing.

## 8. Note for AI-assisted work

If you point a coding assistant at this competition, give it the Evaluation page — the payoff
rule is unusual enough (**you choose the exit level, not just whether to buy**) that a model
which assumes an ordinary binary classification target will write confidently wrong code.

The metric is total PnL, so the useful question is never "what is my accuracy" but
"what is my expected value at each candidate level, and is the best one above zero".
  