Description  # Overview

**New to crypto, machine learning or Kaggle?** No background needed — skip straight to the
[AI-assisted start](https://www.kaggle.com/competitions/memecoins-pump-or-dump/overview/ai-assisted-start)
tab: your Kaggle key, the competition link, one prompt, and a first result in five minutes.
Come back here when you want to know why it worked.

## The whole competition in ten lines

1. You submit a **notebook**, not predictions: it trains inside the run, on CPU, without internet.
2. Every day the bot retrains it on the history before the test day (the last 30 days in `train.csv`, plus the archive if you use it) and scores it on one new day — **real PnL**, not AUC.
3. `submission.csv` holds one number per token: the sell target `tp`, or `0` for *do not buy*.
4. The Kaggle leaderboard is a **sandbox** on one day; the standings that matter are the bot's, on this tab.
5. **The competition closes on 30 November 2026, 23:59 UTC.** That is the freeze: your last version is locked.
6. Then **14 days of scoring** on days that did not exist at the freeze — 1–14 December.
7. The official score is the **sum** of those 14 daily PnLs. Skipping everything scores exactly zero.
8. To be eligible for prizes, send your notebook to the bot — **[@pumpfun_competition_bot](https://t.me/pumpfun_competition_bot)** — at least once and link your Kaggle account (`/link`) before the freeze; unlinked entries are scored under an anonymous code. Scoring through the bot is also **3–4× faster than on Kaggle**: your notebook runs on dedicated hardware and the trial score comes straight back to the chat. The bot is also your direct line to the organisers: we see everything you write there and answer right in that chat — questions, errors, ideas, we are there to help.
9. Prizes for ten places plus community awards; a public review of the winning notebooks comes before payment.
10. The exact numbers live in "How this competition is built" further down; the rules are on the Rules tab.

## First: join the chat

Most of what you will want to ask is faster to ask than to look up.

👉 **[t.me/BlockchainExploratorsChat](https://t.me/BlockchainExploratorsChat)**

That is where the organisers and participants sit. Several people there work with Solana and
on-chain data professionally, so questions about the domain itself — how launches behave, what a
bundle really means, why a pool ends up empty — get answered properly rather than guessed at.
Questions about the competition mechanics get answered there too, usually within minutes.

The submission bot is the same story in private: that one chat is both where you upload your
notebook and your direct line to the whole organising team. Everything you write there is read by
the organisers, and the answer comes back from a person, not from a model. You are not going to be
left alone with an error message you cannot parse.

### Open solutions from the league

Three participants have opened the notebooks that earned their league results, with a digest of
the approach and the author's own comment. The posts live in the chat; the notebooks are public in
the Code tab of this competition. This is the fastest way to see what actually works on this data.

- **viktorparamonov** — wallet and "buy fingerprint" reputation, a ladder of take-profit classifiers.
  Post: https://t.me/BlockchainExploratorsChat/1625 · Notebook: https://www.kaggle.com/code/parrotexplorator/pump-or-dump-solution-by-viktorparamonov-v11
- **emoslut** — pool microstructure, label-free wallet profiles, one fixed 7x exit.
  Post: https://t.me/BlockchainExploratorsChat/1626 · Notebooks: https://www.kaggle.com/code/parrotexplorator/pump-or-dump-solution-by-emoslut-league-v6 and https://www.kaggle.com/code/parrotexplorator/pump-or-dump-solution-by-emoslut-early-v2
- **Petro S** — holder structure, snipers, market regime, expected-value exits, built from the prompt on the AI-assisted start tab.
  Post: https://t.me/BlockchainExploratorsChat/1627 · Notebook: https://www.kaggle.com/code/parrotexplorator/pump-or-dump-solution-by-petro-s-v1

You can also open a topic in the **Kaggle discussions** for anything that should stay on the
record. Two things people usually go looking for there are on this page instead: the **starter
notebooks** are further down, and the **standings** are in the Standings section of this tab,
rewritten once a day after each rotation.

If something on these pages is unclear or looks wrong, say so. Ambiguity in the rules is a bug,
and we would rather fix it than have you work around it.

## A living competition

Be warned, and be part of it: this format has more moving parts than a normal Kaggle competition —
a daily walk-forward, a bot, a freeze, a review window, community awards — and some details we will
only get right once real participants are running through it. We will adjust things along the way,
based on your feedback and on what turns out to be necessary. The Rules page holds the core of what a
solution may and may not do; everything else on these pages describes how the league is configured
**right now**.

## What is going on here, in plain terms

On Solana there is a website called **pump.fun** where anyone can create a new coin in a few clicks. Thousands are created every day. Almost all of them are jokes, and almost all of them go to zero. A handful explode in value within minutes.

Every new coin goes through the same two stages:

**Stage 1 — the bonding curve.** At birth the coin can only be bought through a fixed formula: the more people buy, the higher the price climbs, along a preset curve. Think of a vending machine with a published price ladder — no negotiation, no other sellers, just the machine. This stage is a filter: most coins die here because nobody shows up.

**Stage 2 — migration.** If enough people buy in (about 85 SOL worth), the curve is exhausted and the coin "graduates": the money collected is used to open a **real trading pool** where anyone can trade freely, price set by supply and demand. That transition is called **migration**, and it is the moment this competition is about.

**The two stages are one chart.** The split is an artefact of how pump.fun is built, not something a
trader sees: the price simply keeps going, curve trades and pool trades on the same line, and
migration is one tick on it. The history explains the shape. Pump.fun set out to solve *launching*:
before it, creating a coin meant funding a liquidity pool yourself and being able to pull it — the
classic rug. The bonding curve removed that step: no pool, no creator liquidity, a fixed formula
anyone can buy from, and the collected SOL locked until the curve is full. At first the graduated
coins were handed to an outside exchange (Raydium); later pump.fun opened its own pool venue,
PumpSwap, so the second stage now runs on its own rails too. Two mechanisms, one price series —
and the seam between them is where this competition looks.

Migration is the coin's public debut. It is also when the frenzy peaks — the first minutes after migration are where nearly everything happens. Most coins collapse almost immediately. A few multiply many times over.

## Where this comes from, and what is at stake

**There was a competition before this one.**
[Solana Skill Sprint — Memcoin Graduation](https://www.kaggle.com/competitions/solana-skill-sprint-memcoin-graduation)
was organised and run personally by **Dmitry Dryomov**, a member of this community — 363 teams,
a $5,625 prize fund, no institution behind it. It worked, and it also drew a fair number of
objections: about what the label really measured, about how much of the signal was leakage, about
whether the winning solutions would hold up on data that did not exist when they were written.

This competition is the attempt to take every one of those objections seriously. The target is a
tradeable outcome rather than a label that looks good on paper; tokens that could not actually be
traded are filtered out of the universe; the real scoring happens forward in time, on days that had
not happened when your code was submitted; pre-trained models are excluded by construction; and
every solution is published so that the claims can be checked rather than trusted.

**The prize fund is $5,000, sponsored by Dmitry Dryomov, and it is split across ten places** — the exact split is in the Prizes section. That is deliberate: with a metric this noisy, a single winner would be close to a lottery, and ten places is what makes the ranking mean something.

**There are separate incentives for public work, on top of the prize places.** Notebooks with
interesting approaches, analyses of the data, ideas shared on the forum — material that is useful
to other participants is rewarded as well. These incentives are **not fixed**: there is no set amount
and no set share of the fund, and they are awarded at the organisers' discretion, during the
competition and/or once it ends. You do not need to top the table to be compensated for making
everyone else better.

**Every submitted solution becomes public once the competition ends** — not only the final ones, every version that was uploaded. That is deliberate. One of the goals here is to raise the
level of the whole group — machine-learning practitioners on one side, blockchain developers and
on-chain analysts on the other — and to bring those two communities closer together. Both sides
have half of what this problem needs, and they rarely sit in the same room.

**Prizes are paid after a public review window.** Once the competition closes, the prize-winning
solutions stay open for the community to examine for leakage, rule violations and anything else
that would make a result unearned. If nothing is found, the prizes are distributed. This is not a
formality: it is the reason the solutions are published in the first place.

## Your job

You are placed **exactly 60 seconds after a coin migrates**. You can see everything that happened up to that second: every purchase on the curve, who bought, how much, and the first minute of real trading. You cannot see one millisecond beyond it.

For each coin you answer one question: **do I buy this, and if so, when do I sell?**

You express the answer as a **single number**, and that number is your **take-profit level** —
the multiple at which you want to be sold out automatically.

Only `0` has a fixed meaning: **skip this coin, do not buy it.** Every other value is a level
**you pick yourself**, anywhere from `3` to `100`. It is a dial, not a menu:

| you submit | what it means |
|---|---|
| `0` | skip — do not buy at all |
| `4` | buy, sell automatically at **4×** my entry price |
| `7.5` | buy, sell automatically at **7.5×** |
| `30` | buy, but hold out all the way to **30×** |

That multiple is what traders call an **"x"**: 7x means seven times what you paid. Fractional
levels are fine — `7.5` is as valid as `7`.

So the number *is* your forecast of how far the coin will run. Naming `7` is not choosing
"option 7" from a list; it is saying "I think this one gets at least seven times bigger, and I
want out there."

And if it never reaches the level you named, no sale is triggered: you hold to the end of the
hour and sell at whatever it is worth by then — usually far less than you paid.

That is the whole game. No trading, no timing, no order management — one number per coin.

## Why this is genuinely hard

You are not just guessing "will it go up". You must guess **how far**, because your level decides your payout:

- Ask for too little (say `3x`) and you sell a coin that was about to do `40x`.
- Ask for too much (say `50x`) and the sale never triggers — you hold to the end of the hour and eat the loss.

And the odds get steep fast. In this dataset, out of every 100 coins:

- about **28** ever double
- about **6** reach 5x (it drifts between 5 and 7 from week to week)
- about **2** reach 10x
- **less than one** reaches 20x

Meanwhile the typical coin ends the hour worth a few percent of what you paid — a loss of well over **90%**. So buying everything is financial suicide, and buying nothing scores exactly zero. The skill is picking the rare ones — and naming the right level on them.

## The timeline

![Timeline: what you see and what you predict](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F30600083%2Ff140483611e5fcb5bf85d19471bb9613%2Ftimeline_en.png?generation=1787489556006938&alt=media)

Everything to the **left** of the decision point is given to you as data. Everything to the **right** is what you are predicting.

## A worked example

A coin migrates. In its first 60 seconds you see heavy buying from many different wallets. You decide it has a real chance and submit `tp = 8`.

- If it reaches **8x** within the hour, you sell there: profit `8 − 1 − 0.3 = +6.70`
- If it only reaches 5x and then fades to 0.4x by the end of the hour: `0.4 − 1 − 0.3 = −0.90`

The `1` is your own money back, and `0.3` is trading costs. Skipping would have scored `0` — safe, but you never win anything.

---

## Where you submit — and why it is not just Kaggle

Kaggle is a great place to run this: the data lives there, the notebooks run there, the tooling is
familiar. But it has one limitation that matters enormously here.

Kaggle's **code competition** mode — where the host hides the test data and Kaggle itself executes
your notebook against it — is not available to *community* competitions like this one. Only
Kaggle-run competitions get it.

Without it, a leaderboard on on-chain data is close to meaningless. Every test token is a real
Solana token whose outcome is permanently recorded on the blockchain. Anyone can look it up in
seconds. A public leaderboard here measures willingness to look things up, not skill.

So we built the missing piece ourselves. The **league bot**
[@pumpfun_competition_bot](https://t.me/pumpfun_competition_bot) does what a code competition would do:
it takes your notebook, runs it in a sealed sandbox with no network access, on data you have never
seen, and scores the result. That is what makes an honest ranking possible.

### How the bot works

- **You submit once.** From then on the bot re-runs *that same notebook* on every rotation against
  the freshly slid window and updates the standings. No daily re-uploading — you send a new file
  only when you actually want to change your solution.
- **Every submission is checked before it runs**: a static scan for network access, shell escapes
  and embedded binaries, then an automated code review that also verifies no pre-trained model was
  smuggled in.
- **Then it runs in a sandbox** — no network, 4 CPU cores, 31 GB of RAM, **one hour** of wall time.
  That hour is on dedicated hardware: it corresponds to roughly **3.5–4 hours of a Kaggle CPU
  kernel**, so a notebook that finishes on Kaggle in a couple of hours is comfortably inside it. The
  same limit applies to the trial run when you upload and to every daily rotation.
- **Your score comes back in the chat**, along with a PnL chart for the current window.

**Every run the bot does happens in Kaggle's own image, not an imitation of it.** That covers the
whole scoring path: the trial run when you first send the notebook, and every re-run on every
rotation afterwards. Nothing is scored anywhere else. It is the official CPU
image that Kaggle notebooks themselves execute in — built in the open at
[github.com/Kaggle/docker-python](https://github.com/Kaggle/docker-python) and published as
`gcr.io/kaggle-images/python` — pinned to a fixed version (currently `v170`) and referenced by its
exact digest. Same Python, same library versions, same everything, and you can read exactly what is
in it: the Dockerfile is public.

We verified that claim rather than assuming it: a real Kaggle notebook was re-run in this sandbox
and produced a submission file **identical to Kaggle's own output, byte for byte** — all 478,832
predictions matching exactly. The pin matters for that: the image is versioned, and comparing a
notebook from an older environment against a newer image would not be a fair test.

Practically this means two things for you. Whatever runs in your Kaggle notebook will run in the
league unchanged, with no environment surprises. And if you prefer to work locally, pulling the
same public image gives you a bit-for-bit reproduction of both.

### That chat is two things at once

**It is where you upload your notebook, and it is your private line to the whole organising team.**
The same conversation. You drop a file in, the run comes back with a score — and in the same window
you can ask anything at all and a person will answer.

The bot moves files and runs code. It does not answer you; we do.

**Everything you write there, we see** — questions, complaints, a notebook that failed with an error
you cannot read, a half-formed idea you are not sure about. It lands in front of the organisers
immediately, and the reply comes back into the same chat. There is no separate support address, no
ticket queue, no waiting room, and nothing you write gets lost between systems.

**The replies are written by humans.** Not a language model, not a canned answer set: the people who
built this competition and know the data. The automated part is exactly the part that should be
automated — the static checks and the sandbox run on your notebook. Everything you say in words is
read and answered by a person.

This is deliberate, and it is the part of the design we care about most. The domain is unfamiliar to
most machine-learning people, the data has traps we hit ourselves, and a competition where you are
alone with a red error message and no one to ask is a competition most people quietly abandon on
day two. You will not be left alone with something you do not understand.

So ask. "Why did my run fail", "is this feature legal", "what does this column actually mean",
"is my idea stupid" — all of it is a normal message to send. The worst outcome is that someone
explains something you already knew.

### Linking your Kaggle account to the bot

The bot knows you by your Telegram account; the standings and your published notebook live on
Kaggle. Nothing connects the two automatically, and we will not take anyone's word for a Kaggle
username — otherwise anybody could claim to be anybody.

So there is a one-time handshake, and the bot walks you through it: send `/link`, and it asks you
to make one ordinary submission on this competition with a short comment, from the Kaggle account
you want to be known by. That is the whole procedure — a couple of minutes, once. Nothing is posted
anywhere, and nobody sees your Telegram handle: a submission comment is visible only to you and
the organisers. The bot confirms in chat, and from then on the standings show your Kaggle name.

One Kaggle account maps to exactly one Telegram account. **Linking is required for prizes**: an unlinked entry is scored — in the daily rotations and in the
final table alike — under an anonymous code (the bot tells you yours; your Telegram identity is never
shown anywhere), but it cannot be paid —
we need to know which Kaggle account the published solution and the prize belong to. Do it early; it
takes two minutes.

### Teams

You can team up, and you do it on Kaggle — the Team tab of the competition, with Kaggle's own
invitations and merges. The bot reads the composition from there, so there is nothing to register
with us and no team commands to learn. `/team` in the bot shows what we currently see.

One rule shapes everything else: **a team is scored on a single notebook, the leader's.** A team
of three has one active solution, exactly like an individual.

That is deliberate, and the reason is arithmetic. This score is noisy — ten copies of the same
model differing only in random seed produce totals spread over dozens of points. If a team were
scored on the best of its members' separate notebooks, then three people submitting three
independent solutions would collect the best of three draws from that noise, a free advantage of
roughly the size that separates a good method from a bad one. Teaming up should pay because three
people build a better notebook, not because three tickets win more often than one.

The rest follows from it:

- maximum team size is **10**, Kaggle's default;
- a change of leader applies from the **next** rotation, never backwards, so the standings cannot
  be repainted with whoever happens to be ahead today;
- every member must have linked their Kaggle account (`/link`) — an unlinked member is invisible to
  us, and a team whose leader is unlinked is not scored as a team;
- composition **freezes together with the code freeze**, since the final scoring runs on days that
  do not exist yet at that moment.

Prizes go to the team as a unit, split as the team declares (equal shares by default). The part of
community-contribution awards stay individual: it follows whoever published the notebook.

### If you would rather just use Kaggle

Nothing about your workflow changes. Download the data, work in Kaggle notebooks, submit to the
Kaggle leaderboard, iterate there as much as you like — all of that works exactly as you expect.

Two things make you eligible for prizes, both before the freeze: **send your notebook to the bot at
least once**, and **link your Telegram to your Kaggle account** — `/link` in the bot, then one
submission on Kaggle with the code as the description. That is it. One message and one submission,
and your solution is in the league under your Kaggle name.

## The setting, in market terms

On pump.fun, a token first trades on a bonding curve. Once the curve is bought out, the token **migrates**: an AMM pool is created on PumpSwap and the token starts trading freely. That moment is the starting gun — most of a token's life happens in the minutes that follow.

This competition puts you at that moment, exactly **60 seconds after migration**, with everything the chain knew up to that instant. For each token you make one decision:

- **skip it** — submit `tp = 0`, you get `0`
- **buy it, and name your own take-profit** — submit any `tp` between `3` and `100`

Then the hour plays out and you are paid what the trade would actually have paid.

## The decision you are really making

A binary "will it pump?" call is only half the problem. The other half — the one that decides whether a strategy makes money — is **how far**. This competition asks for both in a single number.

- Set the take-profit **too low** and you clip your winners: you exit a 40x at 5x.
- Set it **too high** and the exit never fires. You ride the position to the end of the hour, and by then the median token has lost most of its value.
- Set it deliberately out of reach (say `100`) and you have made a real, legitimate choice: *hold for the whole hour*. Sometimes that is the right call.

So `tp` carries your full opinion: whether to be in at all, and how big the move will be. Being right about direction but wrong about magnitude will cost you.

## Why this is hard

Reaching for higher multiples pays linearly but happens exponentially less often. In this dataset:

| level | share of tokens that reach it |
|---|---|
| 2x | ~28% |
| 3x | ~14% |
| 5x | ~6% |
| 10x | ~2% |
| 20x | ~0.4% |
| 50x | ~0.08% |

Meanwhile the median token ends the hour at a few hundredths of its entry price — a loss of well over 90%. Buying indiscriminately is ruinous at any fixed take-profit level; selection is not optional.

## Starter notebooks — three, in the order to read them

All three run on the CPU kernel with internet disabled, train inside the run, and write a valid
`submission.csv` — fork any of them and submit as-is. They are meant to be read in order, and each
one says what it does *not* do.

**1. Minimal submission**
https://www.kaggle.com/code/parrotexplorator/pump-or-dump-1-minimal-submission

The shortest path from the files to a submission that is not all zeros: five numbers that are
already in the CSVs (trades and failed transactions before the snapshot, curve age, deployer's
share, bundled buys), one small model for *"will this reach 5x"*, buy every token whose score
clears a threshold fixed from training, at `tp = 5`. It checks itself the only honest way — one fold per day on the last week of
training, each fold trained on tokens whose outcome was already known an hour before that day
started — and writes the file in the exact shape the scorer expects. Start here even if you intend
to end somewhere else: the walk-forward table is the habit to keep.

**2. Full feature model**
https://www.kaggle.com/code/parrotexplorator/pump-or-dump-2-full-feature-model

The heavy version. Reads the tape — every curve trade, reverted ones counted separately, and the
first sixty seconds on the pool — into about twenty-five per-token features, each one a sentence
of market structure; adds twenty launch features from the creation transaction; builds **wallet
reputation** under the one-hour resolution rule so that it is a legal feature and not a leak; and
stacks a two-stage cascade (exclude what will die, score what is left) on top. Prices come from
pool reserves (`new_price`), never from a trade's own amounts, and every token is decided on its
own against a threshold set from training — no ranking inside the test day. Sixteen embargoed
daily folds at four depths, with the cumulative PnL drawn against the only line that matters, zero.
The closing section says how little of the resulting number to believe.

**3. Data analysis — what moves what**
https://www.kaggle.com/code/parrotexplorator/pump-or-dump-3-data-analysis

No model. A walk through the dataset with charts and tables, asking one question of every column:
does it separate the tokens that ran from the tokens that died, and by how much. The universe and
the depth floor; the outcome and why buying everything loses at every take-profit level; hour and
weekday against regime; the launch transaction; the bonding curve, including what the failed
transactions say; the first sixty seconds; the deployers and wallets that come back, with the
resolution rule applied; and a summary of rank correlations and how the strong features overlap.
It ends with the traps: the two places where a reasonable line of pandas quietly uses the future.

### What the notebooks agree on

*Exclusion beats selection.* The largest effects in the data are negative — heavy insider share at
launch, an instant curve fill, a price already vertical in the first minute. Throw those away first.

*Flow beats price.* Among the positive signals, money still arriving at the end of the window and
the size of the largest buy are the ones that hold up.

*Depth is the enemy.* Every policy degrades as it takes more tokens per day; the useful shape is a
few trades a day, and skipping a day costs exactly zero.

*The edge is real and thin.* Break-even precision at `tp = 5` is about 17%. The better
configurations sit in the low twenties at the tightest depths, on a few dozen trades, with a seed
spread as wide as the gaps between them. Bag your seeds, and do not believe a comparison smaller
than that spread.

*Leakage here does not look like a broken split.* It looks like a `groupby` over the whole
training file. Notebook 2 builds the reputation feature the legal way and notebook 3 shows, on
deployers, what the illegal way looks like. The walk-forward numbers in each notebook are the
honest comparison; the public leaderboard is one day.

Corrections and disagreements in the discussions or in the bot chat, please. The scoring window
is forward in time, so telling the truth here costs you nothing.

## Benchmarks

Three reference points frame the whole problem:

- **Skip everything** — scores exactly `0`. Beating zero is the actual bar.
- **Buy everything** at any single fixed level — deeply negative (thousands of units of loss on this data).
- **Perfect foresight** — an order of magnitude above zero.

The gap between `0` and perfect foresight is the money on the table. A good model lives somewhere inside it.

## What you get

The **raw trade tape**, not pre-cooked features: every bonding-curve trade before migration and every PumpSwap trade of the first 60 seconds, with full columns — pool reserves before and after each trade, wallets, fees, timestamps. Plus token creation metadata including bundle structure.

Nothing after the 60-second snapshot is given to you for test tokens. That is the point.

## Data quality note

The universe is deliberately cleaned. A large share of raw pump.fun "migrations" produce pools that are essentially empty — the bonding curve completes with almost no SOL in it, so the resulting pool holds dust and any tiny trade prints an extreme price. Those tokens produce spectacular-looking multiples that could never be traded. They are excluded here, along with non-SOL-quoted pools and flagged manipulated launches, so that a multiple in this dataset means a move you could actually have captured.

## A simulation is not a trading account

Read this before you take a good score here as a signal to go and trade.

The metric is a clean, deliberately simplified model of a trade: you buy at the snapshot price, you
are credited `tp − 1 − 0.3` if the sustained maximum reaches your level, and otherwise you exit at
the end of the hour. That is enough to make the competition well-posed and comparable across
participants. It is **not** a faithful model of what happens when real money meets a one-minute-old
pool.

What it does not model, concretely:

- **Your own impact.** You fill at a price the tape printed without you. In pools this thin, a real
  order of any size moves the price it is trying to take, and the size you can deploy is bounded by
  a depth that changes second to second.
- **Getting filled at all.** The exit is credited when the price *reaches* your level. Live, an
  order fills where there is liquidity on the other side; a spike through your level on two trades
  is not the same thing as an exit you could actually have taken. Discarding the top prints when
  computing `max_x` softens this — it does not remove it.
- **Costs that vary.** The flat `0.3` is a stand-in for round-trip cost. Real fees, priority fees
  and failed transactions you still pay for are neither flat nor known in advance.
- **Latency and competition.** You are not alone at the snapshot. Other people's bots see the same
  tape and act on it faster than a notebook can.
- **Capital and concurrency.** The score sums per-token PnL as if every position were the same size
  and capital were unlimited. A live book has neither property.
- **A cleaned universe.** We removed hollow pools, non-SOL pairs and flagged launches for you. Live,
  detecting those in real time is part of the job — and doing it wrong is where a lot of the
  advertised "100x" outcomes come from.

So a positive score here is evidence that you can rank launches better than chance under a fixed
idealised payoff. It is a real, hard-won result, and it is a necessary step toward a live strategy.
It is not the same thing as a live strategy, and the gap between the two has ended more trading
accounts than bad models have.

**None of which is a reason not to try.** Success is achievable — the top of the ranking here is
above the break-even line, on data we all share. But it is the product of stubborn, careful work
rather than one clever idea: reading market microstructure honestly, resisting the features that
flatter your validation, and accepting that most of what you try will not work. What makes it worth
doing is where it sits — the intersection of machine learning and on-chain engineering, two of the
fastest-moving and least settled areas in the field, with public data and no established playbook.

## How this competition is built

### League mechanics as currently configured

These are the operational settings the bot and the daily cycle run on today. They are not rules and
may be tuned (see "A living competition" above and Rules §11).

- **Key dates.** The Kaggle competition closes on **30 November 2026, 23:59 UTC**, and that is the
  freeze: versions uploaded to the bot before **1 December, 00:00 UTC** are the ones that count.
  Scored period: **1–14 December** (fourteen rotations on days that did not exist at the freeze).
  Results follow the last scored day and the review window. After the freeze the bot stops
  accepting new notebooks; whatever you sent last keeps running. Everything before the freeze is practice with a public scoreboard — a score
  accumulated while you can still change the notebook is partly a fit to days you have already seen.
- **How scoring works.** Every day is a rotation: your ranked notebook is retrained on the labelled
  history before the test day (the last two hours before it are excluded from training) and scored on that
  one day; the daily table is that day's PnL alone. A version counts only for test days that
  started after it was uploaded (00:00 UTC), so a new upload appears with a lag of about two days.
  The final score is the **sum** of the 14 daily PnLs after the freeze — days that did not exist
  when your notebook was fixed.
- **A run that fails scores `0`** — the same as a submission that skips every token, during the
  season and in the scored period alike. Zero wins nothing, so a crash cannot be used as shelter on
  a bad day. Failures caused by our infrastructure are retried and never count against you.
- **Teams:** maximum size 10; a change of leader takes effect from the next rotation, never
  retroactively; composition freezes together with the code freeze (30 November, 23:59 UTC) — teams formed or
  changed after that do not count for the final scoring. The team's prize is split as the team declares when it
  forms; absent a declaration, equal shares.

### Why CPU only

Solutions run on **CPU**. No GPU is available for scoring, and notebooks should not expect one.

This is a deliberate design choice, for four reasons:

- **Access.** Anyone can take part and anyone can reproduce a result. No one is priced out of the
  leaderboard by hardware.
- **Infrastructure.** Standing up and maintaining GPU capacity for scoring every submission on
  every rotation is complex and expensive — this competition re-runs solutions daily, not once.
- **Reproducibility.** Results on differing GPUs are not reliably identical. Numerical differences
  across hardware make a re-run hard to trust, and everything here rests on re-running.
- **What we want the competition to reward.** The interesting work is understanding the domain and
  turning it into good features whose contribution you can actually measure — not stacking a black
  box that nobody, including its author, can explain. A CPU budget nudges the whole field toward
  interpretable models and honest feature work.

Practically, this is not a constraint on quality: gradient-boosted trees and linear models on
well-built features are strong here, and the whole feature pass over a window takes about a minute.

### The spirit of it

The metric is money, not accuracy. Overfitting the leaderboard is easy and useless; the interesting question is whether the edge is real. Zero is a respectable score — a strategy that reliably beats zero is doing something genuinely difficult.

  