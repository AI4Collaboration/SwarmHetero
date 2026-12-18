# Kimi and GLM versus three Kimi agents

**We are stopping this configuration.** With team sharing enabled, mixed teams won three of eight task comparisons. The mean margin of +6.62 points depended on a single task. Removing Hermite changes it to −0.18. Spending and truncation imbalances in the independent condition limit what we can infer about communication.

## What we tested

The [independent regrouping study](../independent_regrouping/README.md) found that mixed teams beat the average of the two homogeneous rosters but fell short of Kimi alone on the eight tasks with complete held-out scores. This follow-up used eight different AlphaEvolve tasks and a common dollar cap.

Each task had four matches. Pair A matched KKG against KKK. Pair B matched KGG against a separate KKK team. Both pairs ran with team sharing on and off. K is Kimi K3.1 Pro and G is GLM 5.3 Flash. Each team had three seats. [Schedule](schedule.csv) records the models, seats, seeds, instance sizes and settings.

- Each seat saw its own development feedback. Shared teams could also see up to three distinct verified programs and notes from previous rounds. The two teams never exchanged code.
- Both teams paused after reaching USD 1. Each saw the opponent's best development score from full rounds costing at most USD 1 in total, or a notice that no score qualified. In 25 of 32 matches both teams had a score to share. There was no control without this announcement.
- After each round, a team stopped at USD 2 in attributed spend, subject to a USD 2.10 ceiling. Each team selected its highest valid development score, breaking ties by earlier round and lower seat index. We froze all selections before testing the larger instances with the [repository verifier](../../src/swarm_diversity/benchmarks/alphaevolve.py). Five selected programs failed the held-out check and scored zero.

## Results

Each task scores its eight teams on a common scale, 100 times the held-out score divided by that task's maximum, or zero if all scores are zero. Within each mode we average the mixed-minus-KKK margins of A and B. Each task gets one vote. J is the change in the margin when both teams enable sharing.

| Metric | Mean | Median | Wins / losses / ties | Mean excluding Hermite |
|---|---:|---:|---:|---:|
| S, shared | +6.6177 | −0.0024 | 3 / 4 / 1 | −0.1805 |
| I, independent | −4.8478 | −0.0779 | 2 / 5 / 1 | +0.1273 |
| J, S − I | +11.4656 | +0.0252 | 4 / 3 / 1 | −0.3078 |

The performance threshold required six positive S values, median S of at least one point and a positive mean after omitting any one task. The communication threshold required six positive J values and a positive median change for the mixed teams themselves. Neither passed. The sign count uses unrounded scores. One positive S was about 7.6 × 10⁻¹⁴ points on the planar distance task. Treating it as a tie gives two wins, four losses and two ties.

On Hermite both shared KKK entries failed the larger instance. One returned invalid coefficients and one failed to converge. Kimi authored both shared mixed-team winners. Of the 93.88-point change in the relative margin on this task, 86.75 points came from lower KKK scores with sharing.

Mixed teams improved under sharing on seven tasks, with a median gain of 0.169 points. Visibility was asymmetric. After round one, GLM could see Kimi code in 114 of 156 shared mixed-team turns. Kimi could see GLM code in 10 of 135. These counts describe exposure. They cannot establish reuse or explain a change in the opponent's performance.

## Cost and quality checks

| Mode | KG USD | KKK USD | Relative gap | KG output limit rate | KKK output limit rate |
|---|---:|---:|---:|---:|---:|
| Shared | 32.7827 | 33.0291 | 0.752% | 49.56% | 40.54% |
| Independent | 32.5907 | 33.1029 | 1.571% | 53.87% | 40.26% |

All 32 paired gaps were under USD 0.10. The independent mode exceeded both the 1% aggregate spend tolerance and the 10 percentage point truncation tolerance. Across completed seats, GLM hit the limit 291/358 times and Kimi 241/770 times. Results remain exploratory.

The original provider was unavailable. All paid runs used Switchpoint US. We reduced the minimum final output allowance from 3,072 to 2,048 tokens when necessary. The account recorded USD 136.609872858. Of this, USD 131.505363260 was attributable to specific requests, including USD 2.80087510 for 30 interrupted attempts. A network disconnect left 54 in-flight requests without receipts. We charged the remaining USD 5.104509598 to the incident reserve and resumed those requests, including three GLM retries. We cannot assign that amount to individual teams.

Replaying complete rounds with a common USD 2 cutoff retained all 64 selected programs. The USD 1.50 and 1.75 cutoffs retained 52 and 60 respectively. All three gave the same shared task win count. Six tasks had at least four rounds for every team. Restricting those tasks to four rounds gave mean S of −0.572 points.

## Reproduce the comparisons

Run `python3 results/kg_vs_kkk/replay.py` from the repository root. The script reads local CSVs with the Python standard library. It makes no model calls.

- [Team results](results.csv) and [match records](matches.csv) include the frozen selections, midpoint scores and held-out outcomes. Match signs use +1 for KG, −1 for KKK and 0 for ties.
- [Task margins](effects.csv) include separate A and B contrasts and changes for each side. [Budget snapshots](caps.csv) use only complete rounds.
- [Attempt records](calls.csv) omit provider request IDs. A failed attempt contributes to cost. Its replacement fills the seat. The 1,158 itemized attempts correspond to 1,128 completed seats.
